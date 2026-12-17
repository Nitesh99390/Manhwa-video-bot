#!/usr/bin/env python3
"""Recap video bot: send a webtoon/manhwa chapter PDF, get back a Hindi video.
Default (VIDEO_MODE=dialogue): the text in the speech bubbles is read, translated
with Google Translate and voiced with edge-tts (Madhur), panel by panel.
Chapters with adult/explicit content are refused.

Uses Pyrogram (pyrofork) so files up to 2 GB can be downloaded and uploaded,
which the plain Bot API (20 MB download / 50 MB upload) can't do.
Settings come from .env next to this file (see .env.example).
"""

import asyncio
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

from pyrogram import Client, enums, filters  # noqa: E402
from pyrogram.errors import FloodWait, MessageIdInvalid, MessageNotModified  # noqa: E402

from recap.config import Settings, work_root  # noqa: E402
from recap.panels import PdfError  # noqa: E402
from recap.pipeline import make_recap  # noqa: E402
from recap.render import RenderError  # noqa: E402
from recap.script import ContentRejected, ScriptError  # noqa: E402
from recap.translate import TranslateError  # noqa: E402
from recap.tts import TtsError  # noqa: E402

API_ID = int(os.environ.get("API_ID", "0") or 0)
API_HASH = os.environ.get("API_HASH", "").strip()
BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_USER_IDS", "").replace(" ", "").split(",") if x}
MAX_PDF_MB = int(os.environ.get("MAX_PDF_MB", "200"))
KEEP_FILES = os.environ.get("KEEP_FILES", "0") in ("1", "true", "yes")
UPLOAD_LIMIT = 2000 * 1024 * 1024

for name, val in (("API_ID", API_ID), ("API_HASH", API_HASH), ("BOT_TOKEN", BOT_TOKEN), ("ALLOWED_USER_IDS", ALLOWED)):
    if not val:
        raise SystemExit(f"{name} missing hai. .env file mein daalo.")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("pyrogram").setLevel(logging.WARNING)
log = logging.getLogger("recap_bot")

SETTINGS = Settings()
WORK = work_root()
app = Client("recap_bot", api_id=API_ID, api_hash=API_HASH, bot_token=BOT_TOKEN,
             workdir=str(Path(__file__).resolve().parent), parse_mode=enums.ParseMode.DISABLED)

queue: asyncio.Queue = asyncio.Queue()
waiting: list = []      # jobs not started yet
current = None          # job running now


class Job:
    def __init__(self, message, status):
        self.message = message
        self.status = status
        self.user = message.from_user.id
        self.cancel = threading.Event()
        self.dir = WORK / f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"


class Status:
    """One status message, edited in place, at most every few seconds."""

    def __init__(self, msg):
        self.msg = msg
        self.last = 0.0
        self.text = ""

    async def set(self, text, force=False):
        now = time.monotonic()
        if text == self.text or (not force and now - self.last < 4):
            return
        self.text, self.last = text, now
        try:
            await self.msg.edit_text(text)
        except MessageNotModified:
            pass
        except FloodWait as e:
            self.last = now + e.value
        except MessageIdInvalid:
            pass
        except Exception as e:  # noqa: BLE001
            log.warning("status edit failed: %s", e)


def _mb(n):
    return f"{n / 1024 / 1024:.1f} MB"


def _bar_cb(status, verb):
    async def cb(cur, total):
        if total:
            await status.set(f"{verb}... {cur * 100 // total}% ({_mb(cur)} / {_mb(total)})")
    return cb


def allowed(_, __, m):
    return bool(m.from_user and m.from_user.id in ALLOWED)


only_allowed = filters.create(allowed)

HELP = (
    "Chapter ka PDF bhejo (webtoon/manhwa, har page ek lambi image). Main panels kaatunga, "
    "har bubble ka text padhunga, Google Translate se Hindi karunga, Madhur ki awaaz mein "
    "bolwaunga aur har panel ko uski awaaz ke hisaab se set karke 16:9 video bhejunga.\n\n"
    "Adult ya explicit content wale chapters ka video nahi banega.\n\n"
    "/mode    dialogue ya recap mode badlo\n"
    "/voice   madhur / swara / dual voice badlo\n"
    "/status  queue dekho\n/cancel  apna chal raha ya queue wala kaam roko"
)


@app.on_message(filters.private & filters.command(["start", "help"]))
async def start(_, m):
    if m.from_user.id not in ALLOWED:
        await m.reply_text(f"Ye bot private hai. Tumhara user id: {m.from_user.id}")
        return
    await m.reply_text(HELP)


@app.on_message(filters.private & only_allowed & filters.command("mode"))
async def mode_cmd(_, m):
    parts = (m.text or "").split(maxsplit=1)
    if len(parts) < 2:
        await m.reply_text(
            f"Abhi mode: {SETTINGS.mode}\n\n"
            "Badalne ke liye bhejo:\n"
            "/mode dialogue  (bubbles dub + Google Translate)\n"
            "/mode recap     (YouTube style Hinglish storytelling)"
        )
        return
    choice = parts[1].strip().lower()
    if choice not in ("dialogue", "recap"):
        await m.reply_text("Sirf 'dialogue' ya 'recap' choose karo.")
        return
    SETTINGS.mode = choice
    await m.reply_text(f"Mode ab '{choice}' par set ho gaya hai.")


@app.on_message(filters.private & only_allowed & filters.command("voice"))
async def voice_cmd(_, m):
    parts = (m.text or "").split(maxsplit=1)
    if len(parts) < 2:
        fv = SETTINGS.female_voice or "off"
        await m.reply_text(
            f"Male/Default voice: {SETTINGS.voice}\nFemale voice: {fv}\n\n"
            "Badalne ke liye bhejo:\n"
            "/voice dual    (Male=Madhur, Female=Swara)\n"
            "/voice madhur  (Sabke liye Madhur)\n"
            "/voice swara   (Sabke liye Swara)"
        )
        return
    choice = parts[1].strip().lower()
    if choice == "dual":
        SETTINGS.voice = "hi-IN-MadhurNeural"
        SETTINGS.female_voice = "hi-IN-SwaraNeural"
        await m.reply_text("Dual voice ON: Male = Madhur, Female = Swara.")
    elif choice == "madhur":
        SETTINGS.voice = "hi-IN-MadhurNeural"
        SETTINGS.female_voice = ""
        await m.reply_text("Voice set: Sabke liye Madhur.")
    elif choice == "swara":
        SETTINGS.voice = "hi-IN-SwaraNeural"
        SETTINGS.female_voice = ""
        await m.reply_text("Voice set: Sabke liye Swara.")
    else:
        await m.reply_text("Sirf 'dual', 'madhur', ya 'swara' bhejo.")


@app.on_message(filters.private & only_allowed & filters.command("status"))
async def status_cmd(_, m):
    running = "Abhi ek video ban raha hai." if current else "Abhi kuch nahi chal raha."
    await m.reply_text(f"{running}\nQueue mein: {len(waiting)}")


@app.on_message(filters.private & only_allowed & filters.command("cancel"))
async def cancel_cmd(_, m):
    n = 0
    for job in list(waiting):
        if job.user == m.from_user.id:
            job.cancel.set()
            n += 1
    if current and current.user == m.from_user.id:
        current.cancel.set()
        n += 1
    await m.reply_text("Rok diya." if n else "Tumhara koi kaam nahi chal raha.")


@app.on_message(filters.private & only_allowed & filters.document)
async def on_pdf(_, m):
    doc = m.document
    name = (doc.file_name or "").lower()
    if doc.mime_type != "application/pdf" and not name.endswith(".pdf"):
        await m.reply_text("Sirf PDF file bhejo.")
        return
    if doc.file_size and doc.file_size > MAX_PDF_MB * 1024 * 1024:
        await m.reply_text(f"PDF {_mb(doc.file_size)} ka hai, limit {MAX_PDF_MB} MB hai.")
        return
    ahead = len(waiting) + (1 if current else 0)
    msg = await m.reply_text(f"Mil gaya. Queue mein {ahead} kaam aage hain." if ahead else "Mil gaya, shuru kar raha hoon.")
    job = Job(m, Status(msg))
    waiting.append(job)
    await queue.put(job)


async def run_job(job):
    st = job.status
    job.dir.mkdir(parents=True, exist_ok=True)
    pdf = job.dir / "chapter.pdf"
    await st.set("PDF download ho raha hai...", force=True)
    await job.message.download(file_name=str(pdf), progress=_bar_cb(st, "PDF download ho raha hai"))

    title = Path(job.message.document.file_name or "Chapter").stem.replace("_", " ").strip()
    res = await make_recap(pdf, job.dir, SETTINGS, progress=st.set, cancel=job.cancel, title=title)
    if res.size_bytes > UPLOAD_LIMIT:
        await st.set(f"Video {_mb(res.size_bytes)} ka bana, Telegram limit 2000 MB hai. "
                     ".env mein VIDEO_CRF badhao ya VIDEO_HEIGHT kam karo.", force=True)
        return
    await st.set("Video upload ho raha hai...", force=True)
    mins, secs = divmod(int(res.duration), 60)
    caption = f"{res.title or 'Chapter'}\n\n{mins}:{secs:02d} min • {res.panels} panels • {res.lines} lines"
    await job.message.reply_video(
        str(res.video), caption=caption[:1000], duration=int(res.duration), width=res.width,
        height=res.height, thumb=str(res.thumb) if res.thumb else None, supports_streaming=True,
        file_name="recap.mp4", progress=_bar_cb(st, "Video upload ho raha hai"))
    await job.message.reply_document(str(res.script_txt), file_name="script.txt",
                                     caption="Har panel ka original text aur Hindi translation")
    await st.set(f"Ho gaya. Video {_mb(res.size_bytes)}, {mins}:{secs:02d} min.", force=True)


async def worker():
    global current
    while True:
        job = await queue.get()
        if job in waiting:
            waiting.remove(job)
        if job.cancel.is_set():
            await job.status.set("Cancel kar diya.", force=True)
            continue
        current = job
        started = time.monotonic()
        try:
            await run_job(job)
            log.info("job done in %.0fs", time.monotonic() - started)
        except InterruptedError:
            await job.status.set("Cancel kar diya.", force=True)
        except ContentRejected as e:
            log.info("refused chapter: %s", e)
            await job.status.set("Is chapter mein adult/explicit content mila, isliye iska video nahi banega.", force=True)
        except (PdfError, ScriptError, TranslateError, TtsError, RenderError) as e:
            log.warning("job failed: %s", e)
            await job.status.set(f"Video nahi ban paya: {e}"[:3500], force=True)
        except Exception as e:  # noqa: BLE001
            log.exception("job crashed")
            await job.status.set(f"Kuch gadbad ho gayi: {type(e).__name__}: {e}"[:3500], force=True)
        finally:
            current = None
            if not KEEP_FILES:
                shutil.rmtree(job.dir, ignore_errors=True)


async def main():
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg nahi mila. sudo apt install ffmpeg")
    await app.start()
    me = await app.get_me()
    log.info("Bot @%s chal raha hai. mode=%s reader=%s translate=%s voice=%s %dx%d",
             me.username, SETTINGS.mode, SETTINGS.llm_provider, SETTINGS.translate_provider,
             SETTINGS.voice, SETTINGS.width, SETTINGS.height)
    task = asyncio.create_task(worker())
    try:
        await asyncio.Event().wait()
    finally:
        task.cancel()
        await app.stop()


if __name__ == "__main__":
    app.run(main())



"""The whole job: PDF -> panels -> text -> Hindi voice -> MP4.

VIDEO_MODE=dialogue (default): the text already in the bubbles is read, translated
  with Google Translate and voiced line by line; every panel stays on screen exactly
  as long as its own lines take, and tall panels scroll to the bubble being spoken.
VIDEO_MODE=recap: Gemini writes its own retelling and that is voiced instead.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .dialogue import Line, read_dialogue
from .panels import cut_panels
from .render import Shot, build_shots, make_thumb, probe, render_video, segment_cues, write_ass
from .script import ScriptError, write_script
from .translate import translate_all
from .tts import SAMPLE_RATE, narrate, synth_many, write_wav

log = logging.getLogger(__name__)


@dataclass
class Result:
    video: Path
    script_txt: Path
    thumb: Path | None
    title: str
    duration: float
    width: int
    height: int
    panels: int
    lines: int
    size_bytes: int


def _voice_for(line, settings):
    if line.gender == "female" and settings.female_voice:
        return settings.female_voice
    return settings.voice


def dialogue_timeline(panels, lines, clips, settings):
    """Place every line's clip on one timeline, panel by panel.
    Returns (audio samples, shots, caption cues)."""
    sr = SAMPLE_RATE
    by_panel = defaultdict(list)
    for i, line in enumerate(lines):
        by_panel[line.panel].append(i)
    t = 0.0
    shots, cues, placed = [], [], []
    for p in panels:
        idxs = by_panel.get(p.index, [])
        aspect = p.height / max(p.width, 1)
        start = t
        if not idxs:
            # no text: a short look, a bit longer for tall panels so the scroll isn't rushed
            t += min(6.0, settings.silent_panel + 0.6 * max(0.0, aspect - 1.5))
            shots.append(Shot(p.path, start, t))
            continue
        t += settings.panel_lead
        known = [lines[i].y for i in idxs if lines[i].y is not None]
        focus = []
        for k, i in enumerate(idxs):
            line, clip = lines[i], clips[i]
            d = len(clip) / sr
            y = line.y if line.y is not None else (k + 0.5) / len(idxs) if not known else known[min(k, len(known) - 1)]
            placed.append((t, clip))
            cues.append((t, t + d, line.hindi))
            # camera reaches the bubble just as its line starts and leaves just before it ends
            focus.append((t - start + min(0.25, 0.2 * d), y))
            focus.append((t - start + d - min(0.3, 0.25 * d), y))
            t += d
            if k < len(idxs) - 1:
                t += settings.line_gap
        t += settings.panel_tail + (0.6 if aspect > 2.0 else 0.0)
        shots.append(Shot(p.path, start, t, focus))
    audio = np.zeros(int(math.ceil(t * sr)) + 1, dtype=np.int32)
    for at, clip in placed:
        a = int(round(at * sr))
        audio[a:a + len(clip)] += clip[: max(0, len(audio) - a)]
    audio = np.clip(audio, -32768, 32767).astype(np.int16)
    return audio, shots, cues


async def _dialogue(panels, workdir, settings, say, cancel, reader):
    dlg = await read_dialogue(panels, settings, reader=reader, progress=say, cancel=cancel)
    lines = dlg.lines
    if not lines:
        raise ScriptError("Panels mein koi text nahi mila. Bina text wale chapter ke liye VIDEO_MODE=recap use karo.")
    tr_name = "Local AI (Qwen)" if settings.translate_provider == "local_llm" else "Google Translate"
    await say(f"{len(lines)} lines mili. {tr_name} se Hindi kar raha hoon")
    hindi = await asyncio.to_thread(translate_all, [l.text for l in lines], settings)
    for line, h in zip(lines, hindi):
        line.hindi = h
    if settings.outro_text:
        lines.append(Line(panel=panels[-1].index, text=settings.outro_text,
                          kind="narration", hindi=settings.outro_text))

    txt = workdir / "script.txt"
    out = []
    for line in lines:
        who = f" {line.speaker}" if line.speaker else ""
        out.append(f"[Panel {line.panel}] ({line.kind}{who})\n  {line.text}\n  {line.hindi}")
    txt.write_text("\n".join(out) + "\n", encoding="utf-8")

    clips = await synth_many([(l.hindi, _voice_for(l, settings)) for l in lines], settings,
                             workdir / "audio", progress=say, cancel=cancel)
    audio, shots, cues = dialogue_timeline(panels, lines, clips, settings)
    wav = workdir / "audio" / "narration.wav"
    write_wav(audio, wav)
    return wav, shots, cues, len(audio) / SAMPLE_RATE, txt, "", len(lines)


async def _recap(panels, workdir, settings, say, cancel, writer):
    script = await write_script(panels, settings, writer=writer, progress=say, cancel=cancel)
    txt = workdir / "script.txt"
    lines = [script.title, ""] if script.title else []
    lines += [f"[{', '.join(map(str, s.panels))}] {s.text}" for s in script.segments]
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    wav, timings = await narrate(script.segments, settings, workdir / "audio", progress=say, cancel=cancel)
    shots = build_shots(script.segments, timings, {p.index: p for p in panels})
    return wav, shots, segment_cues(script.segments, timings), timings[-1][2], txt, script.title, len(script.segments)


async def make_recap(pdf_path, workdir, settings, progress=None, cancel=None, writer=None, title=""):
    """progress: async fn(text) for status updates. cancel: threading.Event.
    writer: test hook (a stub reader for dialogue mode, a stub writer for recap mode)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()

    async def say(text):
        if progress:
            await progress(text)

    await say("PDF se panels nikaal raha hoon")
    panels = await asyncio.to_thread(cut_panels, pdf_path, workdir / "panels",
                                     settings.max_pages, settings.max_panels, cancel)
    await say(f"{len(panels)} panels mile")

    if settings.mode == "recap":
        wav, shots, cues, total, txt, got_title, n_lines = await _recap(panels, workdir, settings, say, cancel, writer)
    elif settings.mode == "dialogue":
        wav, shots, cues, total, txt, got_title, n_lines = await _dialogue(panels, workdir, settings, say, cancel, writer)
    else:
        raise ScriptError(f"VIDEO_MODE '{settings.mode}' samajh nahi aaya (dialogue ya recap).")

    ass = None
    if settings.captions:
        ass = workdir / "captions.ass"
        write_ass(cues, ass, settings)

    await say("Video render ho raha hai 0%")

    def on_render(frac):
        asyncio.run_coroutine_threadsafe(say(f"Video render ho raha hai {int(frac * 100)}%"), loop)

    out = workdir / "recap.mp4"
    await asyncio.to_thread(render_video, shots, total, wav, ass, out, settings, on_render, cancel)
    info = probe(out)
    thumb = await asyncio.to_thread(make_thumb, out, workdir / "thumb.jpg", min(1.0, total / 2))
    return Result(out, txt, thumb, got_title or title, info["duration"], info["width"], info["height"],
                  len(panels), n_lines, out.stat().st_size)



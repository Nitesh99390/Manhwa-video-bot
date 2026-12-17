#!/usr/bin/env python3
"""Make a video from one chapter PDF, without Telegram.

    python make_video.py chapter.pdf
    python make_video.py chapter.pdf -o out/ch1.mp4 --mode dialogue --size 1280x720

Settings come from .env / environment variables (GEMINI_API_KEY, VOICE_MODEL, ...),
the same ones the bot uses. The flags below override a few of them.
"""

import argparse
import asyncio
import logging
import os
import shutil
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


def main():
    ap = argparse.ArgumentParser(description="Chapter PDF -> narrated recap video")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="output .mp4 (default: next to the PDF)")
    ap.add_argument("--mode", choices=["dialogue", "recap"], help="dialogue = voice the bubbles (default), recap = retold story")
    ap.add_argument("--size", help="video size, e.g. 1920x1080 or 1280x720")
    ap.add_argument("--voice", help="edge-tts voice, e.g. hi-IN-MadhurNeural")
    ap.add_argument("--bgm", help="optional BGM audio file or folder of tracks")
    ap.add_argument("--bgm-volume", type=float, help="BGM volume 0.01..1.0 (default 0.12)")
    ap.add_argument("--workdir", type=Path, help="keep working files here (panels, audio, logs)")
    args = ap.parse_args()

    if args.mode:
        os.environ["VIDEO_MODE"] = args.mode
    if args.size:
        w, h = args.size.lower().split("x")
        os.environ["VIDEO_WIDTH"], os.environ["VIDEO_HEIGHT"] = w, h
    if args.voice:
        os.environ["VOICE_MODEL"] = args.voice
    if args.bgm:
        os.environ["BGM_PATH"] = args.bgm
    if args.bgm_volume is not None:
        os.environ["BGM_VOLUME"] = str(args.bgm_volume)

    from recap.config import Settings
    from recap.pipeline import make_recap
    from recap.script import ContentRejected

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.pdf.is_file():
        sys.exit(f"PDF not found: {args.pdf}")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not installed")

    settings = Settings()
    workdir = args.workdir or args.pdf.with_suffix("").with_name(args.pdf.stem + "_work")
    out = args.out or args.pdf.with_suffix(".mp4")

    last = {"stage": None, "t": 0.0}

    async def progress(text):
        # print each stage once, then at most every 10 seconds
        stage = text.split("(")[0].rstrip("0123456789% ")
        now = time.monotonic()
        if stage != last["stage"] or now - last["t"] >= 10:
            print("..", text, flush=True)
            last.update(stage=stage, t=now)

    try:
        res = asyncio.run(make_recap(args.pdf, workdir, settings, progress=progress, title=args.pdf.stem))
    except ContentRejected:
        sys.exit("Adult/explicit content found, no video made.")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(res.video, out)
    shutil.copy(res.script_txt, out.with_suffix(".txt"))
    print(f"\nDone: {out}  ({res.duration:.0f}s, {res.panels} panels, {res.lines} lines, {res.size_bytes / 1e6:.1f} MB)")
    print(f"Script: {out.with_suffix('.txt')}")
    if args.workdir is None:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()



#!/usr/bin/env python3
"""Checks the bot against chapters built exactly like real ones: a ReportLab PDF,
20 pages, each page one 719 x 6395 JPEG filling the page, no text layer.

The made-up chapter has textured panel art, speech bubbles with text, white /
black / gradient / coloured gutters, a panel and a lone bubble that cross a page
break, panels taller than a screen, and one very tall panel spread over two pages.

    pip install reportlab
    python test_real_format.py
"""

import asyncio
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas as rl_canvas

from recap.config import Settings
from recap.dialogue import StubReader
from recap.panels import MAX_PANEL_RATIO, cut_panels, iter_pages
from recap.pipeline import make_recap
from recap.render import probe
from recap.script import _jpeg_bytes

PW, PH, PAGES = 719, 6395, 20
rng = random.Random(7)
nrng = np.random.default_rng(7)
FONT = ImageFont.load_default(size=26)


def art(w, h, seed, bubbles=(), flat_band=None):
    """Busy panel art: colour gradient + noise + shapes + bubbles with text."""
    r = np.random.default_rng(seed)
    c0, c1 = r.integers(40, 220, 3), r.integers(40, 220, 3)
    t = np.linspace(0, 1, h)[:, None, None]
    base = (c0 * (1 - t) + c1 * t).repeat(w, axis=1)
    base = base + r.normal(0, 9, (h, w, 3))
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(max(3, h // 250)):
        x, y = r.integers(0, w - 80), r.integers(0, max(1, h - 80))
        d.ellipse((x, y, x + r.integers(40, 200), y + r.integers(40, 200)), fill=tuple(int(v) for v in r.integers(0, 255, 3)))
    if flat_band:  # a thin flat sky band inside the panel (must NOT split it)
        y0, y1 = flat_band
        d.rectangle((0, y0, w, y1), fill=(200, 225, 245))
    for frac, text in bubbles:
        cy = int(h * frac)
        d.ellipse((90, cy - 55, w - 90, cy + 55), fill="white", outline="black", width=3)
        d.text((w // 2, cy), text, fill="black", font=FONT, anchor="mm")
    d.rectangle((0, 0, w - 1, h - 1), outline="black", width=3)
    return img


def lone_bubble(w, text):
    img = Image.new("RGB", (w, 150), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 10, w - 60, 140), fill="white", outline="black", width=3)
    d.text((w // 2, 75), text, fill="black", font=FONT, anchor="mm")
    return img


def narration_box(w, text):
    img = Image.new("RGB", (w - 120, 120), (250, 245, 220))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, img.width - 1, img.height - 1), outline="black", width=3)
    d.text((img.width // 2, 60), text, fill="black", font=FONT, anchor="mm")
    return img


def build_chapter(path):
    """Returns the list of designed blocks: (top, bottom, kind, texts)."""
    H = PW * 0 + PH * PAGES
    pages = [Image.new("RGB", (PW, PH), "white") for _ in range(PAGES)]

    def paste(img, x, y):
        for i in range(y // PH, min(PAGES - 1, (y + img.height - 1) // PH) + 1):
            pages[i].paste(img, (x, y - i * PH))

    def gutter(y0, y1, kind):
        if kind == "white":
            return
        if kind == "black":
            col = np.zeros((y1 - y0, PW, 3)) + 5
        elif kind == "gradient":
            col = np.linspace(255, 0, y1 - y0)[:, None, None].repeat(PW, 1).repeat(3, 2)
        else:
            col = np.zeros((y1 - y0, PW, 3)) + np.array([210, 230, 250])
        paste(Image.fromarray(col.astype(np.uint8)), 0, y0)

    blocks = []
    y = 200
    n = 0
    plan = []
    # regular panels, with some special cases placed at chosen spots
    while y < H - 3000:
        n += 1
        if n == 3:
            h = 2700                     # taller than a screen, below the split limit
        elif n == 7:
            h = 9000                     # very tall: crosses a page, gets split for reading
        else:
            h = rng.randint(450, 1500)
        if n == 5:                       # make panel 5 straddle the page-2/page-3 break
            y = max(y, 2 * PH - h // 2)
        plan.append((y, h, n))
        y += h + rng.randint(120, 420)
        if n == 9:                       # a lone bubble sitting across a page break
            y = (y // PH + 1) * PH - 75
            plan.append((y, 150, "lone"))
            y += 150 + 200
        if n == 12:                      # narration box on a black gutter
            plan.append((y, 120, "box"))
            y += 120 + 300
    gutter_kinds = ["white", "black", "gradient", "colour"]
    prev_end = 0
    for i, (top, h, kind) in enumerate(plan):
        gk = gutter_kinds[i % 4] if kind != "box" else "black"
        gutter(prev_end, top, gk)
        if kind == "box":
            gutter(top, top + h, "black")
        if kind == "lone":
            img, texts = lone_bubble(PW, "Is anyone there?"), ["Is anyone there?"]
        elif kind == "box":
            img, texts = narration_box(PW, "Three days later..."), ["Three days later..."]
        else:
            texts = [f"Panel {kind} first line!", f"Panel {kind} second line."]
            img = art(PW, h, kind, bubbles=[(0.15, texts[0]), (0.8, texts[1])],
                      flat_band=(h // 2, h // 2 + 20) if kind == 2 else None)
        paste(img, 60 if kind == "box" else 0, top)
        if kind == "lone":               # the bubble itself is rows 10..140 of its 150px tile
            blocks.append((top + 10, top + 140, kind, texts))
        else:
            blocks.append((top, top + h, kind, texts))
        prev_end = top + h
    gutter(prev_end, H, "white")

    c = rl_canvas.Canvas(str(path), pagesize=(PW, PH))
    for i, pg in enumerate(pages):
        jp = Path(path).with_name(f"p{i:02d}.jpg")
        pg.save(jp, quality=80, dpi=(72, 72))
        c.drawImage(str(jp), 0, 0, width=PW, height=PH)
        c.showPage()
    c.save()
    return blocks


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        check.failed = True


check.failed = False


async def main():
    tmp = Path(tempfile.mkdtemp(prefix="real_fmt_"))
    pdf = tmp / "chapter.pdf"
    blocks = build_chapter(pdf)
    print(f"PDF {pdf.stat().st_size / 1e6:.1f} MB, {len(blocks)} designed blocks")

    t0 = time.time()
    pages = list(iter_pages(pdf, 120))
    check(len(pages) == 20 and all(p.size == (PW, PH) for p in pages), "20 pages read as 719x6395 images (no re-render)")
    del pages
    panels = cut_panels(pdf, tmp / "cut")
    print(f"cut {len(panels)} panels in {time.time() - t0:.1f}s")

    # every designed block must sit inside one cut panel; the very tall one may be split in pieces
    for top, bottom, kind, _ in blocks:
        inside = [p for p in panels if p.top < bottom and p.bottom > top]
        if kind == 7:
            covered = sum(min(p.bottom, bottom) - max(p.top, top) for p in inside)
            check(len(inside) >= 3 and covered >= (bottom - top) - 10 and all(p.height <= MAX_PANEL_RATIO * PW for p in inside),
                  f"9000px panel split into {len(inside)} readable pieces")
        else:
            ok = len(inside) == 1 and inside[0].top <= top + 3 and inside[0].bottom >= bottom - 3
            check(ok, f"block {kind} ({top}-{bottom}, {bottom - top}px) kept whole in one panel")
    others = [b for b in blocks if b[2] != 7]
    for p in panels:
        hits = [b for b in others if p.top < b[1] and p.bottom > b[0]]
        if len(hits) > 1:
            check(False, f"panel {p.index} merged blocks {[h[2] for h in hits]}")
    check(len(panels) == len(blocks) - 1 + len([p for p in panels if p.top < blocks[6][1] and p.bottom > blocks[6][0]]),
          f"no extra or missing panels ({len(panels)})")

    # what Gemini receives stays readable: original width for normal panels
    sizes = [Image.open(__import__("io").BytesIO(_jpeg_bytes(p.path))).size for p in panels]
    check(all(w >= 600 for w, h in sizes), f"panels go to Gemini at readable width (min {min(w for w, _ in sizes)}px)")

    # full run in dialogue mode with a reader that returns the designed bubble text
    def block_for(p):
        return max(blocks, key=lambda b: min(p.bottom, b[1]) - max(p.top, b[0]))
    texts = {}
    for p in panels:
        b = block_for(p)
        if b[2] != 7 or p.top <= b[0] + 5:  # in the tall panel only the first piece has the first bubble
            texts[p.index] = b[3]
    s = Settings(llm_provider="stub", tts_provider="stub", translate_provider="stub", width=854, height=480, fps=24)
    t0 = time.time()
    res = await make_recap(pdf, tmp / "job", s, writer=StubReader(texts=texts), title="Ch 1")
    took = time.time() - t0
    info = probe(res.video)
    print(f"video {info['duration']:.1f}s, {res.size_bytes / 1e6:.1f} MB, {res.panels} panels, {res.lines} lines, made in {took:.0f}s")
    check(info["has_audio"] and info["width"] == 854, "video has picture and sound")
    check(abs(info["duration"] - res.duration) < 0.5, "video length matches the narration")
    check(res.lines == sum(len(v) for v in texts.values()), "every bubble line was voiced")
    print("work dir:", tmp)
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

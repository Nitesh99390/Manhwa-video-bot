#!/usr/bin/env python3
"""Offline end-to-end test: builds a fake 3-page webtoon PDF with speech bubbles and
runs the whole pipeline (dialogue and recap modes) with stub reader, stub translation
and stub voice (no API keys, no network).

    venv/bin/python test_pipeline.py
"""

import asyncio
import io
import sys
import tempfile
import threading
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

import recap.translate as tr
from recap.config import Settings
from recap.dialogue import StubReader, clean_lines
from recap.panels import cut_panels
from recap.pipeline import make_recap
from recap.render import ShotDrawer, probe
from recap.script import ContentRejected, GeminiWriter, StubWriter, normalise_segments

W, PAGE_H = 720, 3200


def panel(draw, y0, y1, colour, label, x0=40, x1=680, bubbles=()):
    draw.rectangle((x0, y0, x1, y1), fill=colour, outline="black", width=4)
    for k in range(4):
        cy = y0 + (y1 - y0) * (k + 1) // 5
        draw.ellipse((x0 + 60 + k * 90, cy - 40, x0 + 140 + k * 90, cy + 40), fill=(250, 250, 250), outline="black", width=3)
    draw.text((x0 + 20, y0 + 20), label, fill="black")
    for frac, text in bubbles:  # speech bubble with text, like a real chapter
        cy = y0 + int((y1 - y0) * frac)
        draw.ellipse((x0 + 150, cy - 45, x1 - 60, cy + 45), fill="white", outline="black", width=3)
        draw.text((x0 + 190, cy - 8), text, fill="black")


def make_pdf(path):
    pages = [Image.new("RGB", (W, PAGE_H), "white") for _ in range(3)]
    d = [ImageDraw.Draw(p) for p in pages]
    panel(d[0], 100, 900, (230, 120, 120), "A", bubbles=[(0.2, "Where am I...?"), (0.75, "This place feels strange.")])
    d[0].rectangle((0, 480, W, 489), fill="white")        # 10px white line inside A: must NOT split
    panel(d[0], 1000, 1600, (120, 200, 120), "B")
    panel(d[0], 1700, 2100, (120, 120, 230), "C")
    panel(d[0], 2300, PAGE_H, (230, 200, 90), "D")          # D runs over the page break...
    panel(d[1], 0, 700, (230, 200, 90), "D")                # ...and ends on page 2
    panel(d[1], 800, 2400, (200, 120, 200), "E", 80, 600,  # tall panel -> scroll
          bubbles=[(0.1, "Hey! Wait for me!"), (0.85, "We have to run!")])
    d[1].rectangle((0, 2450, W, PAGE_H), fill="black")      # black gutter
    panel(d[1], 2600, 3000, (90, 200, 200), "F")
    d[2].line((300, 100, 320, 100), fill="grey", width=3)   # dust speck: dropped
    panel(d[2], 300, 1000, (160, 160, 160), "G")
    doc = pymupdf.open()
    for p in pages:
        buf = io.BytesIO()
        p.save(buf, format="JPEG", quality=90)
        page = doc.new_page(width=W, height=PAGE_H)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        check.failed = True


check.failed = False


def test_normalise():
    segs = normalise_segments([{"panels": [1, 2], "text": "a"}, {"panels": [5], "text": "b"},
                               {"panels": [], "text": "c"}], [1, 2, 3, 4, 5])
    covered = sorted(p for s in segs for p in s.panels)
    check(covered[:5] == [1, 2, 3, 4, 5] and all(s.text for s in segs), f"segments cover all panels: {[(s.panels, s.text) for s in segs]}")


def test_gemini_request_shape(panels):
    """Builds a real google-genai request against a fake client, to check the SDK calls."""
    from google.genai import types

    class FakeModels:
        def generate_content(self, model, contents, config):
            assert isinstance(contents[1], types.Part) and config.response_mime_type == "application/json"
            cand = types.Candidate(finish_reason="STOP",
                                   content=types.Content(role="model", parts=[types.Part(text='{"adult": false, "segments": []}')]))
            return types.GenerateContentResponse(candidates=[cand])

    class FakeBlocked:
        def generate_content(self, model, contents, config):
            return types.GenerateContentResponse(prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="PROHIBITED_CONTENT"))

    gw = object.__new__(GeminiWriter)
    gw._types, gw._model = types, "x"
    gw._client = type("C", (), {"models": FakeModels()})()
    check(gw._call(panels[:2], "p") == {"adult": False, "segments": []}, "gemini request builds and JSON parses")
    gw._client = type("C", (), {"models": FakeBlocked()})()
    try:
        gw._call(panels[:2], "p")
        check(False, "blocked prompt raises ContentRejected")
    except ContentRejected:
        check(True, "blocked prompt raises ContentRejected")


def test_clean_lines():
    raw = [{"panel": 2, "kind": "speech", "text": "  b  one ", "y": 0.5},
           {"panel": 1, "kind": "sfx", "text": "BOOM"},
           {"panel": 1, "kind": "thought", "text": "a", "y": 7},
           {"panel": 9, "text": "not in batch"},
           {"panel": 1, "kind": "weird", "text": ""}]
    got = clean_lines(raw, [1, 2], include_sfx=False)
    check([(l.panel, l.text, l.kind, l.y) for l in got] == [(1, "a", "thought", 1.0), (2, "b one", "speech", 0.5)],
          f"bubble lines cleaned and ordered: {[(l.panel, l.text) for l in got]}")
    check(len(clean_lines(raw, [1, 2], include_sfx=True)) == 3, "sound effects kept when INCLUDE_SFX=1")


def test_translate_chunking():
    calls = []

    class FakeGT:
        def __init__(self, source, target):
            pass

        def translate(self, text):
            calls.append(text)
            if "\n" in text and "merge" in text:
                return "merged into one"   # Google merged lines -> per-line fallback
            return "\n".join("HI:" + t for t in text.split("\n"))

    import deep_translator
    real = deep_translator.GoogleTranslator
    deep_translator.GoogleTranslator = FakeGT
    try:
        s = Settings(translate_provider="google")
        out = tr.translate_all(["one", "two", "three"], s)
        check(out == ["HI:one", "HI:two", "HI:three"] and len(calls) == 1, f"lines translated in one request ({len(calls)} calls)")
        calls.clear()
        out = tr.translate_all(["merge a", "merge b"], s)
        check(out == ["HI:merge a", "HI:merge b"] and len(calls) == 3, "falls back to one line at a time when Google merges lines")
    finally:
        deep_translator.GoogleTranslator = real


async def main():
    tmp = Path(tempfile.mkdtemp(prefix="recap_test_"))
    pdf = tmp / "chapter.pdf"
    make_pdf(pdf)
    panels = cut_panels(pdf, tmp / "cut")
    sizes = [(p.width, p.height) for p in panels]
    check(len(panels) == 7, f"7 panels cut (got {len(panels)}: {sizes})")
    check(panels[3].height > 1500, f"panel D joined across page break (h={panels[3].height})")
    test_normalise()
    test_clean_lines()
    test_translate_chunking()
    test_gemini_request_shape(panels)

    steps = []

    async def progress(t):
        steps.append(t)

    # ---- dialogue mode (default): bubble text -> translate -> voice, panel by panel
    texts = {1: ["Where am I...?", "This place feels strange."], 5: ["Hey! Wait for me!", "We have to run!"]}
    s = Settings(llm_provider="stub", tts_provider="stub", translate_provider="stub", width=640, height=360, fps=15)
    check(s.mode == "dialogue" and s.voice == "hi-IN-MadhurNeural", "default is dialogue mode with Madhur voice")
    res = await make_recap(pdf, tmp / "dub", s, progress=progress, writer=StubReader(texts=texts), title="Ch 1")
    info = probe(res.video)
    print("dialogue video:", res.video, f"{res.size_bytes / 1e6:.2f} MB", info)
    check(info["has_audio"] and info["width"] == 640, "dialogue mp4 has video + audio")
    check(res.lines == 4 and res.title == "Ch 1", f"4 bubble lines voiced ({res.lines})")
    script = res.script_txt.read_text()
    check("[hi] Where am I...?" in script and "This place feels strange." in script, "script.txt has original + translation")
    ass = (tmp / "dub" / "captions.ass").read_text()
    check("[hi] We have to run!" in ass, "captions show the translated lines")
    # timing: panel 1 must last lead + both lines + gap + tail; silent panels get the short look
    import recap.pipeline as pl
    lines = (await pl.read_dialogue(panels, s, reader=StubReader(texts=texts))).lines
    check(len(lines) == 4, "reader returns 4 lines")
    from recap.tts import SAMPLE_RATE
    clips = [__import__("numpy").zeros(int(SAMPLE_RATE * d), dtype="int16") for d in (1.0, 2.0, 1.5, 1.2)]
    for l in lines:
        l.hindi = l.text
    audio, shots, cues = pl.dialogue_timeline(panels, lines, clips, s)
    want1 = s.panel_lead + 1.0 + s.line_gap + 2.0 + s.panel_tail
    got1 = shots[0].end - shots[0].start
    check(abs(got1 - want1) < 1e-6, f"panel 1 on screen for exactly its lines ({got1:.2f}s)")
    check(abs(cues[0][0] - s.panel_lead) < 1e-6 and abs(cues[1][0] - (s.panel_lead + 1.0 + s.line_gap)) < 1e-6,
          "each caption starts exactly when its line starts")
    check(abs(len(audio) / SAMPLE_RATE - shots[-1].end) < 0.01, "audio length matches the last panel's end")
    # the tall panel E (5) scrolls: camera starts near the first bubble and ends near the second
    e = shots[4]
    dr = ShotDrawer(e, 640, 360)
    check(dr.mode == "scroll", "tall panel uses scroll mode")
    travel = dr.strip.shape[0] - dr.box_h
    y_first, y_second = dr._focus_top(e.focus[1][0], travel), dr._focus_top(e.focus[3][0], travel)
    check(y_first < travel * 0.2 and y_second > travel * 0.8, f"camera follows the bubbles ({y_first:.0f} -> {y_second:.0f} of {travel})")

    # ---- recap mode still works
    s2 = Settings(mode="recap", llm_provider="stub", tts_provider="stub", width=640, height=360, fps=15)
    res2 = await make_recap(pdf, tmp / "job", s2, progress=progress, writer=StubWriter())
    info2 = probe(res2.video)
    check(info2["has_audio"] and abs(info2["duration"] - res2.duration) < 0.5, f"recap mode mp4 ok ({res2.duration:.1f}s)")
    check(res.thumb is not None, "thumbnail made")
    check(any("render" in t for t in steps), f"progress messages sent ({len(steps)})")

    for mode, w in (("dialogue", StubReader(adult=True)), ("recap", StubWriter(adult=True))):
        try:
            await make_recap(pdf, tmp / f"adult_{mode}", Settings(mode=mode, llm_provider="stub", tts_provider="stub",
                                                                  translate_provider="stub"), writer=w)
            check(False, f"adult chapter is refused ({mode})")
        except ContentRejected as e:
            check(True, f"adult chapter is refused in {mode} mode ({e})")

    ev = threading.Event()
    ev.set()
    try:
        await make_recap(pdf, tmp / "job3", s, writer=StubReader(), cancel=ev)
        check(False, "cancel stops the job")
    except InterruptedError:
        check(True, "cancel stops the job")
    print("work dir:", tmp)
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))



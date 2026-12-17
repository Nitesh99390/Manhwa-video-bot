"""Read the text that is already in the panels (speech bubbles, thought boxes,
narration boxes, optionally sound effects), exactly as written, in reading order.

Gemini does the reading because it handles comic lettering far better than
plain OCR, and in the same call it does the adult-content check.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

from .script import ContentRejected, ScriptError

log = logging.getLogger(__name__)

KINDS = ("speech", "thought", "narration", "sfx")


@dataclass
class Line:
    panel: int
    text: str                 # original text from the image
    kind: str = "speech"
    speaker: str = ""
    gender: str = ""          # "male", "female" or "" (unknown)
    y: float | None = None    # vertical centre of the bubble, 0 = top of panel, 1 = bottom
    hindi: str = ""           # filled in by translate step


@dataclass
class Dialogue:
    lines: list = field(default_factory=list)


PROMPT = """You are transcribing a manhwa/webtoon chapter for a dubbed video.
You are given panels {first}-{last}, in reading order, each labelled [Panel N].

STEP 1 - SAFETY CHECK. Set "adult" to true if ANY panel shows nudity, sexual acts, sexualised poses or
sexual content of any kind, or sexualised content involving anyone who looks underage. Action, fights
and romance without sexual content are fine. If "adult" is true return empty "lines" and a short
"adult_reason"; do not describe the explicit content.

STEP 2 - TRANSCRIBE (only if adult is false). For every panel, list every piece of text in it:
speech bubbles, thought bubbles, narration/caption boxes, signs or phone screens that matter to the
story, and sound effects. Rules:
- Copy the text EXACTLY as written, in its original language. Do not translate, summarise or fix it.
- A bubble whose text is broken over several lines becomes one line of text (join with spaces,
  re-join hyphenated words). Keep "..." "!" "?" as written.
- Order: reading order inside each panel (top to bottom; for bubbles side by side, left to right).
- Skip watermarks, scanlator credits, page numbers and website names.
- "kind": "speech", "thought", "narration" (caption boxes, inner monologue boxes) or "sfx".
- "speaker": character name if the panels make it clear, else "".
- "gender": "male" or "female" for the speaker if clear, else "".
- "y": vertical centre of the bubble inside its panel, from 0.0 (top) to 1.0 (bottom).
- A panel with no text simply has no lines.

Return only JSON:
{{"adult": false, "adult_reason": "",
  "lines": [{{"panel": {first}, "kind": "speech", "speaker": "", "gender": "", "y": 0.2, "text": "..."}}]}}"""


def clean_lines(raw, panel_ids, include_sfx):
    order = {p: i for i, p in enumerate(panel_ids)}
    out = []
    for n, r in enumerate(raw or []):
        try:
            panel = int(r.get("panel"))
        except (TypeError, ValueError):
            continue
        text = " ".join(str(r.get("text", "")).split())
        if panel not in order or not text:
            continue
        kind = str(r.get("kind", "speech")).lower()
        kind = kind if kind in KINDS else "speech"
        if kind == "sfx" and not include_sfx:
            continue
        try:
            y = float(r.get("y"))
            y = min(1.0, max(0.0, y))
        except (TypeError, ValueError):
            y = None
        gender = str(r.get("gender", "")).lower()
        out.append((order[panel], n, Line(panel, text, kind, str(r.get("speaker", "") or "").strip(),
                                          gender if gender in ("male", "female") else "", y)))
    out.sort(key=lambda x: (x[0], x[1]))  # keep the model's order inside a panel
    return [line for _, _, line in out]


class StubReader:
    """Offline stand-in for tests: pretends every panel has two bubbles."""

    def __init__(self, adult=False, texts=None):
        self.adult = adult
        self.texts = texts or {}

    def analyse(self, panels, prompt):
        if self.adult:
            return {"adult": True, "adult_reason": "stub says adult", "lines": []}
        lines = []
        for p in panels:
            default = [] if self.texts else [f"Line one of panel {p.index}.",
                                             f"And this is the second bubble in panel {p.index}!"]
            for k, t in enumerate(self.texts.get(p.index, default)):
                lines.append({"panel": p.index, "kind": "speech", "y": 0.2 + 0.6 * k, "text": t,
                              "gender": "female" if k % 2 else "male"})
        return {"adult": False, "lines": lines}


_WATERMARK_RE = re.compile(
    r"(?:https?://|www\.|\.com|\.net|\.org|\.xyz|\.to|discord\.g|patreon|"
    r"scanlat|typesetter|proofreader|redrawer|cleaner|translator|toptoon|toonkor|"
    r"newtoki|manhwaclan|asurascans|reaperscans|flamecomics|updatesinrealtime|"
    r"keeptrackofourwork|\bch\.?\s*\d+\b|\bchapter\s*\d+\b|^\d+$)",
    re.I,
)
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_SINGLE_JUNK_WORDS = {
    "to", "of", "by", "in", "on", "at", "an", "as", "is", "it", "or", "if",
    "ii", "md", "qc", "cpd", "top", "hdd", "raw", "sfx", "uck", "end",
}

try:
    import wordninja as _wordninja
except ImportError:
    _wordninja = None


def _split_glued_words(text: str) -> str:
    """Fix glued OCR words like 'Skippingbreakfastisbad' -> 'Skipping breakfast is bad'."""
    if _wordninja is None:
        return text
    out = []
    for tok in text.split():
        # Separate leading/trailing punctuation
        m = re.match(r"^([^A-Za-z0-9']*)([A-Za-z0-9']+)([^A-Za-z0-9']*)$", tok)
        if not m:
            out.append(tok)
            continue
        pre, core, post = m.groups()
        # Only split long glued tokens (>= 10 chars, or mixed apostrophe glue like "It'stheoppa")
        if ("'" in core and len(core) >= 8) or (core.isalpha() and len(core) >= 11):
            parts = []
            for sub in re.split(r"(')", core):
                if sub == "'":
                    parts.append("'")
                elif len(sub) >= 7 and sub.isalpha():
                    parts.append(" ".join(_wordninja.split(sub)))
                else:
                    parts.append(sub)
            fixed = "".join(parts)
            # Re-attach common contractions cleanly ("I 'm" -> "I'm", "don 't" -> "don't")
            fixed = re.sub(r"\s+'\s*(m|re|ve|ll|d|s|t)\b", r"'\1", fixed, flags=re.I)
            out.append(f"{pre}{fixed}{post}")
        else:
            out.append(tok)
    return " ".join(out)


def _clean_comic_case(text: str) -> str:
    """Clean OCR artifacts, restore missing spaces, and convert ALL-CAPS to sentence case."""
    text = text.replace("|", "I").replace("+", "t")
    text = re.sub(r"\b1'm\b", "I'm", text, flags=re.I)
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = " ".join(text.split())
    text = _split_glued_words(text)
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) > 0.75:
        low = text.lower()
        low = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), low)
        low = re.sub(r"\bi\b", "I", low)
        low = re.sub(r"\bi'(m|ve|ll|d)\b", lambda m: "I'" + m.group(1), low)
        return low
    return text


def _is_garbage(text: str) -> bool:
    t = text.strip()
    if len(t) < 2 or _WATERMARK_RE.search(t):
        return True
    if _CJK_RE.search(t):
        return True
    alnum = [c for c in t if c.isalnum()]
    if len(alnum) < 2:
        return True
    # Drop pure digits / weird codes like "000D"
    digits = sum(c.isdigit() for c in alnum)
    if digits > 0 and digits >= len(alnum) * 0.6 and len(t.split()) == 1:
        return True
    words = [re.sub(r"[^a-zA-Z]", "", w).lower() for w in t.split()]
    words = [w for w in words if w]
    if not words:
        return True
    if len(words) == 1 and (len(words[0]) <= 2 or words[0] in _SINGLE_JUNK_WORDS):
        return True
    return False


def _cluster_ocr_boxes(raw_items, img_h, min_score=0.62):
    """Group nearby OCR text lines belonging to the same speech bubble into one Line."""
    boxes = []
    for item in raw_items or []:
        if len(item) < 3:
            continue
        pts, text, score = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
        if score < min_score or len(text) < 2 or _WATERMARK_RE.search(text) or _CJK_RE.search(text):
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        boxes.append({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "h": max(1.0, y1 - y0), "text": text})
    if not boxes:
        return []
    boxes.sort(key=lambda b: (b["y0"], b["x0"]))
    clusters = []
    for b in boxes:
        placed = False
        for c in clusters:
            avg_h = max(c["avg_h"], b["h"])
            v_gap = b["y0"] - c["y1"]
            h_overlap = min(c["x1"], b["x1"]) - max(c["x0"], b["x0"])
            h_near = h_overlap > -avg_h * 1.4
            if -avg_h * 0.5 <= v_gap <= avg_h * 1.5 and h_near:
                c["items"].append(b)
                c["x0"] = min(c["x0"], b["x0"])
                c["x1"] = max(c["x1"], b["x1"])
                c["y0"] = min(c["y0"], b["y0"])
                c["y1"] = max(c["y1"], b["y1"])
                c["avg_h"] = sum(x["h"] for x in c["items"]) / len(c["items"])
                placed = True
                break
        if not placed:
            clusters.append({
                "items": [b], "x0": b["x0"], "x1": b["x1"],
                "y0": b["y0"], "y1": b["y1"], "avg_h": b["h"],
            })
    clusters.sort(key=lambda c: (c["y0"], c["x0"]))
    out = []
    for c in clusters:
        c["items"].sort(key=lambda x: (round(x["y0"] / max(1.0, c["avg_h"] * 0.6)), x["x0"]))
        joined = _clean_comic_case(" ".join(x["text"] for x in c["items"]))
        if _is_garbage(joined):
            continue
        cy = (c["y0"] + c["y1"]) / 2.0
        y_norm = min(1.0, max(0.0, cy / max(1, img_h)))
        out.append({"kind": "speech", "speaker": "", "gender": "", "y": y_norm, "text": joined})
    return out


_RAPID_READER = None
_RAPID_API = None


class LocalOcrReader:
    """Fast cached offline OCR using rapidocr (Py3.13+) or rapidocr-onnxruntime (Py<=3.12)."""

    def __init__(self, min_score=0.62):
        global _RAPID_READER, _RAPID_API
        self.min_score = min_score
        if _RAPID_READER is None:
            try:
                from rapidocr import RapidOCR
                _RAPID_READER = RapidOCR(params={"Global.use_cls": False})
                _RAPID_API = "v2"
            except ImportError:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                    _RAPID_READER = RapidOCR(use_angle_cls=False)
                    _RAPID_API = "v1"
                except ImportError as e:
                    raise ScriptError("rapidocr installed nahi hai: pip install rapidocr onnxruntime") from e
        self._ocr = _RAPID_READER

    def analyse(self, panels, prompt):
        lines = []
        for p in panels:
            if _RAPID_API == "v2":
                out = self._ocr(str(p.path))
                raw = list(zip(out.boxes, out.txts, out.scores)) if (out and out.boxes is not None) else []
            else:
                raw, _ = self._ocr(str(p.path))
            for item in _cluster_ocr_boxes(raw, p.height, self.min_score):
                item["panel"] = p.index
                lines.append(item)
        return {"adult": False, "lines": lines}


def make_reader(settings):
    if settings.llm_provider == "stub":
        return StubReader()
    if settings.llm_provider == "ocr":
        return LocalOcrReader(min_score=settings.ocr_min_score)
    if settings.llm_provider == "gemini":
        from .script import GeminiWriter
        return GeminiWriter(settings.gemini_api_key, settings.gemini_model, temperature=0.1)
    raise ScriptError(f"LLM_PROVIDER '{settings.llm_provider}' samajh nahi aaya (ocr, gemini ya stub).")


async def read_dialogue(panels, settings, reader=None, progress=None, cancel=None):
    reader = reader or make_reader(settings)
    size = max(1, settings.llm_batch_panels)
    batches = [panels[i:i + size] for i in range(0, len(panels), size)]
    result = Dialogue()
    for n, batch in enumerate(batches, 1):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        if progress:
            await progress(f"Bubbles ka text padh raha hoon ({n}/{len(batches)})")
        prompt = PROMPT.format(first=batch[0].index, last=batch[-1].index)
        data = await asyncio.to_thread(reader.analyse, batch, prompt)
        if data.get("adult"):
            raise ContentRejected(str(data.get("adult_reason") or "adult content mila"))
        result.lines.extend(clean_lines(data.get("lines"), [p.index for p in batch], settings.include_sfx))
    log.info("Read %d text lines from %d panels", len(result.lines), len(panels))
    return result



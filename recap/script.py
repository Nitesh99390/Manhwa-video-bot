"""Panels -> safety check + Hinglish recap script, using a vision LLM.

Panels go to the model in batches. Each batch returns:
  adult        true if any panel is sexual/explicit (the whole chapter is then refused)
  segments     narration lines, each tied to the panels it talks over
  summary      story so far, fed to the next batch for continuity
"""

import asyncio
import io
import json
import logging
import re
from dataclasses import dataclass, field

from PIL import Image

log = logging.getLogger(__name__)


class ContentRejected(Exception):
    """The chapter has adult/explicit content, or the model refused to read it."""


class ScriptError(Exception):
    pass


@dataclass
class Segment:
    panels: list
    text: str


@dataclass
class Script:
    title: str = ""
    segments: list = field(default_factory=list)


PROMPT = """You are the script writer for a Hindi YouTube channel that makes recap videos of manhwa/webtoon chapters.
You are given panels {first}-{last} of a chapter, in reading order, each labelled [Panel N].

{context}

STEP 1 - SAFETY CHECK. Set "adult" to true if ANY panel shows nudity, sexual acts, sexualised poses or
sexual content of any kind, or sexualised content involving anyone who looks underage. Action,
fights, and romance without sexual content are fine. If "adult" is true,
return empty "segments" and explain briefly in "adult_reason". Do not describe the explicit content.

STEP 2 - SCRIPT (only if adult is false). Write narration in conversational Hinglish, the way Indian
recap YouTubers talk: mostly Hindi with common English words mixed in. Write it ALL in Devanagari script
(English words too, e.g. "हीरो", "पावर", "सिस्टम") so a Hindi text-to-speech voice reads it naturally.
- Third person, present tense, energetic storytelling. Explain what happens and what characters say
  (paraphrase dialogue, read speech bubbles carefully). Use character names when the panels show them.
- Split the narration into segments of 1-3 short sentences. Each segment lists the panel numbers it
  plays over. Together the segments must cover every panel from {first} to {last}, in order, each
  panel exactly once. Several quiet panels can share one segment.
- No headings, emojis, stage directions, or quotes from this prompt.
{position_rules}

Return only JSON:
{{"adult": false, "adult_reason": "", "title": "", "segments": [{{"panels": [{first}], "text": "..."}}],
  "summary": "2-4 sentences in English: story so far, character names, open threads"}}"""

FIRST_RULES = """- This is the start of the chapter: open the first segment with a short hook line.
- Also fill "title" with a catchy video title in Hinglish (Devanagari), under 60 characters."""
MIDDLE_RULES = '- This is the middle of the chapter: continue smoothly, no new intro. Leave "title" empty.'
LAST_RULES = '- This is the final part: end with a short cliffhanger line about what may happen next. Leave "title" empty unless this is also the first part.'


def _jpeg_bytes(path, max_w=1024, max_h=4096):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_w, max_h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


def normalise_segments(raw_segments, panel_ids):
    """Make segments cover every panel in order, exactly once."""
    wanted = list(panel_ids)
    seen = set()
    segs = []
    for s in raw_segments or []:
        text = str(s.get("text", "")).strip()
        ids = [int(p) for p in s.get("panels", []) if str(p).lstrip("-").isdigit()]
        ids = [p for p in ids if p in wanted and p not in seen]
        if not text:
            continue
        seen.update(ids)
        segs.append(Segment(sorted(ids), text))
    # panels the model skipped go to the segment just before them
    for p in wanted:
        if p in seen:
            continue
        target = None
        for s in segs:
            if s.panels and s.panels[0] < p:
                target = s
        if target is None and segs:
            target = segs[0]
        if target is None:
            segs.append(Segment([p], ""))
        else:
            target.panels.append(p)
            target.panels.sort()
        seen.add(p)
    segs = [s for s in segs if s.panels or s.text]
    # a segment with text but no panels borrows the last panel of the previous one
    for i, s in enumerate(segs):
        if not s.panels:
            prev = next((x for x in reversed(segs[:i]) if x.panels), None)
            s.panels = [prev.panels[-1]] if prev else [wanted[0]]
    segs.sort(key=lambda s: s.panels[0])
    return segs


class GeminiWriter:
    def __init__(self, api_key, model, temperature=0.8):
        self._temperature = temperature
        if not api_key:
            raise ScriptError("GEMINI_API_KEY .env mein nahi hai.")
        from google import genai  # imported here so tests don't need it
        from google.genai import types
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def _call(self, panels, prompt):
        types = self._types
        contents = []
        for p in panels:
            contents.append(f"[Panel {p.index}]")
            contents.append(types.Part.from_bytes(data=_jpeg_bytes(p.path), mime_type="image/jpeg"))
        contents.append(prompt)
        resp = self._client.models.generate_content(
            model=self._model,
            contents=contents,
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               temperature=getattr(self, "_temperature", 0.8)),
        )
        fb = getattr(resp, "prompt_feedback", None)
        if fb is not None and getattr(fb, "block_reason", None):
            raise ContentRejected(f"model ne panels padhne se mana kiya ({fb.block_reason})")
        cands = getattr(resp, "candidates", None) or []
        if not cands:
            raise ContentRejected("model ne koi jawab nahi diya (safety block)")
        reason = str(getattr(cands[0], "finish_reason", "") or "")
        if any(k in reason for k in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII", "IMAGE_SAFETY")):
            raise ContentRejected(f"model ne safety ki wajah se roka ({reason})")
        return _parse_json(resp.text)

    def analyse(self, panels, prompt):
        last = None
        for attempt in range(3):
            try:
                return self._call(panels, prompt)
            except ContentRejected:
                raise
            except Exception as e:  # noqa: BLE001  (network, quota, bad JSON)
                last = e
                log.warning("Gemini call failed (try %d): %s", attempt + 1, e)
                import time
                time.sleep(5 * (attempt + 1))
        raise ScriptError(f"Gemini se script nahi bani: {last}")


class StubWriter:
    """Offline stand-in for tests. Never use it for real videos."""

    def __init__(self, adult=False):
        self.adult = adult

    def analyse(self, panels, prompt):
        if self.adult:
            return {"adult": True, "adult_reason": "stub says adult", "segments": []}
        segs = []
        for i in range(0, len(panels), 2):
            group = panels[i:i + 2]
            ids = [p.index for p in group]
            segs.append({"panels": ids, "text": f"Panel {ids[0]} mein hero aage badhta hai aur kahani naya mod leti hai."})
        return {"adult": False, "title": "Test Chapter Recap", "segments": segs, "summary": "stub"}


def make_writer(settings):
    if settings.llm_provider == "stub":
        return StubWriter()
    if settings.llm_provider == "gemini":
        return GeminiWriter(settings.gemini_api_key, settings.gemini_model)
    raise ScriptError(f"LLM_PROVIDER '{settings.llm_provider}' samajh nahi aaya (gemini ya stub).")


async def write_script(panels, settings, writer=None, progress=None, cancel=None):
    writer = writer or make_writer(settings)
    size = max(1, settings.llm_batch_panels)
    batches = [panels[i:i + size] for i in range(0, len(panels), size)]
    script = Script()
    summary = ""
    for n, batch in enumerate(batches, 1):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        if progress:
            await progress(f"Script likh raha hoon ({n}/{len(batches)})")
        first, last = batch[0].index, batch[-1].index
        rules = []
        if n == 1:
            rules.append(FIRST_RULES)
        if n == len(batches):
            rules.append(LAST_RULES)
        if not rules:
            rules.append(MIDDLE_RULES)
        context = f"Story so far (from earlier panels): {summary}" if summary else "These are the first panels of the chapter."
        prompt = PROMPT.format(first=first, last=last, context=context, position_rules="\n".join(rules))
        data = await asyncio.to_thread(writer.analyse, batch, prompt)
        if data.get("adult"):
            raise ContentRejected(str(data.get("adult_reason") or "adult content mila"))
        if n == 1:
            script.title = str(data.get("title") or "").strip()
        script.segments.extend(normalise_segments(data.get("segments"), [p.index for p in batch]))
        summary = str(data.get("summary") or summary)
    if settings.outro_text:
        script.segments.append(Segment([panels[-1].index], settings.outro_text))
    if not any(s.text for s in script.segments):
        raise ScriptError("Model ne khaali script di.")
    return script



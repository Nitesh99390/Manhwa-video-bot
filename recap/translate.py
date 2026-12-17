"""Translate bubble text with local Qwen2.5 GPU LLM, Google Translate (free), or Google Cloud."""

import logging
import re
import time

import requests

log = logging.getLogger(__name__)
CHUNK_CHARS = 1800
CHUNK_LINES = 20
REQ_DELAY = 0.4

_LLM_TOK = None
_LLM_MOD = None


class TranslateError(Exception):
    pass


def _retry(fn, what):
    last = None
    for attempt in range(5):
        try:
            time.sleep(REQ_DELAY)
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            wait = 2.0 * (attempt + 1)
            log.warning("%s failed (try %d): %s (waiting %.1fs)", what, attempt + 1, e, wait)
            time.sleep(wait)
    raise TranslateError(f"Translation nahi hua ({what}): {last}")


def _chunks(texts):
    chunk, size = [], 0
    for i, t in enumerate(texts):
        if chunk and (len(chunk) >= CHUNK_LINES or size + len(t) + 1 > CHUNK_CHARS):
            yield chunk
            chunk, size = [], 0
        chunk.append(i)
        size += len(t) + 1
    if chunk:
        yield chunk


def _gtx_translate(text, source, target):
    r = requests.get(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": source, "tl": target, "dt": "t", "q": text},
        timeout=20,
    )
    r.raise_for_status()
    data = r.json()
    return "".join(part[0] for part in (data[0] or []) if part and part[0])


def _free_google(texts, source, target):
    out = [""] * len(texts)
    for idx in _chunks(texts):
        joined = "\n".join(texts[i] for i in idx)
        res = _retry(lambda j=joined: _gtx_translate(j, source, target), "Google Translate")
        parts = [p.strip() for p in (res or "").split("\n")]
        if len(parts) == len(idx):
            for i, p in zip(idx, parts):
                out[i] = p
        else:
            for i in idx:
                t = texts[i]
                out[i] = (_retry(lambda s=t: _gtx_translate(s, source, target), "Google Translate") or "").strip()
    return out


def _cloud_google(texts, source, target, key):
    out = []
    for start in range(0, len(texts), 100):
        batch = texts[start:start + 100]
        body = {"q": batch, "target": target, "format": "text"}
        if source != "auto":
            body["source"] = source

        def call():
            r = requests.post("https://translation.googleapis.com/language/translate/v2",
                              params={"key": key}, json=body, timeout=30)
            r.raise_for_status()
            return [t["translatedText"] for t in r.json()["data"]["translations"]]
        out.extend(_retry(call, "Cloud Translation"))
    return out


def _load_local_llm(model_id):
    global _LLM_TOK, _LLM_MOD
    if _LLM_MOD is not None:
        return _LLM_TOK, _LLM_MOD
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    log.info("Loading local translator %s on %s ...", model_id, device)
    _LLM_TOK = AutoTokenizer.from_pretrained(model_id)
    _LLM_MOD = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    _LLM_MOD.eval()
    return _LLM_TOK, _LLM_MOD


def _local_llm_translate(texts, model_id, source, target):
    import torch

    tok, mod = _load_local_llm(model_id)
    out = [""] * len(texts)
    sys_prompt = (
        "You are an expert Hindi manhwa/anime dubbing script writer. "
        "Translate each numbered English OCR dialogue line into natural, expressive, conversational Hindi "
        "written in Devanagari script. Fix obvious OCR typos or missing spaces from context. "
        "Use everyday spoken Hindi (not stiff textbook Hindi), keep punctuation (!, ?, ...) for emotion, "
        "and return ONLY the exact same numbered lines: [1] ..., [2] ..., with no extra notes."
    )
    batch_size = 15
    line_re = re.compile(r"^\s*\[(\d+)\]\s*(.+)$")

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        numbered = "\n".join(f"[{k + 1}] {t}" for k, t in enumerate(batch))
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": numbered},
        ]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok([prompt], return_tensors="pt").to(mod.device)
        with torch.no_grad():
            gen = mod.generate(**inputs, max_new_tokens=1024, do_sample=False)
        reply = tok.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        parsed = {}
        for raw_line in reply.splitlines():
            m = line_re.match(raw_line.strip())
            if m:
                parsed[int(m.group(1))] = m.group(2).strip()

        for k in range(len(batch)):
            if (k + 1) in parsed and parsed[k + 1]:
                out[start + k] = parsed[k + 1]

    missing = [i for i, v in enumerate(out) if not v]
    if missing:
        log.warning("Local LLM missed %d lines, falling back to Google Translate for those.", len(missing))
        fb = _free_google([texts[i] for i in missing], source, target)
        for i, val in zip(missing, fb):
            out[i] = val
    return out


def translate_all(texts, settings):
    if not texts:
        return []
    p = settings.translate_provider
    if p == "none":
        return list(texts)
    if p == "stub":
        return [f"[hi] {t}" for t in texts]
    if p == "local_llm":
        try:
            out = _local_llm_translate(texts, settings.local_llm_model, settings.translate_source, settings.translate_target)
        except Exception as e:  # noqa: BLE001
            log.warning("Local LLM translate failed (%s), falling back to Google Translate.", e)
            out = _free_google(texts, settings.translate_source, settings.translate_target)
    elif p == "google":
        out = _free_google(texts, settings.translate_source, settings.translate_target)
    elif p == "google_cloud":
        if not settings.google_translate_key:
            raise TranslateError("GOOGLE_TRANSLATE_API_KEY .env mein nahi hai.")
        out = _cloud_google(texts, settings.translate_source, settings.translate_target, settings.google_translate_key)
    else:
        raise TranslateError(f"TRANSLATE_PROVIDER '{p}' samajh nahi aaya.")
    return [o if o else t for o, t in zip(out, texts)]

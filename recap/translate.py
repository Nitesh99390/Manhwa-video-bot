"""Translate the bubble text with Google Translate (rate-limit safe)."""

import logging
import time

import requests

log = logging.getLogger(__name__)
CHUNK_CHARS = 1800
CHUNK_LINES = 20
REQ_DELAY = 0.4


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
    raise TranslateError(f"Google Translate se translation nahi hua: {last}")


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


def translate_all(texts, settings):
    if not texts:
        return []
    p = settings.translate_provider
    if p == "none":
        return list(texts)
    if p == "stub":
        return [f"[hi] {t}" for t in texts]
    if p == "google":
        out = _free_google(texts, settings.translate_source, settings.translate_target)
    elif p == "google_cloud":
        if not settings.google_translate_key:
            raise TranslateError("GOOGLE_TRANSLATE_API_KEY .env mein nahi hai.")
        out = _cloud_google(texts, settings.translate_source, settings.translate_target, settings.google_translate_key)
    else:
        raise TranslateError(f"TRANSLATE_PROVIDER '{p}' samajh nahi aaya.")
    return [o if o else t for o, t in zip(out, texts)]

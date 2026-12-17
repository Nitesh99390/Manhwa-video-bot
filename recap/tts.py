"""Speech synthesis with Chatterbox Multilingual (local GPU emotional Hindi) or edge-tts."""

import asyncio
import logging
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
SAMPLE_RATE = 24000

_CLEAN_RE = re.compile(r"[^\w\s\u0900-\u097F.,!?;:'\"-]", re.UNICODE)

_CB_MODEL = None
_CB_FAILED = False
_CB_LOCK = asyncio.Lock()


class TtsError(Exception):
    pass


def _run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise TtsError(f"ffmpeg failed: {p.stderr[-400:]}")


def _speakable(text: str) -> str:
    s = _CLEAN_RE.sub(" ", text or "")
    s = " ".join(s.split())
    if not any(ch.isalnum() for ch in s):
        return ""
    return s


def _load_chatterbox():
    global _CB_MODEL, _CB_FAILED
    if _CB_MODEL is not None:
        return _CB_MODEL
    if _CB_FAILED:
        return None
    try:
        import perth
        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            perth.PerthImplicitWatermarker = perth.DummyWatermarker
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        if torch.cuda.is_available():
            device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        else:
            device = "cpu"
        log.info("Loading ChatterboxMultilingualTTS on %s ...", device)
        _CB_MODEL = ChatterboxMultilingualTTS.from_pretrained(device=device)
        return _CB_MODEL
    except Exception as e:  # noqa: BLE001
        log.warning("Chatterbox load failed (%s). Using Edge TTS fallback.", e)
        _CB_FAILED = True
        return None


def _chatterbox_sync(text, wav_path, settings):
    import soundfile as sf

    model = _load_chatterbox()
    if model is None:
        return False
    kwargs = {
        "language_id": "hi",
        "exaggeration": settings.tts_exaggeration,
        "cfg_weight": settings.tts_cfg_weight,
    }
    if settings.voice_ref_audio and Path(settings.voice_ref_audio).exists():
        kwargs["audio_prompt_path"] = settings.voice_ref_audio
    wav = model.generate(text, **kwargs)
    audio_np = wav.squeeze().detach().cpu().numpy().astype(np.float32)
    sf.write(str(wav_path), audio_np, model.sr)
    return wav_path.exists() and wav_path.stat().st_size > 0


async def _edge(text, voice, path, settings):
    import edge_tts
    kwargs = {"rate": settings.voice_rate}
    if settings.tts_proxy:
        kwargs["proxy"] = settings.tts_proxy
    last = None
    for attempt in range(4):
        try:
            await edge_tts.Communicate(text, voice, **kwargs).save(str(path))
            if path.exists() and path.stat().st_size > 0:
                return True
            last = "empty audio"
        except Exception as e:  # noqa: BLE001
            last = e
            if "without sending any audio" in str(e) or "NoAudioReceived" in type(e).__name__:
                log.warning("edge-tts could not pronounce %r, skipping line with silence", text[:60])
                return False
        log.warning("edge-tts failed (try %d): %s", attempt + 1, last)
        await asyncio.sleep(3 * (attempt + 1))
    raise TtsError(f"Awaaz nahi bani (edge-tts): {last}")


def _stub(text, path):
    dur = max(0.8, len(text) * 0.06)
    _run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=220:duration={dur}",
          "-af", "volume=0.05", str(path)])


def _decode(src):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE),
                        "-af", "silenceremove=start_periods=1:start_threshold=-50dB,areverse,"
                               "silenceremove=start_periods=1:start_threshold=-50dB,areverse",
                        "-f", "s16le", "-"], capture_output=True)
    if p.returncode != 0:
        raise TtsError(f"ffmpeg decode failed: {p.stderr[-300:]!r}")
    samples = np.frombuffer(p.stdout, dtype=np.int16)
    if len(samples) == 0:
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SAMPLE_RATE),
                            "-f", "s16le", "-"], capture_output=True)
        samples = np.frombuffer(p.stdout, dtype=np.int16)
    return samples


async def synth_many(items, settings, workdir, progress=None, cancel=None, label="Awaaz bana raha hoon"):
    """items: [(text, voice)] -> [np.int16 array] in the same order."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(1 if settings.tts_provider == "chatterbox" else max(1, settings.tts_concurrency))
    done = 0
    results = [None] * len(items)
    silence = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.int16)

    async def one(i, text, voice):
        nonlocal done
        async with sem:
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            clean = _speakable(text)
            if not clean:
                results[i] = silence
            elif settings.tts_provider == "stub":
                clip = workdir / f"line_{i:04d}.mp3"
                await asyncio.to_thread(_stub, clean, clip)
                results[i] = await asyncio.to_thread(_decode, clip)
            elif settings.tts_provider == "chatterbox":
                wav_clip = workdir / f"line_{i:04d}.wav"
                ok = False
                try:
                    async with _CB_LOCK:
                        ok = await asyncio.to_thread(_chatterbox_sync, clean, wav_clip, settings)
                except Exception as e:  # noqa: BLE001
                    log.warning("Chatterbox line %d failed (%s), falling back to edge-tts", i, e)
                if ok:
                    results[i] = await asyncio.to_thread(_decode, wav_clip)
                else:
                    mp3_clip = workdir / f"line_{i:04d}.mp3"
                    e_ok = await _edge(clean, voice, mp3_clip, settings)
                    results[i] = await asyncio.to_thread(_decode, mp3_clip) if e_ok else silence
            else:
                clip = workdir / f"line_{i:04d}.mp3"
                ok = await _edge(clean, voice, clip, settings)
                results[i] = await asyncio.to_thread(_decode, clip) if ok else silence
            done += 1
            if progress and (done % 5 == 0 or done == len(items)):
                await progress(f"{label} ({done}/{len(items)})")

    await asyncio.gather(*(one(i, t, v) for i, (t, v) in enumerate(items)))
    return results


def write_wav(samples, path):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.astype(np.int16).tobytes())


async def narrate(segments, settings, workdir, progress=None, cancel=None):
    workdir = Path(workdir)
    speak = [(i, s.text.strip()) for i, s in enumerate(segments) if s.text.strip()]
    clips = await synth_many([(t, settings.voice) for _, t in speak], settings, workdir, progress, cancel)
    by_seg = {i: c for (i, _), c in zip(speak, clips)}
    gap = int(settings.segment_gap * SAMPLE_RATE)
    parts, timings, pos = [], [], 0
    for i, _seg in enumerate(segments):
        start = pos
        clip = by_seg.get(i)
        if clip is not None:
            parts.append(clip)
            pos += len(clip)
            tail = gap
        else:
            tail = int(1.5 * SAMPLE_RATE)
        speech_end = pos
        parts.append(np.zeros(tail, dtype=np.int16))
        pos += tail
        timings.append((start / SAMPLE_RATE, speech_end / SAMPLE_RATE, pos / SAMPLE_RATE))
    out = workdir / "narration.wav"
    write_wav(np.concatenate(parts), out)
    return out, timings

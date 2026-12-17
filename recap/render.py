"""Panels + narration -> 16:9 MP4 with gentle motion and burned-in captions.

Frames are drawn with numpy/Pillow and piped to ffmpeg, which adds the audio
and burns the captions with libass, using complex shaping so Hindi matras sit right.
"""

import logging
import math
import random
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

log = logging.getLogger(__name__)

FADE = 0.3          # seconds of crossfade between panels
HOLD = 0.5          # seconds a tall panel rests at top and bottom while scrolling


class RenderError(Exception):
    pass


@dataclass
class Shot:
    path: Path
    start: float
    end: float
    # optional camera targets for tall panels: [(seconds into the shot, y 0..1 in the panel)]
    focus: list | None = None


def build_shots(segments, timings, panels_by_index):
    shots = []
    for seg, (start, _speech_end, end) in zip(segments, timings):
        ids = [p for p in seg.panels if p in panels_by_index] or [seg.panels[0]]
        weights = []
        for p in ids:
            pan = panels_by_index[p]
            aspect = pan.height / max(pan.width, 1)
            weights.append(1.0 + 0.5 * max(0.0, aspect - 1.0))
        total_w = sum(weights)
        t = start
        for p, w in zip(ids, weights):
            d = (end - start) * w / total_w
            shots.append(Shot(panels_by_index[p].path, t, t + d))
            t += d
    return shots


# ---------- captions ----------

def _chunks(text, max_chars=48):
    """Split a line into caption pieces that fit on screen. A line that fits stays whole;
    longer lines split at sentence ends first, then into pieces of about equal length,
    so no piece is a lone word flashing by."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = [p for p in re.split(r"(?<=[।.!?;])\s+", text) if p]
    merged = []
    for sent in sentences:
        if merged and len(merged[-1]) + 1 + len(sent) <= max_chars:
            merged[-1] += " " + sent
        else:
            merged.append(sent)
    out = []
    for part in merged:
        if len(part) <= max_chars:
            out.append(part)
            continue
        words = part.split()
        k = math.ceil(len(part) / max_chars)
        target = len(part) / k
        line = ""
        for w in words:
            if line and len(line) + 1 + len(w) > target * 1.15:
                out.append(line)
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            out.append(line)
    return out


def _ass_time(t):
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_text(s):
    return s.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def segment_cues(segments, timings):
    """Recap mode: one segment's text spread over its speech time."""
    return [(start, speech_end, seg.text) for seg, (start, speech_end, _end) in zip(segments, timings)]


def write_ass(cues, path, settings):
    """cues: [(start, end, text)]; long text is split into short caption lines over that time."""
    W, H = settings.width, settings.height
    size = round(H * 0.058)
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{settings.caption_font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,"
        f"-1,0,0,0,100,100,0,0,1,{max(2, size // 12)},{max(1, size // 20)},2,{W // 10},{W // 10},{round(H * 0.05)},1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for start, end, text in cues:
        pieces = _chunks(text)
        if not pieces or end <= start:
            continue
        total = sum(len(p) for p in pieces)
        t = start
        for p in pieces:
            d = (end - start) * len(p) / total
            lines.append(f"Dialogue: 0,{_ass_time(t)},{_ass_time(t + d)},Default,,0,0,0,,{_ass_text(p)}")
            t += d
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------- frames ----------

def _ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class ShotDrawer:
    def __init__(self, shot, W, H):
        self.W, self.H = W, H
        self.focus = shot.focus
        self.dur = max(0.04, shot.end - shot.start)
        img = Image.open(shot.path).convert("RGB")
        w, h = img.size
        # background: the panel itself, blurred and darkened
        cover = max(W / w, H / h)
        small = img.resize((max(1, round(w * cover / 8)), max(1, round(h * cover / 8))), Image.BILINEAR)
        left, top = (small.width - W // 8) // 2, (small.height - H // 8) // 2
        small = small.crop((left, top, left + W // 8, top + H // 8)).filter(ImageFilter.GaussianBlur(4))
        self.bg = (np.asarray(small.resize((W, H), Image.BILINEAR), dtype=np.float32) * 0.4).astype(np.uint8)
        if w > 3 * h:  # a thin strip (a "To be continued" line): blowing it up looks odd, use its plain colour
            self.bg[:] = np.median(np.asarray(img).reshape(-1, 3), axis=0).astype(np.uint8)

        box_h, box_w = int(H * 0.92), int(W * 0.9)
        fit = min(box_h / h, box_w / w, 2.5)  # never blow a small panel up more than 2.5x
        self.img = img
        if w * fit >= 0.42 * W:
            self.mode = "zoom"
            self.fit = fit
        else:
            s = min(0.5 * W / w, 2.5)
            sw, sh = round(w * s), round(h * s)
            if sh <= box_h:
                self.mode = "zoom"
                self.fit = fit
            else:
                self.mode = "scroll"
                self.strip = np.asarray(img.resize((sw, sh), Image.LANCZOS))
                self.box_h = box_h

    def _focus_top(self, t, travel):
        """Camera follows the bubble being spoken: it rests on each bubble while
        its line plays and glides to the next one in between."""
        if not hasattr(self, "_anchors"):
            sh = self.strip.shape[0]

            def top_for(yf):
                return min(travel, max(0.0, yf * sh - self.box_h / 2))
            anchors = [(0.0, top_for(self.focus[0][1]))]
            for ts, yf in self.focus:
                anchors.append((max(ts, anchors[-1][0]), top_for(yf)))
            # after the last line, show the rest of the panel if there is time
            end_top = travel if self.dur - anchors[-1][0] > 0.8 else anchors[-1][1]
            anchors.append((self.dur, max(anchors[-1][1], end_top)))
            self._anchors = anchors
        a = self._anchors
        if t <= a[0][0]:
            return a[0][1]
        for (t0, y0), (t1, y1) in zip(a, a[1:]):
            if t <= t1:
                if t1 - t0 < 1e-6:
                    return y1
                return y0 + (y1 - y0) * _ease((t - t0) / (t1 - t0))
        return a[-1][1]

    def _place(self, frame, fg):
        fh, fw = fg.shape[:2]
        y0, x0 = (self.H - fh) // 2, (self.W - fw) // 2
        b = 4
        frame[max(0, y0 - b):y0 + fh + b, max(0, x0 - b):x0 + fw + b] = 12
        frame[y0:y0 + fh, x0:x0 + fw] = fg

    def frame(self, t):
        frame = self.bg.copy()
        if self.mode == "scroll":
            travel = self.strip.shape[0] - self.box_h
            if self.focus:
                y = int(round(self._focus_top(t, travel)))
            else:
                hold = min(HOLD, self.dur * 0.15)
                p = _ease((t - hold) / max(0.01, self.dur - 2 * hold))
                y = int(round(travel * p))
            self._place(frame, self.strip[y:y + self.box_h])
        else:
            z = self.fit * (1.0 + 0.06 * _ease(t / self.dur))
            w, h = self.img.size
            nw, nh = min(self.W, max(1, round(w * z))), min(self.H, max(1, round(h * z)))
            fg = np.asarray(self.img.resize((nw, nh), Image.BILINEAR))
            self._place(frame, fg)
        return frame


_SUBS_OK = None


def has_subtitles_filter():
    """True when this ffmpeg has the libass 'ass' filter (needed for burned-in captions)."""
    global _SUBS_OK
    if _SUBS_OK is None:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30).stdout
            _SUBS_OK = any(line.split()[1:2] == ["ass"] for line in out.splitlines() if line.strip())
        except Exception:
            _SUBS_OK = False
        if not _SUBS_OK:
            log.warning("ffmpeg has no 'ass' filter (libass), videos will have no captions")
    return _SUBS_OK


AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}


def pick_bgm(bgm_path):
    """Return a Path to a BGM audio file (or random file from a folder), or None."""
    if not bgm_path:
        return None
    p = Path(bgm_path).expanduser()
    if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
        return p
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS)
        if files:
            return random.choice(files)
    log.warning("BGM_PATH '%s' mein koi valid audio file nahi mili, bina BGM render hoga.", bgm_path)
    return None


def render_video(shots, total, audio_path, ass_path, out_path, settings, progress=None, cancel=None):
    W, H, fps = settings.width, settings.height, settings.fps
    out_path = Path(out_path)
    workdir = out_path.parent
    vf = []
    if ass_path is not None and has_subtitles_filter():
        # complex shaping (HarfBuzz) is needed for Hindi: without it matras like ि land
        # on the wrong letter ("निकलती" shows as "नकिलती")
        sub = f"ass={Path(ass_path).name}:shaping=complex"
        if settings.font_dir:
            esc = settings.font_dir.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
            sub += f":fontsdir='{esc}'"
        vf.append(sub)
    bgm = pick_bgm(getattr(settings, "bgm_path", ""))
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
           "-i", str(Path(audio_path).resolve())]
    if bgm is not None:
        vol = max(0.01, min(1.0, float(getattr(settings, "bgm_volume", 0.12))))
        fade = max(0.0, min(float(getattr(settings, "bgm_fade", 1.5)), total / 3.0))
        fade_out_start = max(0.0, total - fade)
        af = (
            f"[1:a]volume=1.0[vox];"
            f"[2:a]volume={vol:.3f},afade=t=in:st=0:d={fade:.2f},"
            f"afade=t=out:st={fade_out_start:.2f}:d={fade:.2f}[bgm];"
            f"[vox][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
        cmd += ["-stream_loop", "-1", "-i", str(bgm.resolve()),
                "-filter_complex", af, "-map", "0:v:0", "-map", "[aout]"]
        log.info("Mixing BGM %s at volume %.2f", bgm.name, vol)
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-c:v", "libx264", "-preset", settings.x264_preset, "-crf", str(settings.crf),
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
            "-movflags", "+faststart", str(out_path.resolve())]
    errlog = open(workdir / "ffmpeg.log", "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errlog, cwd=str(workdir))
    n_frames = max(1, math.ceil(total * fps))
    si = 0
    drawer = ShotDrawer(shots[0], W, H)
    prev_last = None
    last_frame = None
    fade_frames = int(FADE * fps)
    try:
        for k in range(n_frames):
            if cancel is not None and cancel.is_set():
                raise InterruptedError
            t = k / fps
            while si + 1 < len(shots) and t >= shots[si + 1].start:
                si += 1
                prev_last = last_frame
                drawer = ShotDrawer(shots[si], W, H)
            local = t - shots[si].start
            frame = drawer.frame(local)
            fi = int(local * fps)
            if prev_last is not None and fi < fade_frames:
                a = (fi + 1) / (fade_frames + 1)
                frame = (frame.astype(np.float32) * a + prev_last.astype(np.float32) * (1 - a)).astype(np.uint8)
            last_frame = frame
            proc.stdin.write(frame.tobytes())
            if progress and k % (fps * 5) == 0:
                progress(k / n_frames)
        proc.stdin.close()
        code = proc.wait()
    except BrokenPipeError:
        code = proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        errlog.close()
    if code != 0 or not out_path.exists():
        err = (workdir / "ffmpeg.log").read_text(errors="replace")[-600:]
        raise RenderError(f"Video render fail hua: {err}")
    if progress:
        progress(1.0)
    return out_path


def probe(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
                        "-of", "json", str(path)], capture_output=True, text=True)
    import json
    data = json.loads(p.stdout or "{}")
    dur = float(data.get("format", {}).get("duration", 0) or 0)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return {"duration": dur, "width": v.get("width", 0), "height": v.get("height", 0), "has_audio": a}


def make_thumb(video, out, at=1.0):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1",
                    "-vf", "scale=320:-2", "-q:v", "4", str(out)], capture_output=True)
    return Path(out) if Path(out).exists() else None



"""PDF -> page images -> panels cut at the blank gaps between them.

Webtoon chapters are tall strips, so a panel can start on one page and end on
the next. Pages are walked as one continuous strip, one page in memory at a
time, and each finished panel is saved to disk as a JPEG.
"""

import io
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

log = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = 200_000_000

ROW_STD_BLANK = 2.5      # a row this flat (any colour, also gradients) can be gutter; a framed flat band (~4) is not
MIN_GAP_FRAC = 0.04      # gutter at least 4% of strip width (~29 px at 719) splits panels
LONG_GAP_FRAC = 0.15     # a flat band that is not white/black (coloured, gradient) must be this tall
                         # (~108 px at 719) to count as a gutter, so a plain wall or sky inside a panel stays
MIN_PANEL_FRAC = 0.03    # drop slivers shorter than 3% of width (a one-line "To be continued" stays)
MAX_PANEL_RATIO = 4.0    # panels taller than 4x their width are cut into smaller pieces,
SPLIT_RATIO = 2.5        # about 2.5x width each, at the quietest row, so Gemini can still read the text
MAX_STRIP_WIDTH = 1080


@dataclass
class Panel:
    index: int
    path: Path
    width: int
    height: int
    top: int = 0      # position in the whole chapter strip (pixels, after width normalising)
    bottom: int = 0


class PdfError(Exception):
    pass


def iter_pages(pdf_path, max_pages):
    """Yield each page as an RGB PIL image."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:  # noqa: BLE001
        raise PdfError(f"PDF khul nahi raha: {e}") from e
    with doc:
        if doc.page_count == 0:
            raise PdfError("PDF mein koi page nahi hai.")
        if doc.page_count > max_pages:
            raise PdfError(f"PDF mein {doc.page_count} pages hain, limit {max_pages} hai.")
        for page in doc:
            img = None
            images = page.get_images(full=True)
            if len(images) == 1:
                # Typical webtoon PDF: one image fills the page. Take it as is.
                try:
                    raw = doc.extract_image(images[0][0])
                    img = Image.open(io.BytesIO(raw["image"]))
                    img.load()
                    pw, ph = page.rect.width, page.rect.height
                    if abs(img.width / img.height - pw / ph) > 0.05:
                        img = None  # image is cropped or placed oddly; render instead
                except Exception:  # noqa: BLE001
                    img = None
            if img is None:
                zoom = min(2.0, MAX_STRIP_WIDTH / max(page.rect.width, 1))
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
            yield img.convert("RGB")


def _runs(mask):
    """Split a bool array into (is_blank, start, end) runs."""
    if len(mask) == 0:
        return []
    change = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(mask)]))
    return [(bool(mask[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def _trim_sides(img):
    """Cut a plain white or black margin on the left and right of a panel.

    A margin is a run of flat columns of one colour starting at the edge, so a
    flat box or sky that sits inside the margin (a narration box on black) is kept.
    """
    g = np.asarray(img.convert("L"), dtype=np.float32)
    col_std, col_mean = g.std(axis=0), g.mean(axis=0)
    w = img.width

    def run(order):
        edge = col_mean[order[0]]
        if col_std[order[0]] >= ROW_STD_BLANK or not (edge > 235 or edge < 20):
            return 0
        n = 0
        for x in order:
            if col_std[x] >= ROW_STD_BLANK or abs(col_mean[x] - edge) > 12:
                break
            n += 1
        return n

    left, right = run(range(w)), run(range(w - 1, -1, -1))
    if left + right >= w:
        return img
    pad = 6
    x0, x1 = max(0, left - pad), min(w, w - right + pad)
    if x1 - x0 < w * 0.98:
        return img.crop((x0, 0, x1, img.height))
    return img


def _split_points(gray, width):
    """Rows where a too-tall panel is cut: the flattest row near every SPLIT_RATIO*width."""
    h = gray.shape[0]
    if h <= MAX_PANEL_RATIO * width:
        return []
    row_std = gray.std(axis=1)
    cuts, start = [], 0
    while h - start > MAX_PANEL_RATIO * width:
        target = start + int(SPLIT_RATIO * width)
        lo, hi = max(start + int(1.5 * width), target - int(0.7 * width)), min(h - int(1.5 * width), target + int(0.7 * width))
        if hi <= lo:
            break
        y = lo + int(np.argmin(row_std[lo:hi]))
        cuts.append(y)
        start = y
    return cuts


def _gutter_rows(gray, width):
    """Rows that belong to a gutter. Flat white/black rows always do. Other flat rows
    (a coloured or gradient gutter) only in a band at least LONG_GAP_FRAC*width tall,
    or touching the page edge (the band may go on in the next page)."""
    flat = gray.std(axis=1) < ROW_STD_BLANK
    mean = gray.mean(axis=1)
    gutter = flat & ((mean > 235) | (mean < 20))
    long_gap = int(width * LONG_GAP_FRAC)
    n = len(flat)
    for is_flat, y0, y1 in _runs(flat):
        if is_flat and (y1 - y0 >= long_gap or y0 == 0 or y1 == n):
            gutter[y0:y1] = True
    return gutter


def cut_panels(pdf_path, out_dir, max_pages=120, max_panels=250, cancel=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    strip_w = None
    current = []   # [(page_img, y0, y1, page_offset)] parts of the panel being built
    pending = []   # gutter rows seen since the last content rows (may span pages)
    gap = 0

    def save(img, top, bottom):
        idx = len(panels) + 1
        path = out_dir / f"panel_{idx:03d}.jpg"
        img.save(path, quality=92)
        panels.append(Panel(idx, path, img.width, img.height, top, bottom))
        if len(panels) > max_panels:
            raise PdfError(f"Chapter mein {max_panels} se zyada panels hain, itna lamba nahi chalega.")

    def flush():
        nonlocal current
        parts, current = current, []
        if not parts:
            return
        h = sum(y1 - y0 for _, y0, y1, _ in parts)
        if h < strip_w * MIN_PANEL_FRAC:
            return
        canvas = Image.new("RGB", (strip_w, h), "white")
        y = 0
        for img, y0, y1, _ in parts:
            canvas.paste(img.crop((0, y0, strip_w, y1)), (0, y))
            y += y1 - y0
        top = parts[0][3] + parts[0][1]
        cuts = _split_points(np.asarray(canvas.convert("L"), dtype=np.float32), strip_w)
        edges = [0] + cuts + [h]
        for a, b in zip(edges, edges[1:]):
            save(_trim_sides(canvas.crop((0, a, strip_w, b))), top + a, top + b)

    offset = 0
    for page in iter_pages(pdf_path, max_pages):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        if strip_w is None:
            strip_w = min(page.width, MAX_STRIP_WIDTH)
        if page.width != strip_w:
            page = page.resize((strip_w, round(page.height * strip_w / page.width)), Image.LANCZOS)
        min_gap = max(8, int(strip_w * MIN_GAP_FRAC))
        g = np.asarray(page.convert("L"), dtype=np.float32)
        blank = _gutter_rows(g, strip_w)
        for is_blank, y0, y1 in _runs(blank):
            if is_blank:
                gap += y1 - y0
                if current:
                    pending.append((page, y0, y1, offset))
                if current and gap >= min_gap:
                    flush()
                    pending = []
            else:
                if current:
                    current.extend(pending)  # small gap inside a panel, keep it
                current.append((page, y0, y1, offset))
                pending = []
                gap = 0
        offset += page.height
    flush()
    if not panels:
        raise PdfError("PDF mein koi panel nahi mila (sab pages khaali lag rahe hain).")
    log.info("Cut %d panels from %s", len(panels), pdf_path)
    return panels



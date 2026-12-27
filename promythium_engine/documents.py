"""Documents: a PDF's pages as pictures, and any document's text with where
each passage sits. An image is a document of one pictured page (#23). No model here; OCR for a page with no text layer is the
engine's, which hands its lines to `assemble`.

Every position is a character offset into one text, the whole document's.
A box is (x0, y0, x1, y1) as fractions of the page as displayed, y down, so
the page picture can be any size.
"""
import time
from pathlib import Path
from typing import NamedTuple

from .types import DocumentText, PageSample, Passage, TextPage

TEXT_SUFFIXES = (".txt", ".md")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")

# Between pages and between passages: a blank line, so a reader of the bare
# text sees the same breaks the boxes do.
BREAK = "\n\n"

Box = tuple[float, float, float, float]


class Layout(NamedTuple):
    """One page's text before it is joined: passages, each a list of
    (line text, box or None)."""
    width: float
    height: float
    passages: list[list[tuple[str, Box | None]]]
    ocr: bool
    # Whether the page holds a picture: a scan is a picture with little or no
    # text, and a page of little text and no picture is just a short page.
    pictured: bool = False


def is_pdf(path) -> bool:
    # The header may sit anywhere in the first 1024 bytes (ISO 32000-1, 7.5.2).
    try:
        with open(path, "rb") as f:
            return b"%PDF-" in f.read(1024)
    except OSError:
        return False


def is_text(path) -> bool:
    return Path(path).suffix.lower() in TEXT_SUFFIXES


def _image_kind(head: bytes) -> str | None:
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def is_image(path) -> bool:
    """By what the bytes are, not what the name says."""
    try:
        with open(path, "rb") as f:
            return _image_kind(f.read(12)) is not None
    except OSError:
        return False


def is_document(path) -> bool:
    return is_text(path) or is_pdf(path) or is_image(path)


def whole_image(path) -> bool:
    """Whether the file is a picture that ends as its format ends: a decoder
    shows a cut picture as grey below the cut rather than refusing it. Reads
    a few bytes and needs no library, so a host can check an upload with it."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(12)
        f.seek(max(0, size - 16))
        tail = f.read()
    kind = _image_kind(head)
    if kind == "jpeg":
        return tail.rstrip(b"\x00").endswith(b"\xff\xd9")
    if kind == "png":
        return tail[-8:-4] == b"IEND"
    if kind == "webp":
        return int.from_bytes(head[4:8], "little") + 8 == size
    return False


def _read_image(path):
    """Upright by its EXIF orientation, which OpenCV applies when it reads."""
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def verify_image(path) -> tuple[int, int] | None:
    """(width, height) of a whole picture as shown, or None."""
    p = Path(path)
    try:
        if not whole_image(p):
            return None
        pixels = _read_image(p)
    except OSError:
        return None
    if pixels is None or not pixels.size:
        return None
    return int(pixels.shape[1]), int(pixels.shape[0])


def render_image(path, dest_dir, max_height: int, quality: int) -> PageSample:
    """The picture as page 1, 000001.jpg, no taller than `max_height` and
    never enlarged; its size the picture's own, in pixels."""
    import cv2
    t0 = time.time()
    pixels = _read_image(path)
    if pixels is None:
        raise ValueError(f"{Path(path).name} could not be read as a picture")
    h, w = pixels.shape[:2]
    if h > max_height:
        pixels = cv2.resize(pixels, (max(1, round(w * max_height / h)), max_height),
                            interpolation=cv2.INTER_AREA)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest / "000001.jpg"), pixels, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return PageSample(directory=str(dest), files=("000001.jpg",), sizes=((float(w), float(h)),),
                      elapsed_s=round(time.time() - t0, 3))


def verify_pdf(path) -> int | None:
    """The page count of a whole PDF, or None.

    A file cut while a later part was arriving still opens in pdfium with
    the pages before it; the closing `%%EOF`, which every complete file and
    every incremental update ends with, is what the cut removes."""
    import pypdfium2 as pdfium
    p = Path(path)
    try:
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - 1024))
            if b"%%EOF" not in f.read():
                return None
        doc = pdfium.PdfDocument(str(p))
    except (OSError, pdfium.PdfiumError):
        return None
    try:
        return len(doc) or None
    finally:
        doc.close()


def render_pages(path, dest_dir, max_height: int, quality: int,
                 only: list[int] | None = None) -> PageSample:
    """Each page (or the 1-based numbers in `only`) as NNNNNN.jpg, N the page
    number, at most `max_height` pixels tall."""
    import cv2
    import pypdfium2 as pdfium
    t0 = time.time()
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(path))
    files, sizes = [], []
    try:
        numbers = only if only is not None else range(1, len(doc) + 1)
        for n in numbers:
            page = doc[n - 1]
            width, height = page.get_size()
            pixels = page.render(scale=max_height / height).to_numpy()
            name = f"{n:06d}.jpg"
            cv2.imwrite(str(dest / name), pixels,
                        [cv2.IMWRITE_JPEG_QUALITY, quality])
            files.append(name)
            sizes.append((round(width, 2), round(height, 2)))
            page.close()
    finally:
        doc.close()
    return PageSample(directory=str(dest), files=tuple(files),
                      sizes=tuple(sizes), elapsed_s=round(time.time() - t0, 3))


def _displayed(box, mediabox, rotation) -> Box:
    """A pdfium char box (left, bottom, right, top, in unrotated points) as
    fractions of the page as it is shown, after its /Rotate."""
    left, bottom, right, top = box
    ml, mb, mr, mt = mediabox
    w, h = (mr - ml) or 1.0, (mt - mb) or 1.0
    x0, x1 = (left - ml) / w, (right - ml) / w
    y0, y1 = 1 - (top - mb) / h, 1 - (bottom - mb) / h
    if rotation == 90:
        x0, y0, x1, y1 = 1 - y1, x0, 1 - y0, x1
    elif rotation == 180:
        x0, y0, x1, y1 = 1 - x1, 1 - y1, 1 - x0, 1 - y0
    elif rotation == 270:
        x0, y0, x1, y1 = y0, 1 - x1, y1, 1 - x0
    return tuple(round(min(1.0, max(0.0, v)), 4) for v in (x0, y0, x1, y1))


def _union(boxes) -> Box | None:
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else 0.0


def paragraphs(lines: list[tuple[str, Box | None]],
               cores: list[tuple[float, float] | None] | None = None
               ) -> list[list[tuple[str, Box | None]]]:
    """Lines in reading order, split where a line sits further below the last
    than its type size allows (set solid to one and a half spaced runs 1.0 to
    1.5 times the size), or jumps back up (a new column).

    Measured centre to centre, from `cores` (each line's middle and type size)
    when given, else from its box. A box spans every glyph a line holds, so a
    line with no ascenders, or one oversized glyph, moves a box edge far more
    than the line's middle moves."""
    if cores is None:
        cores = [((b[1] + b[3]) / 2, b[3] - b[1]) if b else None for _, b in lines]
    out: list[list] = []
    prev = None
    for (text, box), core in zip(lines, cores):
        if not text.strip() or box is None or core is None:
            prev = None
            continue
        size = max(core[1], prev[1]) if prev else core[1]
        pitch = core[0] - prev[0] if prev else 0.0
        if prev is None or pitch > 1.6 * size or pitch < -0.5 * size:
            out.append([])
        out[-1].append((text, box))
        prev = core
    return out


def _core(boxes, sizes) -> tuple[float, float] | None:
    """A line's middle and type size from the median of its glyphs, not their
    extremes."""
    if not boxes:
        return None
    return _median((b[1] + b[3]) / 2 for b in boxes), _median(sizes)


def text_layer(path) -> list[Layout]:
    """Each page's own text, lines and passages with their boxes. A scanned
    page comes back with no passages and is the caller's to read."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    doc = pdfium.PdfDocument(str(path))
    pages = []
    try:
        for page in doc:
            width, height = page.get_size()
            mediabox, rotation = page.get_mediabox(), page.get_rotation()
            textpage = page.get_textpage()
            lines, cores, chars, boxes, sizes = [], [], [], [], []
            # Char by char rather than get_text_range: one code point per index
            # keeps text and boxes aligned past the BMP, where UTF-16 would not.
            for i in range(textpage.count_chars()):
                cp = raw.FPDFText_GetUnicode(textpage, i)
                if cp == 0x0A:
                    lines.append(("".join(chars), _union(boxes)))
                    cores.append(_core(boxes, sizes))
                    chars, boxes, sizes = [], [], []
                    continue
                if cp == 0x02:        # pdfium's mark for a hyphen it found at a line end
                    cp = 0x2D
                if cp < 0x20:
                    continue
                chars.append(chr(cp))
                if not chr(cp).isspace():
                    boxes.append(_displayed(textpage.get_charbox(i), mediabox,
                                            rotation))
                    # in points; as a fraction of the page's shown height, like the boxes
                    sizes.append(raw.FPDFText_GetFontSize(textpage, i) / height)
            lines.append(("".join(chars), _union(boxes)))
            cores.append(_core(boxes, sizes))
            textpage.close()
            pictured = next(iter(page.get_objects(
                filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=2)), None) is not None
            page.close()
            pages.append(Layout(round(width, 2), round(height, 2),
                                paragraphs(lines, cores), False, pictured))
    finally:
        doc.close()
    return pages


def assemble(layouts: list[Layout], model: str, elapsed_s: float) -> DocumentText:
    """One text from the pages, with each passage's offsets into it."""
    parts: list[str] = []
    at = 0
    passages, pages = [], []

    def put(s: str):
        nonlocal at
        parts.append(s)
        at += len(s)

    for n, layout in enumerate(layouts, 1):
        if n > 1:
            put(BREAK)
        page_start = at
        for k, lines in enumerate(layout.passages):
            if k:
                put(BREAK)
            start = at
            for j, (line, _box) in enumerate(lines):
                if j:
                    put("\n")
                put(line.rstrip())
            passages.append(Passage(start=start, end=at, page=n,
                                    boxes=tuple(b for _, b in lines if b)))
        pages.append(TextPage(n=n, start=page_start, end=at,
                              width=layout.width, height=layout.height,
                              ocr=layout.ocr))
    return DocumentText(text="".join(parts), passages=tuple(passages),
                        pages=tuple(pages), model=model, elapsed_s=elapsed_s)


def read_text_file(path) -> DocumentText:
    """A text file as it is, its passages split on blank lines. UTF-8 or a
    refusal: a wrong guess at the encoding would corrupt every offset."""
    t0 = time.time()
    text = Path(path).read_bytes().decode("utf-8-sig")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    passages = []
    start = None
    pos = 0
    for line in text.split("\n"):
        end = pos + len(line)
        if line.strip():
            if start is None:
                start = pos
            last = end
        elif start is not None:
            passages.append(Passage(start=start, end=last, page=None))
            start = None
        pos = end + 1
    if start is not None:
        passages.append(Passage(start=start, end=last, page=None))
    return DocumentText(text=text, passages=tuple(passages), pages=(),
                        model="text", elapsed_s=round(time.time() - t0, 3))

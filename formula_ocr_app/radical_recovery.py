"""Read a missing radical degree only when it can be isolated in the image."""

from __future__ import annotations

import re
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageOps

# A parallel decoder can emit the literal JavaScript string [object Object]
# in place of a degree. A normal (including implicit square) root is never a
# candidate. Restrict the image search to a single leading damaged radical.
_MISSING = re.compile(r"^\s*\\sqrt\s*\[\s*\[\s*object\s*Object\s*\]\s*\]\s*(?=\{)")


def missing_degree(latex: str) -> bool:
    return bool(_MISSING.match(latex)) and latex.count("Object") == 1


def _degree_image(image: Image.Image) -> Image.Image | None:
    """Find a small isolated label on the left of the radical's rising edge."""
    import numpy as np

    if image.height > 1024 or image.width * image.height > 2_000_000:
        return None
    gray = image.convert("L")
    low, high = gray.getextrema()
    if high - low < 48:
        return None
    ink = np.asarray(gray) < low + (high - low) * 0.68
    bounds = Image.fromarray(ink).getbbox()
    if not bounds:
        return None
    left, top, right, bottom = bounds
    ink = ink[top:bottom, left:right]
    h, w = ink.shape
    if h < 20 or h > 512 or w > 4096 or ink.mean() > 0.45:
        return None

    # Locate the longest horizontal stroke near the top. Follow it down
    # through the connected radical sign; text after the bar is irrelevant.
    length = x = y = 0
    for row, line in enumerate(ink[: max(3, h // 4)]):
        runs = np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(-1, 2)
        for start, stop in runs:
            if stop - start > length:
                length, x, y = int(stop - start), int(start), row
    if length < 10 or not 6 <= x <= min(384, 1.8 * h):
        return None
    block = ink[:, : x + 2]
    # Keep the fill writable and independent of the source array.
    component = Image.fromarray(block.astype("uint8")).copy()
    ImageDraw.floodfill(component, (x, y), 2)
    radical = np.asarray(component) == 2
    box = Image.fromarray(radical).getbbox()
    if not box or box[3] - y < 0.6 * h or x - box[0] < 6:
        return None
    foot = np.flatnonzero(radical[box[3] - 1])
    if not box[0] < foot[0] < x:
        return None

    # Keep only ink strictly to the left of the stroke on each scan line.
    edge = x + 1 - np.argmax(radical[:, ::-1], axis=1)
    index = block & ~radical & (np.arange(x + 2) < edge[:, None])
    label = Image.fromarray(index).getbbox()
    if not label:
        return None
    x1, y1, x2, y2 = label
    width, height = x2 - x1, y2 - y1
    if not (4 <= width <= 5 * height and 7 <= height <= 0.55 * h):
        return None
    if y2 > box[3] * 0.68 or x2 <= box[0] or radical[y1:y2, x1:x2].any():
        return None
    tile = gray.crop((left + x1, top + y1, left + x2, top + y2))
    return ImageOps.expand(tile.convert("RGB"), 5, fill="white")


def _read_label(text: str) -> str | None:
    label = "".join(text.split()).replace("{+}", "+").replace("{-}", "-")
    # The isolated glyph may itself be decoded as a superscript.
    script = re.fullmatch(r"\^(?:\{([a-zA-Z0-9])\}|([a-zA-Z0-9]))", label)
    if script:
        label = script[1] or script[2]
    if re.fullmatch(r"(?:[1-9][0-9A-Za-z]?|[A-Za-z])(?:[+-][a-zA-Z0-9])?", label):
        return label
    return None


def recover_degree(
    image: Image.Image, latex: str, recognize: Callable[[Image.Image], str]
) -> str:
    """Require two matching local readings; never infer a degree from the radicand."""
    if (
        not missing_degree(latex)
        or len(latex) > 2048
        or latex.count("{") != latex.count("}")
    ):
        return latex
    tile = _degree_image(image)
    if tile is None:
        return latex
    other = tile.resize(
        (tile.width, round(tile.height * 1.12)), Image.Resampling.BICUBIC
    )
    first = _read_label(recognize(tile))
    if first is None or first != _read_label(recognize(other)):
        return latex
    return _MISSING.sub(lambda _: rf"\sqrt[{first}]", latex, count=1)

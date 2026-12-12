"""Re-read damaged OCR subscripts and superscripts without guessing words."""

from __future__ import annotations

import re
from typing import Callable

from PIL import Image


_REPEATED = re.compile(r"(?<!\\)([_^])\s*\1")
_LOST_OPEN = re.compile(r"(?<=\})\s*\\\s+(?=[A-Za-z\\])")
_DANGLING_SIZE = re.compile(r"\\(?:big|Big)g?\s*([A-Za-z]?)\s*$")
_LABEL = r"[A-Za-z0-9](?:\s*[A-Za-z0-9]){0,15}"
# The parallel decoder can echo the script marker and the first letter,
# e.g. ``_ _ a{ ag }``. Match short literal labels, never arbitrary TeX.
_SCRIPT = re.compile(
    r"(?<!\\)(?P<mark>[_^])\s*"
    r"(?:(?P<repeat>(?P=mark))\s*(?P<echo>[A-Za-z0-9]?)\s*)?"
    rf"\{{\s*(?:\\(?:mathrm|mathbf|operatorname|mathsf)\s*\{{\s*(?P<styled>{_LABEL})\s*\}}"
    rf"|(?P<plain>{_LABEL}))\s*\}}"
)
_STYLE = re.compile(
    r"\\(?:mathrm|mathbf|mathsf|bf|operatorname|left|right|(?:big|Big)g?[lr]?)\b|\\[ ,;!]"
)


def script_needs_review(latex: str) -> bool:
    """Flag adjacent markers or a lost opening fence following a script."""

    if "_" not in latex and "^" not in latex:
        return False
    math = re.sub(r"\\text\s*\{(?:[^{}]|\{[^{}]*\})*\}", " ", latex)
    return bool(_REPEATED.search(math)) or (
        "(" not in math
        and math.count(")") == 1
        and r"\big" in math
        and bool(_LOST_OPEN.search(math))
        and bool(_SCRIPT.search(math))
    )


def _label(match: re.Match[str]) -> str:
    return "".join((match["styled"] or match["plain"]).split())


def _layout(text: str) -> list[str]:
    # Compare tokens, not a concatenated string: \alpha x != \alphax. The
    # alignment ignores presentation only; it is never used as output TeX.
    text = _SCRIPT.sub(r"\g<mark>#", text)
    return re.findall(r"\\[A-Za-z]+|\\.|[^\s{}]", _STYLE.sub("", text))


def _compatible(old: re.Match[str], new: re.Match[str]) -> bool:
    if old["mark"] != new["mark"] or new["repeat"]:
        return False
    before, after = _label(old), _label(new)
    echo = old["echo"]
    if not echo:
        return before == after
    # Only the echoed position may differ. Require both readings to supply
    # the missing character; never infer it from a list of operator names.
    if after == echo + before or after == before == echo:
        return True
    if before[0] != echo or not after.startswith(echo):
        return False
    return (len(before) >= 2 and after[2:] == before[1:]) or (
        len(before) >= 4 and after[2:] == before[2:]
    )


def _align_fences(original: str, retry: str) -> str | None:
    """Restore a lost fence only at a decoder artifact, never from balance alone."""

    tokens = _layout(retry)
    if _layout(original) == tokens:
        return original
    if "(" in original or tokens.count("(") != 1 or tokens.count(")") != 1:
        return None
    # A control-space sometimes replaces the opening parenthesis, and a
    # dangling size command can replace the closing fence and product sign.
    opened, count = _LOST_OPEN.subn(" ( ", original)
    if count != 1:
        return None
    if _layout(opened) == tokens:
        return opened
    end = _DANGLING_SIZE.search(opened)
    if not end or tokens[-3:-1] != [")", r"\cdot"] or not re.fullmatch(r"[A-Za-z]", tokens[-1]):
        return None
    if end[1] and end[1] != tokens[-1]:
        return None
    closed = opened[: end.start()] + r") \cdot " + tokens[-1]
    return closed if _layout(closed) == tokens else None


def recover_scripts(
    image: Image.Image,
    latex: str,
    recognize: Callable[[Image.Image], str],
) -> str:
    """Use two alternate aspect ratios only for a damaged, single-line read."""

    if len(latex) > 2048 or not script_needs_review(latex):
        return latex
    if re.search(r"\\(?:begin|end|text)\b|\\\\", latex) or latex.count("{") != latex.count("}"):
        return latex
    original = list(_SCRIPT.finditer(latex))
    damaged = [m for m in original if m["repeat"]]
    if len(damaged) != len(_REPEATED.findall(latex)):
        return latex
    if image.width * image.height > 4_000_000 or image.height < 12:
        return latex

    # Isotropic zoom is undone by the model's fit-to-canvas transform.
    # Vary vertical sampling instead, keeping all horizontal context intact.
    # Very narrow, echoed single glyphs need a little more relative width.
    single = any(m["echo"] == _label(m) for m in damaged)
    scales = (0.70, 0.65) if single else (0.75, 0.72)
    first_height = round(image.height * scales[0])
    second_height = min(first_height - 1, round(image.height * scales[1]))
    repairs: list[str] = []
    for height in (first_height, second_height):
        size = (image.width, height)
        retry = recognize(image.resize(size, Image.Resampling.LANCZOS))
        if not retry or script_needs_review(retry) or retry.count("{") != retry.count("}"):
            return latex
        labels = list(_SCRIPT.finditer(retry))
        if len(labels) != len(original) or not all(
            _compatible(old, new) for old, new in zip(original, labels)
        ):
            return latex
        # Preserve original symbols and styling outside the damaged spans.
        repaired = latex
        for old, new in zip(reversed(original), reversed(labels)):
            if old["repeat"]:
                # Keep the original font wrapper, even for an external label.
                name = "styled" if old["styled"] else "plain"
                group_start = latex.index("{", old.start(), old.end())
                replacement = (
                    old["mark"]
                    + latex[group_start : old.start(name)]
                    + _label(new)
                    + latex[old.end(name) : old.end()]
                )
                repaired = repaired[: old.start()] + replacement + repaired[old.end() :]
        proposal = _align_fences(repaired, retry)
        if proposal is None or script_needs_review(proposal):
            return latex
        repairs.append(proposal)
    return repairs[0] if repairs[0] == repairs[1] else latex

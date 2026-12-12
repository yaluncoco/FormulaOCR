"""Check narrowly identifiable decoder artifacts, without editing valid input."""

from __future__ import annotations

import re
from collections.abc import Callable

from PIL import Image

_ESCAPED_INDEX = re.compile(r"(?<=[A-Za-z0-9])\\_(?=\s*\{\s*[A-Za-z0-9]\s*\})")
_CONTROL_SPACE = re.compile(r"(?<!\\)\\\s+(?=[A-Za-z0-9\\])")
_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|[^\s]")
_SIZE = re.compile(r"\\(?:big|Big)g?[lr]?\b")


def _proposal(text: str) -> tuple[str, tuple[float, float]] | None:
    """Offer one local edit, which still needs confirmation from the image."""
    if len(text) > 2048 or r"\text" in text or text.count("{") != text.count("}"):
        return None
    if r"\_" in text and not re.search(
        r"\\(?:mathrm|operatorname|mathtt|begin)\b", text
    ):
        fixed, count = _ESCAPED_INDEX.subn("_", text)
        if count == 1:
            return fixed, (0.75, 0.72)
    # Do not confuse a half-open interval with a lost parenthesis.
    if text.count(")") == text.count("(") + 1 and text.count("[") == text.count("]"):
        fixed, count = _CONTROL_SPACE.subn(" ( ", text)
        if count == 1:
            return fixed, (1.15, 1.25)
    for fence in ("floor", "ceil"):
        broken = r"\left[l" + fence
        if text.count(broken) == 1 and r"\right\r" + fence in text:
            return text.replace(broken, r"\left\l" + fence), (1.15, 1.25)
    return None


def needs_artifact_retry(text: str) -> bool:
    return _proposal(text) is not None


def recover_artifact(
    image: Image.Image, text: str, recognize: Callable[[Image.Image], str]
) -> str:
    """Accept only if both re-reads agree with every token after one edit."""
    proposed = _proposal(text)
    if not proposed or image.height < 12 or image.width * image.height > 4_000_000:
        return text
    fixed, scales = proposed
    expected = _TOKEN.findall(_SIZE.sub("", fixed))
    for scale in scales:
        resized = image.resize(
            (image.width, round(image.height * scale)), Image.Resampling.LANCZOS
        )
        if _TOKEN.findall(_SIZE.sub("", recognize(resized))) != expected:
            return text
    return fixed


def recognition_warning(text: str) -> str:
    """Report specific damage only; do not try to infer the missing symbols."""
    if (
        "Object" in text
        and r"\sqrt" in text
        and re.search(r"\[\s*\]\s*Object|\[\s*object\s*Object", text)
    ):
        return "根指数未能确认，请对照原图核对根号左上角"
    if any(ch in text for ch in ("\ufffd", "\ufff0", "\ufff1")):
        return "识别结果含异常字符，请核对原图或切换模型重试"
    stripped = text.rstrip()
    if (len(stripped) - len(stripped.rstrip("\\"))) % 2:
        return "公式可能被截断，请核对末尾及百分号之后的内容"
    if needs_artifact_retry(text):
        return "公式的括号或下标可能有误，请对照原图核对"
    # Ignore escaped braces (including the delimiters of sets and cases).
    depth = 0
    for token in _TOKEN.findall(text):
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if depth < 0:
                break
    if depth:
        return "公式分组不完整，请核对大括号或重新截图"
    return ""

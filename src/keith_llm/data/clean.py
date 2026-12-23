"""Text cleanup: header/footer stripping, encoding repair, quality filtering."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import ftfy

_HYPHEN_WRAP = re.compile(r"(\w)-\n(\w)")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_MULTI_BLANK = re.compile(r"\n{3,}")
_PAGE = re.compile(r"page\s+\d+(?:\s+of\s+\d+)?", re.IGNORECASE)


def _margin_candidates(lines: list[str], page: int) -> dict[int, tuple[int, str]]:
    """Key by nonblank margin position, keeping original indices for removal."""
    indices = [i for i, line in enumerate(lines) if line.strip()]
    if len(indices) < 2:
        return {}
    candidates = {}
    for position in (0, -1, 1, -2):
        index = indices[position]
        if index in candidates:
            continue
        line = lines[index].strip()
        if _PAGE.fullmatch(line):
            key = "page #"
        elif position not in (0, -1) or len(indices) < 3:
            continue
        elif line.isdecimal() and len(line) <= 5:
            # Bare folios must advance with the physical page index.
            key = f"folio {int(line) - page}"
        elif (
            len(line) <= 80
            and (line.isupper() or line.istitle())
            and all(c.isalpha() or c in " '-’" for c in line)
        ):
            key = line
        else:
            continue
        candidates[index] = (position, key)
    return candidates


def clean_pages(pages: list[str], min_pages: int = 4, max_line_frac: float = 0.5) -> str:
    """Strip repeated margin titles and pagination while retaining body repetitions."""
    if len(pages) < min_pages:
        return "\n".join(pages)
    margins = [_margin_candidates(page.splitlines(), i) for i, page in enumerate(pages)]
    counts = Counter(key for margin in margins for key in margin.values())
    cutoff = max_line_frac * len(pages)
    kept_pages = []
    for page, margin in zip(pages, margins, strict=True):
        lines = page.splitlines()
        remove = {i for i, key in margin.items() if counts[key] > cutoff}
        if len(remove) == sum(bool(line.strip()) for line in lines):
            remove.clear()
        kept_pages.append("\n".join(line for i, line in enumerate(lines) if i not in remove))
    return "\n".join(kept_pages)


def clean_text(text: str) -> str:
    text = ftfy.fix_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_WRAP.sub(r"\1\2", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def is_quality(text: str, min_chars: int = 200, min_alpha_frac: float = 0.5) -> bool:
    """Lenient filter: TTRPG stat blocks are table-heavy, so the alpha-ratio
    threshold is deliberately low."""
    if len(text) < min_chars:
        return False
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return False
    alpha = sum(c.isalpha() for c in non_ws)
    return alpha / len(non_ws) > min_alpha_frac

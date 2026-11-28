"""Fixed background vocabulary with explicit missing-file errors."""

from pathlib import Path

_DEFAULT_NEG_WORDS = [
    "background",
    "texture",
    "pattern",
    "shadow",
    "reflection",
    "glare",
    "highlight",
    "edge",
    "corner",
    "border",
    "frame",
    "stripe",
    "line",
    "bar",
    "fabric",
    "curtain",
    "drapery",
    "valance",
    "wall",
    "floor",
    "ceiling",
    "poster",
    "banner",
    "signage",
    "label",
    "tag",
    "noise",
    "artifact",
    "blur",
    "bokeh",
    "sky",
    "road",
    "grass",
    "clutter",
    "stuff",
]


def _parse_neg_words(s: str):
    s = (s or "").strip()
    if not s:
        return list(_DEFAULT_NEG_WORDS)
    if s.startswith("@"):
        p = Path(s[1:])
        if p.exists():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()]
            return [x for x in lines if x]
        raise FileNotFoundError(p)
    parts = [x.strip() for x in s.split(",")]
    parts = [x for x in parts if x]
    return parts if parts else list(_DEFAULT_NEG_WORDS)

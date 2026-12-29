import re

from pipeline.parser import ParsedDocument


def _norm_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and lowercase; return normalised text and a map to original offsets."""
    out, idx = [], []
    prev_space = True
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            prev_space = True
        else:
            out.append(ch.lower())
            prev_space = False
        idx.append(i)
    return "".join(out), idx


def locate_span(doc: ParsedDocument, evidence: str) -> tuple[int, int] | None:
    full = "".join(p.text for p in doc.pages)  # matches the chunkers' char offsets
    norm_full, idx = _norm_map(full)
    norm_ev = re.sub(r"\s+", " ", evidence.strip().lower())
    pos = norm_full.find(norm_ev)
    if pos == -1:
        return None
    return idx[pos], idx[pos + len(norm_ev) - 1] + 1

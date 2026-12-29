"""
Generate an eval set from the documents in a folder using the LLM gateway.

For each sampled passage the LLM writes one question plus the verbatim sentence(s) that answer it.
A pair is kept only if that evidence is found verbatim in the parsed document, so every
ground-truth span is real. Review the output before trusting the numbers.

Usage:
    python -m eval.generate_eval_set [--docs docs] [--per-doc 15] [--out eval/eval_set.jsonl]
"""
import argparse
import json
import random
import re
from pathlib import Path

from openai import OpenAI

import config
from eval.spans import locate_span
from pipeline import parser

WINDOW_CHARS = 1500
MIN_WINDOW_CHARS = 600
SUPPORTED = {".pdf", ".docx", ".doc", ".txt"}

_client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL)

PROMPT = """Below is a passage from a document. Write ONE question that this passage answers.

Rules:
- The question must make sense on its own, without the passage. Never say "the passage", "the text" or "this document".
- It must ask about a specific fact, not something generic that any page could answer.
- Also return the evidence: the 1-2 consecutive sentences copied EXACTLY, character for character, from the passage that answer the question.

Reply with only JSON: {{"question": "...", "evidence": "..."}}

Passage:
{passage}"""


def _windows(doc: parser.ParsedDocument) -> list[str]:
    out = []
    for page in doc.pages:
        text = page.text
        for i in range(0, len(text), WINDOW_CHARS):
            w = text[i:i + WINDOW_CHARS]
            if len(w.strip()) >= MIN_WINDOW_CHARS:
                out.append(w)
    return out


def _ask(passage: str) -> dict | None:
    resp = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": PROMPT.format(passage=passage)}],
        temperature=0.3,
    )
    match = re.search(r"\{.*\}", resp.choices[0].message.content, re.DOTALL)
    if not match:
        return None
    try:
        row = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return row if row.get("question") and row.get("evidence") else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default="docs")
    ap.add_argument("--per-doc", type=int, default=15)
    ap.add_argument("--out", default="eval/eval_set.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.docs).iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"No documents found in {args.docs}/")

    rng = random.Random(args.seed)
    rows, seen = [], set()
    for path in files:
        doc = parser.parse(path)
        windows = _windows(doc)
        rng.shuffle(windows)
        kept = 0
        for passage in windows:
            if kept >= args.per_doc:
                break
            row = _ask(passage)
            if row is None or locate_span(doc, row["evidence"]) is None:
                continue
            q = row["question"].strip()
            if q.lower() in seen:
                continue
            seen.add(q.lower())
            rows.append({"question": q, "file": str(path), "evidence": row["evidence"].strip()})
            kept += 1
        print(f"{path.name}: {kept} kept from {len(windows)} passages")

    Path(args.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"\nWrote {len(rows)} questions to {args.out}")


if __name__ == "__main__":
    main()

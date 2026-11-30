"""Split a transcript into model-sized chunks without cutting through a speaker turn.

Each chunk is a list of whole turns, about `max_tokens` long. An oversized turn (a long
opening monologue) is split on sentence boundaries. The last turn of each chunk is
repeated at the start of the next chunk when it is short, which keeps an
analyst's question next to management's answer when a chunk boundary falls between them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..extract.pdf import Turn


def est_tokens(s: str) -> int:
    return max(1, len(s) // 4)


@dataclass
class Chunk:
    index: int
    turns: list[Turn]

    @property
    def text(self) -> str:
        return "\n\n".join(f"{t.speaker}: {t.text}" for t in self.turns)


def _split_turn(t: Turn, max_tokens: int) -> list[Turn]:
    if est_tokens(t.text) <= max_tokens:
        return [t]
    sentences = re.split(r"(?<=[.?!])\s+", t.text)
    parts, buf = [], ""
    for s in sentences:
        if buf and est_tokens(buf + " " + s) > max_tokens:
            parts.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf)
    return [Turn(t.speaker, p) for p in parts]


def chunk_turns(turns: list[Turn], max_tokens: int = 5000, overlap_chars: int = 800) -> list[Chunk]:
    pieces = [p for t in turns for p in _split_turn(t, max_tokens)]
    chunks: list[Chunk] = []
    cur: list[Turn] = []
    size = 0
    for p in pieces:
        n = est_tokens(p.text) + 5
        if cur and size + n > max_tokens:
            chunks.append(Chunk(len(chunks), cur))
            carry = cur[-1] if len(cur[-1].text) <= overlap_chars else None
            cur = [carry] if carry else []
            size = est_tokens(carry.text) if carry else 0
        cur.append(p)
        size += n
    if cur:
        chunks.append(Chunk(len(chunks), cur))
    return chunks

"""A small, dependency-free byte-pair-style tokenizer for Ganges experiments."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class BPETokenizer:
    """Learns frequent adjacent character merges and preserves whitespace."""

    def __init__(self, tokens: list[str], merges: list[list[str]]) -> None:
        self.itos = ["<unk>"] + tokens
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        self.merges = [(left, right) for left, right in merges]
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    @classmethod
    def from_text(cls, text: str, vocab_size: int = 256) -> "BPETokenizer":
        if not text:
            raise ValueError("Cannot train a tokenizer on empty text.")
        sequences = [list(text)]
        tokens = sorted(set(text))
        known = set(tokens)
        merges: list[list[str]] = []

        while len(tokens) + 1 < vocab_size:
            counts: Counter[tuple[str, str]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < 2:
                break
            merged = pair[0] + pair[1]
            if merged in known:
                # A repeated concatenation can already exist as a base token;
                # still record the merge only if it adds a new token.
                break
            merges.append([pair[0], pair[1]])
            tokens.append(merged)
            known.add(merged)
            updated_sequences = []
            for sequence in sequences:
                output: list[str] = []
                i = 0
                while i < len(sequence):
                    if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
                        output.append(merged)
                        i += 2
                    else:
                        output.append(sequence[i])
                        i += 1
                updated_sequences.append(output)
            sequences = updated_sequences

        return cls(tokens, merges)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        pieces = list(text)
        for pair in self.merges:
            merged = pair[0] + pair[1]
            output: list[str] = []
            i = 0
            while i < len(pieces):
                if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
                    output.append(merged)
                    i += 2
                else:
                    output.append(pieces[i])
                    i += 1
            pieces = output
        unknown = self.stoi["<unk>"]
        return [self.stoi.get(piece, unknown) for piece in pieces]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self.itos[index]
            for index in token_ids
            if 0 <= index < len(self.itos) and self.itos[index] != "<unk>"
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {"type": "bpe", "itos": self.itos, "merges": self.merges},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "bpe":
            raise ValueError("Tokenizer file is not a BPE tokenizer.")
        return cls(data["itos"][1:], data["merges"])

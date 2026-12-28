"""A tiny character-level tokenizer for the first Ganges AI prototype.

This is intentionally simple and is not intended for production language models.
"""
from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    def __init__(self, characters: list[str] | None = None) -> None:
        if characters is None:
            characters = []
        self.itos = ["<unk>"] + sorted(set(characters))
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(list(text))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unknown_id = self.stoi["<unk>"]
        return [self.stoi.get(character, unknown_id) for character in text]

    def decode(self, token_ids: list[int]) -> str:
        output: list[str] = []
        for token_id in token_ids:
            if 0 <= token_id < len(self.itos):
                token = self.itos[token_id]
                if token != "<unk>":
                    output.append(token)
        return "".join(output)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"itos": self.itos}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tokenizer = cls()
        tokenizer.itos = data["itos"]
        tokenizer.stoi = {token: index for index, token in enumerate(tokenizer.itos)}
        return tokenizer

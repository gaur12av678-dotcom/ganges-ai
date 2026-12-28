"""Check a Ganges AI text corpus before training."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a UTF-8 Ganges AI corpus.")
    parser.add_argument("--data", default="data/train.txt")
    args = parser.parse_args()
    path = Path(args.data)
    if not path.is_file():
        raise SystemExit(f"Dataset not found: {path}. Create it using text you wrote, public-domain text, or text licensed for this use.")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"Dataset must be UTF-8 text: {exc}") from exc
    if not text.strip():
        raise SystemExit("Dataset is empty.")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    unique_lines = set(lines)
    duplicates = len(lines) - len(unique_lines)
    print(f"File: {path}")
    print(f"Bytes: {len(raw):,}")
    print(f"Characters: {len(text):,}")
    print(f"Non-empty lines: {len(lines):,}")
    print(f"Unique non-empty lines: {len(unique_lines):,}")
    print(f"Repeated lines: {duplicates:,}")
    print(f"Unique characters: {len(set(text)):,}")
    print(f"SHA-256: {hashlib.sha256(raw).hexdigest()}")
    if len(text) < 10_000:
        print("WARNING: Small corpus; use only for pipeline experiments.")
    if duplicates:
        print("WARNING: Repeated lines found. Review before training.")
    print("Check complete. This does not verify factual quality or licence.")

if __name__ == "__main__":
    main()

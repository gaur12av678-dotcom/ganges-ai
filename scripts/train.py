"""Train the first Ganges Transformer from randomly initialized weights."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from ganges.model import GangesTransformer
from ganges.bpe_tokenizer import BPETokenizer


def get_batch(
    data: torch.Tensor, batch_size: int, sequence_length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - sequence_length - 1, (batch_size,))
    x = torch.stack([data[start : start + sequence_length] for start in starts])
    y = torch.stack([data[start + 1 : start + sequence_length + 1] for start in starts])
    return x.to(device), y.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ganges AI from scratch.")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--output", default="checkpoints/ganges-small.pt")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.seq_len < 2:
        raise SystemExit("steps and batch-size must be positive; seq-len must be at least 2.")

    random.seed(42)
    torch.manual_seed(42)
    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"Training text not found: {data_path}. Add a UTF-8 text file first; "
            "use material you own or are allowed to use."
        )

    text = data_path.read_text(encoding="utf-8")
    tokenizer = BPETokenizer.from_text(text, vocab_size=args.vocab_size)
    encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(encoded) <= args.seq_len + 1:
        raise SystemExit(
            f"Training text is too short ({len(encoded)} characters). "
            f"Provide more than {args.seq_len + 1} characters."
        )

    split_at = max(args.seq_len + 2, int(0.9 * len(encoded)))
    train_data = encoded[:split_at]
    validation_data = encoded[split_at:]
    if len(validation_data) <= args.seq_len + 1:
        validation_data = train_data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GangesTransformer(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.seq_len,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Device: {device}")
    print(f"Characters: {len(text):,} | BPE vocabulary: {tokenizer.vocab_size}")
    print("Training from randomly initialized weights; no pretrained model is loaded.")

    for step in range(1, args.steps + 1):
        model.train()
        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, tokenizer.vocab_size), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 100 == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(
                    validation_data, args.batch_size, args.seq_len, device
                )
                val_logits = model(vx)
                val_loss = F.cross_entropy(
                    val_logits.reshape(-1, tokenizer.vocab_size), vy.reshape(-1)
                )
            print(
                f"Step {step:>5}/{args.steps} | "
                f"train loss {loss.item():.4f} | val loss {val_loss.item():.4f}"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_path.with_suffix(".tokenizer.json")
    tokenizer.save(tokenizer_path)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "vocab_size": tokenizer.vocab_size,
                "d_model": 128,
                "nhead": 4,
                "num_layers": 2,
                "max_seq_len": args.seq_len,
                "dropout": 0.1,
            },
            "training_steps": args.steps,
        },
        output_path,
    )
    print(f"Model saved to: {output_path}")
    print(f"Tokenizer saved to: {tokenizer_path}")


if __name__ == "__main__":
    main()

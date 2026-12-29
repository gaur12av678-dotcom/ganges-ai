"""Load and run the independently trained Ganges language model."""
from __future__ import annotations

from pathlib import Path

import torch

from ganges.model import GangesTransformer
from ganges.tokenizer import CharTokenizer
from ganges.bpe_tokenizer import BPETokenizer
import json


class ModelNotReadyError(RuntimeError):
    """Raised when a trained checkpoint is not available."""


class GangesGenerator:
    def __init__(self, checkpoint_path: str | Path) -> None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise ModelNotReadyError(
                f"Ganges model checkpoint was not found at '{path}'. "
                "Train the model and place its .pt checkpoint at this path, "
                "or set GANGES_MODEL_CHECKPOINT to its location."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            config = checkpoint["model_config"]
            tokenizer_path = path.with_suffix(".tokenizer.json")
            if not tokenizer_path.is_file():
                raise ModelNotReadyError(
                    f"Tokenizer file was not found: '{tokenizer_path}'. "
                    "Keep the checkpoint and matching tokenizer JSON together."
                )
            tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
            if tokenizer_data.get("type") == "bpe":
                self.tokenizer = BPETokenizer.load(tokenizer_path)
            else:
                self.tokenizer = CharTokenizer.load(tokenizer_path)
            self.model = GangesTransformer(**config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
        except ModelNotReadyError:
            raise
        except Exception as exc:
            raise ModelNotReadyError(
                f"Could not load the Ganges checkpoint: {exc}"
            ) from exc

    @torch.inference_mode()
    def reply(
        self,
        message: str,
        max_new_tokens: int = 120,
        temperature: float = 0.8,
    ) -> str:
        prompt = f"\nUser: {message.strip()}\nAssistant:"
        encoded = self.tokenizer.encode(prompt)
        if not encoded:
            raise ValueError("The message did not contain any usable characters.")

        context = encoded[-self.model.max_seq_len :]
        input_ids = torch.tensor([context], dtype=torch.long, device=self.device)
        output = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        generated_ids = output[0, len(context) :].tolist()
        answer = self.tokenizer.decode(generated_ids).strip()
        return answer or "Mujhe abhi iska jawab banana nahi aaya. Training data aur badhani hogi."


_generator_cache: dict[str, GangesGenerator] = {}


def get_generator(checkpoint_path: str | Path) -> GangesGenerator:
    key = str(Path(checkpoint_path).resolve())
    if key not in _generator_cache:
        _generator_cache[key] = GangesGenerator(key)
    return _generator_cache[key]

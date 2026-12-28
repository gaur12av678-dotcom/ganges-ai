# Training data

Place your UTF-8 plain-text training file here as `train.txt`.

Only use text you wrote yourself, public-domain material, or material whose licence/permission allows this use. Keep private information and credentials out of training data.

The first prototype uses a character-level tokenizer. It is a learning experiment, not a capable general-purpose assistant. A larger and more diverse properly licensed dataset and much more compute would be needed for meaningful language ability.

Training command:

```bash
python -m scripts.train --data data/train.txt --steps 1000
```

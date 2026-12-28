# Ganges AI training data

## Add a dataset

Create data/train.txt as UTF-8 plain text. Use only text you wrote yourself, public-domain material whose status you checked, or material whose licence or written permission explicitly allows model training.

Do not include private messages, personal data, passwords, API keys, copyrighted books/articles without permission, or scraped content with unclear rights.

For a first meaningful experiment, collect varied, well-written passages in Hindi and English. Prefer factual, educational material with clear source records. Keep a separate source log recording each source title, URL or origin, author/publisher, licence/permission, date accessed, and restrictions. Publicly viewable does not automatically mean licensed for AI training.

## Check before training

    python -m scripts.check_dataset --data data/train.txt

This reports corpus size, repeated lines, unique characters, and a checksum. It does not verify factual accuracy or legal permissions.

## Train

    python -m scripts.train --data data/train.txt --steps 1000

The current model uses a simple character-level tokenizer and is an educational prototype. A larger corpus alone will not make this small architecture a capable assistant; tokenizer, model design, evaluation, and compute also need substantial work.

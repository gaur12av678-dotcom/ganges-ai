# Ganges AI

An independent AI project built as a learning-first, free-tier-friendly system.

## Project principles

- Independent of SocialIndia: no SocialIndia code, Firebase project, database, or backend.
- Model: experiment with a small Transformer initialized and trained from scratch.
- Search: a multi-source search layer that supplements model responses with sourced information.
- Database: a separate PostgreSQL database.
- Asset storage: Cloudinary for suitable images and documents; model weights and training datasets belong in appropriate model/dataset storage.
- Hosting: cloud services so your personal computer does not need to stay switched on.

## Important expectations

A small scratch-trained model is an educational prototype, not a ChatGPT- or Sarvam-level model. Strong general-purpose language ability requires substantial high-quality licensed data and compute. Free cloud tiers have limits and may sleep or become unavailable. The current character-level model may produce incomplete or nonsensical replies.

## Current chat prototype

The FastAPI app serves a simple chat page at `/` and provides:

- `GET /health` — API health check.
- `GET /api/status` — checks whether the model checkpoint exists.
- `POST /api/chat` — generates a reply using the Ganges Transformer only.
- `POST /api/research` — searches multiple web results and returns source titles, excerpts, and links. Search excerpts are not independently verified facts.

### Run it

1. Install dependencies: `pip install -r requirements.txt`.
2. Train the model from the repository root, for example:

   ```bash
   python -m scripts.train --data data/starter_corpus.txt --steps 100 --batch-size 4 --seq-len 64 --output checkpoints/ganges-starter.pt
   ```

3. Keep both generated files together:
   - `checkpoints/ganges-starter.pt`
   - `checkpoints/ganges-starter.tokenizer.json`

4. Start the app:

   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

5. Open `http://localhost:8000` in your browser.

The default checkpoint path is `checkpoints/ganges-starter.pt`. To use another path, set the `GANGES_MODEL_CHECKPOINT` environment variable. Model weights are excluded from Git by `.gitignore`; do not commit large checkpoints to the repository.

If the checkpoint is missing, the chat page still opens but the chat API returns a clear setup message. The current model is a tiny learning experiment, not a reliable general-purpose assistant.

## Initial research system

The first research endpoint uses the `ddgs` search library and returns up to eight distinct web results. It does not claim that the scratch-trained model has verified or synthesized the findings. Users should open and compare the original source pages. A future phase can add page extraction, source-quality checks, persistent research history, and carefully reviewed model training data.

## Initial stack

- Python
- FastAPI
- PyTorch
- PostgreSQL (planned)
- Cloudinary (planned for suitable assets)
- GitHub

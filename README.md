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

A small scratch-trained model is an educational prototype, not a ChatGPT- or Sarvam-level model. Strong general-purpose language ability requires substantial high-quality licensed data and compute. Free cloud tiers have limits and may sleep or become unavailable.

## Initial stack

- Python
- FastAPI
- PyTorch
- PostgreSQL
- Cloudinary
- GitHub

## Local development

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and fill in development settings.
4. Start the API with `uvicorn app.main:app --reload`.

The API currently provides a health endpoint only. Model training, search providers, database integration, and Cloudinary integration will be added in separate tested steps.

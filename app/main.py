"""FastAPI application for the Ganges AI prototype."""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    version="0.3.0",
    description="Independent Ganges AI prototype API",
)

# GitHub Pages hosts the frontend; the API is deployed separately.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://gaur12av678-dotcom.github.io",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=120, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.1, le=1.5)


@app.get("/", include_in_schema=False)
def chat_page():
    page = Path(__file__).parent / "static" / "index.html"
    return FileResponse(page)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.app_env,
    }


@app.get("/api/status")
def model_status() -> dict[str, str | bool]:
    checkpoint = Path(settings.model_checkpoint)
    tokenizer = checkpoint.with_suffix(".tokenizer.json")
    return {
        "app": settings.app_name,
        "model_ready": checkpoint.is_file() and tokenizer.is_file(),
        "model_type": "Ganges Transformer (trained from random initialization)",
        "checkpoint": str(checkpoint),
        "tokenizer_ready": tokenizer.is_file(),
    }


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    checkpoint = Path(settings.model_checkpoint)
    tokenizer = checkpoint.with_suffix(".tokenizer.json")
    if not checkpoint.is_file() or not tokenizer.is_file():
        raise HTTPException(
            status_code=503,
            detail="Ganges model files are not installed yet. The API is online, "
            "but the independently trained model is not connected.",
        )

    # Import PyTorch only when a real model checkpoint is available. This keeps
    # the lightweight API health service within a small free instance's limits.
    try:
        from ganges.inference import get_generator, ModelNotReadyError

        generator = get_generator(settings.model_checkpoint)
        answer = generator.reply(
            request.message,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="The model runtime (PyTorch) is not installed on this API instance.",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

    return {"answer": answer, "model": "Ganges AI"}

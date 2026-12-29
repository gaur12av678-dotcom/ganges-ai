"""FastAPI application for the Ganges AI prototype."""
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.core.config import settings
from app.research import ResearchUnavailableError, research as run_research

app = FastAPI(
    title=settings.app_name,
    version="0.4.0",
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


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    max_results: int = Field(default=5, ge=2, le=8)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=120, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.1, le=1.5)


def _download_artifact(url: str, destination: Path) -> None:
    """Stream a public Cloudinary artifact to disk without loading it into RAM."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "res.cloudinary.com":
        raise ValueError("Model artifact URLs must be HTTPS Cloudinary URLs.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "GangesAI/0.4"})
    temporary_path = None
    try:
        with urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise ValueError(f"Artifact download returned HTTP {response.status}.")
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    temporary.write(chunk)
        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
        raise


def _ensure_model_files() -> tuple[Path, Path, str | None]:
    checkpoint = Path(settings.model_checkpoint)
    tokenizer = checkpoint.with_suffix(".tokenizer.json")

    if not checkpoint.is_file() and settings.model_checkpoint_url:
        try:
            _download_artifact(settings.model_checkpoint_url, checkpoint)
        except Exception as exc:
            return checkpoint, tokenizer, f"Checkpoint download failed: {exc}"

    if not tokenizer.is_file() and settings.tokenizer_url:
        try:
            _download_artifact(settings.tokenizer_url, tokenizer)
        except Exception as exc:
            return checkpoint, tokenizer, f"Tokenizer download failed: {exc}"

    return checkpoint, tokenizer, None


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
    checkpoint, tokenizer, download_error = _ensure_model_files()
    result: dict[str, str | bool] = {
        "app": settings.app_name,
        "model_ready": checkpoint.is_file() and tokenizer.is_file(),
        "model_type": "Ganges Transformer (trained from random initialization)",
        "checkpoint": str(checkpoint),
        "tokenizer_ready": tokenizer.is_file(),
    }
    if download_error:
        result["download_error"] = download_error
    return result


@app.post("/api/research")
def web_research(request: ResearchRequest) -> dict:
    """Search several web sources and return their excerpts and links."""
    try:
        return run_research(request.query, request.max_results)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ResearchUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    checkpoint, tokenizer, download_error = _ensure_model_files()
    if not checkpoint.is_file() or not tokenizer.is_file():
        detail = download_error or (
            "Ganges model files are not installed yet. Set "
            "GANGES_MODEL_CHECKPOINT_URL and GANGES_TOKENIZER_URL on the API host."
        )
        raise HTTPException(status_code=503, detail=detail)

    # PyTorch is imported only after both model artifacts are present. The
    # current free Render instance is intentionally kept as a lightweight API
    # shell; it may still be too small for model inference.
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
            detail="Model files are downloaded, but PyTorch is not installed on this lightweight API instance.",
        ) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

    return {"answer": answer, "model": "Ganges AI"}

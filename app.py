"""API service untuk model sentimen ulasan produk (Kasus B).

Menjalankan:
    uvicorn app:app --port 8000

Dokumentasi interaktif (Swagger): http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import hashlib
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"

# Kunci statis. Bisa diganti lewat env var tanpa mengubah kode:
#   PowerShell:  $env:API_KEY = "kunci-baru"
API_KEY = os.getenv("API_KEY", "mlops-rahasia-2026")

MODEL_NAME = "sentiment-tfidf-logreg"

# Label response. Ganti dua konstanta ini kalau mau pakai "positif"/"negatif".
LABEL_POSITIVE = "positive"
LABEL_NEGATIVE = "negative"

# State model, diisi sekali saat startup.
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model tidak ditemukan: {MODEL_PATH}. Jalankan notebook.ipynb dulu."
        )

    bundle = joblib.load(MODEL_PATH)
    _state["pipeline"] = bundle["pipeline"]
    _state["threshold"] = round(float(bundle["threshold"]), 4)
    _state["version"] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]

    print(
        f"[startup] model dimuat: {MODEL_NAME} versi {_state['version']} "
        f"(threshold {_state['threshold']})"
    )
    yield
    _state.clear()


app = FastAPI(
    title="Sentiment API - Kasus B",
    description="Klasifikasi sentimen ulasan produk: negatif vs positif.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Skema request / response
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Isi ulasan. Wajib.")
    title: str | None = Field(None, description="Judul ulasan. Opsional.")


class PredictResponse(BaseModel):
    # Field diawali "model_", jadi matikan protected namespace pydantic.
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    label: str
    score: float
    threshold: float
    status: str


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Cek header x-api-key terhadap kunci statis."""
    if x_api_key is None or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key tidak valid. Kirim header 'x-api-key'.",
        )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/", tags=["info"])
def root():
    return {
        "service": "Sentiment API - Kasus B",
        "docs": "/docs",
        "endpoints": ["GET /health", "POST /predict (butuh x-api-key)"],
    }


@app.get("/health", tags=["info"])
def health():
    return {"status": "ok", "model_loaded": "pipeline" in _state}


@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(require_api_key)],
    tags=["prediction"],
)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="'text' tidak boleh kosong.")

    # Digabung sama seperti saat training: "judul. isi ulasan"
    title = (req.title or "").strip()
    full_text = f"{title}. {text}" if title else text

    proba = float(_state["pipeline"].predict_proba([full_text])[0, 1])
    label = LABEL_POSITIVE if proba >= _state["threshold"] else LABEL_NEGATIVE

    return PredictResponse(
        model_name=MODEL_NAME,
        model_version=_state["version"],
        label=label,
        score=round(proba, 6),
        threshold=_state["threshold"],
        status="ok",
    )

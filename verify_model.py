"""Verifikasi bahwa models/sentiment_model.joblib bisa dipakai standalone.

Skrip ini tidak butuh FastAPI. Cukup joblib + scikit-learn.

Menjalankan:
    python verify_model.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "sentiment_model.joblib"

# Label disamakan dengan app.py supaya output konsisten.
LABEL_POSITIVE = "positive"
LABEL_NEGATIVE = "negative"

CASES = [
    ("Amazing game. Best purchase this year, totally worth it!", LABEL_POSITIVE),
    ("Terrible. Constant crashes and a complete waste of money.", LABEL_NEGATIVE),
    ("Disc arrived scratched and the game would not even start.", LABEL_NEGATIVE),
]


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]
    threshold = round(float(bundle["threshold"]), 4)

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    print(f"file      : {MODEL_PATH}")
    print(f"pipeline  : {type(pipe).__name__}")
    print(f"vectorizer: {len(tfidf.vocabulary_):,} term (maks {tfidf.max_features:,})")
    print(f"classifier: {type(clf).__name__}")
    print(f"threshold : {threshold}")
    print()

    texts = [c[0] for c in CASES]
    probas = pipe.predict_proba(texts)

    ok = True
    print("Uji prediksi:")
    for (text, expected), proba in zip(CASES, probas[:, 1]):
        label = LABEL_POSITIVE if proba >= threshold else LABEL_NEGATIVE
        passed = label == expected
        ok = ok and passed
        mark = "OK   " if passed else "SALAH"
        print(f"  [{mark}] p={proba:.4f} label={label:8s} harus={expected:8s} <- {text}")

    # Skor harus 0..1 dan deterministik (dua kali prediksi identik).
    assert np.all((probas >= 0) & (probas <= 1)), "skor keluar dari rentang 0..1"
    assert np.allclose(probas, pipe.predict_proba(texts)), "prediksi tidak deterministik"

    print()
    if not ok:
        raise SystemExit("Ada prediksi yang tidak sesuai ekspektasi.")

    print("SEMUA CEK LULUS: model .joblib bisa dimuat dan memberi prediksi yang benar.")


if __name__ == "__main__":
    main()

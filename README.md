# Kasus B: Sentimen Ulasan Produk (Amazon Reviews 2023, Video Games)

Model klasifikasi biner yang menentukan apakah ulasan bernada **negatif** (rating 1-2) atau **positif** (rating 4-5). Rating 3 dibuang. Input berupa judul + teks ulasan. Metrik: **macro-F1** (rata-rata F1 kelas negatif dan positif).

## Metode

TF-IDF (unigram + bigram, maks. 300.000 fitur, `sublinear_tf`) + **Logistic Regression** dengan `class_weight="balanced"`. Setelah dilatih, *threshold* keputusan dicari di data validasi (rentang 0,20-0,80) untuk memaksimalkan macro-F1. Hasilnya threshold **0,33**, disimpan bersama model di `models/sentiment_model.joblib`.

## Alasan memilih metode ini

- Kelas timpang (negatif hanya ±17,5%). `class_weight="balanced"` dan tuning threshold menjaga model tidak hanya jago di kelas positif, sesuai tujuan macro-F1.
- Bigram menangkap frasa penting seperti "not good" atau "not bad" yang artinya berbeda dari kata tunggalnya.
- Ringan: baca data 18 detik, training 81 detik di CPU, ukuran model 13,3 MB. Mudah dijalankan ulang tanpa GPU.

## Cara membagi data

- Data dibaca per baris dari file `.gz` (tanpa dimuat utuh), hanya ulasan dengan timestamp sampai **31 Des 2019** (UTC, timestamp dalam milidetik).
- Dari 4.624.615 baris, diambil sampel acak 15% (`SAMPLE_RATE=0.15`, seed 42) lalu difilter dan diberi label: **422.211 ulasan** dipakai (82,5% positif, 17,5% negatif).
- **Split berdasarkan waktu**: latih = ulasan sebelum 2019 (359.082), validasi = ulasan tahun 2019 (63.129).
- Alasan: model dipakai untuk ulasan yang baru masuk, jadi validasi meniru kondisi itu (latih di masa lalu, uji di masa depan). Split acak membuat skor terlalu optimis karena gaya bahasa periode yang sama bocor ke data latih. Proporsi negatif di latih (0,175) dan validasi (0,174) hampir sama.

## Skor di data validasi (63.129 ulasan)

| Kelas | Precision | Recall | F1 |
|---|---|---|---|
| Negatif | 0,9062 | 0,9156 | 0,9109 |
| Positif | 0,9821 | 0,9800 | 0,9811 |

**Macro-F1: 0,9460** (threshold 0,33). Dengan threshold default 0,50: 0,9402. Akurasi: 0,9688.

## Catatan dan keterbatasan

- Threshold dipilih di data validasi yang sama dengan tempat skor dilaporkan, jadi skor bisa sedikit optimis.
- Kata teratas model termasuk frasa seperti "one star" dan "five stars": sebagian penulis menyebut ratingnya di teks, sehingga model memanfaatkannya.
- Kesalahan umumnya pada ulasan campuran (memuji tapi mengeluh), ulasan berbahasa lain, dan label yang tidak cocok dengan isi teks. Kategori Video Games juga memuat aksesori (controller, headset, dll).
- Hanya 15% data yang dipakai. Menaikkan `SAMPLE_RATE` atau memakai model transformer berpotensi menaikkan skor.

## Cara menjalankan

1. `pip install -r requirements.txt`
2. Unduh `Video_Games.jsonl.gz` (review) dari [amazon-reviews-2023.github.io](https://amazon-reviews-2023.github.io), taruh di `data/` (jangan di-extract).
3. Jalankan `notebook.ipynb` dari atas ke bawah. Model tersimpan di `models/sentiment_model.joblib`.

## API service

Model di `models/sentiment_model.joblib` diekspos lewat HTTP supaya bisa dipanggil aplikasi lain.

### Menjalankan

```bash
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Dokumentasi interaktif (Swagger): <http://127.0.0.1:8000/docs>

> **Versi scikit-learn wajib cocok.** Model di-pickle dengan scikit-learn **1.9.1** (env `univ_cu`). Kalau dijalankan dengan versi lama (mis. 1.3.0 di base Anaconda), `predict_proba` gagal dengan `NotFittedError: idf vector is not fitted`. Karena itu `requirements.txt` minta `scikit-learn>=1.9,<2`. Di mesin ini: `conda activate univ_cu`.
>
> Mau auto-reload saat ngoding? `pip install watchfiles` lalu `uvicorn app:app --reload --port 8000`.

### Autentikasi

Request ke `/predict` wajib menyertakan header `x-api-key`. Kunci default ada di `app.py` (`mlops-rahasia-2026`) dan bisa diganti lewat env var tanpa mengubah kode:

```powershell
$env:API_KEY = "kunci-baru"
uvicorn app:app --port 8000
```

Request tanpa kunci atau dengan kunci salah ditolak dengan status **401**.

### Endpoint

| Method | Path | Butuh API key | Keterangan |
|---|---|---|---|
| GET | `/` | tidak | Info service |
| GET | `/health` | tidak | Cek status service |
| POST | `/predict` | ya | Prediksi sentimen satu ulasan |

Body `/predict`:

| Field | Tipe | Wajib | Keterangan |
|---|---|---|---|
| `text` | string | ya | Isi ulasan |
| `title` | string | tidak | Judul ulasan (digabung seperti saat training) |

### Contoh (PowerShell)

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict `
  -Method Post `
  -Headers @{ "x-api-key" = "mlops-rahasia-2026" } `
  -ContentType "application/json" `
  -Body '{"title": "Amazing game", "text": "Best purchase this year, totally worth it!"}'
```

Response:

```json
{
  "model_name": "sentiment-tfidf-logreg",
  "model_version": "8c4a70dfe2a8",
  "label": "positive",
  "score": 0.999978,
  "threshold": 0.33,
  "status": "ok"
}
```

- `model_version` = 12 karakter pertama SHA-256 file model, otomatis berubah kalau model diganti.
- `score` = probabilitas kelas positif (0-1). Label `positive` bila `score >= threshold`.
- Label memakai `positive`/`negative`; ganti konstanta `LABEL_POSITIVE`/`LABEL_NEGATIVE` di `app.py` bila mau bahasa Indonesia.

### Verifikasi model tanpa API

```bash
python verify_model.py
```

### Postman

Import `postman_collection.json` ke Postman. Variabel `baseUrl` dan `apiKey` sudah disiapkan, termasuk request contoh yang harus gagal (401) tanpa API key.

### Deploy ke VPS

Langkah lengkap ada di [`deploy/DEPLOY.md`](deploy/DEPLOY.md). Ringkasnya, di VPS Ubuntu 24.04 (2 GB RAM):

```bash
git clone https://github.com/noufalreyhan881/MLOps_S5B2-MLOps_And_Model_Deployment.git app
cd app
sudo DOMAIN=<IP_VPS>.sslip.io bash deploy/setup.sh
```

Script memasang venv, systemd service, Caddy (HTTPS otomatis), dan firewall. Dependensi runtime saja ada di `requirements-api.txt` (tanpa pandas/ipykernel).

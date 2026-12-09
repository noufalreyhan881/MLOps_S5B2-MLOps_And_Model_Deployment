# Deploy ke VPS

Panduan ini men-deploy API `app.py` ke satu VPS Ubuntu supaya dosen bisa akses
lewat URL tanpa perlu folder project. Model (`models/sentiment_model.joblib`,
13 MB) ikut di repo, jadi VPS tidak perlu training ulang.

## Spesifikasi VPS

| Item | Rekomendasi | Catatan |
|---|---|---|
| OS | **Ubuntu 24.04 LTS** | Python 3.12, wheel `scikit-learn` 1.9 tersedia |
| RAM | **2 GB** (1 GB + swap masih jalan) | Ubuntu ±200 MB, app ±300 MB, sisa buat pip install |
| vCPU | 1 | Inference TF-IDF + LogReg ringan |
| Disk | 20-25 GB | Cukup; `data/` 814 MB tidak ikut di-clone (`git clone --depth 1` + `.gitignore`) |
| Region | Singapore / Jakarta | Latensi lebih rendah dari kampus |

Contoh penyedia: DigitalOcean, Vultr, Linode (region SGP), Hetzner (murah tapi
jauh), atau lokal seperti IDCloudHost / Biznet Gio / Domainesia (bisa bayar
transfer/QRIS).

> **Jangan pakai Ubuntu 22.04** kalau tidak yakin: Python 3.10 kemungkinan tidak
> didukung `scikit-learn>=1.9`, dan `pip install` akan gagal.

## Langkah

1. **Buat VPS**, pilih Ubuntu 24.04, catat IP-nya.
2. **Masuk SSH** (dari PowerShell):
   ```powershell
   ssh root@IP_VPS
   ```
3. **Clone repo di VPS** lalu jalankan script bootstrap:
   ```bash
   cd /root
   git clone https://github.com/noufalreyhan881/MLOps_S5B2-MLOps_And_Model_Deployment.git app
   cd app
   sudo DOMAIN=<IP_VPS>.sslip.io bash deploy/setup.sh
   ```
   Ganti `<IP_VPS>` dengan IP asli, misal `203.0.113.10.sslip.io`.
   `sslip.io` adalah DNS gratis yang otomatis mengarah ke IP di depannya,
   jadi HTTPS Let's Encrypt bisa jalan tanpa beli domain.

   Punya domain sendiri? Arahkan A record subdomain ke IP VPS, lalu:
   ```bash
   sudo DOMAIN=api.namadomain.com bash deploy/setup.sh
   ```

4. **Cek hasilnya**:
   ```bash
   curl -s http://127.0.0.1:8000/health
   curl -s https://<IP_VPS>.sslip.io/health
   ```
   Lalu buka `https://<IP_VPS>.sslip.io/docs` di browser.

5. **API key** dicetak script saat pertama kali jalan, dan tersimpan di
   `/etc/sentiment-api.env`. Itu yang dikirim ke dosen, bukan
   `mlops-rahasia-2026` di source code.

## Kalau tidak mau pakai script

```bash
# 1. user + kode
useradd --system --create-home --shell /usr/sbin/nologin sentiment
git clone https://github.com/noufalreyhan881/MLOps_S5B2-MLOps_And_Model_Deployment.git /opt/sentiment-api
chown -R sentiment:sentiment /opt/sentiment-api

# 2. venv + deps
sudo -u sentiment python3 -m venv /opt/sentiment-api/.venv
sudo -u sentiment /opt/sentiment-api/.venv/bin/pip install -r /opt/sentiment-api/requirements-api.txt

# 3. service
cp /opt/sentiment-api/deploy/sentiment-api.service /etc/systemd/system/
systemctl daemon-reload && systemctl enable --now sentiment-api

# 4. proxy
cp /opt/sentiment-api/deploy/Caddyfile /etc/caddy/Caddyfile   # edit placeholder dulu
systemctl reload caddy
```

## Update setelah ganti kode

```bash
cd /opt/sentiment-api
git pull
sudo -u sentiment .venv/bin/pip install -r requirements-api.txt   # kalau deps berubah
sudo systemctl restart sentiment-api
```

## Troubleshooting

| Gejala | Penyebab / solusi |
|---|---|
| `systemctl status` = `activating` lalu mati | `journalctl -u sentiment-api -n 50`. Biasanya model tidak ada atau versi sklearn salah |
| `NotFittedError: idf vector is not fitted` | Versi `scikit-learn` beda dengan saat training. Cek `pip show scikit-learn`, harus 1.9.x |
| Proses dibunuh saat `pip install` | RAM habis. Pastikan swap 2 GB aktif (`swapon --show`) atau pakai VPS 2 GB |
| `502 Bad Gateway` di browser | uvicorn mati. `systemctl status sentiment-api`, cek `curl 127.0.0.1:8000/health` |
| HTTPS gagal / sertifikat tidak terbit | Port 80/443 tertutup (firewall panel penyedia atau `ufw status`), atau DNS belum mengarah ke IP |
| Dosen dapat 401 | Kirim header `x-api-key` sesuai isi `/etc/sentiment-api.env` |

## Catatan

- Uvicorn bind ke `127.0.0.1`, jadi hanya bisa diakses lewat Caddy (443).
  Port 8000 tidak terbuka ke internet.
- `--workers 1` disengaja: tiap worker memuat model sendiri, worker banyak =
  RAM berlipat.
- `/docs` (Swagger) bisa langsung dipakai dosen untuk coba request.

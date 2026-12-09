#!/usr/bin/env bash
# Bootstrap VPS Ubuntu 24.04 untuk Sentiment API (Kasus B).
#
# Pakai:
#   sudo DOMAIN=203.0.113.10.sslip.io bash deploy/setup.sh
#
# Script ini idempoten: aman dijalankan ulang (update = git pull + restart).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/noufalreyhan881/MLOps_S5B2-MLOps_And_Model_Deployment.git}"
APP_DIR="${APP_DIR:-/opt/sentiment-api}"
APP_USER="${APP_USER:-sentiment}"
DOMAIN="${DOMAIN:-}"

if [ "$(id -u)" -ne 0 ]; then
  echo "Jalankan sebagai root: sudo bash deploy/setup.sh" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

echo "==> Paket sistem"
apt-get update
apt-get install -y python3-venv python3-pip git curl gnupg ufw openssl

echo "==> Swap 2 GB (pip install scikit-learn sering OOM di VPS 1 GB)"
if ! swapon --show | grep -q .; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "==> User aplikasi: $APP_USER"
id -u "$APP_USER" >/dev/null 2>&1 || \
  useradd --system --create-home --shell /usr/sbin/nologin "$APP_USER"

echo "==> Ambil kode"
if [ ! -d "$APP_DIR/.git" ]; then
  git clone --depth 1 "$REPO_URL" "$APP_DIR"
else
  git -C "$APP_DIR" pull --ff-only
fi
chown -R "$APP_USER":"$APP_USER" "$APP_DIR"

echo "==> Virtualenv + dependensi runtime"
sudo -u "$APP_USER" python3 -m venv "$APP_DIR/.venv"
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install --upgrade pip wheel
sudo -u "$APP_USER" "$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements-api.txt"

echo "==> API key"
if [ ! -f /etc/sentiment-api.env ]; then
  KEY="$(openssl rand -hex 24)"
  printf 'API_KEY=%s\n' "$KEY" > /etc/sentiment-api.env
  chmod 600 /etc/sentiment-api.env
  echo "    API key baru: $KEY  (simpan, ini yang dikasih ke dosen)"
else
  echo "    /etc/sentiment-api.env sudah ada, tidak diubah"
fi

echo "==> systemd service"
install -m 644 "$APP_DIR/deploy/sentiment-api.service" /etc/systemd/system/sentiment-api.service
systemctl daemon-reload
systemctl enable sentiment-api
systemctl restart sentiment-api

echo "==> Caddy (reverse proxy + HTTPS otomatis)"
if ! command -v caddy >/dev/null 2>&1; then
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
    | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
    > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update
  apt-get install -y caddy
fi

if [ -n "$DOMAIN" ]; then
  sed "s/DOMAIN_PLACEHOLDER/$DOMAIN/" "$APP_DIR/deploy/Caddyfile" > /etc/caddy/Caddyfile
  systemctl enable caddy
  systemctl restart caddy
else
  echo "    DOMAIN kosong: edit /etc/caddy/Caddyfile lalu 'systemctl reload caddy'"
fi

echo "==> Firewall"
ufw allow OpenSSH
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable

echo
echo "Selesai."
echo "  status : systemctl status sentiment-api"
echo "  log    : journalctl -u sentiment-api -f"
echo "  lokal  : curl -s http://127.0.0.1:8000/health"
if [ -n "$DOMAIN" ]; then
  echo "  publik : https://$DOMAIN/docs"
fi

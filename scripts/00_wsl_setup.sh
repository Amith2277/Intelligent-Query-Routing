#!/usr/bin/env bash
# Run once, inside Ubuntu-24.04 on WSL2:   bash scripts/00_wsl_setup.sh
# Installs PostgreSQL 16 + TimescaleDB natively (no Docker), Go TSBS tools and the Python venv.
set -euo pipefail

mem_gb=$(free -g | awk '/Mem:/ {print $2}')
if [ "$mem_gb" -lt 9 ]; then
  echo "WSL only sees ${mem_gb} GB of RAM. Copy windows/wslconfig.txt to C:\\Users\\<you>\\.wslconfig,"
  echo "run 'wsl --shutdown' in PowerShell, reopen Ubuntu and rerun this script."; exit 1
fi
case "$PWD" in /mnt/*) echo "Run from the Linux filesystem (cd ~/rqr), not /mnt/c: it is 5-10x slower."; exit 1;; esac

sudo apt-get update
sudo apt-get install -y gnupg postgresql-common apt-transport-https lsb-release wget curl unzip git \
     build-essential python3-venv python3-pip tmux

# --- PostgreSQL 16 (PGDG) + TimescaleDB ---------------------------------------------------------
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y
echo "deb https://packagecloud.io/timescale/timescaledb/ubuntu/ $(lsb_release -c -s) main" | \
  sudo tee /etc/apt/sources.list.d/timescaledb.list
wget -qO- https://packagecloud.io/timescale/timescaledb/gpgkey | sudo gpg --dearmor --yes -o /etc/apt/trusted.gpg.d/timescaledb.gpg
sudo apt-get update
sudo apt-get install -y postgresql-16 postgresql-client-16 timescaledb-2-postgresql-16 timescaledb-tools

# --- server settings sized for a 11 GB WSL VM shared with DuckDB ----------------------------------
sudo mkdir -p /etc/postgresql/16/main/conf.d
sudo tee /etc/postgresql/16/main/conf.d/rqr.conf >/dev/null <<'CONF'
shared_preload_libraries = 'timescaledb'
shared_buffers = 2GB
effective_cache_size = 4GB
work_mem = 64MB
maintenance_work_mem = 512MB
max_parallel_workers_per_gather = 2
max_worker_processes = 12
jit = off
max_wal_size = 4GB
checkpoint_timeout = 15min
wal_compression = on
timescaledb.telemetry_level = off
listen_addresses = 'localhost'
CONF
sudo pg_ctlcluster 16 main restart || sudo pg_ctlcluster 16 main start
sleep 3
sudo -u postgres psql -c "ALTER USER postgres PASSWORD 'password'"
for db in rqr_smoke; do
  sudo -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1 || sudo -u postgres createdb "$db"
  sudo -u postgres psql -d "$db" -c "CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE"
done
# (the database 'rqr' is created by the TSBS loader in step 1)

# --- Go + TSBS (go is already installed here: $(go version)) ------------------------------------
if ! command -v go >/dev/null; then echo "Go not found: sudo apt install golang-go"; exit 1; fi
mkdir -p ~/go/bin ~/src
[ -d ~/src/tsbs ] || git clone --depth 1 https://github.com/timescale/tsbs.git ~/src/tsbs
# TSBS still passes replication_factor (removed from create_hypertable in TimescaleDB 2.14+)
sed -i 's/replication_factor => NULL/if_not_exists => FALSE/' ~/src/tsbs/pkg/targets/timescaledb/creator.go
(cd ~/src/tsbs && go mod tidy && go build -o ~/go/bin/tsbs_generate_data ./cmd/tsbs_generate_data \
                && go build -o ~/go/bin/tsbs_load_timescaledb ./cmd/tsbs_load_timescaledb)
grep -q 'go/bin' ~/.bashrc || echo 'export PATH=$PATH:$HOME/go/bin' >> ~/.bashrc

# --- Python venv ------------------------------------------------------------------------------
python3 -m venv ~/rqr/.venv
~/rqr/.venv/bin/pip install --upgrade pip
~/rqr/.venv/bin/pip install -r ~/rqr/requirements.txt
echo "setup done. Next:  source ~/rqr/.venv/bin/activate && bash scripts/smoke_test.sh"

# source this in every new shell:  source ~/rqr/scripts/env.sh
export PATH=$PATH:$HOME/go/bin
source ~/rqr/.venv/bin/activate
export RQR_ROOT=${RQR_ROOT:-$HOME/rqr}
export PYTHONPATH="$HOME/rqr/src${PYTHONPATH:+:$PYTHONPATH}"
export RQR_TIMESCALE=1
export RQR_TIMEOUT_S=${RQR_TIMEOUT_S:-15}
export RQR_PG_DSN=${RQR_PG_DSN:-"host=localhost port=5432 dbname=rqr user=postgres password=password"}
export PGPASSWORD=password
cd ~/rqr
# make sure PostgreSQL is running (WSL does not always start it)
sudo pg_ctlcluster 16 main status >/dev/null 2>&1 || sudo pg_ctlcluster 16 main start

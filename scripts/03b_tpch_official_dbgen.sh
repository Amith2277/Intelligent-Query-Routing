#!/usr/bin/env bash
# FALLBACK only if 'INSTALL tpch' fails in DuckDB (blocked extension download). UNTESTED here.
# The official kit (tpc.org) is behind a registration form, so it cannot be fetched with curl.
# This uses the GitHub mirror of the same dbgen source, which builds with the stock makefile.suite.
set -euo pipefail
source ~/rqr/scripts/env.sh
SF=${SF:-1}
mkdir -p ~/src && cd ~/src
curl -L --fail -o tpch-dbgen.zip https://github.com/electrum/tpch-dbgen/archive/refs/heads/master.zip
unzip -q -o tpch-dbgen.zip && cd tpch-dbgen-master
[ -f Makefile ] || cp makefile.suite Makefile
sed -i 's/^CC .*/CC = gcc/; s/^DATABASE.*/DATABASE = ORACLE/; s/^MACHINE .*/MACHINE = LINUX/; s/^WORKLOAD.*/WORKLOAD = TPCH/' Makefile
make
./dbgen -s "$SF" -f
mkdir -p ~/rqr/data/tpch_tbl && mv *.tbl ~/rqr/data/tpch_tbl/
cd ~/rqr && python -m rqr.prep_tpch --tbl-dir data/tpch_tbl

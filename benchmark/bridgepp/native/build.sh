#!/usr/bin/env bash
# Build the original Bridge++ source tree in a new temporary directory.
set -euo pipefail
: "${BRIDGE_SOURCE:?Set BRIDGE_SOURCE to the absolute path of Bridge++ 2.1.3}"
: "${RUN:?Set RUN to a fresh absolute build directory}"
[[ $RUN == /* && $BRIDGE_SOURCE == /* && $(cat "$BRIDGE_SOURCE/VERSION") == 2.1.3 ]]
stage="$RUN/stock-cpu"
mkdir -p "$RUN"
mkdir "$stage"
mkdir "$stage/extra"
cp -R "$BRIDGE_SOURCE"/{Makefile,Makefile_target.inc,VERSION,src} "$stage/"
diff -qr "$BRIDGE_SOURCE/src" "$stage/src"
make -C "$stage" -j"${JOBS:-4}" lib use_mpi=yes use_thread=omp use_opt_code=yes \
    use_gauge_group=su3 use_static=no use_complex=std use_cpp11=yes \
    target=PC_GNU use_alternative=no use_alt_qxs=no use_alt_accel=no \
    CXXFLAGS="-O3 -std=gnu++11 -fopenmp -fPIC"
make -C "$(dirname "$0")" RUN="$RUN"

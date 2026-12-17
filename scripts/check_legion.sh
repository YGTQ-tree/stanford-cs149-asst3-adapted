#!/usr/bin/env bash
# Snapshot the lab files to a fresh /tmp/asst3.XXXXXXXX directory on legion,
# install the mamba CUDA environment there if missing, build everything and
# run the tutorial + CPU-reference smoke test. It does not copy .git, objs/,
# local binaries, logs or PPM outputs, and never overwrites earlier snapshots.
set -euo pipefail
cd "$(dirname "$0")/.."

remote=$(ssh legion 'mktemp -d /tmp/asst3.XXXXXXXX')
[[ $remote =~ ^/tmp/asst3\.[[:alnum:]]+$ ]] || { echo "Unexpected mktemp output: $remote" >&2; exit 1; }
echo "Remote snapshot: legion:$remote"

rsync -a \
    --exclude '.git' --exclude 'objs' --exclude '*.o' --exclude 'logs' \
    --exclude '__pycache__' --exclude '*.tar.gz' --exclude 'output_*.ppm' \
    --exclude '/saxpy/cudaSaxpy' --exclude '/scan/cudaScan' --exclude '/render/render' \
    --exclude '/tutorial/hello' --exclude '/tutorial/vecadd' --exclude '/tutorial/race' \
    ./ "legion:$remote/"

ssh legion "cd '$remote' && \
    (./scripts/find_cuda.sh >/dev/null 2>&1 || ./scripts/install_cuda.sh) && \
    . ./scripts/env.sh && ./scripts/machine_info.sh && \
    make -C saxpy -j && make -C scan -j && make -C render -j && make -C tutorial -j && \
    ./tutorial/hello && ./tutorial/vecadd 1048576 && ./tutorial/race 1048576 && \
    (cd render && ./render -r cpuref rgb -s 256 -f /tmp/smoke_asst3)"

printf '\nBuild ok. For benchmarks: ssh legion, then cd %s\n' "$remote"
printf 'Inside the remote shell run: source scripts/env.sh\n'

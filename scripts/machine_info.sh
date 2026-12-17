#!/usr/bin/env bash
# Print the hardware and toolchain facts you need for the write-up.
# Run it on both machines (local and `ssh legion`) and paste the output.
set -u
export LC_ALL=C

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

echo "== Host =="
uname -srmo
printf 'hostname: %s\n' "$(hostname)"
if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then
    echo "Environment: WSL (GPU is the Windows GPU; clocks/thermals may be hidden)"
fi

echo
echo "== CPU =="
lscpu | grep -E '^Model name:|^CPU\(s\):|^Thread\(s\) per core:|^Core\(s\) per socket:' | sed 's/^/  /'
printf '  Available logical CPUs (T): %s\n' "$(nproc)"

echo
echo "== Memory =="
free -h | sed -n '1,2p' | sed 's/^/  /'
echo "  Disk: $(df -h . | awk 'NR==2 {print $4 " free on " $6}')"

echo
echo "== GPU (nvidia-smi) =="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L | sed 's/^/  /'
    nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader | sed 's/^/  /'
    echo "  (columns: name, memory, driver, compute capability)"
else
    echo "  nvidia-smi not found"
fi

echo
echo "== CUDA toolkit =="
CUDA_HOME_FOUND=$("${script_dir}/find_cuda.sh" 2>/dev/null || true)
if [ -n "${CUDA_HOME_FOUND}" ]; then
    echo "  CUDA_HOME=${CUDA_HOME_FOUND}"
    "${CUDA_HOME_FOUND}/bin/nvcc" --version | tail -n 2 | sed 's/^/  /'
else
    echo "  nvcc not found (run ./scripts/install_cuda.sh)"
fi

echo
echo "== Host toolchain =="
g++ --version | head -1 | sed 's/^/  /'
make --version | head -1 | sed 's/^/  /'
python3 --version | sed 's/^/  /'
if printf '#include <GL/glut.h>\n' | g++ -E -x c++ - >/dev/null 2>&1; then
    echo "  freeglut headers: yes (-i interactive display available)"
else
    echo "  freeglut headers: no (headless build; use -f file.ppm)"
fi

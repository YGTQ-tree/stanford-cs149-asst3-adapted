# Source this file to put the mamba-installed CUDA toolkit on PATH:
#     source ./scripts/env.sh        (zsh / bash)
# It works on the local machine and on `ssh legion` alike.

if [ -n "${BASH_SOURCE:-}" ]; then
    _asst3_src="${BASH_SOURCE[0]}"
else
    _asst3_src="$0"
fi
_asst3_root=$(cd "$(dirname "$_asst3_src")/.." && pwd)

if _asst3_cuda=$("$_asst3_root/scripts/find_cuda.sh"); then
    export CUDA_HOME="$_asst3_cuda"
    export PATH="$CUDA_HOME/bin:$PATH"
    for _asst3_lib in "$CUDA_HOME/lib" "$CUDA_HOME/lib64"; do
        if [ -d "$_asst3_lib" ]; then
            case ":${LD_LIBRARY_PATH:-}:" in
                *":$_asst3_lib:"*) ;;
                *) export LD_LIBRARY_PATH="$_asst3_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
            esac
        fi
    done
    echo "CUDA_HOME=$CUDA_HOME"
else
    unset CUDA_HOME
    echo "CUDA toolkit not found. Run ./scripts/install_cuda.sh first." >&2
fi
unset _asst3_src _asst3_root _asst3_cuda _asst3_lib

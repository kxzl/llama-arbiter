#!/usr/bin/env bash
# Build llama-server with the Vulkan backend (AMD/Intel/NVIDIA cards without CUDA) from the
# patched llama.cpp checkout that tools/get-llama.sh makes.
#
#   DIR=$PWD/llama.cpp-vk BUILD=0 CUDA=0 tools/get-llama.sh     # clone, patch, stop before cmake
#   tools/build-vulkan.sh                                       # configure and build, low priority
#
# DIR       the checkout (default llama.cpp-vk under the repo)
# JOBS      compile jobs (default 6: leaves the CPU to a running server)
# Needs: cmake, a C++ compiler, the Vulkan headers and glslc. ccache is used when present.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
DIR=${DIR:-$ROOT/llama.cpp-vk}
JOBS=${JOBS:-6}
[[ -e $DIR/.git ]] || { echo "${0##*/}: no checkout at $DIR; run tools/get-llama.sh with DIR=$DIR BUILD=0 first" >&2; exit 1; }
launcher=()
if command -v ccache >/dev/null; then
  launcher=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi
low=(nice -n 19)
command -v ionice >/dev/null && low+=(ionice -c3)
"${low[@]}" cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DGGML_LLAMAFILE=ON "${launcher[@]}"
"${low[@]}" cmake --build "$DIR/build" -j"$JOBS" --target llama-server llama-bench llama-perplexity test-backend-ops
echo "built: $DIR/build/bin/llama-server"
echo "set SERVER_MTP=$DIR/build/bin/llama-server in config.local.sh"

# Copy of the prod config.local.sh of 2026-12-08, the one profiles/qwen4.sh must reproduce.
# overdrive test stack: Qwen4-35B-A3B Q4_K_M, one Vulkan backend on 127.0.0.1:8180.
# Port 8080 is production (llama-qwen.service). Do not use it here.
export MODELS=$HOME/models/qwen4
MODEL_Q8=$MODELS/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
DRAFT=$MODELS/mtp-Qwen4-35B-A3B-Q8_0.gguf
export VISION=0
export SERVER_MTP=${SERVER_MTP:-$HOME/git/llama-arbiter/llama.cpp-verify/build/bin/llama-server}
export NUMA_MODE=off
export THREADS=6
export NGL=99
export N_CPU_MOE=${N_CPU_MOE:-28}
export CTX=${CTX:-65536}
export PRIME_SKIP='*00003-of-00003.gguf'
BACKENDS='
solo 8180 qwen-mtp.sh
'
export ROUTER_BACKENDS=$HOME/git/llama-arbiter/backends.local.json
export RUN=$HOME/git/llama-arbiter/run
export PARK_BUDGET_GB=100
export BLOCK_BUDGET_GB=30
export ROUTER_HOST=0.0.0.0
export ROUTER_PORT=8090
export PROVIDER=overdrive
export ALIAS=qwen4-35b-a3b
# Sweep 2026-12-06: PCIe here is fast enough to upload experts for prefill (2x prefill).
export GGML_OP_OFFLOAD_MIN_BATCH=32

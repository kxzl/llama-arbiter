# Profile ornith-122b: Ornith-1.5-122B-A10B UD-Q2_K_XL (41.5 GiB, qwen35moe, MTP head in the file).
# The "heavy mode" model: slow but the strongest that fits. Bench 2026-12-04, -fit on, ctx 32768, q8 KV:
# pp512 110 t/s, tg128 5.7 t/s, tg at depth 32768 3.0 t/s, without MTP.
# NOT READY: n-cpu-moe and the draft length wait for the fit probes
# (~/.cache/llm-bench/night/results/<date>/20-fit-probes/SUMMARY.md, night of 2026-12-09).
# Most of the weights sit in RAM, so check llama-arbiter.service MemoryHigh=44G / MemoryMax=50G
# and llm-guard's MemAvailable and PSI rules before the first real switch.
PROFILE_DESC="Ornith-1.5-122B UD-Q2_K_XL, self MTP, 32k ctx q8 KV, heavy mode (TODO fit probe)"
PROFILE_READY=0
_M=${ARBITER_MODELS:-$HOME/models}
ALIAS=heavy,ornith-122b
MODEL_Q8=$_M/Ornith-1.5-122B-UD-Q2_K_XL.gguf
DRAFT_MODE=self
DRAFT_TYPE=mtp
N_DRAFT_MAX=2       # TODO probes
NGL=99
N_CPU_MOE=48        # TODO probes: 48 = every expert layer on the CPU, the safe start
CTX=32768
KV_K=q8_0
KV_V=q8_0
GGML_OP_OFFLOAD_MIN_BATCH=32
PRIME=0             # 41 GiB cat into the page cache beside the model's own pages: skip until measured
unset _M

# Profile qwen3.8-27b-iq3: Qwen3.8-27B GSQ-RCO IQ3_S (12.1 GB, dense qwen35, MTP head in the file).
# NOT READY: the GPU layer count and the draft length wait for the fit probes
# (~/.cache/llm-bench/night/results/<date>/20-fit-probes/SUMMARY.md, night of 2026-12-09).
# A dense 27B at ctx 64k froze the desktop twice: keep ctx at 32768 with q8 KV.
PROFILE_DESC="Qwen3.8-27B GSQ-RCO IQ3_S, dense, self MTP, 32k ctx q8 KV (TODO fit probe)"
PROFILE_READY=0
_M=${ARBITER_MODELS:-$HOME/models}
ALIAS=coder,qwen3.8-27b-iq3
MODEL_Q8=$_M/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
DRAFT_MODE=self
DRAFT_TYPE=mtp
N_DRAFT_MAX=3       # TODO probes
NGL=99              # TODO probes: all layers fit in 12.1 GB plus KV only if the desktop stays under ~1.9 GB
N_CPU_MOE=none      # dense: no expert flag
CTX=32768
KV_K=q8_0
KV_V=q8_0
GGML_OP_OFFLOAD_MIN_BATCH=32
PRIME=1
unset _M

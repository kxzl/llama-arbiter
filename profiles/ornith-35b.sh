# Profile ornith-35b: Ornith-1.5-35B-A3B Q4_K_M (21.7 GB, qwen35moe, MTP head in the file).
# NOT READY: n-cpu-moe and the draft length wait for the fit probes
# (~/.cache/llm-bench/night/results/<date>/20-fit-probes/SUMMARY.md, night of 2026-12-09).
# PROFILE_READY=1 only after those numbers are filled in.
PROFILE_DESC="Ornith-1.5-35B-A3B Q4_K_M, self MTP, 32k ctx q8 KV (TODO fit probe)"
PROFILE_READY=0
_M=${ARBITER_MODELS:-$HOME/models}
ALIAS=coder,ornith-35b
MODEL_Q8=$_M/Ornith-1.5-35B-Q4_K_M.gguf
DRAFT_MODE=self     # the file has MTP tensors (night_gguf.py, 2026-12-08)
DRAFT_TYPE=mtp
N_DRAFT_MAX=1       # TODO probes: a community run found n=1 best (model-candidates.md)
NGL=99
N_CPU_MOE=28        # TODO probes: copied from qwen4, which is the same size class; measure
CTX=32768           # TODO probes: raise to 65536 if VRAM allows
KV_K=q8_0
KV_V=q8_0
GGML_OP_OFFLOAD_MIN_BATCH=32
PRIME=1
unset _M

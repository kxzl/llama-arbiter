# Profile qwen4: Qwen4-35B-A3B Q4_K_M with the MTP draft file. Prod since 2026-12-06.
# These are the flags config.local.sh held before profiles; tests/test_profiles.py
# checks that they give the same command line.
# Names a profile may set: PROFILE_VARS in bin/profile.sh. Others are ignored.
PROFILE_DESC="Qwen4-35B-A3B Q4_K_M + MTP draft file, 64k ctx, f16 KV, 12 of 40 expert layers on GPU (~12.7 GB VRAM)"
PROFILE_READY=1
_M=${ARBITER_MODELS:-$HOME/models}
# The role alias (consumers use it and never change), then the model's own name. The order does not
# matter to the server (it keeps aliases in a sorted set) nor to bin/arbiter-switch (it checks membership).
ALIAS=coder,qwen4-35b-a3b
MODEL_Q8=$_M/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
DRAFT_MODE=file
DRAFT=$_M/qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf
DRAFT_TYPE=mtp
N_DRAFT_MAX=2         # night-1 bench 2026-12-09: 2 gave gen 29.5 vs 26.4 tok/s, accept 54% vs 39%, same peak VRAM; lossless
NGL=99
N_CPU_MOE=28        # sweep 2026-12-06: 26 gave +5% at 13.6 GB
CTX=65536
KV_K=               # empty: llama.cpp default (f16)
KV_V=
CPU_MOE_DRAFT=1
GGML_OP_OFFLOAD_MIN_BATCH=32   # sweep 2026-12-06: PCIe here uploads experts for prefill, 2x
PRIME_SKIP='*00003-of-00003.gguf'
unset _M

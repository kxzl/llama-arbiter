# Profile bonsai27b-c65k: Ternary-Bonsai-2.5-27B Q2_0 (dense, 7.9 GB, MTP head in the file), 64k ctx.
# The server config of the duel job 34-duel-bonsai27b-c65k-s2 (night results 2026-12-10), 21/24 on the
# hard set, equal to qwen4. Source of the flags: <results>/34-duel-bonsai27b-c65k-s2/bonsai27b-c65k-c65536/server.args
# and the profile bonsai27b-c65k in ~/.cache/llm-bench/night/duel/duel.py (SHARED + THINK, sampling body).
# Probe: all 65 layers on the GPU, MTP self draft n=3, q8_0 KV, peak ~11.1 GB VRAM, gen ~56 t/s.
# NOT active by default. Switch with: bin/arbiter-switch bonsai27b-c65k --apply
# Names a profile may set: PROFILE_VARS in bin/profile.sh. Others are ignored.
PROFILE_DESC="Ternary-Bonsai-2.5-27B Q2_0 dense, self MTP n=3, 65k ctx q8 KV, all layers on GPU, reasoning budget 3000 + effort medium (~11.1 GB VRAM)"
PROFILE_READY=1
_M=${ARBITER_MODELS:-$HOME/models}
# The role alias (consumers use it and never change), then the model name.
ALIAS=coder,ternary-bonsai-2.5-27b
MODEL_Q8=$_M/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf
DRAFT_MODE=self       # the file carries the MTP head: no --model-draft
DRAFT_TYPE=mtp
N_DRAFT_MAX=3         # duel server.args: --spec-draft-n-max 3
NGL=99                # all 65 layers on the GPU
N_CPU_MOE=none        # dense model: no --n-cpu-moe
CTX=65536
KV_K=q8_0
KV_V=q8_0
GGML_OP_OFFLOAD_MIN_BATCH=32   # as in the duel server.args; moot for a dense model that sits on the card
# The duel sent these per request (body of its profile). The server-side defaults make a consumer that
# sends none get the same: llama-server takes a field of the request over its own default.
# --presence-penalty 0 is llama.cpp own default, written out so the set is the one in the duel body.
SAMPLING_ARGS="--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0"
# duel THINK: --reasoning-budget 3000 and its message.
REASONING_BUDGET=3000
REASONING_BUDGET_MESSAGE="Okay, I have enough. Now the answer."
# --reasoning-effort medium is the server-side default of chat_template_kwargs.reasoning_effort (the duel
# body sent it per request). A request that sets its own effort (the router does for /v1/messages
# effort low) still wins. --flash-attn on and -fit off are in the duel server.args.
EXTRA_ARGS="--flash-attn on -fit off --reasoning-effort medium"
unset _M

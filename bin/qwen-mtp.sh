#!/usr/bin/env bash
# Backend on node 0, with the GPU. One slot. ./qwen-mtp.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

# Never copy the experts to the card. A batch of 32 tokens or more ran its
# experts there, which uploads nearly all 120 GB of them for each ubatch. On
# koishi's PCIe gen3 x8 the upload set the pace: 120-token prompts read at
# 9.8 tok/s and 2000-token ones at 30, against 68 and 112 with the experts on
# the CPU and the rest on the card. A generate step is 4 tokens and never
# uploaded. A card on a faster link may want this back at 32.
export GGML_OP_OFFLOAD_MIN_BATCH=${GGML_OP_OFFLOAD_MIN_BATCH:-1000000}

MODEL=${MODEL:-$MODEL_Q8}
SERVER=$SERVER_MTP
ALIAS=${ALIAS:-qwen3.8-flash-next-mtp}  # config.local.sh may name the model it serves
# The router answers 409 to a role id ("coder", "heavy") that no backend serves, and
# clients use "coder". A backend with no profile (ALIAS from config.local.sh, or the
# default above) serves neither role, so "coder" goes first: the same line a profile gives.
# A name that already holds a role, or a profile's own list, stays as it is.
with_role_alias() { case ",$1," in *,coder,*|*,heavy,*) printf '%s' "$1" ;; *) printf 'coder,%s' "$1" ;; esac; }
ALIAS=$(with_role_alias "$ALIAS")

mapfile -t VISION_ARGS < <(vision_args "$MMPROJ")

ARGS=(
  "${MTP_ARGS[@]}"
  "${VISION_ARGS[@]}"
  --n-gpu-layers "${NGL:-99}"
)

# Attention and KV on the card, experts in RAM. VRAM is the limit, not RAM.
# Raise N_CPU_MOE for a smaller card. N_CPU_MOE=none leaves the flag out, for a
# dense model.
[[ ${N_CPU_MOE:-48} == none ]] || ARGS+=(--n-cpu-moe "${N_CPU_MOE:-48}")

ARGS+=(
  --backend-sampling   # Sample on the card: +2 to +5% generate at temperature
                       # 1.0 on koishi, the same acceptance. llama.cpp turns it
                       # off for a request with a grammar, and the grammar
                       # readout of /v1/systemone came back the same.
  --ctx-size "${CTX:-150000}"
                       # Sized to this card's 16 GiB at f16 KV, about 36.5 KiB
                       # a token. Every backend must use the same CTX (see
                       # config.local.example.sh). docs/LAYOUT.md has the rest.
  --batch-size "${BATCH:-2048}"
  --ubatch-size "${UBATCH:-512}"
)

# KV cache type, from a profile. Unset: llama.cpp's own default (f16).
[[ -n ${KV_K:-} ]] && ARGS+=(--cache-type-k "$KV_K")
[[ -n ${KV_V:-} ]] && ARGS+=(--cache-type-v "$KV_V")

# The draft's experts on the card unless CPU_MOE_DRAFT=0. Keeping them on the
# CPU frees 2.5 GiB of VRAM (with them on the card the draft context did not fit
# at ctx 150000) and costs 4 to 5% of generate speed: 14.4/19.0/17.0 against
# 15.1/19.8/17.8 tok/s at ctx 130000, the same acceptance.
# Only a draft model has experts of its own: with DRAFT_MODE self or none this is moot.
if [[ ${CPU_MOE_DRAFT:-1} == 1 && $DRAFT_MODE == file ]]; then
  ARGS+=(--cpu-moe-draft)
fi

# Thinking budget, from a profile. Unset: llama.cpp default (unlimited). The message is its own
# field because EXTRA_ARGS splits on spaces and cannot carry one. The budget turns --backend-sampling
# off by itself (llama.cpp, common/sampling.cpp), so a profile that sets it samples on the CPU.
[[ -n ${REASONING_BUDGET:-} ]] && ARGS+=(--reasoning-budget "$REASONING_BUDGET")
[[ -n ${REASONING_BUDGET_MESSAGE:-} ]] && ARGS+=(--reasoning-budget-message "$REASONING_BUDGET_MESSAGE")

# Flags no profile field covers, as one string of words.
if [[ -n ${EXTRA_ARGS:-} ]]; then
  read -ra _extra <<<"$EXTRA_ARGS"
  ARGS+=("${_extra[@]}")
fi

launch

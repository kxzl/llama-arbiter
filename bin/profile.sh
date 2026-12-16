#!/usr/bin/env bash
# Model profiles. Source it from bin/common.sh; it is not a command.
#
# One file per model in profiles/NAME.sh holds what belongs to that model:
# weights, draft, expert split, context, KV type, alias. Which one runs is
# set, in this order, by
#   1. ARBITER_PROFILE in the environment,
#   2. the first line of $ROOT/profile.active (bin/arbiter-switch writes it),
#   3. ARBITER_PROFILE in config.local.sh.
# None of the three: no profile, and config.local.sh alone says what runs.
# A profile.active that names a missing or broken profile makes every script that sources
# common.sh exit 1 (restart-router.sh and the launch scripts). stop-all.sh does not source it, so
# it still works; delete profile.active (or run arbiter-switch --rollback) to get out.
#
# The profile is applied after config.local.sh and wins over it for every name
# in PROFILE_VARS (and only those). A variable that was in the caller's environment wins over
# the profile: bin/restart-backend.sh passes N_CPU_MOE and the like for a sweep.

# What a profile may set. A name not here is ignored on purpose: host settings
# (THREADS, NUMA_MODE, MODELS, ports, the router) stay in config.local.sh.
PROFILE_VARS=(ALIAS MODEL_Q8 DRAFT DRAFT_MODE DRAFT_TYPE N_DRAFT_MAX NGL N_CPU_MOE
  CTX KV_K KV_V BATCH UBATCH CPU_MOE_DRAFT GGML_OP_OFFLOAD_MIN_BATCH
  EXTRA_ARGS SAMPLING_ARGS REASONING_BUDGET REASONING_BUDGET_MESSAGE PRIME PRIME_SKIP)

profile_snapshot() {
  _ARB_PROFILE_ENV=${ARBITER_PROFILE:-}
  _ARB_CALLER_NAMES=()
  _ARB_CALLER_VALUES=()
  local v
  for v in "${PROFILE_VARS[@]}"; do
    if [[ -n ${!v+x} ]]; then
      _ARB_CALLER_NAMES+=("$v")
      _ARB_CALLER_VALUES+=("${!v}")
    fi
  done
}

# profile_name: print the active profile name, or nothing.
profile_name() {
  local name=$_ARB_PROFILE_ENV file=$ROOT/profile.active
  if [[ -z $name && -r $file ]]; then
    name=$(sed -n '1{s/[[:space:]]*$//;p;q}' "$file")
  fi
  printf '%s\n' "${name:-${ARBITER_PROFILE:-}}"
}

profile_apply() {
  local name dir=${ARBITER_PROFILES_DIR:-$ROOT/profiles} v i
  name=$(profile_name)
  [[ -n $name ]] || return 0
  if [[ ! $name =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "${0##*/}: bad profile name '$name'" >&2; return 1
  fi
  if [[ ! -f $dir/$name.sh ]]; then
    echo "${0##*/}: no profile '$name' ($dir/$name.sh)" >&2; return 1
  fi
  # The profile owns every name in PROFILE_VARS: one it leaves out is unset,
  # not inherited from a stale line in config.local.sh. It runs in a subshell
  # and only those names (and its description and ready flag) come back, so it
  # cannot change a host setting.
  local dump
  dump=$(
    for v in "${PROFILE_VARS[@]}"; do unset "$v"; done
    # shellcheck disable=SC1090
    source "$dir/$name.sh" >&2 || exit 1
    for v in "${PROFILE_VARS[@]}" PROFILE_DESC PROFILE_READY; do
      [[ -n ${!v+x} ]] && printf '%s=%q\n' "$v" "${!v}"
    done
  ) || { echo "${0##*/}: profile '$name' failed to load" >&2; return 1; }
  for v in "${PROFILE_VARS[@]}"; do unset "$v"; done
  unset PROFILE_DESC PROFILE_READY _ARB_PROFILE_ALIAS
  eval "$dump"
  # common.sh unsets ALIAS after the config (a row names its own); the profile's one is put back.
  [[ -n ${ALIAS+x} ]] && _ARB_PROFILE_ALIAS=$ALIAS
  for i in "${!_ARB_CALLER_NAMES[@]}"; do
    printf -v "${_ARB_CALLER_NAMES[$i]}" '%s' "${_ARB_CALLER_VALUES[$i]}"
  done
  for v in "${PROFILE_VARS[@]}"; do
    [[ -n ${!v+x} ]] && export "$v"
  done
  export ARBITER_PROFILE=$name PROFILE_READY=${PROFILE_READY:-1}
}

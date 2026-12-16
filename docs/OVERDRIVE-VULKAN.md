# overdrive: Qwen4-35B-A3B on an RX 6800 XT with Vulkan

Branch `overdrive-vulkan`: the rebased series (`rebase-e14727229`, llama.cpp master
`e14727229`) plus the overdrive router work (prefix pin, heavy mode, profiles), built with
the Vulkan backend. Ryzen 5 5600X (AVX2, no AVX-512), 62 GB RAM, RX 6800 XT 16 GB (RADV,
gfx1030, no cooperative matrix, so scalar flash attention and integer-dot matmul).

## Build

```
DIR=$PWD/llama.cpp-vk BUILD=0 CUDA=0 tools/get-llama.sh   # clone, apply 56 patches, stop
tools/build-vulkan.sh                                      # nice 19, -j6, ccache; ~13 min cold
llama.cpp-vk/build/bin/llama-server --version              # 1.2.0-dev (build 13400, commit e14727229)
llama.cpp-vk/build/bin/llama-server --list-devices         # Vulkan0: AMD Radeon RX 6800 XT (RADV NAVI21)
```

All the flags the launch scripts pass exist in this build (`--checkpoint-min-step`,
`--ctx-checkpoints`, `--no-cache-idle-slots`, `--backend-sampling`, `--agent`,
`--spec-type draft-mtp`, `--spec-draft-n-max`, `--spec-draft-p-min`, `--cpu-moe-draft`,
`--n-cpu-moe`, `--lazy-mode`, `--ple`, `--slot-save-path`).
The CUDA patches in the series are not compiled by this build.

## Settings (config.local.sh, not tracked)

Model `Qwen4-35B-A3B-UD-IQ3_XXS` (16.0 GiB without the lazy 10.7 GiB table; the MTP head is
inside the file, so `DRAFT=none`), f16 KV, ctx 65536, `UBATCH=1024`, `BATCH=2048`,
`N_DRAFT_MAX=2`, `N_CPU_MOE=22`, `GGML_OP_OFFLOAD_MIN_BATCH=32`, `-fit off`, threads 6,
`PRIME=0`, no `--spec-draft-p-min`. A second instance beside a running one needs its own ports
and RUN dir: `ROUTER_PORT=8290`, backend 8280, `RUN=$ROOT/run`. Never let a script default to
8090. The row names the aliases the router answers to: `solo 8280 qwen-mtp.sh ALIAS=coder,qwen4-35b-a3b-iq3`
(no `DEFAULT_MODEL` and no `model` in `backends.local.json` for a single model).

## Measured on 17 Dec 2026 (host quiet, load average under 3.5)

One 7.1k-token coding prompt, then a follow-up of about 350 new tokens, max_tokens 600, temperature 0,
`reasoning_effort: low`, a fresh server for each line, sent straight to the backend. `--n-cpu-moe 22`
for all. Prefill is the cold 7.1k prompt; decode is turn 1 / turn 2; VRAM is what the card has free
while serving (the desktop holds 2.7 GB of it).

| setting | prefill tok/s | decode tok/s | draft acceptance | VRAM free |
|---|---|---|---|---|
| `-ub 512` (run 1 / run 2 of the same setting) | 382 / 392 | 31.8 / 33.7 and 40.0 / 40.9 | 0.66 / 0.80 | 1936 MiB |
| `-ub 256` | 239 | 31.7 and 33.7 | 0.70 / 0.59 | 1989 MiB |
| **`-ub 1024`** | **594** | 35.5 and 38.1 | 0.69 / 0.80 | 1834 MiB |
| `GGML_OP_OFFLOAD_MIN_BATCH=100000` | 227 | 33.5 and 39.6 | 0.64 / 0.87 | 2111 MiB |
| `--spec-draft-p-min 0.7` | 391 | 31.7 and 39.8 | 0.87 / 0.91 | 1936 MiB |

Two runs of the same setting differ by 2-6%, so decode differences under 6% are noise.
`-ub 1024` reads the prompt 55% faster than 512 for 100 MiB of VRAM and does not change decode.
Turning the expert offload for large batches off costs 40% of prefill and gives back only 175 MiB.
A p-min of 0.7 raises the acceptance but not the speed. Not tried: `-ub 2048`, `--n-cpu-moe` other than 22
(20 left 1.3 GB free in an earlier, load-disturbed run).

The router on :8290 in front of this backend answered `coder` and `qwen4-35b-a3b-iq3`, and refused
`heavy` with 409 (no backend lists it).

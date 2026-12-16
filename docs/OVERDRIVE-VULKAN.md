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
inside the file, so `DRAFT=none`), f16 KV, ctx 65536, `UBATCH=512`, `BATCH=2048`,
`N_DRAFT_MAX=2`, `N_CPU_MOE=22`, `GGML_OP_OFFLOAD_MIN_BATCH=32`, `-fit off`, threads 6,
`PRIME=0`. A second instance beside a running one needs its own ports and RUN dir:
`ROUTER_PORT=8290`, backend 8280, `RUN=$ROOT/run`. Never let a script default to 8090.

## Measured on 16 Dec 2026 (one 7.1k-token coding prompt, then a follow-up, max_tokens 600, temp 0)

| setting | VRAM free while serving | prefill tok/s | decode tok/s | draft acceptance |
|---|---|---|---|---|
| `--n-cpu-moe 22` | 1938 MiB | 344 | 22.5 | 0.66 |
| `--n-cpu-moe 20` | 1322 MiB | 353 | 29.3 | 0.70 |
| `--n-cpu-moe 26` | 3330 MiB | (contended) | (contended) | 0.71 |

The desktop and other programs hold 2.7 GB of the card, so free VRAM is what is left after them.
These are not clean numbers: from 23:09 other jobs on the host (container builds, tests)
pushed the load average to 13-22, and decode of the later runs fell to 2-6 tok/s. Only the
`n-cpu-moe 22` run (before the load) and the VRAM figures are reliable. The planned sweep of
`-ub 1024/2048`, `GGML_OP_OFFLOAD_MIN_BATCH=100000` and `--spec-draft-p-min 0.7` did not
produce numbers. Rerun it on a quiet host; keep the best of it in config.local.sh.

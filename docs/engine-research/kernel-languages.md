# Kernel languages and install-time compile for a new GGUF engine

Date: 2026-12-17. Scope: quantized matvec (decode), quantized matmul (prefill), flash attention, MoE expert gather, on Apple Silicon (Metal), NVIDIA (CUDA) and AMD (ROCm/HIP and Vulkan).

Marks used: **measured** = I ran it on this Mac (Apple M2, shared and loaded, load average 5 to 10, so treat as order of magnitude). **cited** = taken from the linked source. **UNVERIFIED** = read from a search snippet or a single third-party post, or inferred.

## Conclusion

1. **No single kernel source reaches 90% of hand-tuned speed on all four kernels on all three vendors. No published number says it does.** The best evidence is llama.cpp's Vulkan backend, which is one GLSL tree for NVIDIA, AMD and Intel. It reaches about 91 to 105% of CUDA on NVIDIA **decode** (bandwidth bound), but only about 74 to 90% of CUDA on NVIDIA prefill, 47% of HIP on one AMD prefill test, and shows 20 to 300% gaps on flash attention and MoE gather in the issue tracker (table in section 5). Even that tree contains per-vendor branches (AMD, Intel and NVIDIA tile sizes, subgroup rules, coopmat on or off).
2. **Decode matvec is the one kernel where "write once" works.** It is memory bound, so a clean kernel with the right block decode reaches 90%+ everywhere. Prefill matmul, flash attention and MoE gather need the vendor's matrix instruction (tensor core, MFMA/WMMA, simdgroup_matrix or the Metal 4 tensor API) and per-vendor tiling. That is where the gap lives.
3. **Recommendation: one algorithm source per kernel, written in the plain C++ GPU dialect that MSL, CUDA C++ and HIP C++ share, plus three small per-vendor "primitive" headers, compiled at run time by the vendor's own runtime compiler (Metal `newLibraryWithSource`, NVRTC, hipRTC), with Vulkan GLSL as the fallback for every other GPU.** Do not make a new compiler the foundation in v1. CubeCL (Rust to all backends) is the one to track and spike, not to bet on: it is alpha, has no GGUF k-quant kernels, and its LLM numbers on Metal are far behind MLX today (section 1).
4. **Per-vendor escape hatch**: each kernel family has an optional `kernels/<vendor>/<name>` override that replaces the shared source. Overrides are differential-tested against the shared kernel and the slow reference (matches design-survey rank 3).
5. **Install-time compile is realistic but it must be model-driven, cached and never on the request path.** Compile cost on this Mac: **cold** source to AIR for a 340 KB llama.cpp matvec source (133 functions) took 1.2 s; the 5 big kernel files together took 9.2 s; one pipeline (function-constant specialisation) took 14 to 57 ms; **warm** (OS shader cache or our own archive) 1 to 2 ms. A model needs about 30 to 80 distinct pipelines (UNVERIFIED estimate from a third-party post), so cold start is a few seconds if we generate only what the model needs, versus about 16 to 20 s when llama.cpp compiles its whole embedded library cold. Design in section 6.

## 1. CubeCL (Tracel AI) and Burn

**What it is.** `#[cube]` Rust functions become a CubeCL IR (built on pliron). From the IR, LLVM emits PTX (NVIDIA), AMDGPU code (HIP) and CPU code; MSL, SPIR-V and WGSL are emitted directly. There are also `cuda-cpp`, `hip-cpp` and `wgpu-msl` alternative compilers. Kernels are JIT compiled, `comptime!` bakes constants into the IR (shape, tile, dtype specialisation), and an autotuner runs micro-benchmarks and stores the winner. A cache "bundle" (SQLite file) can ship pre-warmed autotune results and compiled kernels; the bundle namespace includes the cubecl version and a device fingerprint, and a mismatch is ignored. Sources: [cubecl README](https://github.com/tracel-ai/cubecl), [bundle docs](https://docs.rs/cubecl/latest/cubecl/bundle). The README says "in alpha" and that the public API changes between minor versions.

**Kernel library.** [CubeK](https://github.com/tracel-ai/cubek) has matmul (mma, unit, tma, multi-stage, specialization, ordered, multi-rows), convolution, attention (mma, unit, multi-rows, plus backward), reductions and quantization (`symmetric`, `per-block`, `per-tensor`, `q2`, `q4`, `q8`, `fp4`). It does not mention GGUF block formats (Q4_K, Q6_K, IQ*). I found no MoE gather kernel in the list. A fresh open issue reports wrong results for a block-quantized transposed matmul when k equals one scale block ([cubek#1309](https://goodfirstissue.org/tracel-ai/cubek/issues/1309), 2026-11-27).

**Matmul numbers (cited, from the project's own blog, chart readings, no table).** [Blog](https://tracel.ai/blog/sota-multiplatform-matmul) (2025-07): on an RTX 4080 CUDA "nearly always outperforming the cuBLAS/CUTLASS reference", Vulkan on the same card is lower (chart axis 20 to 120 TFLOPS vs 20 to 140). On an RTX 3070 laptop "competitive". AMD RX 7600 and Radeon 8060S: no vendor reference plotted, and "the HIP compiler for ROCm has unresolved issues", so focus is Vulkan. Apple M2 Pro (Metal): 1 to 9 TFLOPS on the chart, no reference, and the specialised variant underperforms because Metal "exposes less low-level plane control". Heuristic parameters, not per-shape autotune; results from the team's own machines. Counter-evidence: [cubek#706](https://github.com/tracel-ai/cubek/issues/706) (2026-09) reports f16 gemm plateauing at about 64 TFLOPS on a V100 where cuBLAS reaches 107 (60% at 8192^3, 94% at 4096^3 batch 2); the reporter is unsure whether it is sm_70 specific.

**LLM-level numbers on Apple (cited).** [burn#4512](https://github.com/tracel-ai/burn/issues/4512), Qwen3-0.6B decode: M4 Max, Burn wgpu 25.9 tok/s, Burn Metal 25.7, mlx-lm 213; M3 Max, Burn wgpu 20.3, Burn Metal 32.4, mlx-lm 140. That is 4.3 to 8.3x slower than MLX. Maintainers said flash attention and a new gemv should "bring the gap closer" and a native Metal runtime "would probably help". A contributor blames kernel launch overhead and low fusion. This is a graph framework run, not an engine with a recorded decode loop, so it understates what kernels alone could do, but it is the only public LLM number for CubeCL on Metal.

**Native Metal runtime.** `cubecl-metal` exists (`Device::metal`), separate from the wgpu to MSL path. Open issues: GPU watchdog kills large workloads on display-attached M1 Max ([cubecl#1523](https://github.com/tracel-ai/cubecl/issues/1523)), bf16 simd shuffle generates invalid MSL ([cubecl#1202](https://github.com/tracel-ai/cubecl/issues/1202)), subgroup problems on Mac (#909, quoted in #1202). Burn Metal, per the 0.17 release, goes through wgpu's MSL.

**burn-lm.** [Announced 2025-08](https://burn.dev/blog/burn-lm-announcement) as "really a testbed for Burn and CubeCL". No llama.cpp comparison found.

**Verdict for us.** Good ideas to copy (comptime specialisation, autotune cache with device fingerprint, cache bundles, "compile-only" warmup pass in `cubecl_runtime::execution`). Poor foundation for v1: alpha API, no GGUF k-quant matvec, unproven decode speed, three open Metal correctness issues, and an LLVM dependency for NVIDIA and AMD.

## 2. wgpu / WGSL and Vulkan compute

- **wgpu** has `Features::SUBGROUP` (Vulkan, DX12, Metal) and an **experimental** `EXPERIMENTAL_COOPERATIVE_MATRIX` that maps to NVIDIA tensor cores, Metal simdgroup matrices and `VK_KHR_cooperative_matrix` ([docs](https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices)). WGSL has `packed_4x8_integer_dot_product` (dp4a, [WGSL spec](https://w3.org/TR/WGSL)), which is the int8 path llama.cpp's MMQ needs. WGSL has no block-quant types, no per-vendor escape, and naga is the only compiler, so every vendor trick (NVIDIA coopmat2, AMD wave32 hints, Intel tricks) is out of reach. Reaching Metal goes through naga to MSL, which loses `simdgroup_matrix` layout control. wgpu is right for a browser target, wrong as the fast path.
- **Vulkan compute (llama.cpp shows it).** 174 `.comp` files, 30.7k lines of GLSL, plus 20k lines of host C++ (`ggml-vulkan.cpp`) and a 1k-line shader generator (counted in the repo at commit `3c7ab9a`, 2026-12-17). It uses `VK_KHR_cooperative_matrix`, NVIDIA's `VK_NV_cooperative_matrix2`, integer dot, and falls back to scalar. Support per vendor is uneven: NVIDIA proprietary yes; AMD proprietary and RADV (RDNA3+) yes, with llama.cpp blacklisting some AMD proprietary cases ([PR 11074](https://github.com/ggml-org/llama.cpp/pull/11074)); Intel disabled for coopmat in that PR (since then used on Xe2, per [issue 34375](https://github.com/ggml-org/llama.cpp/issues/34375)); NVK Turing+ yes ([Mesa 25.2](https://docs.mesa3d.org/relnotes/25.2.0.html)); MoltenVK and KosmicKrisp on Mac: no coopmat (one third-party issue, UNVERIFIED: [ScarletNX#1972](https://github.com/scarletnx/ScarletNX/issues/1972)). On Mac, native Metal beats Vulkan through MoltenVK for prompt processing ([llama.cpp#19187](https://github.com/ggml-org/llama.cpp/discussions/19187), Intel Mac, so only indicative).
- **Compile model.** Merged 2026-12-14 ([PR 33639](https://github.com/ggml-org/llama.cpp/pull/33639)): llama.cpp Vulkan now embeds GLSL and compiles each shader variant on first use with a pinned shaderc, caching SPIR-V. Author reports "less than a second" of compile time on a few models and `ggml-vulkan.dll` shrinking from about 50 MB to 10 MB. Reason given: build-time compilation of every variant exploded combinatorially. This is the same architecture we want, adopted by llama.cpp a few days ago. Driver-side SPIR-V to ISA compile is extra and driver-cached; use `VkPipelineCache`.

## 3. Slang, Triton, TileLang, Mojo/MAX, runtime compilers

**Slang** ([shader-slang.org](https://shader-slang.org), Khronos-hosted). One language, targets SPIR-V, MSL, CUDA C++, WGSL, HLSL, CPU. Supports `SPV_KHR_cooperative_matrix`, NV cooperative vector, generics and modules, which is the closest thing to "write once, derive variants". Gaps: no direct HIP target (go through SPIR-V on AMD, or hand-written HIP), still needs the Metal compiler after emitting MSL, and compile time is high: [Blender's evaluation](https://projects.blender.org/blender/blender/issues/162098) measured 1222 ms for Slang vs 271 ms for GLSL on one EEVEE material (graphics shader, not a compute kernel, but a 4.5x ratio worth testing before relying on it). Rust bindings are third party ([slang-rs](https://github.com/FloatyMonkey/slang-rs), [slang-slim](https://docs.rs/crate/slang-slim/latest)). A runtime-Slang crate with a content-addressed disk cache exists ([ultrafast-shaderc](https://docs.rs/ultrafast-shaderc/latest/ultrafast_shaderc)); its docs do not state the cache key. Good Phase 2 candidate to replace our three primitive headers; do not make it a hard v1 dependency.

**Triton.** Strong on NVIDIA, usable on AMD datacenter (MI300/MI355), but AMD's best attention is hand-written CK/aiter, and a third-party 2026 post reports TileLang's hand-tuned attention 1.53x faster than Triton's AMD backend on MI300X ([Spheron](https://spheron.network/blog/triton-on-amd-rocm-vs-nvidia-cuda-same-kernel-different-perf), UNVERIFIED). Apple: community alpha only ([triton-msl](https://github.com/bledden/triton-msl) claims FlashAttention about 0.88x MLX at largest sizes and weight-only int8/int4 on M4 Max, author-reported; [triton-metal](https://github.com/mocusez/triton-metal) is a proof of concept). JIT is slow: vLLM reports about 0.7 s per new attention variant and 2.2 s for a pair after cold start, stalling the engine ([vllm#69451](https://github.com/vllm-project/vllm/issues/69451)). Python runtime. Not for us.

**TileLang** ([repo](https://github.com/tile-ai/tilelang)). Python tile DSL on TVM. CUDA, ROCm (host `hipcc` required at run time), Metal (release wheels, Metal 4 cooperative-tensor GEMM on M5 since 2026-07). Interesting as a research reference; Python dependency rules it out for a Rust engine.

**Mojo / MAX.** Mojo 1.0 released 2026-08-11 and the compiler open-sourced 2026-08-18 under Apache 2.0 with LLVM exceptions; MAX remains under a community license ([Modular](https://modular.com/blog/mojo-open-source), [repo](https://github.com/modular/modular)). Targets NVIDIA, AMD and Apple M1 to M5. The important detail is how they get portability: **separate kernel trees per architecture** (`mma_nvidia`, `mma_nvidia_sm100`, `mma_amd`, `mma_amd_rdna`, `mma_apple`) plus separate AMD matmul kernels per M range, and a dedicated GEMV for M=1 ([arch docs](https://max.modular.com/stable/api/mojo/max/gpu/compute/arch), [4-wave matmul](https://max.modular.com/stable/api/mojo/linalg/matmul/gpu/amd/amd_4wave_matmul/structured_4wave_matmul)). Their own AMD numbers (bf16 8192 on MI355X, vendor-run): about 1.2x hipBLASLt at M=128, within about 15% at M=512, split-K beats hipBLASLt by 10 to 25% at M 64 to 256. Apple M5 kernels include a W4A16 NVFP4 matmul and GEMV ([docs](https://max.modular.com/stable/api/mojo/linalg/matmul/gpu/apple/fp4_matmul)). MAX needs Xcode and the Metal toolchain on Mac ([hardware page](https://max.modular.com/stable/gpu/hardware-compatibility)). This is the strongest evidence for my recommendation: even the best-funded "portable" stack is one language with several hand-written per-arch kernel trees. For us Mojo would be a second language next to Rust, so no.

**Runtime compilers (the "compile for this machine" primitive).**

| Compiler | Output | Cost | Cache | Source |
|---|---|---|---|---|
| Metal `newLibraryWithSource` + `newComputePipelineState` | AIR, then GPU binary | **measured** below | OS shader cache keyed by source (opaque, can be evicted), plus `MTLBinaryArchive` we control | section 4 |
| NVRTC | PTX or cubin (`-arch=sm_XX` gives SASS directly) | 9.5 ms for a trivial add kernel ([post](https://gau-nernst.github.io/nvrtc-matmul)); template-heavy MMA kernels take seconds ([same post: 9.2 s for a `load_inline` nvcc build, 24 ms cached](https://gau-nernst.github.io/nvrtc-matmul)); DeepGEMM says NVRTC gave "up to 10x" faster compile than nvcc ([README](https://github.com/deepseek-ai/DeepGEMM)) | Ours (write cubin to disk) | NVIDIA |
| hipRTC (comgr) | code object (HSACO) | about 160 to 190 ms for 4 small kernels with its cache disabled, gfx1151, third-party ([gist](https://gist.github.com/benvanik/274b1fdb5201b3bc6827b17f62be9241), UNVERIFIED) | comgr cache on by default in ROCm 7, keyed by source, flags, compiler version ([HIP docs](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html)); also needs ROCm installed on the user's machine | AMD |
| shaderc/glslang to SPIR-V, then driver | SPIR-V, then ISA | "<1 s" across a few models (llama.cpp PR) | SPIR-V cache plus `VkPipelineCache` | section 2 |

**Warning from production.** DeepGEMM compiles a new kernel whenever it meets a new token count M, and vLLM documents this stalling live requests even with warmup ([vllm#64824](https://github.com/vllm-project/vllm/issues/64824)). Rule: all shapes the engine can request are enumerated and compiled before the first token, or a generic kernel runs while the specialised one compiles in the background.

## 4. How llama.cpp already specialises (counted at commit `3c7ab9a`, 2026-12-17)

| Backend | Specialisation mechanism | Size |
|---|---|---|
| CUDA | C++ templates. Many instances are generated into separate files to parallelise the build. | 78 `.cu` files in `ggml-cuda/`, 152 files in `template-instances/` (113 flash-attention, 22 MMQ, 16 MMF), 60.6k lines of `.cu`/`.cuh` in total |
| HIP | Reuses the CUDA tree through a single header (`vendors/hip.h`, 372 lines) and a 142-line CMake file | Adds about 0.5k lines on top of CUDA. This is the real-world proof that CUDA and HIP C++ can be one source |
| Vulkan | GLSL with `#define` variants (type, coopmat/mmq/scalar, size class), generated by a 1k-line generator. Now compiled on demand with shaderc (PR 33639) | 174 `.comp`, 30.7k lines GLSL, 20k lines host |
| Metal | MSL with templates (`[[host_name]]` instances, 1474 lines carrying `host_name` across 43 kernel files) and **function constants** (99 `function_constant` uses; ids for `FC_MUL_MV`, `FC_MUL_MM`, `FC_FLASH_ATTN_EXT`, norm, rope, unary, bin ...). Promoting divisors to function constants was merged as an optimisation (PR 22711; [post](https://guyfischman.com/posts/idiv-metal): AGX compiler turns uniform-buffer divides into about 2,800 cycles per dispatch unless the divisor is a constant). The engine already supports compiling the embedded source at run time (`newLibraryWithSource`, compiled in parallel per kernel group) in addition to a build-time metallib | 17.7k lines MSL, 20.2k lines host |

**Metal compile cost, measured on this M2 (Command Line Tools only, no offline `metal` compiler, so only the run-time path works).** I inlined llama.cpp's kernel files (`#include` resolved) and called `makeLibrary(source:)` with `MTL_SHADER_CACHE_SIZE=0` (cold), then created pipelines with function constants. No kernel was dispatched, so the GPU workload is nil.

| Step | Cold | Warm (OS cache) |
|---|---|---|
| `mul_mv` source, 342 KB, 133 functions | 1.26 s | 2 ms |
| `mul_mm`, 262 KB, 173 functions | 2.43 s | n/a |
| `fa_f16`, 238 KB, 17 functions | 0.94 s | n/a |
| `fa_vec_f16`, 263 KB, 69 functions | 2.96 s | n/a |
| `mul_mv_mma`, 234 KB, 162 functions | 1.54 s | n/a |
| `norm` + `rope` (50 KB each) | 64 ms + 55 ms | n/a |
| Sum of those 7 libraries | **about 9.2 s** | |
| Pipeline `mul_mv_q4_0/q4_K/q8_0/id_q4_K` | 14 to 27 ms each | 1 ms |
| Pipeline `mul_mm_id_q4_K` (f16/f32/prec_f32) | 46 to 57 ms each | n/a |
| My own 2 KB Q4_0 matvec with two function constants, 8 values of K | library 45 ms; pipeline 18 to 25 ms each | pipeline repeat in process 0.1 ms |
| 8 new pipelines on a concurrent queue | 20 ms total (about 2.5 ms each of wall time) | |
| Same kernel specialised by editing the source (`constant int K = ...`) | library 10.9 ms + pipeline 15.3 ms | |
| `MTLBinaryArchive`: add 8 pipelines, serialize | 120 ms add, 18.5 ms serialize, 143 KB file | reload from the file and create 8 pipelines with `failOnBinaryArchiveMiss`: 0.2 ms total (same process, not tested across processes) |

Reading: (a) the cost is dominated by source size and template count, not by function-constant count, so **generate only the kernels this model needs** and compile cost drops from seconds to tens of milliseconds; (b) function constants are cheap (about 15 to 25 ms per pipeline cold) and can run in parallel; (c) `MTLBinaryArchive` works and gives sub-millisecond reload. Cross-check from others: whole-library cold compile about 16 s on an M4 Max and about 0.4 to 0.5 s warm ([issue](https://github.com/leehack/stable-diffusion-native/issues/8)), about 20 s whenever the OS cache misses ([colgrep](https://docs.rs/colgrep-agent/latest/src/colgrep_agent/metal.rs.html)). On Metal 4 (M5 and newer) the tensor API needs `languageVersion = 4.0`; llama.cpp disables it on pre-M5 devices.

## 5. Can one source reach 90% of hand-tuned for the four kernels?

"Hand-tuned" = the vendor-specific backend in the same project. All rows are llama.cpp unless noted, so the model is the same and only the backend differs.

| Kernel | Evidence | Ratio, portable vs tuned | Verdict |
|---|---|---|---|
| Quantized matvec (decode) | Llama 2 7B Q4_0, tg128, Vulkan vs CUDA: RTX 5090 263.6 vs 290.0 (0.91), 4090 188.0 vs 186.2 (1.01), 3090 164.1 vs 158.2 (1.04), 3080 139.2 vs 139.7 (1.00) ([scoreboards via meghraj.dev](https://meghraj.dev/posts/llama-cpp-cuda-vs-vulkan-nvidia-prefill-decode)). AMD: RX 7900 XTX Q4_0 7B tg128 Vulkan 167 to 177 vs ROCm 129 to 144 (about 1.2 to 1.3x, [llama.cpp#20934](https://github.com/ggml-org/llama.cpp/issues/20934)); Strix Halo Qwen3-0.6B Q8_0 Vulkan 149.5 vs HIP 98.9 (1.5x, [llama.cpp#34688](https://github.com/ggml-org/llama.cpp/issues/34688)). Halide-style derived kernels: at least 95% of GGML speed in 91% of cases, M3 Max, microbenchmark ([arXiv 2611.17526](https://arxiv.org/abs/2611.17526), via design-survey.md) | 0.91 to 1.5 | **Yes, 90%+ with one source** (bandwidth bound). Note the ROCm result is also a sign that HIP kernels in llama.cpp are less tuned for decode, not a proof that Vulkan is perfect |
| Quantized matmul (prefill) | Same table, pp512: 5090 10,382 vs 14,073 (0.74), 4090 9,452 vs 11,993 (0.79), 3090 4,666 vs 5,175 (0.90), 3080 4,287 vs 5,014 (0.85). AMD Strix Halo Qwen3-0.6B Q8_0: Vulkan 116 vs HIP 249 (0.47). 7900 XTX: ROCm pp about 4,000 to 4,400, Vulkan figure not given in the snippet. Metal vs MoltenVK: native faster (Intel Mac, indicative). CubeCL matmul: near or above cuBLAS on RTX 4080 CUDA, about 60% of cuBLAS on V100 at 8192^3 | 0.47 to 0.90 | **No** without a vendor matrix-instruction path (MMQ with integer dot, tensor cores, MFMA, simdgroup_matrix). A portable layer that exposes coopmat gets to 0.8 to 0.9 on NVIDIA |
| Flash attention | llama.cpp Vulkan FA head size 256, Intel Arc Pro B70: about 3x slower than SYCL with coopmat on; SYCL 817 vs Vulkan 349 tok/s at 98k depth ([llama.cpp#34375](https://github.com/ggml-org/llama.cpp/issues/34375)). A 2026 scalar FA refactor needed per-vendor tuning (AMD GCN smaller Br, Intel Br=8 and no subgroup ops, wave32 for N=1) ([PR 19625](https://github.com/ggml-org/llama.cpp/pull/19625)). Triton AMD: TileLang about 1.53x faster than Triton on MI300X (UNVERIFIED) | 0.33 to about 0.9 depending on shape | **No**. Needs per-vendor tile and layout choice. Hand-written override per vendor is the norm |
| MoE gather (`MUL_MAT_ID`) | Qwen3.5-122B-A10B Q6_K on Strix Halo: Vulkan 268.9 pp512 vs patched ROCm 354.6 (0.76); pp8192 0.83; tg128 Vulkan 23.52 vs 21.00 (1.12); `MUL_MAT_ID` is 66% of prefill step time at 512 context ([llama.cpp#21948](https://github.com/ggml-org/llama.cpp/issues/21948), single user, no maintainer reply). tinygrad's MoE path reading all experts per token ran about 30x slower than llama.cpp (design-survey.md, issue snippet only, UNVERIFIED). Loopy (Rust, hand-written CUDA and Metal kernels, no AMD) reports 1.5 to 2.5x llama.cpp decode and 1.8 to 2.1x prefill on Qwen4-35B-A3B with MTP, but its Gemma 4 26B-A4B Q4_0 prefill is 0.65 to 0.66x ([repo](https://github.com/itsthecsguy/loopy), self-reported) | decode 1.1; prefill 0.76 to 0.83 | **Decode: yes. Prefill: no.** Make "gather experts by index" a first-class op so kernels cannot read all experts. Loopy shows a hand-written per-vendor Rust engine can beat llama.cpp but is uneven |

Gaps I could not close: no published numbers for a portable-language **Q4_K or Q6_K** matvec on AMD or Metal against hand kernels; no numbers for any portable language on **MoE gather** other than llama.cpp Vulkan; nothing measured here on NVIDIA or AMD.

## 6. Recommendation

### 6.1 Language stack

```
Rust host (ours)
 |- kernel IR: op + dtype + shape class -> kernel *instance request*
 |- kernels/shared/*.gpu     one algorithm source per kernel family
 |       (block decode per quant format, matvec, matmul tile, attention, MoE gather)
 |       written in the C++ subset common to MSL, CUDA C++ and HIP C++
 |- kernels/prims/{metal,cuda,hip}.h   ~300 lines each: simd reduce, shared memory,
 |       matrix-tile load/mma/store, atomics, vector types, fast math
 |- kernels/<vendor>/*.gpu   optional override per (kernel, vendor), same name
 |- kernels/vulkan/*.comp    GLSL fallback for any GPU without CUDA/ROCm/Metal
 '- compile: Metal newLibraryWithSource | NVRTC | hipRTC | shaderc
```

Why this and not a compiler:

- The evidence that C++-dialect sharing works is llama.cpp itself: HIP runs the CUDA tree through a 372-line header. MSL is C++14 based, so the same trick extends to the third vendor for the non-matrix parts. The matrix parts (about 200 lines per vendor) go in the `prims` headers.
- Mojo/MAX, the best-funded portable stack, ships one language with per-architecture kernel trees. We get the same structure at lower cost with strings and Rust generics for the host side.
- A new compiler (CubeCL, Slang, Triton, TileLang) adds a moving dependency to the one part that decides speed. Each of them still needed hand-written inner kernels or is alpha on at least one of our three targets.
- Vulkan GLSL stays as the one portable fallback because llama.cpp proves it covers NVIDIA, AMD and Intel with decode parity. Do not use it as the fast path on Mac or on NVIDIA prefill.

Time-boxed spikes (one day each, none blocks v1): (1) CubeCL native Metal Q4_0 matvec vs our MSL matvec; (2) Slang generating MSL, CUDA and SPIR-V for the same matvec, measuring compile time; (3) Halide-style `decode_block` generic instantiation in the `.gpu` sources.

### 6.2 Install-time compile and cache

Compile when the model is first loaded, not when the engine is installed, because the engine does not yet know the shapes. Provide `engine warmup <model.gguf>` so an installer can run it.

**Plan.**

1. At load, parse GGUF and build the **instance list**: for each (op, quant type, K, N, head dim, expert count, top-k, batch bucket) the model needs. Expect 30 to 80 instances (UNVERIFIED estimate for llama.cpp pipelines: 26 to 36 dense, 62 to 84 hybrid MoE, per [this post](https://zolotukhin.ai/blog/2026-04-20-why-cold-metal-llms-pay-a-pipeline-state-tax)).
2. For each instance compute `key = H(engine_kernel_abi, backend, device_id, toolchain_id, source_hash, flags, specialisation)`. Look up in the cache.
3. On a miss, generate the source for just that instance (shared source plus `prims` header plus `#define`/template arguments, or a function-constant set on Metal), compile on a thread pool of `min(cores, 8)`, store the binary.
4. Until the specialised binary exists, run a generic kernel (runtime shape arguments, slower) so first token is not blocked. Enumerate every batch bucket and context bucket up front: nothing compiles after the first token (the DeepGEMM and Triton stall reports above).
5. Autotune only a small set per (device, quant, shape class): 2 to 4 tile candidates, run once, store the winner in the same cache (CubeCL and `MTLBinaryArchive` do the same).

**Key fields.**

| Field | Metal | NVIDIA | AMD | Vulkan |
|---|---|---|---|---|
| device_id | GPU family, core count, `has_tensor`, OS build | SM version (`sm_86`), SM count, driver version | `gfx` arch string, CU count, `wave size` | vendor id, device id, driver id and version, coopmat/dot4/subgroup caps |
| toolchain_id | macOS build (the AIR to GPU compiler lives in the OS) | NVRTC version and CUDA driver version | hipRTC/comgr version and ROCm version | shaderc version and driver build |
| artifact | `MTLBinaryArchive` file plus our source-hash index | cubin per `sm_XX` (PTX only as fallback for new GPUs) | HSACO per `gfx` | SPIR-V plus `VkPipelineCache` blob |

Rules:

- Never trust a cache entry blindly. Store a checksum with each blob and the key in the file; reject on mismatch. Triton has an open bug where an incomplete cache key loads the wrong binary ([triton#12429](https://github.com/triton-lang/triton/issues/12429)), and Metal loads a damaged library "without complaint" (colgrep source above).
- Treat the OS shader cache as a bonus, not as our cache: it is opaque and can be evicted (about 20 s cold recompiles reported). Keep our own `MTLBinaryArchive`.
- Cache directory is per user, files private, and a bundle export/import (SQLite or a single file, as CubeCL does) lets one machine warm many identical ones.
- Compile errors on one instance must fall back to the generic kernel and log the key, not abort.
- Safety side effect: the runtime compilers consume source text we generate from enums and integers only. Never put model strings (tensor names, metadata) into generated source.

**Expected user-visible cost (estimate from the measurements above, not a promise).** First load of a new model on a new GPU: 1 to 4 s of parallel compile on Mac for 30 to 80 pipelines of about 15 to 60 ms each plus library compile for only the needed source (tens to hundreds of ms); NVIDIA and AMD likely similar to a few seconds (NVRTC ms to seconds per kernel, hipRTC about 0.16 to 0.2 s per small kernel); later loads under 100 ms from cache.

### 6.3 What to do next (ordered)

1. Build the `prims/metal.h` + shared Q4_0/Q8_0 matvec and a simdgroup_matrix matmul, compile at run time, and record per-instance compile time with the harness above. This is runnable on this Mac without the offline Metal toolchain.
2. Write the same matvec in the shared dialect for CUDA and HIP and compile with NVRTC and hipRTC on a machine that has them (needs access to an NVIDIA and an AMD box; not testable here).
3. Add the instance-list and cache key code in Rust with a fuzz target on the cache loader.
4. Run the three spikes in 6.1.
5. Re-check the one number I rate most doubtful: the NVIDIA prefill gap of 0.74 to 0.90 for Vulkan vs CUDA. If a portable coopmat path closes it, a Vulkan-first design for NVIDIA and AMD becomes viable and removes NVRTC and hipRTC from v1.

## Method notes and limits

- Searches through the self-hosted SearXNG, pages read with a fetch tool that summarises with a small model; numbers I could not see in a table are marked chart-read or UNVERIFIED. Several issue pages were fetched without comments (no maintainer replies visible).
- Source counts are from a shallow clone of llama.cpp at `3c7ab9a` (2026-12-17). `host_name` count is lines containing the string, so it approximates instance count.
- The Metal timing program is about 100 lines of Swift (library compile, function-constant pipelines, binary archive round trip). It does not dispatch any kernel. Machine load was 5 to 10 during runs, so absolute numbers are noisy; cold timings used `MTL_SHADER_CACHE_SIZE=0`.
- Nothing was measured on NVIDIA or AMD. All NVIDIA and AMD figures are cited.
- Date-sensitive: Mojo license state, llama.cpp Vulkan shaderc (merged 2026-12-14), CubeCL (alpha) change fast. Re-check before relying on them.

## Sources

- CubeCL: <https://github.com/tracel-ai/cubecl>, CubeK: <https://github.com/tracel-ai/cubek>, matmul blog: <https://tracel.ai/blog/sota-multiplatform-matmul>, Burn Metal vs MLX: <https://github.com/tracel-ai/burn/issues/4512>, V100 gemm issue: <https://github.com/tracel-ai/cubek/issues/706>, bundle docs: <https://docs.rs/cubecl/latest/cubecl/bundle>
- wgpu cooperative matrix: <https://wgpu.rs/doc/wgpu/documentation/extensions/cooperative_matrices>, WGSL: <https://w3.org/TR/WGSL>
- llama.cpp Vulkan on-demand shaderc: <https://github.com/ggml-org/llama.cpp/pull/33639>; MUL_MAT_ID: <https://github.com/ggml-org/llama.cpp/issues/21948>; HIP vs Vulkan: <https://github.com/ggml-org/llama.cpp/issues/34688>; FA on Intel: <https://github.com/ggml-org/llama.cpp/issues/34375>; FA refactor: <https://github.com/ggml-org/llama.cpp/pull/19625>; ROCm vs Vulkan 7900 XTX: <https://github.com/ggml-org/llama.cpp/issues/20934>
- CUDA vs Vulkan scoreboards: <https://meghraj.dev/posts/llama-cpp-cuda-vs-vulkan-nvidia-prefill-decode>
- Metal compile: <https://github.com/leehack/stable-diffusion-native/issues/8>, <https://guyfischman.com/posts/idiv-metal>, <https://zolotukhin.ai/blog/2026-04-20-why-cold-metal-llms-pay-a-pipeline-state-tax>
- Slang: <https://shader-slang.org>, <https://projects.blender.org/blender/blender/issues/162098>, <https://docs.rs/ultrafast-shaderc/latest/ultrafast_shaderc>
- Triton and TileLang: <https://github.com/bledden/triton-msl>, <https://github.com/mocusez/triton-metal>, <https://github.com/vllm-project/vllm/issues/69451>, <https://github.com/tile-ai/tilelang>, <https://spheron.network/blog/triton-on-amd-rocm-vs-nvidia-cuda-same-kernel-different-perf>
- Mojo and MAX: <https://modular.com/blog/mojo-open-source>, <https://max.modular.com/stable/api/mojo/max/gpu/compute/arch>, <https://max.modular.com/stable/api/mojo/linalg/matmul/gpu/amd/amd_4wave_matmul/structured_4wave_matmul>
- NVRTC, hipRTC, DeepGEMM: <https://gau-nernst.github.io/nvrtc-matmul>, <https://github.com/deepseek-ai/DeepGEMM>, <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html>, <https://gist.github.com/benvanik/274b1fdb5201b3bc6827b17f62be9241>, <https://github.com/vllm-project/vllm/issues/64824>, <https://github.com/triton-lang/triton/issues/12429>
- Loopy: <https://github.com/itsthecsguy/loopy>; Halide-style codec paper: <https://arxiv.org/abs/2611.17526>

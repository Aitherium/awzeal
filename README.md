# awzeal

A micro-OS with an LLM in ring 0, deployable as a container. awzeal is ZealOS with the model running inside the kernel. You boot it and the OS answers questions. There is no Linux under it, no host doing the work, and no network call. The tokens come from the CPU, inside ZealOS.

> **Looking for the CUDA / GPU inference engine?** Ring-0 `awzeal` (this repo) runs CPU inference bare-metal inside the ZealOS kernel. For GPU-accelerated ternary (`PTQ1_0` / `PQ2_0`) and hybrid-SSM inference on Linux / DGX Spark, see **[`Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)** (`v1.1.0`, zero-libc/CUDA engine).

![awzeal answering on the console](aipack/evidence/p3-answers.png)

Measured 2026-11-26 on QEMU KVM, Ryzen 9 9950X3D (single-core run shown; 4 cores do 25-32 tok/s):

```
[AILLM] ready: engine 552640 B, model 613 MiB, ctx 1024, vocab 151936, load 102.59s
The capital of France is Paris.
ZLOUT-END prefill=24 tok 1.34s decode=7 tok 1.88s (3.72 tok/s) ctx=31/1024
The capital of Germany is Berlin.          <- follow-up turn, same KV cache
ZLOUT-END prefill=20 tok 0.47s decode=7 tok 0.37s (18.96 tok/s) ctx=60/1024
```

Bonsai 2.5 27B, inside ZealOS (12 GB guest, single-core baseline):

```
[AIBONSAI] ready: engine 1121152 B, model 7 parts 6917 MiB, ctx 2048, vocab 248320, arena 300 MiB, load 1229.81s
The capital of France is **Paris**.
The capital of Germany is **Berlin**.        <- follow-up turn, same state
ZLOUT-END prefill=20 tok 13.30s decode=8 tok 7.71s (1.04 tok/s) ctx=57/2048
```

awzeal is a fork of [ZealOS](https://github.com/Zeal-Operating-System/ZealOS), which is itself a modernized fork of TempleOS. The upstream README is kept in [UPSTREAM-README.md](UPSTREAM-README.md).

## Run it (`v1.0.0`)

Pinned release `v1.0.0` (`ghcr.io/aitherium/awzeal:v1.0.0`) is published alongside `:latest` (and `:sha-<12>`) from [`.github/workflows/awzeal-image.yml`](.github/workflows/awzeal-image.yml):

```bash
podman run -it --device /dev/kvm ghcr.io/aitherium/awzeal:v1.0.0
# or latest:
podman run -it --device /dev/kvm ghcr.io/aitherium/awzeal:latest
# or Docker:
docker run -it --device /dev/kvm ghcr.io/aitherium/awzeal:v1.0.0
```

The container boots the awzeal ISO under QEMU/KVM and wires the guest's COM1 to your terminal. You get an `awzeal>` chat prompt. Every token is computed inside ZealOS. One-shot mode is for scripts:

```bash
podman run --rm --device /dev/kvm -e AWZEAL_PROMPT="Write one sentence about operating systems." ghcr.io/aitherium/awzeal:v1.0.0
```

`AWZEAL_SMP` sets the cores (default: min(host, 8)) and `AWZEAL_RAM` the guest RAM (default `4G`). Without `/dev/kvm` it falls back to TCG, which works but is slow. Build it yourself with `podman build -f image/Containerfile -t awzeal .`

## What works today

| piece | status |
|---|---|
| Qwen3-0.6B (Q8_0) inference in ring 0 | **works**: multi-turn chat with a retained KV cache, about 19 tok/s on one core; 4 cores reach 25-32 tok/s |
| `AIAsk(prompt)` / `AIChat` from the ZealOS shell | **works** |
| Kernel tool calling (`AITOOLS.ZC`, `ZlSystem`) | **works**: Hermes `<tools>` / `<tool_call>` / `<tool_response>` loop (`MAX_TOOL_ROUNDS=3`) wired to kernel functions (`get_time`, `list_dir`, `system_info`) |
| Boot-to-answer autostart from the live ISO | **works**: the autostart mounts the AI-pack SATA disk and runs it |
| Answers mirrored to COM1 (`ZLOUT-BEGIN` / `ZLOUT-END`) | **works**: this is how CI and the host scripts verify a run |
| Container image (`ghcr.io/aitherium/awzeal:v1.0.0` / `:latest`) | **works**: boot to chat in one `podman run`; CI builds it, smoke-tests it under KVM, and publishes semver `v*` + `:latest` tags |
| Spawned agents think locally (AgentForge -> AgentTick -> InferQueue) | **works**: `worker#0` answers through its own capability token |
| Multi-core inference (Qwen3 & Bonsai) | **works**: workers pinned per core (`ZlWorker` / `ZlThreads`, `bz_worker` / `bz_threads` in `ENGINE2.BIN`); all-cores sweep harness in `aipack/host/bench_all_cores.py` + `aipack/host/bench_sweep.sh` |
| Bonsai 2.5 27B (`qwen35` hybrid) & Bonsai 2 4B (`PTQ1_0` / `Q1_0` / `Q2_0`) | **works**: freestanding C engine `ENGINE2.BIN` (`aipack/bonsai`), PQ2_0 / PTQ1_0 / Q1_0 / Q2_0 + Hadamard (block-512 & block-1024), Gated DeltaNet + gated attention, row-split multi-core matmuls; 241 kernel checks pass (`tests/kernel_test.c`) and token-exact against `llama.cpp` on 1 and 4 cores ([screen](aipack/evidence/bz-answers.png)) |
| Qwen3 dense Bonsai Q1_0 1.7B / 4B | **works**: `general.architecture` dispatch (`qwen3` \| `qwen35`) in `ENGINE2.BIN` with plain GQA + QK-norm, NeoX RoPE + YaRN scaling, and `qwen2` pre-tokenizer; 1-core and 4-core parity verified via `aipack/bonsai/tools/q1proof.sh` |
| Agent inference through the kernel `InferQueue` | **works**: FluxIDT + CapEngine + InferQueue JIT-compile at boot (`AIKERNEL.ZC`); a capability-checked `InferSync` from agent 1 completes on the `LOCAL_CPU` backend |
| Syscall (INT 0x80 ring-3 gate; needs a rebuilt kernel) | source is in `src/Kernel`; the full fork-kernel build is not proven yet. The performance table in [ZEALOS-AI.md](ZEALOS-AI.md) is a design target, not a measurement |

## How it works

Two freestanding ring-0 engines share the same HolyC calling convention and zero-relocation binary layout:

1. **`ENGINE.BIN`** (`aipack/engine/`): wraps [llm.asm](https://github.com/alesha-pro/llm.asm)'s Qwen3 forward pass in pure x86-64 AVX2/FMA assembly as a flat, position-independent blob. ZealOS never turns AVX on, so every entry point enables it (`CR4.OSXSAVE` plus `XCR0`) on whatever core it lands on. `AILLM.ZC` loads the engine and `.asmbin` model into memory, binds the entry points, and streams tokens to the console.
2. **`ENGINE2.BIN`** (`aipack/bonsai/`): freestanding C engine supporting both `qwen35` hybrid models (Ternary-Bonsai-2.5-27B `PQ2_0`, Ternary-Bonsai-2-4B `PTQ1_0`) and `qwen3` dense models (Bonsai `Q1_0` 1.7B / 4B), with row-split multi-core workers (`bz_worker` / `bz_threads`) driven from `AIBONSAI.ZC`.

Everything is in [`aipack/`](aipack/README.md).

```
ZealOS shell / agent
   |  AIAsk("...")                       HolyC  (aipack/zealos/AILLM.ZC, aipack/bonsai/zealos/AIBONSAI.ZC)
   v
ENGINE.BIN / ENGINE2.BIN                 x86-64 AVX2/FMA  (llm.asm or freestanding C bonsai.c)
   |  ZlBegin -> ZlNext ... -> ZlEnd
   v
QWEN3.BIN / GGUF parts                   Read from the FAT32 AI-pack disk
```

## Develop it

You need a Linux host with KVM, podman and QEMU, and a CPU with AVX2 + FMA + F16C.

```bash
bash aipack/host/fetch-and-export.sh          # Qwen3-0.6B -> .asmbin
bash aipack/host/z.sh engine                  # build ENGINE.BIN
bash aipack/host/z.sh disk                    # FAT32 AI-pack disk
bash aipack/host/z.sh iso                     # live ISO with the AI autostart
bash aipack/host/z.sh run @aipack/steps/proof.txt
```

To run the multi-core scaling sweep across `qwen3` and `bonsai` guests, see `aipack/host/bench_sweep.sh` and `aipack/host/bench_all_cores.py` (with `aipack/zealos/BENCHQ.ZC` and `aipack/bonsai/zealos/BENCHBZ.ZC`). The full walkthrough and the traps we hit are in [aipack/README.md](aipack/README.md).

## Related: `awzeal` vs `awzeal-core`

- **`Aitherium/awzeal`** (this repository): bare-metal ZealOS micro-OS running LLMs on the CPU in ring 0 (`ghcr.io/aitherium/awzeal:v1.0.0`).
- **[`Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core)** (`v1.1.0`): zero-libc/CUDA GPU inference engine for ternary (`PTQ1_0` / `PQ2_0`) and hybrid-SSM models on Linux workstations and NVIDIA DGX Spark.

## Roadmap

1. Bake the AI layer into a rebuilt kernel (Syscall, agent scheduler on the timer ISR).
2. Cut Bonsai 27B's 20-minute AHCI/FAT32 weight load time and ship a dedicated `awzeal:bonsai` container image variant.

## Credits and licences

- ZealOS / TempleOS: public domain (Unlicense). See [LICENSE](LICENSE).
- llm.asm: MIT, (c) alesha-pro. The engine sources are fetched at build time.
- Qwen3-0.6B: Apache-2.0, Qwen team. The weights are downloaded at build time and never committed.
- awzeal additions: Aitherium.
- Ternary-Bonsai-2.5-27B / Bonsai 2 4B / Bonsai Q1_0 1.7B & 4B: PrismML. The weights are not included.

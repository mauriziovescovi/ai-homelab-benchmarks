# AI Homelab Benchmarks — NInfer-all vs Strata vs Whatever Comes Next

*Real-world local LLM & MoE benchmarks (up to 554B), asymmetric GPU thermal tuning, and Linux build traps on Dual RTX 3090 + EPYC 256GB 8-Channel & Dual RTX 3060 (with Dual RTX 5070 Ti Blackwell coming next).*

> **[Leggi la versione in Italiano (README.it.md)](./README.it.md)**

> **Disclaimer & License (MIT):** Everything here is shared under the [MIT License](./LICENSE) for educational and homelab benchmarking purposes. **Should you fry a GPU, melt a riser, or trip your main breaker, all technical and operational liability remains exclusively yours.**

![554B MoE swallowed by EPYC 8-channel RAM + Dual 3090](./assets/hero_epyc_554b.jpg)

## Why This Exists

Most local LLM benchmarks stop at single-GPU 24 GB models or theoretical cloud rigs. We wanted to see what happens when you take real, messy homelab hardware—an **AMD EPYC 7402 (24C/48T) with 251 GiB of 8-channel DDR4-3200 + Dual RTX 3090 (48 GB VRAM)** and a **Ryzen 9 9950X + Dual RTX 3060 (24 GB VRAM)**—and push **[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)** against **Strata** and **llama.cpp**, including:

- Asymmetric power limits (`320 W / 280–300 W`) to tame vertical dual-GPU heat-soak,
- Massive **MoE models (95B, 120B, 220B, 554B!)** spilling experts and `BF16` / `Engram` tables into 8-channel EPYC RAM,
- Honest Italian/multilingual quality checks on `UD-IQ4_XS` + `BF16` tables + `OpenUncensored` LoRA.

---

## Hardware Tested

| Rig | CPU & RAM | GPUs & Power Limits | Role |
| :--- | :--- | :--- | :--- |
| **Clara** | AMD EPYC 7402 (24C/48T, Zen 2) · **251 GiB DDR4-3200 (8-channel)** · ASRockRack `ROME2D16-2T` | **2× RTX 3090 (48 GB)** · `320 W` (GPU0) / `280–300 W` (GPU1) | Heavy coding, 95B–554B MoEs |
| **Maia** | AMD Ryzen 9 9950X (16C/32T, Zen 5 AVX-512) · **62 GiB DDR5-6400 (2-channel)** · Gigabyte X870E | **2× RTX 3060 (24 GB)** · `180 W` (GPU0) / `160 W` (GPU1) | Daily workstation, 1×/2× 3060 tests |

---

## 1. Clara (`2× RTX 3090 + 251 GiB 8-Channel EPYC`): `NInfer-all` Benchmarks

All `NInfer-all` tests were compiled natively on Clara (`CUDA 13.3`, `-march=native`, `sm_86`) and benchmarked on sustained `~3k` and `~39k–48k` fresh prompts (`temperature=0.0`, `max_tokens=256–512`).

| Model | Engine & Placement | Prefill `~3k` | Prefill `~39k–48k` | Decode (tok/s) | VRAM / System RAM | Peak Temps (GPU0 · GPU1) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B DealignAI Q4_K_M** *(Uncensored)* | `NInfer-all` (`2 GPU` + `BF16` table in RAM) | — | **`9,702 – 10,329`** | **`305.2 – 314.1`** | `26.3 GB` VRAM / `~42 GiB` RAM | `60.5 °C` · `67.3 °C` |
| **NemoChonk-Nano-95B-A7B MXFP4-r2** *(Uncensored)* | `NInfer-all` (`2 GPU TP` + `--expert-residency host`) | **`5,388.1`** | **`6,209.3`** | **`145.5 – 151.6`** | `47.4 GB` VRAM / `~50 GiB` RAM | `61.4 °C` · `65.4 °C` |
| **Edge0-120B-q3k** | `NInfer-all` (`2 GPU TP` + `FP8` table in RAM) | **`3,126.6`** | **`3,597.3`** *(48.4k)* | **`155.6 – 177.0`** | `42.3 GB` VRAM / `~52 GiB` RAM | `60.1 °C` · `62.1 °C` |
| **Muse-Glimmer-1.5-30B NVFP4** *(Uncensored)* | `NInfer-all` (`2 GPU TP`) | **`2,126.2`** | **`2,077.6`** | **`147.9 – 192.8`** | `21.5 GB` VRAM | `60.9 °C` · `70.3 °C` |
| **DeepSeek-V4.1-Flash-1214 IQ1_M** *(554B)* | `NInfer-all` (`2 GPU TP` + experts & `103.3 GB` Engram in RAM) | **`856.1`** | **`1,515.9`** | **`63.3 – 64.9`** | `47.4 GB` VRAM / **`230 GiB` RAM** | `61.9 °C` · `65.8 °C` |
| **Hy4.1-flash-OrbitQuant-STQ-2bit** *(220B)* | `NInfer-all` (`1 GPU` + experts & Engram in RAM) | **`1,552.3`** | — | **`32.2`** | `23.7 GB` VRAM | `59.5 °C` · `55.4 °C (0% fan)` |
| *Ref: Qwen4 SC117 UD-Q6_K_XL* | *Strata + DFlash2 (`320/300 W`)* | — | *`7,582 – 7,621`* | *`257.0 – 282.3`* | *~44 GB VRAM* | *`58.8 °C` · `63.6 °C`* |
| *Ref: NemoChonk-Nano-95B Compact* | *Strata (`131K`)* | *`465.6`* | *`~392 – 440`* | *`99.0`* | *43.1 GiB VRAM* | — |

### Key Takeaways on Clara

![8-Channel EPYC Highway vs 2-Channel Road](./assets/ram_8channel_highway.jpg)

1. **Yes, 256 GB of 8-channel RAM actually matters:** Running **DeepSeek-V4.1-Flash-1214 (554B)** with `126.1 GB` weights + `103.3 GB` Engram table consumed **`230 / 251 GiB` RAM** and **`47.4 / 48 GB` VRAM**—and still delivered **`63–65 tok/s` decode** and **`1,516 tok/s` prefill** (`29.9 s` total for a 39k-token prompt!).
2. **NemoChonk 95B jumped 13× in prefill:** On Strata, `NemoChonk Compact` did `~400–465 tok/s` prefill and `99 tok/s` decode. On `NInfer-all` (`2 GPU TP` + `--expert-residency host`), `NemoChonk MXFP4-r2` hit **`6,209 tok/s` prefill** and **`145–152 tok/s` decode**.
3. **Qwen4 `DealignAI` broke 10k prefill & 314 decode:** **`+35%` prefill** and **`+15%` decode** over Strata `SC117`.

---

## 2. Dual-GPU Thermals: Why Asymmetric Power Limits (`320 W / 280–300 W`) Matter

![Vertical Thermal Stack Comic](./assets/thermal_stack.jpg)

When two 3-slot RTX 3090s sit stacked horizontally inside a standard/fishbowl case, **GPU0 (bottom)** dumps ~320 W of exhaust straight into **GPU1 (top)**.

On short 4-run bursts (`SC117`, `41.4k` prompt):
- **Stock (`370 W / 350 W`):** `7,899 tok/s` prefill · GPU0 `66.1 °C (74% fan)` · GPU1 `63.7 °C (69% fan)`
- **Asymmetric (`280 W / 300 W`):** `7,163 tok/s` prefill · GPU0 `60.9 °C (69%)` · GPU1 `66.5 °C (72%)`
- **Symmetric (`300 W / 300 W`):** `7,396 tok/s` prefill · GPU0 `60.9 °C (69%)` · GPU1 `66.2 °C (69%)`
- **Sweet Spot (`320 W / 300 W`):** **`7,602 tok/s` prefill (`-3.8%` vs stock)** · GPU0 `58.8 °C (69%)` · GPU1 `63.6 °C (69%)` — **saves 100 W peak** and keeps both cards on the quiet `69%` VBIOS fan floor during bursts.

**Predictive formula (GPU0 `280–320 W`, `PL1 = 300 W`):**
- Linear (`280–320 W`): `Prefill(PL0) ≈ 11.0 * PL0 + 4091 tok/s` (`< 0.12%` error)
- Global Ampere saturation (`280–370 W`): `Prefill(PL0) ≈ 2607 * ln(PL0) - 7491 tok/s` (`< 0.7%` error)

> **Reality check under sustained heat-soak:** Under continuous 20-run load or GPU1-heavy splits (`--peer-share0 0.35`), enclosed cases still heat-soak GPU1 to `78–82 °C (91–93% fan)` even at `245 W`. Dropping GPU1 to `280 W` helps, but physically separating the two cards (e.g., dual stacked vertical bays or 90°-rotated chimney chassis) is the only real fix for 24/7 sustained loads.

---

## 3. Maia (`Ryzen 9 9950X + 2× RTX 3060 12 GB`): `NInfer-all` vs `Strata` & Italian Quality

![Dual RTX 3060 juggling IQ4 blocks in Italian](./assets/maia_3060_italian.jpg)

We also compiled `NInfer-all` on Maia (`Zen 5 AVX-512`, `CUDA 13.4`, `sm_86`) and tested **`Qwen4-35B-A3B UD-IQ4_XS` + `BF16` n-gram table + `OpenUncensored` LoRA** at `96K` context (with `maia-llm` still occupying `7.8 GB` on GPU1):

| Setup on Maia (`96K` context) | Prefill `3.6k` | Prefill `18.9k` | Decode (tok/s) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`NInfer-all` `1× RTX 3060` (`--device 0`, host)** | **`2,065.7`** | **`1,999.5`** | `58.8 / 56.8` | Fast prefill; decode limited by 1-GPU hot-expert cache (`8.8 GB` free) |
| **`NInfer-all` `2× RTX 3060` (pipeline, host)** | `516.1` | `556.6` | **`76.0 / 72.1`** | Larger combined expert cache boosts decode `+30%`, but no-P2P pipeline hurts prefill |
| **Strata `UD-IQ4_XS` `1× RTX 3060` (`96K`)** | *`~2,358`* | — | ***`82.9`*** | **Still faster on 1× 12 GB 3060 with DDR5 experts** |
| **Avalon / llama.cpp `1× RTX 3060` (`262K`)** | *`~2,019`* | — | *`68.1`* | Solid, slower than Strata |

- **Italian language check (`UD-IQ4_XS` + `BF16` table + `OpenUncensored` LoRA):** Zero Chinese/English token leakage and solid technical reasoning, though 4-bit `IQ4_XS` still occasionally produces minor Italian morphological slips (*"viene rilettura"*, *"arrivinge"*). For spotless Italian, `Q6_K`/`Q8_0` or native `NemoChonk` on Clara remains noticeably cleaner.

---

## 4. Build & Linux Gotchas (Save Yourself Hours)

1. **CUDA 13 headers vs `libcudart.so.12` ABI shift:** If your system has both CUDA 12.4 and CUDA 13.x, pass `-DCUDAToolkit_ROOT=/usr/local/cuda-13.x -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.x/bin/nvcc -DCMAKE_BUILD_RPATH=/usr/local/cuda-13.x/lib64` (and clear `CMakeCache.txt` if reconfiguring). Otherwise `ninfer-serve` silently links `libcudart.so.12`, misreads `cudaDeviceProp` (`1 SM` and fake `ECC ENABLED`), and aborts at `cudaFuncSetAttribute`.
2. **False-positive `ECC is ENABLED` warning on RTX 3090:** Driver `620.73.04` / CUDA 13 can trigger a spurious ECC warning on GeForce 3090s even when `nvidia-smi -q` reports `ECC [N/A]` and full `24,576 MiB` VRAM.
3. **`ninfer-3090` (v3) vs `ninfer-all` (v4) artifacts:** `WarlaxZ` `*-NInfer-3090` artifacts lack `ple_layers` required by `WaveCut/ninfer-all`; use `WaveCut` v4 artifacts.
4. **Static link order (`mapped_host_copy.cu`):** On recent `ninfer-all` commits with `ld.bfd`, `device_wait.cu` in `ninfer_core_device` calls `ninfer::serialized_copy_queue()` defined in `mapped_host_copy.cu` (`ninfer_core`). Moving `mapped_host_copy.cu` into `ninfer_core_device` in `src/core/CMakeLists.txt` fixes the undefined reference cleanly.
5. **Single-GPU vs Dual-GPU Tensor Parallel flags:**
   - `Qwen4-35B-A3B` `--tensor-parallel` requires `--expert-residency device` (fits in 48 GB VRAM, not 24 GB).
   - `NemoChonk-Nano-95B` and `DeepSeek-V4.1-Flash-1214` support `--devices 0,1 --tensor-parallel --expert-residency host`!
   - `Hy4.1-flash` `220B` requires `--expert-residency device` for `--tensor-parallel`, so on 24 GB cards it runs single-GPU (`--device 0 --expert-residency host`).

---

## AI & Homelabbers Welcome!

This repo is **MIT-licensed** and built as an open playground for homelabbers, GPU tinkerers, and AI coding agents alike:
- **Humans & AI agents:** feel free to reuse these benchmark setups, scripts, and findings to test your own rigs (`3060`, `3090`, `4090`, `5070 Ti`, `5090`, EPYC, Threadripper, Xeon, or whatever Frankenstein build sits under your desk).
- **Share your numbers:** open an Issue or Pull Request with your hardware specs, power limits, thermals, and `tok/s`—let's turn this into a fun, real-world collection of homelab benchmarks instead of synthetic lab charts!

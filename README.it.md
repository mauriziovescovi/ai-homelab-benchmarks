# AI Homelab Benchmarks — NInfer-all vs Strata vs Quello che Verrà Domani

*Benchmark reali su LLM e MoE locali (fino a 554B), tuning termico asimmetrico multi-GPU e trappole Linux/CUDA su Dual RTX 3090 + EPYC 256GB 8-canali e Dual RTX 3060 (in attesa delle Dual RTX 5070 Ti Blackwell).*

> **[Read the English version (README.md)](./README.md)**

> **Disclaimer & Licenza (MIT):** Tutto il materiale è rilasciato sotto [Licenza MIT](./LICENSE) a scopo divulgativo e di benchmarking in ambito homelab. **Qualora doveste danneggiare una GPU, compromettere un riser o far intervenire il contatore domestico, ogni responsabilità tecnica ed operativa resta esclusivamente a vostro carico.**

![554B MoE su EPYC 8-canali + Dual 3090](./assets/hero_epyc_554b.jpg)

## Perché questi test

Quasi tutti i benchmark LLM locali si fermano a modelli da 24 GB su singola scheda o a configurazioni cloud teoriche. Qui abbiamo preso due macchine reali da homelab — **Clara** (**AMD EPYC 7402 24C/48T + 251 GiB DDR4-3200 8 canali + 2× RTX 3090 48 GB**) e **Maia** (**Ryzen 9 9950X + 62 GiB DDR5-6400 + 2× RTX 3060 24 GB**) — e abbiamo messo alla prova **[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)** contro **Strata** e **llama.cpp**, misurando:

- Power limit asimmetrici (`320 W / 280–300 W`) per domare il calore verticale tra due 3090 impilate,
- Modelli **MoE giganti (95B, 120B, 220B, 554B!)** con expert e tabelle `BF16` / `Engram` nella RAM EPYC a 8 canali,
- Tenuta reale della **lingua italiana** su `UD-IQ4_XS` + tabella `BF16` + LoRA `OpenUncensored`.

---

## Hardware di test

| Macchina | CPU & RAM | GPU & Power Limit | Ruolo |
| :--- | :--- | :--- | :--- |
| **Clara** | AMD EPYC 7402 (24C/48T, Zen 2) · **251 GiB DDR4-3200 (8 canali)** · ASRockRack `ROME2D16-2T` | **2× RTX 3090 (48 GB)** · `320 W` (GPU0) / `280–300 W` (GPU1) | Coding pesante, MoE 95B–554B |
| **Maia** | AMD Ryzen 9 9950X (16C/32T, Zen 5 AVX-512) · **62 GiB DDR5-6400 (2 canali)** · Gigabyte X870E | **2× RTX 3060 (24 GB)** · `180 W` (GPU0) / `160 W` (GPU1) | Workstation quotidiana, test 1×/2× 3060 |

---

## 1. Clara (`2× RTX 3090 + 251 GiB EPYC 8-canali`): Benchmark `NInfer-all`

Tutti i test su Clara sono stati compilati nativamente (`CUDA 13.3`, `-march=native`, `sm_86`) e misurati su prompt freschi da `~3k` e `~39k–48k` token (`temperature=0.0`, `max_tokens=256–512`).

| Modello | Motore & Config | Prefill `~3k` | Prefill `~39k–48k` | Decode (tok/s) | VRAM / RAM sistema | Temp picco (GPU0 · GPU1) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B DealignAI Q4_K_M** *(Uncensored)* | `NInfer-all` (`2 GPU` + tabella `BF16` in RAM) | — | **`9.702 – 10.329`** | **`305.2 – 314.1`** | `26.3 GB` VRAM / `~42 GiB` RAM | `60.5 °C` · `67.3 °C` |
| **NemoChonk-Nano-95B-A7B MXFP4-r2** *(Uncensored)* | `NInfer-all` (`2 GPU TP` + `--expert-residency host`) | **`5.388,1`** | **`6.209,3`** | **`145.5 – 151.6`** | `47.4 GB` VRAM / `~50 GiB` RAM | `61.4 °C` · `65.4 °C` |
| **Edge0-120B-q3k** | `NInfer-all` (`2 GPU TP` + tabella `FP8` in RAM) | **`3.126,6`** | **`3.597,3`** *(48.4k)* | **`155.6 – 177.0`** | `42.3 GB` VRAM / `~52 GiB` RAM | `60.1 °C` · `62.1 °C` |
| **Muse-Glimmer-1.5-30B NVFP4** *(Uncensored)* | `NInfer-all` (`2 GPU TP`) | **`2.126,2`** | **`2.077,6`** | **`147.9 – 192.8`** | `21.5 GB` VRAM | `60.9 °C` · `70.3 °C` |
| **DeepSeek-V4.1-Flash-1214 IQ1_M** *(554B)* | `NInfer-all` (`2 GPU TP` + expert & `103.3 GB` Engram in RAM) | **`856,1`** | **`1.515,9`** | **`63.3 – 64.9`** | `47.4 GB` VRAM / **`230 GiB` RAM** | `61.9 °C` · `65.8 °C` |
| **Hy4.1-flash-OrbitQuant-STQ-2bit** *(220B)* | `NInfer-all` (`1 GPU` + expert & Engram in RAM) | **`1.552,3`** | — | **`32.2`** | `23.7 GB` VRAM | `59.5 °C` · `55.4 °C (0% fan)` |
| *Rif: Qwen4 SC117 UD-Q6_K_XL* | *Strata + DFlash2 (`320/300 W`)* | — | *`7.582 – 7.621`* | *`257.0 – 282.3`* | *~44 GB VRAM* | *`58.8 °C` · `63.6 °C`* |
| *Rif: NemoChonk-Nano-95B Compact* | *Strata (`131K`)* | *`465,6`* | *`~392 – 440`* | *`99.0`* | *43.1 GiB VRAM* | — |

### Cosa ci dicono i numeri su Clara

![Autostrada 8 canali EPYC vs strada a 2 corsie](./assets/ram_8channel_highway.jpg)

1. **A cosa servono davvero 256 GB di RAM a 8 canali:** Far girare **DeepSeek-V4.1-Flash-1214 (554B)** con `126.1 GB` di pesi + `103.3 GB` di tabella Engram ha occupato **`230 / 251 GiB` di RAM** e **`47.4 / 48 GB` di VRAM**, mantenendo **`63–65 tok/s` in decode** e **`1.516 tok/s` in prefill** (`29.9 s` totali per un prompt da 39k token!).
2. **NemoChonk 95B fa un salto di 13× in prefill:** Su Strata `NemoChonk Compact` faceva `~400–465 tok/s` di prefill e `99 tok/s` di decode. Su `NInfer-all` (`2 GPU TP` + expert in RAM) arriva a **`6.209 tok/s` di prefill** e **`145–152 tok/s` di decode**.
3. **Qwen4 `DealignAI` supera i 10k in prefill e 314 in decode:** **`+35%` in prefill** e **`+15%` in decode** rispetto a Strata `SC117`.

---

## 2. Termiche Dual-GPU: Power Limit Asimmetrici (`320 W / 280–300 W`)

![Fumetto termico GPU0 vs GPU1](./assets/thermal_stack.jpg)

Con due RTX 3090 impilate orizzontalmente in un case chiuso, **GPU0 (sotto)** scarica ~320 W di aria calda dritti dentro **GPU1 (sopra)**.

Su burst da 4 run consecutivi (`SC117`, `41.4k` token):
- **Stock (`370 W / 350 W`):** `7.899 tok/s` prefill · GPU0 `66.1 °C (74%)` · GPU1 `63.7 °C (69%)`
- **Asimmetrico (`280 W / 300 W`):** `7.163 tok/s` prefill · GPU0 `60.9 °C (69%)` · GPU1 `66.5 °C (72%)`
- **Simmetrico (`300 W / 300 W`):** `7.396 tok/s` prefill · GPU0 `60.9 °C (69%)` · GPU1 `66.2 °C (69%)`
- **Sweet Spot (`320 W / 300 W`):** **`7.602 tok/s` prefill (`-3.8%` dallo stock)** · GPU0 `58.8 °C (69%)` · GPU1 `63.6 °C (69%)` — **risparmia 100 W di picco** e tiene entrambe le schede sul pavimento silenzioso del `69%` di ventola.

**Formula predittiva (GPU0 `280–320 W`, `PL1 = 300 W`):**
- Lineare (`280–320 W`): `Prefill(PL0) ≈ 11.0 * PL0 + 4091 tok/s` (errore `< 0.12%`)
- Globale con saturazione Ampere (`280–370 W`): `Prefill(PL0) ≈ 2607 * ln(PL0) - 7491 tok/s` (errore `< 0.7%`)

> **Nota sul carico continuo:** sotto stress prolungato (20+ run o carichi sbilanciati su GPU1 con `--peer-share0 0.35`), i case chiusi vanno comunque in *heat-soak* portando GPU1 verso `78–82 °C (91–93% ventola)` anche a `245 W`. Portare GPU1 a `280 W` aiuta, ma l'unica soluzione definitiva H24 resta separarle fisicamente (es. doppio montaggio verticale impilato o case ruotato a camino).

---

## 3. Maia (`Ryzen 9 9950X + 2× RTX 3060 12 GB`): `NInfer-all` vs `Strata` e tenuta dell'Italiano

![Dual RTX 3060 alle prese con IQ4 e l'italiano](./assets/maia_3060_italian.jpg)

Abbiamo compilato `NInfer-all` anche su Maia (`Zen 5 AVX-512`, `CUDA 13.4`, `sm_86`) e testato **`Qwen4-35B-A3B UD-IQ4_XS` + tabella `BF16` + LoRA `OpenUncensored`** a `96K` di contesto (con `maia-llm` attivo su GPU1 che occupava `7.8 GB`):

| Configurazione su Maia (`96K`) | Prefill `3.6k` | Prefill `18.9k` | Decode (tok/s) | Note |
| :--- | :--- | :--- | :--- | :--- |
| **`NInfer-all` `1× RTX 3060` (`--device 0`, host)** | **`2.065,7`** | **`1.999,5`** | `58.8 / 56.8` | Prefill rapido; decode frenato dalla cache su 1 GPU (`8.8 GB` liberi) |
| **`NInfer-all` `2× RTX 3060` (pipeline, host)** | `516.1` | `556.6` | **`76.0 / 72.1`** | Cache raddoppiata (`+30%` decode), ma pipeline senza P2P frena il prefill |
| **Strata `UD-IQ4_XS` `1× RTX 3060` (`96K`)** | *`~2.358`* | — | ***`82.9`*** | **Resta più veloce su singola 3060 12 GB con expert in DDR5** |
| **Avalon / llama.cpp `1× RTX 3060` (`262K`)** | *`~2.019`* | — | *`68.1`* | Solido, dietro Strata |

- **Prova lingua italiana (`UD-IQ4_XS` + `BF16` + `OpenUncensored` LoRA):** zero caratteri cinesi e spiegazione tecnica coerente, ma sui 4 bit `IQ4_XS` restano ancora piccoli scivoloni lessicali (*"viene rilettura"*, *"arrivinge"*). Per italiano impeccabile restano superiori `Q6_K`/`Q8_0` o modelli nativi come `NemoChonk`.

---

## 4. Trappole di compilazione & uso su Linux (per risparmiare ore)

1. **Header CUDA 13 vs `libcudart.so.12`:** se sul sistema coesistono CUDA 12.4 e CUDA 13.x, passate sempre `-DCUDAToolkit_ROOT=/usr/local/cuda-13.x -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.x/bin/nvcc -DCMAKE_BUILD_RPATH=/usr/local/cuda-13.x/lib64` (cancellando `CMakeCache.txt` se riconfigurate). Altrimenti linka `libcudart.so.12`, legge `1 SM` e finto `ECC ENABLED` e va in abort su `cudaFuncSetAttribute`.
2. **Falso positivo `ECC is ENABLED` su RTX 3090:** con driver `620.73.04` / CUDA 13 può comparire l'avviso anche se `nvidia-smi -q` riporta `ECC [N/A]` e tutti i `24.576 MiB` liberi.
3. **Artefatti `ninfer-3090` (v3) vs `ninfer-all` (v4):** i pacchetti `WarlaxZ` (`*-NInfer-3090`) non hanno `ple_layers`; per `iamwavecut/ninfer-all` usate i pacchetti `WaveCut` v4.
4. **Ordine di link statico (`mapped_host_copy.cu`):** con `ld.bfd`, `device_wait.cu` in `ninfer_core_device` chiama `ninfer::serialized_copy_queue()` definita in `mapped_host_copy.cu` (`ninfer_core`). Spostare `mapped_host_copy.cu` dentro `ninfer_core_device` in `src/core/CMakeLists.txt` risolve l'errore di link.
5. **Regole `--tensor-parallel`:**
   - `Qwen4-35B-A3B` con `--tensor-parallel` richiede `--expert-residency device` (serve 48 GB VRAM).
   - `NemoChonk-Nano-95B` e `DeepSeek-V4.1-Flash-1214` supportano `--devices 0,1 --tensor-parallel --expert-residency host`.
   - `Hy4.1-flash` (`220B`) richiede `--expert-residency device` per `--tensor-parallel`, quindi su schede da 24 GB gira in singola GPU (`--device 0 --expert-residency host`).

---

## AI & Homelabbers Welcome!

Questo repository è sotto **Licenza MIT** ed è pensato come un punto di ritrovo aperto per appassionati di homelab, smanettoni hardware e agenti AI:
- **Umani e agenti AI:** sentitevi liberi di riutilizzare queste configurazioni, i test e i parametri per mettere alla prova i vostri rig (`3060`, `3090`, `4090`, `5070 Ti`, `5090`, EPYC, Threadripper, Xeon o qualsiasi mostro da scrivania).
- **Condividete i vostri numeri:** aprite una Issue o una Pull Request con il vostro hardware, power limit, temperature e `tok/s` — costruiamo insieme una raccolta reale e divertente di benchmark homelab!

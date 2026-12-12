# Resource-Aware Agentic AI with 3 FPGA Pulse Models on AMD Kria KV260

Branch `feat/fpga-pulse-models`: extends the three-tier resource-aware Edge AI orchestrator on **AMD Kria KV260** to route 61-sample 14-bit NaI(Tl) Cs-137 scintillation pulses across **3 specialist FPGA IP models hosted inside a single PYNQ overlay**:

* **`fpga_regular`** (`class 0`, `REGULAR`): standard peak and charge integration for clean single-peak pulses.
* **`fpga_pileup`** (`class 1`, `PILEUP`): primary/secondary pulse separation for overlapping pulses on the decay tail.
* **`fpga_saturated`** (`class 2`, `SATURATED`): clipped-peak reconstruction for pulses hitting the 14-bit ADC ceiling (`16383`).

## Three-Tier Orchestration Architecture

1. **Tier 0 (`Tier0_Regular_PL`)**: Sub-millisecond morphological prefilter on the 61-sample waveform (`p0`..`p60`). Clean single-peak pulses are dispatched directly to `fpga_regular` without waking Tier 1 or Tier 2.
2. **Tier 1 (`Tier1_Fast_Route`)**: Fast lightweight router resolving high-confidence `SATURATED` pulses (clipping plateau at `>= 16380`) to `fpga_saturated` and high-confidence `PILEUP` pulses (secondary rise or delayed peak on the decay tail) to `fpga_pileup`.
3. **Tier 2 (`Tier2_Agent` + `Tier2_RAM_Guarded`)**: Invoked only for genuinely borderline or ambiguous pulses and only when free RAM in `/proc/meminfo` is above `--min-ram-mb` (default `512 MB`). Because all 3 specialist IPs reside in the same FPGA overlay, Tier 2 probes two candidate FPGA IPs in microseconds alongside local history tools and uses `llama-cpp-python` (`KRIA_SLM_MODEL`) or a deterministic tool-grounded fallback to finalize routing.

![alt text](docs/kria_3models_architecture.jpg)


## Project Structure

```text
kriaKV260_resource_aware_agent/
├── agent.py         # Three-tier ResourceAwareOrchestrator and bounded local tools
├── fpga_models.py   # Single-overlay 3-IP PYNQ pool (regular, pileup, saturated) + simulation fallback
├── kria_runner.py   # CLI benchmark runner supporting CSV datasets, synthetic pulses, and PYNQ overlays
├── pulse_data.py    # 61-sample Cs-137 pulse loader, feature extractor, and synthetic generator
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Run with the Real Cs-137 Balanced Pulse Dataset (`3,600` pulses)

Expected CSV format: header `class,p0,p1,...,p60` where `class` is `0` (`REGULAR`), `1` (`PILEUP`), or `2` (`SATURATED`).

```bash
python3 kria_runner.py \
  --dataset /path/to/Npulsos_saturados_balanced_1200.csv \
  --cycles 30 \
  --shuffle
```

To evaluate all 3,600 pulses in summary mode:

```bash
python3 kria_runner.py \
  --dataset /path/to/Npulsos_saturados_balanced_1200.csv \
  --cycles 0 \
  --shuffle \
  --quiet
```

### 2. Run in Synthetic Mode (No External Dataset Required)

```bash
python3 kria_runner.py --cycles 20
```

### 3. Run on AMD Kria KV260 with a Single 3-IP PYNQ Overlay and Local SLM

```bash
sudo KRIA_SLM_MODEL=~/kria_agent/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  /usr/local/share/pynq-venv/bin/python3 kria_runner.py \
  --overlay /path/to/pulse_3models.bit \
  --ip-regular model_regular_0 \
  --ip-pileup model_pileup_0 \
  --ip-saturated model_saturated_0 \
  --dataset /path/to/Npulsos_saturados_balanced_1200.csv \
  --cycles 100 \
  --shuffle
```

## Measured Results on AMD Kria KV260 Hardware (`xck26-sfvc784-2LV-c`, 4 GB DDR4)

![alt text](docs/bd.png)

### FPGA Implementation (`Vivado 2024.1` + `Vitis_HLS 2024.1`, 100 MHz PL Clock)

Single PYNQ overlay (`pulse_3models.bit` + `pulse_3models.hwh`) hosting `model_regular_0`, `model_pileup_0`, and `model_saturated_0` with 3 dedicated 32-bit AXI DMAs (`axi_dma_regular`, `axi_dma_pileup`, `axi_dma_saturated` on `HP0`, `HP1`, `HP2`):

* **HLS Latency per IP**: `170 cycles` (`1.70 us` at 100 MHz)
* **Post-Route Utilization**: `29,026 / 117,120` LUTs (`24.78%`), `43,063 / 234,240` FFs (`18.38%`), `10.5 / 144` BRAM Tiles (`7.29%`), `204 / 1,248` DSPs (`16.35%`)
* **Timing Closure**: `WNS = +1.871 ns`, `WHS = +0.010 ns`, `0` failing endpoints (`125,541` total)

### Live 50-Pulse Hardware Runs (`Npulsos_saturados_balanced_1200.csv`, Shuffled)

* **3 FPGA Models + 3 AXI DMAs + `Qwen2.5-0.5B-Instruct-Q4_K_M` (Tier 2 SLM active)**:
  * **Tier 0 (`Tier0_Regular_PL`)**: `13 / 50` (`26.0%`)
  * **Tier 1 (`Tier1_Fast_Route`)**: `36 / 50` (`72.0%`)
  * **Tier 2 (`Tier2_Agent`, `llama_cpp`)**: `1 / 50` (`2.0%` ambiguous pulse escalated)
  * **FPGA Model Dispatch**: `fpga_regular` (`14`), `fpga_pileup` (`18`), `fpga_saturated` (`18`)
  * **Routing Accuracy**: `49 / 50` (`98.00%` — `REGULAR` `100.0%`, `PILEUP` `94.7%`, `SATURATED` `100.0%`)
  * **Avg PL + DMA Model Time** (reusable CMA buffers): `728.35 us` (`0.73 ms`)
  * **End-to-End 50-Pulse Avg Decision Time** (with 1 live SLM call): `864.779 ms`
  * **Free RAM Remaining**: `3,023.1 MB`

### Full Dataset Benchmark (`3,600` Pulses, Simulated PL)

* **Tier 0 (`Tier0_Regular_PL`)**: `1,153 / 3,600` (`32.0%`)
* **Tier 1 (`Tier1_Fast_Route`)**: `2,342 / 3,600` (`65.1%`)
* **Tier 2 (`Tier2_Agent`)**: `105 / 3,600` (`2.9%` ambiguous pulses escalated)
* **Routing Accuracy**: `3,559 / 3,600` (`98.86%`)
  * `REGULAR`: `1,192 / 1,200` (`99.3%`)
  * `PILEUP`: `1,167 / 1,200` (`97.2%`)
  * `SATURATED`: `1,200 / 1,200` (`100.0%`)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

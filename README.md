# Resource-Aware Agentic AI on AMD Kria KV260

Reference implementation of a **three-tier, resource-aware Edge AI orchestrator and bounded local small language model (SLM) agent** running on the **AMD Kria KV260 Vision AI Starter Kit** (Zynq UltraScale+ XCK26 MPSoC: Quad-core ARM Cortex-A53 64-bit PS + Programmable Logic FPGA PL + 4 GB DDR4).

This companion repository pairs with [unoq_resource_aware_agent](https://github.com/kaleidoForge) to compare hybrid MCU+MPU boards against FPGA-capable MPSoCs using the same resource-aware orchestration pattern.

## Why Resource-Aware Orchestration on Kria KV260?

Even on a 64-bit quad-core ARM Cortex-A53 with 4 GB of RAM, running an autoregressive language model on every sensor or signal tick introduces tens of seconds of latency per sample. True agency at the edge is about **coordination**, not running a chatbot on every reading.

This project splits decision-making into three tiers:

1. **Tier 0 (Fast Prefilter on PS, Ready for FPGA PL Offload):** Filters nominal baseline windows in sub-millisecond time before invoking heavier models. `KriaBridge` currently simulates the fast prefilter on the ARM PS and exposes an `--overlay` hook to offload this stage onto `hls4ml` / KalEdge IP blocks on the Kria PL via `pynq.Overlay`.
2. **Tier 1 (Lightweight Edge Classifier):** Evaluates telemetry features in sub-millisecond time on the ARM PS and immediately resolves high-confidence faults without waking the SLM.
3. **Tier 2 (Bounded Local Agent + Memory Guardrail):** Invoked only for ambiguous, borderline windows and only when free memory in `/proc/meminfo` stays above `min_ram_for_agent_mb` (default `512 MB`). Uses bounded local tools (`get_recent_history` and `run_crest_factor_check`) backed by `llama-cpp-python` (`Qwen2.5-0.5B-Instruct-Q4_K_M`) or a deterministic tool-grounded fallback when no GGUF file is configured.

## Project Structure

```text
kriaKV260_resource_aware_agent/
├── .gitignore
├── README.md
├── agent.py
├── kria_runner.py
└── requirements.txt
```

## Quick Start on AMD Kria KV260 (Ubuntu 22.04 `aarch64`)

### 1. Create a Python Virtual Environment and Install `llama-cpp-python`

Use the prebuilt `aarch64` wheel for Python 3.10 to avoid compiling from source on the board:

```bash
mkdir -p ~/kria_agent/models
python3 -m venv ~/kria_agent/venv
~/kria_agent/venv/bin/pip install --upgrade pip psutil
~/kria_agent/venv/bin/pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.2.72/llama_cpp_python-0.2.72-cp310-cp310-linux_aarch64.whl
```

### 2. Download a Compact Quantized GGUF Model

```bash
curl -fL https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf -o ~/kria_agent/models/qwen2.5-0.5b-instruct-q4_k_m.gguf
```

### 3. Run the 20-Cycle Resource-Aware Benchmark

Copy `agent.py` and `kria_runner.py` to `~/kria_agent/` and run:

```bash
KRIA_SLM_MODEL=~/kria_agent/models/qwen2.5-0.5b-instruct-q4_k_m.gguf ~/kria_agent/venv/bin/python3 ~/kria_agent/kria_runner.py --cycles 20
```

To run without a GGUF model (testing Tier 0, Tier 1, and deterministic local tool fallback):

```bash
python3 kria_runner.py --cycles 20
```

*(Optional FPGA Overlay Mode)*: To load a bitstream onto the Kria PL (e.g., `/home/ubuntu/Kria-PYNQ/kv260/base.bit`), run inside the `Kria-PYNQ` environment with `sudo`:

```bash
sudo /usr/local/share/pynq-venv/bin/python3 kria_runner.py --overlay /home/ubuntu/Kria-PYNQ/kv260/base.bit --cycles 20
```

## Measured Results on Kria KV260 (ARM PS Baseline, 4 GB DDR4)

Observed in a live 20-cycle ARM Cortex-A53 PS baseline run on Ubuntu 22.04.4 LTS (`aarch64`, `Qwen2.5-0.5B-Instruct-Q4_K_M`, software signal stream without PL DMA offload yet):

* **Tier 0 (`Tier0_PL_Skip`, 13/20 cycles = 65.0%):** `0.184 to 0.488 ms` | `~3,050 to 2,998 MB` free RAM
* **Tier 1 (`Tier1_Fast`, 3/20 cycles = 15.0%):** `0.186 to 0.189 ms` | `~2,998 MB` free RAM
* **Tier 2 (`llama_cpp`, 4/20 cycles = 20.0%):** `23,193 ms` (~23.2 s) on initial cycle, `16,680 to 16,865 ms` (~16.7 s) on subsequent cycles | `~3,000 MB` free RAM remaining
* **End-to-end 20-cycle average decision time:** `3,672.8 ms` (with 80% of cycles resolved in under `0.5 ms`)

With **3.0 GB of free RAM remaining** after loading a 0.5B Q4 model, the Kria KV260 offers substantial headroom compared to 2 GB boards while still showing why fast Tier 0/Tier 1 filtering (and FPGA PL offload) is essential to keep real-time paths responsive.

## Learn More

* **KaleidoForge Substack:** Edge AI, quantization, and ML to hardware workflows: https://substack.com/@kaleidoforge
* **KalEdge & Workshops:** https://www.kaleidoforge.com

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

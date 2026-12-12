# HLS4ML + Vivado Tcl Pipeline for AMD Kria KV260 (3 Specialist Pulse Models)

This directory contains the end-to-end hardware synthesis flow to train, convert (`hls4ml`), and package the 3 Cs-137 pulse specialist models (`regular`, `pileup`, `saturated`) into a **single PYNQ FPGA overlay** (`pulse_3models.bit` + `pulse_3models.hwh`) for the **AMD Kria KV260 (`xck26-sfvc784-2LV-c`)**.

## Tensor Contract (Shared Across Training, HLS, and PYNQ)

* **Input**: `61` float32 samples (`p0`..`p60`), normalized to `[0.0, 1.0]` by dividing by `16383.0` (14-bit ADC ceiling).
* **Output**: `2` float32 values `[energy_norm, confidence]` in `[0.0, 1.0]`.
  * `fpga_regular`: `energy_est = energy_norm * 16383.0`
  * `fpga_pileup`: `energy_est = energy_norm * 24574.5`
  * `fpga_saturated`: `energy_est = energy_norm * 45872.4`

## Step-by-Step Workflow (Standalone or via KalEdge)

### 1. Train the 3 Compact MLPs (`61 -> 32 -> 16 -> 2`)

```bash
python3 hls/train_models.py \
  --dataset /media/ro/Data/datasets/background_cs137/Npulsos_saturados_balanced_1200.csv \
  --epochs 40
```

Outputs `hls/trained_models/model_{regular,pileup,saturated}.{h5,keras}` and `hls/trained_models/test_vectors.npz` (ready to import directly into **KalEdge** for interactive quantization/DSE, or into step 2 below).

### 2. Synthesize the 3 IPs with `hls4ml`

To write the HLS projects and validate C-simulation first:

```bash
python3 hls/synthesize_hls4ml.py --csim
```

To run Vitis HLS synthesis (`csynth`) and export the 3 Vivado IP blocks (`model_regular`, `model_pileup`, `model_saturated`):

```bash
python3 hls/synthesize_hls4ml.py --csim --build --backend Vitis --precision "ap_fixed<16,6>" --reuse-factor 8
```

### 3. Assemble the Single 3-IP Overlay in Vivado (`xck26-sfvc784-2LV-c`)

```bash
vivado -mode batch -source hls/build_kria_3models_bd.tcl
```

Generates `hls/output/pulse_3models.bit` and `hls/output/pulse_3models.hwh` with:
* `model_regular_0` <-> `axi_dma_regular` (`S_AXI_HP0_FPD`)
* `model_pileup_0` <-> `axi_dma_pileup` (`S_AXI_HP1_FPD`)
* `model_saturated_0` <-> `axi_dma_saturated` (`S_AXI_HP2_FPD`)

### 4. Deploy on AMD Kria KV260 with PYNQ

Copy `pulse_3models.bit` and `pulse_3models.hwh` to the Kria KV260 and run:

```bash
sudo /usr/local/share/pynq-venv/bin/python3 kria_runner.py \
  --overlay /path/to/pulse_3models.bit \
  --dataset /path/to/Npulsos_saturados_balanced_1200.csv \
  --cycles 100 \
  --shuffle
```

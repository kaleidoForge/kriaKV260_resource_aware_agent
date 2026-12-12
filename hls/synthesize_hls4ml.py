"""Convert and synthesize 3 specialist pulse models into 32-bit AXI4-Stream DMA Vivado IPs via hls4ml."""

import argparse
import os
import subprocess
from typing import Dict

import numpy as np


KRIA_KV260_PART = "xck26-sfvc784-2LV-c"


AXI_WRAPPER_TEMPLATE = """#include "ap_axi_sdata.h"
#include "hls_stream.h"
#include "{project_name}.h"

typedef ap_axiu<32, 0, 0, 0> axis_pkt_t;

void {top_name}(
    hls::stream<axis_pkt_t> &in_stream,
    hls::stream<axis_pkt_t> &out_stream
) {{
    #pragma HLS INTERFACE axis port=in_stream
    #pragma HLS INTERFACE axis port=out_stream
    #pragma HLS INTERFACE ap_ctrl_none port=return

    hls::stream<input_t> in_local("in_local");
    hls::stream<result_t> out_local("out_local");
    #pragma HLS STREAM variable=in_local depth=2
    #pragma HLS STREAM variable=out_local depth=2

    input_t in_buf;
    for (int i = 0; i < N_INPUT_1_1; i++) {{
        #pragma HLS PIPELINE II=1
        axis_pkt_t pkt = in_stream.read();
        union {{
            unsigned int u;
            float f;
        }} conv;
        conv.u = pkt.data.to_uint();
        in_buf[i] = (model_default_t)conv.f;
    }}
    in_local.write(in_buf);

    {project_name}(in_local, out_local);

    result_t out_buf = out_local.read();
    for (int i = 0; i < N_LAYER_6; i++) {{
        #pragma HLS PIPELINE II=1
        axis_pkt_t pkt;
        union {{
            unsigned int u;
            float f;
        }} conv;
        conv.f = (float)out_buf[i];
        pkt.data = conv.u;
        pkt.keep = 0xF;
        pkt.strb = 0xF;
        pkt.last = (i == N_LAYER_6 - 1) ? 1 : 0;
        out_stream.write(pkt);
    }}
}}
"""


BUILD_AXI_TCL_TEMPLATE = """open_project -reset {project_name}_prj
set_top {top_name}
add_files firmware/{project_name}.cpp -cflags "-std=c++0x"
add_files firmware/{top_name}.cpp -cflags "-std=c++0x"
open_solution -reset "solution1" -flow_target vivado
set_part {{{part}}}
create_clock -period {clock_period} -name default
config_compile -name_max_length 80
csynth_design
export_design -format ip_catalog -vendor kaleidoforge -library hls -version 1.0
exit
"""


def _write_axi_dma_wrapper(output_dir: str, project_name: str, part: str, clock_period: float) -> str:
    """Add a 32-bit float AXI4-Stream wrapper (with TLAST) around the hls4ml core for PYNQ AXI DMA."""
    top_name = f"{project_name}_axi"
    core_cpp = os.path.join(output_dir, "firmware", f"{project_name}.cpp")
    with open(core_cpp, "r", encoding="utf-8") as fh:
        core_src = fh.read()

    # Remove top-level axis pragma from inner core function when called via internal streams
    patched_lines = []
    for line in core_src.splitlines():
        if "#pragma HLS INTERFACE axis" in line:
            patched_lines.append(f"    // (wrapped by {top_name}) {line.strip()}")
        else:
            patched_lines.append(line)
    with open(core_cpp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(patched_lines) + "\n")

    wrapper_cpp = os.path.join(output_dir, "firmware", f"{top_name}.cpp")
    with open(wrapper_cpp, "w", encoding="utf-8") as fh:
        fh.write(AXI_WRAPPER_TEMPLATE.format(project_name=project_name, top_name=top_name))

    tcl_path = os.path.join(output_dir, "build_axi_ip.tcl")
    with open(tcl_path, "w", encoding="utf-8") as fh:
        fh.write(
            BUILD_AXI_TCL_TEMPLATE.format(
                project_name=project_name,
                top_name=top_name,
                part=part,
                clock_period=clock_period,
            )
        )
    return tcl_path


def synthesize_one_model(
    model_key: str,
    model_path: str,
    project_root: str,
    backend: str,
    part: str,
    clock_period: float,
    precision: str,
    io_type: str,
    run_csim: bool,
    run_build: bool,
    vitis_hls_bin: str,
    test_vectors_path: str,
) -> str:
    import hls4ml  # type: ignore
    import tensorflow as tf  # type: ignore

    print(f"\n=== Converting model_{model_key} ({model_path}) with hls4ml ===")
    keras_model = tf.keras.models.load_model(model_path, compile=False)

    config = hls4ml.utils.config_from_keras_model(
        keras_model,
        granularity="name",
        default_precision=precision,
        default_reuse_factor=16,
    )
    config["Model"]["Strategy"] = "Resource"

    # Exact valid ReuseFactors for 61 -> 32 -> 16 -> 2 so all 3 models fit easily on Kria KV260
    for layer_name in config.get("LayerName", {}):
        if layer_name.endswith("_fc1"):
            config["LayerName"][layer_name]["ReuseFactor"] = 61
        elif layer_name.endswith("_fc2"):
            config["LayerName"][layer_name]["ReuseFactor"] = 16
        elif layer_name.endswith("_out"):
            config["LayerName"][layer_name]["ReuseFactor"] = 8
            config["LayerName"][layer_name]["Precision"]["result"] = "ap_fixed<16,6>"

    project_name = f"model_{model_key}"
    output_dir = os.path.join(project_root, project_name)

    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model,
        hls_config=config,
        output_dir=output_dir,
        project_name=project_name,
        part=part,
        clock_period=clock_period,
        io_type=io_type,
        backend=backend,
    )
    hls_model.write()
    print(f"[{project_name}] HLS C++ project written to: {output_dir}")

    if run_csim:
        hls_model.compile()
        if os.path.exists(test_vectors_path):
            data = np.load(test_vectors_path)
            x_val = np.ascontiguousarray(data[f"x_val_{model_key}"], dtype=np.float32)
            ref_pred = data[f"pred_val_{model_key}"]
            hls_pred = hls_model.predict(x_val)
            mae = float(np.mean(np.abs(hls_pred - ref_pred)))
            print(f"[{project_name}] C-sim vs Keras MAE over {len(x_val)} pulses: {mae:.5f}")

    tcl_path = _write_axi_dma_wrapper(output_dir, project_name, part, clock_period)
    print(f"[{project_name}] Added 32-bit AXI4-Stream DMA wrapper + {os.path.basename(tcl_path)}")

    if run_build:
        print(f"[{project_name}] Running Vitis HLS synthesis + IP export ({vitis_hls_bin})...")
        subprocess.run(
            [vitis_hls_bin, "-f", os.path.basename(tcl_path)],
            cwd=output_dir,
            check=True,
        )
        ip_dir = os.path.join(output_dir, f"{project_name}_prj", "solution1", "impl", "ip")
        print(f"[{project_name}] Exported Vivado IP directory: {ip_dir}")
        return ip_dir

    return output_dir


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description="Synthesize 3 pulse models (regular, pileup, saturated) with hls4ml for AMD Kria KV260"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=os.path.join(base_dir, "trained_models"),
        help="Directory containing model_regular.{h5,keras}, model_pileup.*, model_saturated.*",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(base_dir, "hls_projects"),
        help="Output root directory for the 3 hls4ml projects",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="Vitis",
        choices=("Vitis", "Vivado"),
        help="hls4ml backend (Vitis recommended for Vitis HLS 2022.2+)",
    )
    parser.add_argument(
        "--part",
        type=str,
        default=KRIA_KV260_PART,
        help="Target FPGA part (default: AMD Kria KV260 xck26-sfvc784-2LV-c)",
    )
    parser.add_argument(
        "--clock-period",
        type=float,
        default=10.0,
        help="Target PL clock period in ns (10 ns = 100 MHz)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="ap_fixed<16,6>",
        help="Default fixed-point precision",
    )
    parser.add_argument(
        "--io-type",
        type=str,
        default="io_stream",
        choices=("io_stream", "io_parallel"),
        help="Internal hls4ml stream type",
    )
    parser.add_argument(
        "--vitis-hls",
        type=str,
        default="/tools/Xilinx/Vitis_HLS/2024.1/bin/vitis_hls",
        help="Path to vitis_hls executable",
    )
    parser.add_argument("--csim", action="store_true", help="Compile and run C-simulation against test_vectors.npz")
    parser.add_argument("--build", action="store_true", help="Run Vitis HLS synthesis and export Vivado IP blocks")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    test_vectors_path = os.path.join(args.models_dir, "test_vectors.npz")

    exported_paths: Dict[str, str] = {}
    for model_key in ("regular", "pileup", "saturated"):
        h5_path = os.path.join(args.models_dir, f"model_{model_key}.h5")
        keras_path = os.path.join(args.models_dir, f"model_{model_key}.keras")
        model_path = h5_path if os.path.exists(h5_path) else keras_path
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Missing trained model for '{model_key}'. Run hls/train_models.py first."
            )
        exported_paths[model_key] = synthesize_one_model(
            model_key=model_key,
            model_path=model_path,
            project_root=args.output_dir,
            backend=args.backend,
            part=args.part,
            clock_period=args.clock_period,
            precision=args.precision,
            io_type=args.io_type,
            run_csim=args.csim,
            run_build=args.build,
            vitis_hls_bin=args.vitis_hls,
            test_vectors_path=test_vectors_path,
        )

    print("\n=== hls4ml Synthesis & IP Export Summary ===")
    for k, path in exported_paths.items():
        print(f"  model_{k:10s} -> {path}")
    if args.build:
        print("\nNext step: run Vivado Tcl to assemble the single 3-IP KV260 overlay:")
        print("  /tools/Xilinx/Vivado/2024.1/bin/vivado -mode batch -source hls/build_kria_3models_bd.tcl")


if __name__ == "__main__":
    main()

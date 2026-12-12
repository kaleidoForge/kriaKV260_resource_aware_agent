"""Convert and synthesize the 3 specialist pulse models into Vivado IPs via hls4ml for Kria KV260."""

import argparse
import os
from typing import Dict

import numpy as np


KRIA_KV260_PART = "xck26-sfvc784-2LV-c"


def synthesize_one_model(
    model_key: str,
    model_path: str,
    project_root: str,
    backend: str,
    part: str,
    clock_period: float,
    precision: str,
    reuse_factor: int,
    io_type: str,
    run_csim: bool,
    run_build: bool,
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
        default_reuse_factor=reuse_factor,
    )
    config["Model"]["Strategy"] = "Resource"

    # Keep sigmoid outputs high-precision for clean confidence/energy readback
    for layer_name in config.get("LayerName", {}):
        if layer_name.endswith("_out"):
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

    if run_build:
        print(f"[{project_name}] Running Vitis/Vivado HLS synthesis + IP export...")
        hls_model.build(csim=False, synth=True, cosim=False, export=True)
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
        choices=("Vitis", "Vivado", "VivadoAccelerator"),
        help="hls4ml backend (Vitis recommended for Vitis HLS 2022.2+)",
    )
    parser.add_argument(
        "--part",
        type=str,
        default=KRIA_KV260_PART,
        help="Target FPGA part (default: AMD Kria KV260 xck26-sfvc784-2LV-c)",
    )
    parser.add_argument("--clock-period", type=float, default=10.0, help="Target PL clock period in ns (10 ns = 100 MHz)")
    parser.add_argument("--precision", type=str, default="ap_fixed<16,6>", help="Default fixed-point precision")
    parser.add_argument("--reuse-factor", type=int, default=8, help="hls4ml reuse factor to balance LUT/DSP vs latency")
    parser.add_argument(
        "--io-type",
        type=str,
        default="io_stream",
        choices=("io_stream", "io_parallel"),
        help="Interface type (io_stream recommended for AXI4-Stream + PYNQ DMA)",
    )
    parser.add_argument("--csim", action="store_true", help="Compile and run C-simulation against test_vectors.npz")
    parser.add_argument("--build", action="store_true", help="Run HLS synthesis and export Vivado IP blocks")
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
            reuse_factor=args.reuse_factor,
            io_type=args.io_type,
            run_csim=args.csim,
            run_build=args.build,
            test_vectors_path=test_vectors_path,
        )

    print("\n=== hls4ml Conversion Summary ===")
    for k, path in exported_paths.items():
        print(f"  model_{k:10s} -> {path}")
    if args.build:
        print("\nNext step: run Vivado Tcl to assemble the single 3-IP KV260 overlay:")
        print("  vivado -mode batch -source hls/build_kria_3models_bd.tcl")


if __name__ == "__main__":
    main()

"""Train 3 compact hls4ml-ready specialist models for Cs-137 pulses (regular, pileup, saturated)."""

import argparse
import os
import sys
from typing import Dict, Tuple

import numpy as np

# Allow importing pulse_data from repository root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from pulse_data import ADC_MAX, PULSE_LEN, extract_pulse_features, load_pulse_csv


ENERGY_SCALES: Dict[str, float] = {
    "regular": ADC_MAX,
    "pileup": ADC_MAX * 1.5,
    "saturated": ADC_MAX * 2.8,
}


def build_targets(
    samples,
    model_key: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build normalized 61-sample inputs X and 2-element targets Y=[energy_norm, class_conf]."""
    target_cls = {"regular": 0, "pileup": 1, "saturated": 2}[model_key]
    scale = ENERGY_SCALES[model_key]

    xs = np.zeros((len(samples), PULSE_LEN), dtype=np.float32)
    ys = np.zeros((len(samples), 2), dtype=np.float32)

    for idx, sample in enumerate(samples):
        wf = np.asarray(sample.waveform[:PULSE_LEN], dtype=np.float32)
        xs[idx, : len(wf)] = np.clip(wf / ADC_MAX, 0.0, 1.0)

        feats = extract_pulse_features(sample.waveform)
        if model_key == "regular":
            energy = feats.amplitude
        elif model_key == "pileup":
            net = [max(0.0, v - feats.baseline) for v in sample.waveform]
            p1 = max(net[:34]) if len(net) >= 34 else feats.amplitude
            p2 = max(feats.rerise_delta, max(0.0, feats.peak - p1))
            energy = p1 + p2
        else:
            energy = min(scale, feats.amplitude * (1.0 + 0.035 * feats.saturated_samples))

        is_target = 1.0 if sample.true_class == target_cls else 0.0
        ys[idx, 0] = np.clip(energy / scale, 0.0, 1.0)
        ys[idx, 1] = is_target

    return xs, ys


def build_compact_mlp(model_name: str):
    """Build a compact MLP (61 -> 32 -> 16 -> 2) tailored for low-LUT hls4ml synthesis."""
    import tensorflow as tf  # type: ignore

    inputs = tf.keras.Input(shape=(PULSE_LEN,), name=f"{model_name}_input")
    x = tf.keras.layers.Dense(32, activation="relu", name=f"{model_name}_fc1")(inputs)
    x = tf.keras.layers.Dense(16, activation="relu", name=f"{model_name}_fc2")(x)
    outputs = tf.keras.layers.Dense(2, activation="sigmoid", name=f"{model_name}_out")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"model_{model_name}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 3 compact Keras specialist models (regular, pileup, saturated) for hls4ml"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to Npulsos_saturados_balanced_1200.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_models"),
        help="Directory to store trained .keras/.h5 models and test vectors",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Training epochs per specialist model")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset shuffling")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    samples = load_pulse_csv(args.dataset, limit=None, shuffle=True, seed=args.seed)
    if not samples:
        raise RuntimeError(f"No pulse rows loaded from {args.dataset}")

    split_idx = int(len(samples) * (1.0 - args.val_split))
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]

    print(f"Loaded {len(samples)} pulses (train={len(train_samples)}, val={len(val_samples)})")

    test_payload: Dict[str, np.ndarray] = {}
    for model_key in ("regular", "pileup", "saturated"):
        print(f"\n=== Training specialist model: model_{model_key} ===")
        x_train, y_train = build_targets(train_samples, model_key)
        x_val, y_val = build_targets(val_samples, model_key)

        model = build_compact_mlp(model_key)
        model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            verbose=1,
        )

        val_pred = model.predict(x_val, verbose=0)
        cls_acc = float(np.mean((val_pred[:, 1] >= 0.5) == (y_val[:, 1] >= 0.5))) * 100.0
        energy_mae = float(np.mean(np.abs(val_pred[:, 0] - y_val[:, 0])))
        print(
            f"[model_{model_key}] Val class accuracy: {cls_acc:.2f}% | "
            f"Normalized energy MAE: {energy_mae:.4f}"
        )

        keras_path = os.path.join(args.output_dir, f"model_{model_key}.keras")
        h5_path = os.path.join(args.output_dir, f"model_{model_key}.h5")
        model.save(keras_path)
        model.save(h5_path)
        print(f"Saved: {keras_path} and {h5_path}")

        test_payload[f"x_val_{model_key}"] = x_val[:64]
        test_payload[f"y_val_{model_key}"] = y_val[:64]
        test_payload[f"pred_val_{model_key}"] = val_pred[:64]

    npz_path = os.path.join(args.output_dir, "test_vectors.npz")
    np.savez(npz_path, **test_payload)
    print(f"\nSaved validation test vectors for hls4ml/KalEdge verification: {npz_path}")


if __name__ == "__main__":
    main()


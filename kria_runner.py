"""Kria KV260 runner for 3-Model FPGA Pulse Orchestration (regular, pileup, saturated)."""

import argparse
from collections import Counter
import time
from typing import Dict, List

from agent import DecisionResult, ResourceAwareOrchestrator, STATE_NAMES
from fpga_models import DEFAULT_IP_MAP, KriaFpgaModelPool
from pulse_data import PulseSample, generate_synthetic_pulse, load_pulse_csv


def print_summary(results: List[DecisionResult]) -> None:
    if not results:
        return
    tier_counts = Counter(r.tier for r in results)
    model_counts = Counter(r.fpga_model for r in results)
    avg_latency = sum(r.latency_ms for r in results) / len(results)
    avg_pl_us = sum(r.pl_latency_us for r in results) / len(results)
    total = len(results)

    print("\n=== Kria KV260 3-Model FPGA Pulse Orchestration Summary ===")
    print(f"Total pulses:       {total}")
    print("\nTier Distribution:")
    for tier in ("Tier0_Regular_PL", "Tier1_Fast_Route", "Tier2_Agent", "Tier2_RAM_Guarded"):
        n = tier_counts.get(tier, 0)
        pct = 100.0 * n / total
        print(f"  {tier:18s} {n:4d} ({pct:5.1f}%)")

    print("\nFPGA Specialist Model Dispatch:")
    for model_name in ("fpga_regular", "fpga_pileup", "fpga_saturated"):
        n = model_counts.get(model_name, 0)
        pct = 100.0 * n / total
        print(f"  {model_name:18s} {n:4d} ({pct:5.1f}%)")

    labeled = [r for r in results if r.true_class is not None]
    if labeled:
        correct = sum(1 for r in labeled if r.state == r.true_class)
        acc = 100.0 * correct / len(labeled)
        print(f"\nRouting Accuracy:   {correct}/{len(labeled)} ({acc:.2f}%)")
        for cls_id, cls_name in STATE_NAMES.items():
            subset = [r for r in labeled if r.true_class == cls_id]
            if subset:
                cls_ok = sum(1 for r in subset if r.state == cls_id)
                print(f"  {cls_name:10s}: {cls_ok:4d}/{len(subset):4d} ({100.0 * cls_ok / len(subset):5.1f}%)")

    print(f"\nAvg decision time:  {avg_latency:.3f} ms")
    print(f"Avg PL model time:  {avg_pl_us:.2f} us")
    print(f"Latest free RAM:    {results[-1].free_ram_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resource-Aware Edge Agent with 3 FPGA Pulse Models on AMD Kria KV260"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to pulse CSV dataset (e.g., Npulsos_saturados_balanced_1200.csv)",
    )
    parser.add_argument(
        "--cycles",
        type=int,
        default=30,
        help="Number of pulses to process (0 = all rows when --dataset is set)",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle dataset rows before processing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --shuffle is enabled",
    )
    parser.add_argument(
        "--overlay",
        type=str,
        default=None,
        help="Path to single PYNQ .bit FPGA overlay hosting the 3 pulse IP models",
    )
    parser.add_argument(
        "--ip-regular",
        type=str,
        default=DEFAULT_IP_MAP["regular"],
        help="IP block name for regular pulses inside the FPGA overlay",
    )
    parser.add_argument(
        "--ip-pileup",
        type=str,
        default=DEFAULT_IP_MAP["pileup"],
        help="IP block name for pileup pulses inside the FPGA overlay",
    )
    parser.add_argument(
        "--ip-saturated",
        type=str,
        default=DEFAULT_IP_MAP["saturated"],
        help="IP block name for saturated pulses inside the FPGA overlay",
    )
    parser.add_argument(
        "--slm-model",
        type=str,
        default=None,
        help="Path to GGUF model for Tier 2 SLM agent (overrides KRIA_SLM_MODEL)",
    )
    parser.add_argument(
        "--min-ram-mb",
        type=float,
        default=512.0,
        help="Minimum free RAM in MB required to invoke Tier 2 SLM agent",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.0,
        help="Optional delay between pulses in seconds",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-pulse logs and print only the final summary",
    )
    args = parser.parse_args()

    ip_map: Dict[str, str] = {
        "regular": args.ip_regular,
        "pileup": args.ip_pileup,
        "saturated": args.ip_saturated,
    }
    fpga_pool = KriaFpgaModelPool(overlay_path=args.overlay, ip_map=ip_map)
    if fpga_pool.overlay is not None:
        print(
            f"Loaded FPGA Overlay: {args.overlay} "
            f"(IPs={list(fpga_pool.ip_handles.keys())}, DMAs={list(fpga_pool.dma_handles.keys())})"
        )

    orchestrator = ResourceAwareOrchestrator(
        fpga_pool=fpga_pool,
        min_ram_for_agent_mb=args.min_ram_mb,
        slm_model_path=args.slm_model,
    )

    samples: List[PulseSample]
    if args.dataset:
        limit = args.cycles if args.cycles > 0 else None
        samples = load_pulse_csv(
            args.dataset, limit=limit, shuffle=args.shuffle, seed=args.seed
        )
    else:
        total = args.cycles if args.cycles > 0 else 30
        samples = [generate_synthetic_pulse(i + 1) for i in range(total)]

    results: List[DecisionResult] = []
    for sample in samples:
        res = orchestrator.process_pulse(sample)
        results.append(res)
        if not args.quiet:
            truth_tag = ""
            if res.true_class is not None:
                mark = "OK" if res.state == res.true_class else f"ERR(true={STATE_NAMES[res.true_class]})"
                truth_tag = f" | {mark}"
            print(
                f"[seq={res.seq:04d}] {res.tier:17s} | {res.fpga_model:14s} "
                f"| pred={STATE_NAMES[res.state]:9s}{truth_tag} "
                f"| E={res.energy_est:7.0f} | conf={res.confidence:.2f} "
                f"| {res.latency_ms:7.3f} ms | ram={res.free_ram_mb:.1f} MB "
                f"| {res.mode}: {res.reason}"
            )
        if args.interval > 0:
            time.sleep(args.interval)

    print_summary(results)


if __name__ == "__main__":
    main()

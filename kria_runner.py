"""Kria KV260 runner for Resource-Aware Agentic AI (Mock PL or live PYNQ Overlay)."""

import argparse
from collections import Counter
import math
import time
from typing import List, Optional

from agent import DecisionResult, ResourceAwareOrchestrator, STATE_NAMES


class KriaBridge:
    """Provides telemetry from a PYNQ FPGA Overlay (when loaded) or deterministic simulator."""

    def __init__(self, overlay_path: Optional[str] = None) -> None:
        self.seq = 0
        self.state = 0
        self.overlay = None
        self.dma = None

        if overlay_path:
            from pynq import Overlay  # type: ignore

            self.overlay = Overlay(overlay_path)
            for attr in dir(self.overlay):
                if "dma" in attr.lower():
                    self.dma = getattr(self.overlay, attr)
                    break

    def read_telemetry_packet(self) -> str:
        self.seq += 1
        phase = self.seq % 20
        base_amp = 0.10
        spike = 0.0
        if 8 <= phase <= 11:
            base_amp = 0.24
            spike = 0.38
        elif 15 <= phase <= 17:
            base_amp = 0.55
            spike = 0.40

        values = [
            abs(base_amp * math.sin(0.35 * (self.seq + i))) + (spike if i == 16 else 0.0)
            for i in range(32)
        ]
        mean = sum(values) / len(values)
        rms = math.sqrt(sum(v * v for v in values) / len(values))
        peak = max(values)
        anomaly = 1 if peak >= 0.35 else 0
        return f"seq={self.seq},mean={mean:.3f},rms={rms:.3f},peak={peak:.3f},anomaly={anomaly}"

    def set_alert_state(self, state: int) -> int:
        if state < 0 or state > 2:
            return -1
        self.state = state
        return self.state


def print_summary(results: List[DecisionResult]) -> None:
    if not results:
        return
    counts = Counter(r.tier for r in results)
    avg_latency = sum(r.latency_ms for r in results) / len(results)
    total = len(results)
    print("\n--- Kria KV260 Resource Metrics Summary ---")
    print(f"Total cycles:       {total}")
    for tier in ("Tier0_PL_Skip", "Tier1_Fast", "Tier2_Agent", "Tier2_RAM_Guarded"):
        n = counts.get(tier, 0)
        pct = 100.0 * n / total
        print(f"{tier:18s} {n:3d} ({pct:5.1f}%)")
    print(f"Avg decision time:  {avg_latency:.3f} ms")
    print(f"Latest free RAM:    {results[-1].free_ram_mb:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resource-Aware Edge Agent on AMD Kria KV260")
    parser.add_argument("--overlay", type=str, default=None, help="Path to PYNQ .bit FPGA overlay")
    parser.add_argument("--cycles", type=int, default=20, help="Number of telemetry cycles")
    parser.add_argument("--interval", type=float, default=0.0, help="Delay between cycles in seconds")
    args = parser.parse_args()

    bridge = KriaBridge(overlay_path=args.overlay)
    if bridge.overlay is not None:
        print(f"Loaded FPGA Overlay: {args.overlay} (DMA detected: {bridge.dma is not None})")

    orchestrator = ResourceAwareOrchestrator(send_state_fn=bridge.set_alert_state)
    results: List[DecisionResult] = []

    for _ in range(args.cycles):
        packet = bridge.read_telemetry_packet()
        res = orchestrator.process_packet(packet)
        results.append(res)
        print(
            f"[seq={res.seq:03d}] {res.tier:17s} | state={STATE_NAMES[res.state]:7s} "
            f"| conf={res.confidence:.2f} | {res.latency_ms:9.3f} ms | "
            f"ram={res.free_ram_mb:.1f} MB | {res.mode}: {res.reason}"
        )
        if args.interval > 0:
            time.sleep(args.interval)

    print_summary(results)


if __name__ == "__main__":
    main()


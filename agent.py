"""Resource-aware tiered inference and bounded local agent for AMD Kria KV260."""

from collections import deque
from dataclasses import dataclass
import json
import os
import time
from typing import Any, Callable, Deque, Dict, Optional, Tuple


STATE_NAMES = {
    0: "NORMAL",
    1: "WARNING",
    2: "FAULT",
}


@dataclass
class TelemetrySample:
    """Telemetry summary produced by FPGA PL logic or simulated sensor stream."""

    seq: int
    mean: float
    rms: float
    peak: float
    anomaly: int
    pl_latency_us: float = 0.0


@dataclass
class DecisionResult:
    """Structured output returned by the tiered resource-aware pipeline."""

    seq: int
    tier: str
    state: int
    confidence: float
    latency_ms: float
    free_ram_mb: float
    mode: str
    reason: str


def get_free_ram_mb() -> float:
    """Return available system memory in megabytes from Linux procfs."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def parse_telemetry_packet(packet: str) -> TelemetrySample:
    """Parse key-value telemetry string from PL wrapper or mock generator."""
    fields: Dict[str, str] = {}
    for item in packet.strip().split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            fields[k.strip()] = v.strip()

    return TelemetrySample(
        seq=int(fields["seq"]),
        mean=float(fields["mean"]),
        rms=float(fields["rms"]),
        peak=float(fields["peak"]),
        anomaly=int(fields["anomaly"]),
        pl_latency_us=float(fields.get("pl_latency_us", "0.0")),
    )


def tier1_fast_classify(sample: TelemetrySample) -> Tuple[int, float]:
    """Run a sub-millisecond lightweight score on telemetry features."""
    if sample.anomaly == 0:
        return 0, 0.99

    if sample.peak >= 0.80 or sample.rms >= 0.36:
        return 2, 0.95

    return 1, 0.58


class LocalToolRegistry:
    """Bounded diagnostic tools exposed to the local Tier 2 agent."""

    def __init__(self, history_size: int = 16) -> None:
        self._history: Deque[TelemetrySample] = deque(maxlen=history_size)

    def record(self, sample: TelemetrySample) -> None:
        self._history.append(sample)

    def get_recent_history(self, n: int = 5) -> Dict[str, Any]:
        """Return recent anomaly counts and peak trend from local memory."""
        recent = list(self._history)[-max(1, min(n, 10)) :]
        anomalies = sum(s.anomaly for s in recent)
        avg_rms = round(sum(s.rms for s in recent) / max(1, len(recent)), 3)
        return {
            "window_count": len(recent),
            "anomaly_events": anomalies,
            "avg_rms": avg_rms,
        }

    def run_crest_factor_check(self, peak: float, rms: float) -> Dict[str, Any]:
        """Distinguish isolated spikes from sustained waveform drift."""
        crest_factor = round(peak / max(rms, 1e-6), 2)
        signature = "isolated_spike" if crest_factor >= 2.2 else "sustained_drift"
        return {"crest_factor": crest_factor, "signature": signature}


class ResourceAwareOrchestrator:
    """Three-tier Edge AI coordinator with memory budget guardrails for Kria KV260."""

    def __init__(
        self,
        send_state_fn: Callable[[int], int],
        confidence_threshold: float = 0.85,
        min_ram_for_agent_mb: float = 512.0,
        slm_model_path: Optional[str] = None,
    ) -> None:
        self._send_state = send_state_fn
        self.confidence_threshold = confidence_threshold
        self.min_ram_for_agent_mb = min_ram_for_agent_mb
        self.slm_model_path = slm_model_path or os.getenv("KRIA_SLM_MODEL") or os.getenv("UNOQ_SLM_MODEL")
        self.tools = LocalToolRegistry()
        self._llm = self._try_load_slm(self.slm_model_path)

    @staticmethod
    def _try_load_slm(model_path: Optional[str]) -> Any:
        if not model_path or not os.path.exists(model_path):
            return None
        try:
            from llama_cpp import Llama  # type: ignore

            return Llama(model_path=model_path, n_ctx=512, n_threads=4, verbose=False)
        except Exception:
            return None

    def _run_slm_agent(self, sample: TelemetrySample) -> Tuple[int, str, str]:
        """Invoke llama.cpp with bounded tool context, or deterministic fallback."""
        hist = self.tools.get_recent_history(5)
        crest = self.tools.run_crest_factor_check(sample.peak, sample.rms)

        if self._llm is not None:
            prompt = (
                "You are an embedded diagnostic agent. Reply with ONE JSON object and nothing else: "
                '{"state": 1, "reason": "short summary"} where state is 1 (WARNING) or 2 (FAULT). '
                f"Telemetry: peak={sample.peak}, rms={sample.rms}, "
                f"recent_anomalies={hist['anomaly_events']}, "
                f"signature={crest['signature']}."
            )
            try:
                resp = self._llm(prompt, max_tokens=48, temperature=0.1)
                raw = resp["choices"][0]["text"].strip()
                start_idx = raw.find("{")
                if start_idx != -1:
                    parsed, _ = json.JSONDecoder().raw_decode(raw, start_idx)
                    state = max(0, min(2, int(parsed.get("state", 1))))
                    reason = str(parsed.get("reason", "SLM diagnostic"))[:80]
                else:
                    lowered = raw.lower()
                    state = 2 if ("fault" in lowered or '"2"' in lowered) else 1
                    reason = raw.replace("\n", " ")[:80] or "SLM response"
                return state, "llama_cpp", reason
            except Exception as exc:
                print(f"[Tier2_SLM_Error] {exc}")

        if hist["anomaly_events"] >= 3 and crest["signature"] == "sustained_drift":
            return 2, "simulated_slm", "persistent drift across recent window"
        return 1, "simulated_slm", f"{crest['signature']} with {hist['anomaly_events']} recent events"

    def process_packet(self, packet: str) -> DecisionResult:
        """Evaluate one telemetry packet through Tier 0, Tier 1, and optional Tier 2."""
        t0 = time.perf_counter()
        sample = parse_telemetry_packet(packet)
        self.tools.record(sample)
        free_ram = get_free_ram_mb()

        if sample.anomaly == 0:
            self._send_state(0)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return DecisionResult(
                seq=sample.seq,
                tier="Tier0_PL_Skip",
                state=0,
                confidence=0.99,
                latency_ms=elapsed,
                free_ram_mb=free_ram,
                mode="fpga_prefilter",
                reason="below threshold",
            )

        t1_state, t1_conf = tier1_fast_classify(sample)
        if t1_conf >= self.confidence_threshold:
            self._send_state(t1_state)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return DecisionResult(
                seq=sample.seq,
                tier="Tier1_Fast",
                state=t1_state,
                confidence=t1_conf,
                latency_ms=elapsed,
                free_ram_mb=free_ram,
                mode="lightweight_classifier",
                reason="high confidence classification",
            )

        if free_ram > 0 and free_ram < self.min_ram_for_agent_mb:
            self._send_state(1)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return DecisionResult(
                seq=sample.seq,
                tier="Tier2_RAM_Guarded",
                state=1,
                confidence=t1_conf,
                latency_ms=elapsed,
                free_ram_mb=free_ram,
                mode="budget_fallback",
                reason="free RAM below threshold; degraded safely to WARNING",
            )

        t2_state, mode, reason = self._run_slm_agent(sample)
        self._send_state(t2_state)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return DecisionResult(
            seq=sample.seq,
            tier="Tier2_Agent",
            state=t2_state,
            confidence=0.88,
            latency_ms=elapsed,
            free_ram_mb=free_ram,
            mode=mode,
            reason=reason,
        )


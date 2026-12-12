"""Resource-aware tiered inference and bounded local agent for 3 FPGA pulse models on Kria KV260."""

from collections import deque
from dataclasses import dataclass
import json
import os
import sys
import time
from typing import Any, Deque, Dict, Optional, Tuple

from fpga_models import FpgaModelOutput, KriaFpgaModelPool
from pulse_data import (
    CLASS_TO_MODEL,
    MODEL_TO_CLASS,
    PULSE_CLASSES,
    PulseFeatures,
    PulseSample,
    extract_pulse_features,
)


STATE_NAMES = PULSE_CLASSES


@dataclass
class DecisionResult:
    """Structured output returned by the 3-tier FPGA pulse orchestrator."""

    seq: int
    tier: str
    state: int
    true_class: Optional[int]
    fpga_model: str
    fpga_backend: str
    energy_est: float
    pl_latency_us: float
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


def tier0_is_clear_regular(features: PulseFeatures) -> bool:
    """Fast sub-millisecond prefilter for clean single-peak regular pulses."""
    return (
        features.saturated_samples == 0
        and features.peak < 16000.0
        and 24 <= features.peak_idx <= 33
        and features.pos_tail_steps == 0
        and features.rerise_ratio < 0.01
        and features.tail_ratio <= 0.785
    )


def tier1_fast_route(features: PulseFeatures) -> Tuple[int, float, str]:
    """Classify obvious saturated or pileup pulses without invoking the SLM."""
    if features.saturated_samples >= 3:
        return 2, 0.98, "saturated plateau at 14-bit ADC ceiling"

    if features.saturated_samples == 0 and (
        features.pos_tail_steps >= 4
        or features.rerise_ratio >= 0.04
        or (features.peak_idx >= 38 and features.tail_ratio >= 0.82)
    ):
        return 1, 0.94, "clear secondary rise or delayed peak on decay tail"

    # Borderline / ambiguous cases escalate to Tier 2
    if features.saturated_samples >= 1 or features.peak >= 16000.0:
        return 2, 0.62, "near-saturation peak without clear clipping plateau"

    if (
        features.pos_tail_steps >= 1
        or features.rerise_ratio >= 0.008
        or features.peak_idx >= 34
        or features.tail_ratio > 0.785
    ):
        return 1, 0.60, "borderline tail elevation or weak secondary bump"

    return 0, 0.65, "unusual peak timing for regular pulse"


class LocalPulseToolRegistry:
    """Bounded diagnostic tools exposed to the local Tier 2 agent."""

    def __init__(self, history_size: int = 16) -> None:
        self._history: Deque[Tuple[int, PulseFeatures]] = deque(maxlen=history_size)

    def record(self, predicted_class: int, features: PulseFeatures) -> None:
        self._history.append((predicted_class, features))

    def get_recent_history(self, n: int = 5) -> Dict[str, Any]:
        """Return recent class distribution and average peak from local memory."""
        recent = list(self._history)[-max(1, min(n, 10)) :]
        counts = {0: 0, 1: 0, 2: 0}
        for cls, _ in recent:
            if cls in counts:
                counts[cls] += 1
        avg_peak = round(sum(f.peak for _, f in recent) / max(1, len(recent)), 1)
        return {
            "window_count": len(recent),
            "regular_count": counts[0],
            "pileup_count": counts[1],
            "saturated_count": counts[2],
            "avg_peak": avg_peak,
        }

    @staticmethod
    def inspect_pulse_morphology(features: PulseFeatures) -> Dict[str, Any]:
        """Summarize key morphological cues for the Tier 2 agent."""
        return {
            "peak": features.peak,
            "peak_idx": features.peak_idx,
            "saturated_samples": features.saturated_samples,
            "tail_ratio": features.tail_ratio,
            "rerise_ratio": features.rerise_ratio,
            "pos_tail_steps": features.pos_tail_steps,
        }


class ResourceAwareOrchestrator:
    """Three-tier Edge AI coordinator dispatching 3 FPGA pulse models on Kria KV260."""

    def __init__(
        self,
        fpga_pool: KriaFpgaModelPool,
        confidence_threshold: float = 0.85,
        min_ram_for_agent_mb: float = 512.0,
        slm_model_path: Optional[str] = None,
    ) -> None:
        self.fpga_pool = fpga_pool
        self.confidence_threshold = confidence_threshold
        self.min_ram_for_agent_mb = min_ram_for_agent_mb
        self.slm_model_path = (
            slm_model_path
            or os.getenv("KRIA_SLM_MODEL")
            or os.getenv("UNOQ_SLM_MODEL")
        )
        self.tools = LocalPulseToolRegistry()
        self._llm = self._try_load_slm(self.slm_model_path)

    @staticmethod
    def _try_load_slm(model_path: Optional[str]) -> Any:
        if not model_path or not os.path.exists(model_path):
            return None
        try:
            try:
                from llama_cpp import Llama  # type: ignore
            except ImportError:
                # Append secondary venv at the END of sys.path so pynq-venv's NumPy 1.x is never shadowed
                extra_paths = [
                    p
                    for p in (
                        os.getenv("KRIA_EXTRA_SITE_PACKAGES"),
                        "/home/ubuntu/kria_agent/venv/lib/python3.10/site-packages",
                    )
                    if p and os.path.isdir(p) and p not in sys.path
                ]
                for p in extra_paths:
                    sys.path.append(p)
                from llama_cpp import Llama  # type: ignore

            return Llama(model_path=model_path, n_ctx=512, n_threads=4, verbose=False)
        except Exception as exc:
            print(f"[Tier2_SLM_Load_Error] {exc}")
            return None

    def _probe_candidate_models(
        self,
        sample: PulseSample,
        features: PulseFeatures,
        t1_guess: int,
    ) -> Dict[str, FpgaModelOutput]:
        """Probe two candidate FPGA IPs inside the shared overlay for cross-validation."""
        if t1_guess == 2:
            candidates = ("saturated", "regular")
        elif t1_guess == 1:
            candidates = ("pileup", "regular")
        else:
            candidates = ("regular", "pileup")

        return {
            key: self.fpga_pool.run_model(key, sample.waveform, features)
            for key in candidates
        }

    def _run_slm_agent(
        self,
        sample: PulseSample,
        features: PulseFeatures,
        t1_guess: int,
    ) -> Tuple[int, FpgaModelOutput, str, str]:
        """Invoke llama.cpp with bounded tool context + FPGA probes, or deterministic fallback."""
        hist = self.tools.get_recent_history(5)
        morph = self.tools.inspect_pulse_morphology(features)
        probes = self._probe_candidate_models(sample, features, t1_guess)
        probe_summary = {
            k: {"conf": v.confidence, "energy": v.energy_est}
            for k, v in probes.items()
        }

        if self._llm is not None:
            prompt = (
                "You are an embedded FPGA pulse orchestrator for NaI(Tl) Cs-137 signals. "
                "Reply with ONE JSON object and nothing else: "
                '{"model": "regular|pileup|saturated", "reason": "short summary"}. '
                f"Morphology: {json.dumps(morph)}. "
                f"Recent history: {json.dumps(hist)}. "
                f"FPGA probe scores: {json.dumps(probe_summary)}."
            )
            try:
                resp = self._llm(prompt, max_tokens=56, temperature=0.1)
                raw = resp["choices"][0]["text"].strip()
                start_idx = raw.find("{")
                chosen_model: Optional[str] = None
                reason = "SLM routing decision"
                if start_idx != -1:
                    parsed, _ = json.JSONDecoder().raw_decode(raw, start_idx)
                    model_val = str(parsed.get("model", "")).strip().lower()
                    if model_val in MODEL_TO_CLASS:
                        chosen_model = model_val
                    elif "class" in parsed:
                        cls_val = max(0, min(2, int(parsed["class"])))
                        chosen_model = CLASS_TO_MODEL[cls_val]
                    reason = str(parsed.get("reason", reason))[:80]
                else:
                    lowered = raw.lower()
                    for key in ("saturated", "pileup", "regular"):
                        if key in lowered:
                            chosen_model = key
                            break
                    reason = raw.replace("\n", " ")[:80] or reason

                if chosen_model is None:
                    chosen_model = max(probes, key=lambda k: probes[k].confidence)

                fpga_out = probes.get(chosen_model) or self.fpga_pool.run_model(
                    chosen_model, sample.waveform, features
                )
                return MODEL_TO_CLASS[chosen_model], fpga_out, "llama_cpp", reason
            except Exception as exc:
                print(f"[Tier2_SLM_Error] {exc}")

        # Deterministic tool-grounded fallback when no GGUF model is loaded
        if features.saturated_samples >= 2:
            chosen_model = "saturated"
            reason = f"probe confirmed clipping ({features.saturated_samples} sat pts)"
        elif (
            features.pos_tail_steps >= 2
            or features.rerise_ratio >= 0.02
            or (features.peak_idx >= 35 and features.tail_ratio >= 0.80)
        ):
            chosen_model = "pileup"
            reason = (
                f"probe confirmed pileup (tail={features.tail_ratio:.2f}, "
                f"steps={features.pos_tail_steps})"
            )
        else:
            chosen_model = max(probes, key=lambda k: probes[k].confidence)
            reason = (
                f"highest FPGA probe confidence ({chosen_model}={probes[chosen_model].confidence:.2f})"
            )

        fpga_out = probes.get(chosen_model) or self.fpga_pool.run_model(
            chosen_model, sample.waveform, features
        )
        return MODEL_TO_CLASS[chosen_model], fpga_out, "simulated_slm", reason

    def process_pulse(self, sample: PulseSample) -> DecisionResult:
        """Evaluate one 61-sample pulse through Tier 0, Tier 1, optional Tier 2, and FPGA IP."""
        t0 = time.perf_counter()
        features = extract_pulse_features(sample.waveform)
        free_ram = get_free_ram_mb()

        # Tier 0: Fast prefilter directly to FPGA regular specialist IP
        if tier0_is_clear_regular(features):
            fpga_out = self.fpga_pool.run_model("regular", sample.waveform, features)
            self.fpga_pool.set_alert_state(0)
            self.tools.record(0, features)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return DecisionResult(
                seq=sample.seq,
                tier="Tier0_Regular_PL",
                state=0,
                true_class=sample.true_class,
                fpga_model=fpga_out.model_name,
                fpga_backend=fpga_out.backend,
                energy_est=fpga_out.energy_est,
                pl_latency_us=fpga_out.pl_latency_us,
                confidence=fpga_out.confidence,
                latency_ms=elapsed,
                free_ram_mb=free_ram,
                mode="fpga_prefilter",
                reason=f"clean single peak ({fpga_out.details})",
            )

        # Tier 1: Lightweight router for clear saturated or clear pileup pulses
        t1_class, t1_conf, t1_reason = tier1_fast_route(features)
        if t1_conf >= self.confidence_threshold:
            model_key = CLASS_TO_MODEL[t1_class]
            fpga_out = self.fpga_pool.run_model(model_key, sample.waveform, features)
            self.fpga_pool.set_alert_state(t1_class)
            self.tools.record(t1_class, features)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return DecisionResult(
                seq=sample.seq,
                tier="Tier1_Fast_Route",
                state=t1_class,
                true_class=sample.true_class,
                fpga_model=fpga_out.model_name,
                fpga_backend=fpga_out.backend,
                energy_est=fpga_out.energy_est,
                pl_latency_us=fpga_out.pl_latency_us,
                confidence=t1_conf,
                latency_ms=elapsed,
                free_ram_mb=free_ram,
                mode="lightweight_router",
                reason=f"{t1_reason} ({fpga_out.details})",
            )

        # Tier 2 RAM Guardrail: degrade safely without waking SLM
        if free_ram > 0 and free_ram < self.min_ram_for_agent_mb:
            model_key = CLASS_TO_MODEL[t1_class]
            fpga_out = self.fpga_pool.run_model(model_key, sample.waveform, features)
            self.fpga_pool.set_alert_state(t1_class)
            self.tools.record(t1_class, features)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return DecisionResult(
                seq=sample.seq,
                tier="Tier2_RAM_Guarded",
                state=t1_class,
                true_class=sample.true_class,
                fpga_model=fpga_out.model_name,
                fpga_backend=fpga_out.backend,
                energy_est=fpga_out.energy_est,
                pl_latency_us=fpga_out.pl_latency_us,
                confidence=t1_conf,
                latency_ms=elapsed,
                free_ram_mb=free_ram,
                mode="budget_fallback",
                reason="free RAM below threshold; routed via Tier 1 estimate",
            )

        # Tier 2: Bounded local agent with multi-IP FPGA probing
        t2_class, fpga_out, mode, reason = self._run_slm_agent(sample, features, t1_class)
        self.fpga_pool.set_alert_state(t2_class)
        self.tools.record(t2_class, features)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return DecisionResult(
            seq=sample.seq,
            tier="Tier2_Agent",
            state=t2_class,
            true_class=sample.true_class,
            fpga_model=fpga_out.model_name,
            fpga_backend=fpga_out.backend,
            energy_est=fpga_out.energy_est,
            pl_latency_us=fpga_out.pl_latency_us,
            confidence=fpga_out.confidence,
            latency_ms=elapsed,
            free_ram_mb=free_ram,
            mode=mode,
            reason=reason,
        )

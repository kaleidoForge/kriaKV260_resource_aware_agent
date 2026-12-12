"""Single-overlay 3-model FPGA pool for Kria KV260 (regular, pileup, saturated pulses)."""

from dataclasses import dataclass
import time
from typing import Any, Dict, Optional, Sequence

from pulse_data import (
    ADC_MAX,
    MODEL_TO_CLASS,
    PulseFeatures,
    SATURATION_THRESHOLD,
)


DEFAULT_IP_MAP = {
    "regular": "model_regular_0",
    "pileup": "model_pileup_0",
    "saturated": "model_saturated_0",
}

ENERGY_SCALES = {
    "regular": ADC_MAX,
    "pileup": ADC_MAX * 1.5,
    "saturated": ADC_MAX * 2.8,
}


@dataclass
class FpgaModelOutput:
    """Structured inference output from one of the 3 FPGA specialist models."""

    model_key: str
    model_name: str
    predicted_class: int
    confidence: float
    energy_est: float
    pl_latency_us: float
    backend: str
    details: str


class KriaFpgaModelPool:
    """Manages 3 specialist pulse models inside one PYNQ FPGA overlay (or software simulation)."""

    def __init__(
        self,
        overlay_path: Optional[str] = None,
        ip_map: Optional[Dict[str, str]] = None,
    ) -> None:
        self.overlay_path = overlay_path
        self.ip_map = dict(DEFAULT_IP_MAP)
        if ip_map:
            self.ip_map.update(ip_map)

        self.overlay: Any = None
        self.ip_handles: Dict[str, Any] = {}
        self.dma_handles: Dict[str, Any] = {}
        self._dma_buffers: Dict[str, tuple[Any, Any]] = {}
        self.state: int = 0

        if overlay_path:
            self._load_overlay(overlay_path)

    def _load_overlay(self, overlay_path: str) -> None:
        from pynq import Overlay  # type: ignore

        self.overlay = Overlay(overlay_path)
        ip_dict = getattr(self.overlay, "ip_dict", {})
        for model_key, target_name in self.ip_map.items():
            if hasattr(self.overlay, target_name):
                self.ip_handles[model_key] = getattr(self.overlay, target_name)
            else:
                # Fallback auto-discovery by keyword in overlay IP dictionary
                for name in ip_dict:
                    if model_key in name.lower():
                        self.ip_handles[model_key] = getattr(self.overlay, name)
                        self.ip_map[model_key] = name
                        break

            # Discover matching DMA if present (e.g., axi_dma_regular or shared axi_dma_0)
            for name in ip_dict:
                low = name.lower()
                if "dma" in low and model_key in low:
                    self.dma_handles[model_key] = getattr(self.overlay, name)
                    break
            if model_key not in self.dma_handles:
                for name in ip_dict:
                    if "dma" in name.lower():
                        self.dma_handles[model_key] = getattr(self.overlay, name)
                        break

    def set_alert_state(self, state: int) -> int:
        """Record or dispatch the final pulse class state (0=REGULAR, 1=PILEUP, 2=SATURATED)."""
        if state < 0 or state > 2:
            return -1
        self.state = state
        return self.state

    def has_hardware_ip(self, model_key: str) -> bool:
        return self.overlay is not None and (
            model_key in self.ip_handles or model_key in self.dma_handles
        )

    def _run_pynq_ip(
        self,
        model_key: str,
        waveform: Sequence[float],
        features: PulseFeatures,
    ) -> FpgaModelOutput:
        """Invoke the corresponding FPGA IP via PYNQ DMA or AXI-Lite MMIO."""
        import numpy as np  # type: ignore
        from pynq import allocate  # type: ignore

        t0 = time.perf_counter()
        dma = self.dma_handles.get(model_key)
        ip = self.ip_handles.get(model_key)

        if dma is not None:
            buf_pair = self._dma_buffers.get(model_key)
            if buf_pair is None or len(buf_pair[0]) != len(waveform):
                if buf_pair is not None:
                    buf_pair[0].freebuffer()
                    buf_pair[1].freebuffer()
                in_buf = allocate(shape=(len(waveform),), dtype=np.float32)
                out_buf = allocate(shape=(2,), dtype=np.float32)
                self._dma_buffers[model_key] = (in_buf, out_buf)
            else:
                in_buf, out_buf = buf_pair

            in_buf[:] = np.clip(
                np.asarray(waveform, dtype=np.float32) / float(ADC_MAX),
                0.0,
                1.0,
            )
            if ip is not None and hasattr(ip, "write"):
                # Trigger ap_start on AXI-Lite control if exposed by hls4ml IP
                ip.write(0x00, 0x01)
            dma.recvchannel.transfer(out_buf)
            dma.sendchannel.transfer(in_buf)
            dma.sendchannel.wait()
            dma.recvchannel.wait()
            energy_norm = float(out_buf[0])
            energy_est = energy_norm * ENERGY_SCALES.get(model_key, ADC_MAX)
            conf = max(0.0, min(1.0, float(out_buf[1]) or 0.95))
        elif ip is not None and hasattr(ip, "write") and hasattr(ip, "read"):
            # AXI-Lite register trigger (ap_ctrl start = 0x01)
            ip.write(0x00, 0x01)
            raw_out = float(ip.read(0x10))
            energy_est = raw_out if raw_out > 0 else features.amplitude
            conf = 0.95
        else:
            return self._run_simulated_model(model_key, waveform, features)

        elapsed_us = (time.perf_counter() - t0) * 1e6
        return FpgaModelOutput(
            model_key=model_key,
            model_name=f"fpga_{model_key}",
            predicted_class=MODEL_TO_CLASS[model_key],
            confidence=round(conf, 3),
            energy_est=round(energy_est, 2),
            pl_latency_us=round(elapsed_us, 2),
            backend="pynq_pl",
            details=f"IP={self.ip_map.get(model_key, model_key)}",
        )

    def _run_simulated_model(
        self,
        model_key: str,
        waveform: Sequence[float],
        features: PulseFeatures,
    ) -> FpgaModelOutput:
        """Physically grounded software simulation of the 3 specialist FPGA models."""
        t0 = time.perf_counter()

        if model_key == "regular":
            # Baseline-subtracted peak and trapezoidal charge integral
            net = [max(0.0, x - features.baseline) for x in waveform]
            integral = sum(net)
            energy_est = features.amplitude
            shape_penalty = min(0.45, features.rerise_ratio * 1.2 + features.pos_tail_steps * 0.04)
            conf = max(0.50, 0.98 - shape_penalty)
            if features.saturated_samples > 0:
                conf = min(conf, 0.40)
            details = f"amp={features.amplitude:.0f}, integral={integral:.0f}"

        elif model_key == "pileup":
            # Estimate primary vs secondary pulse energy from re-rise on decay tail
            net = [max(0.0, x - features.baseline) for x in waveform]
            primary_window = net[:34] if len(net) >= 34 else net
            primary_amp = max(primary_window) if primary_window else 0.0
            secondary_amp = max(features.rerise_delta, max(0.0, features.peak - primary_amp))
            energy_est = primary_amp + secondary_amp
            evidence = min(
                0.45,
                features.rerise_ratio * 1.4
                + features.pos_tail_steps * 0.03
                + (0.15 if features.peak_idx >= 36 else 0.0),
            )
            conf = min(0.98, 0.52 + evidence)
            details = f"p1={primary_amp:.0f}, p2_delta={secondary_amp:.0f}, pos_steps={features.pos_tail_steps}"

        elif model_key == "saturated":
            # Reconstruct clipped peak using plateau duration and 14-bit ceiling
            sat_pts = features.saturated_samples
            plateau_factor = 1.0 + 0.035 * sat_pts
            reconstructed_peak = min(ADC_MAX * 2.8, features.amplitude * plateau_factor)
            energy_est = reconstructed_peak
            if sat_pts >= 3:
                conf = 0.99
            elif sat_pts >= 1 or features.peak >= SATURATION_THRESHOLD - 300.0:
                conf = 0.72
            else:
                conf = 0.30
            details = f"sat_pts={sat_pts}, recon_amp={reconstructed_peak:.0f}"

        else:
            raise ValueError(f"Unknown FPGA model key: {model_key}")

        elapsed_us = (time.perf_counter() - t0) * 1e6
        return FpgaModelOutput(
            model_key=model_key,
            model_name=f"fpga_{model_key}",
            predicted_class=MODEL_TO_CLASS[model_key],
            confidence=round(conf, 3),
            energy_est=round(energy_est, 2),
            pl_latency_us=round(elapsed_us, 2),
            backend="simulated_pl",
            details=details,
        )

    def run_model(
        self,
        model_key: str,
        waveform: Sequence[float],
        features: PulseFeatures,
    ) -> FpgaModelOutput:
        """Dispatch a pulse waveform to one of the 3 specialist models (`regular`, `pileup`, `saturated`)."""
        if model_key not in MODEL_TO_CLASS:
            raise ValueError(f"Invalid model_key '{model_key}'. Expected one of {list(MODEL_TO_CLASS)}")
        if self.has_hardware_ip(model_key):
            return self._run_pynq_ip(model_key, waveform, features)
        return self._run_simulated_model(model_key, waveform, features)


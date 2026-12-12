"""Pulse waveform data structures, CSV dataset loader, and fast feature extraction."""

import csv
from dataclasses import dataclass
import math
import random
from typing import List, Optional, Sequence


PULSE_LEN = 61
ADC_MAX = 16383.0
SATURATION_THRESHOLD = 16380.0

PULSE_CLASSES = {
    0: "REGULAR",
    1: "PILEUP",
    2: "SATURATED",
}

CLASS_TO_MODEL = {
    0: "regular",
    1: "pileup",
    2: "saturated",
}

MODEL_TO_CLASS = {v: k for k, v in CLASS_TO_MODEL.items()}


@dataclass
class PulseSample:
    """One 61-sample 14-bit ADC pulse waveform with optional ground-truth label."""

    seq: int
    waveform: List[float]
    true_class: Optional[int] = None


@dataclass
class PulseFeatures:
    """Sub-millisecond morphological features extracted on ARM PS or FPGA prefilter."""

    baseline: float
    peak: float
    amplitude: float
    peak_idx: int
    rms: float
    tail_val: float
    tail_ratio: float
    saturated_samples: int
    rerise_delta: float
    rerise_ratio: float
    pos_tail_steps: int


def extract_pulse_features(waveform: Sequence[float]) -> PulseFeatures:
    """Extract fast morphological features from a 61-sample scintillation pulse."""
    n = len(waveform)
    if n == 0:
        return PulseFeatures(0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0)

    baseline = sum(waveform[: min(6, n)]) / min(6, n)
    peak = max(waveform)
    peak_idx = int(max(range(n), key=lambda i: waveform[i]))
    amplitude = max(peak - baseline, 1.0)
    rms = math.sqrt(sum((x - baseline) ** 2 for x in waveform) / n)

    tail_slice = waveform[max(0, n - 5) :]
    tail_val = sum(tail_slice) / len(tail_slice)
    tail_ratio = (tail_val - baseline) / amplitude
    saturated_samples = sum(1 for x in waveform if x >= SATURATION_THRESHOLD)

    if n >= 3:
        smoothed = (
            [waveform[0]]
            + [(waveform[i - 1] + waveform[i] + waveform[i + 1]) / 3.0 for i in range(1, n - 1)]
            + [waveform[-1]]
        )
    else:
        smoothed = list(waveform)

    first_pk = min(15, n - 1)
    for i in range(min(15, n - 1), n - 1):
        if smoothed[i] >= smoothed[i - 1] and smoothed[i] > smoothed[i + 1]:
            if (smoothed[i] - baseline) > 0.2 * amplitude:
                first_pk = i
                break

    run_min = smoothed[first_pk]
    rerise_delta = 0.0
    for i in range(first_pk + 1, n):
        if smoothed[i] < run_min:
            run_min = smoothed[i]
        elif smoothed[i] - run_min > rerise_delta:
            rerise_delta = smoothed[i] - run_min

    rerise_ratio = rerise_delta / amplitude
    tail_start = min(32, n)
    pos_tail_steps = sum(
        1 for i in range(tail_start, n) if (smoothed[i] - smoothed[i - 1]) > 15.0
    )

    return PulseFeatures(
        baseline=round(baseline, 2),
        peak=round(peak, 2),
        amplitude=round(amplitude, 2),
        peak_idx=peak_idx,
        rms=round(rms, 2),
        tail_val=round(tail_val, 2),
        tail_ratio=round(tail_ratio, 4),
        saturated_samples=saturated_samples,
        rerise_delta=round(rerise_delta, 2),
        rerise_ratio=round(rerise_ratio, 4),
        pos_tail_steps=pos_tail_steps,
    )


def load_pulse_csv(
    csv_path: str,
    limit: Optional[int] = None,
    shuffle: bool = False,
    seed: int = 42,
) -> List[PulseSample]:
    """Load pulses from CSV formatted as `class,p0,p1,...,p60`."""
    raw_rows: List[tuple[Optional[int], List[float]]] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return []
        has_class = header[0].strip().lower() in ("class", "label", "y")
        for row in reader:
            if not row:
                continue
            if has_class:
                cls = int(float(row[0]))
                wf = [float(x) for x in row[1:]]
            else:
                cls = None
                wf = [float(x) for x in row]
            raw_rows.append((cls, wf))

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(raw_rows)

    if limit is not None and limit > 0:
        raw_rows = raw_rows[:limit]

    return [
        PulseSample(seq=idx + 1, waveform=wf, true_class=cls)
        for idx, (cls, wf) in enumerate(raw_rows)
    ]


def _pulse_kernel(t: float, t0: float, amp: float, tau_r: float = 8.0, tau_d: float = 64.0) -> float:
    if t <= t0:
        return 0.0
    dt = t - t0
    val = (1.0 - math.exp(-dt / tau_r)) * math.exp(-dt / tau_d)
    # Normalize so peak around t = t0 + 18 is approximately amp
    return amp * (val / 0.68)


def generate_synthetic_pulse(seq: int) -> PulseSample:
    """Generate a deterministic 61-sample 14-bit pulse across regular, pileup, and saturated modes."""
    phase = seq % 20
    baseline = 210.0 + (seq % 7) * 5.0

    if phase in (6, 13):
        # Borderline / weak pileup to exercise Tier 2 agent
        wf = [
            min(
                ADC_MAX,
                baseline
                + _pulse_kernel(i, 8.0, 5200.0)
                + _pulse_kernel(i, 48.0, 700.0),
            )
            for i in range(PULSE_LEN)
        ]
        true_cls = 1
    elif phase in (8, 9, 10):
        # Clear pileup pulse
        wf = [
            min(
                ADC_MAX,
                baseline
                + _pulse_kernel(i, 8.0, 6800.0)
                + _pulse_kernel(i, 36.0, 5900.0),
            )
            for i in range(PULSE_LEN)
        ]
        true_cls = 1
    elif phase in (15, 16, 17):
        # Clear saturated pulse clipped at 14-bit ceiling
        wf = [
            min(ADC_MAX, baseline + _pulse_kernel(i, 7.0, 26000.0))
            for i in range(PULSE_LEN)
        ]
        true_cls = 2
    else:
        # Clear regular pulse matching NaI(Tl) Cs-137 rise/decay morphology
        amp = 4200.0 + (seq % 5) * 750.0
        wf = [
            min(ADC_MAX, baseline + _pulse_kernel(i, 8.0, amp))
            for i in range(PULSE_LEN)
        ]
        true_cls = 0

    return PulseSample(seq=seq, waveform=[round(v, 1) for v in wf], true_class=true_cls)

"""Read and scalar-calibrate continuous MiniSEED waveforms."""

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
from obspy import UTCDateTime, read
import yaml

RATE = 100
SAMPLE_NS = 10_000_000


@dataclass
class WaveformBlock:
    data: np.ndarray
    valid: np.ndarray
    sites: tuple
    components: tuple
    start: UTCDateTime
    end: UTCDateTime
    sampling_rate: float
    report: list
    units: str = "um/s"


def load_waveforms(volcano, start, end, *, verbose=False, data_root=None):
    """Load [start, end) within one UTC day on the midnight-anchored 100 Hz grid.

    Returns scalar-calibrated velocity, a sample mask and per-channel reports.
    Segment start times are rounded to the nearest grid sample, with exact ties
    rounded forward. No interpolation or frequency response correction is used.
    Overlapping samples retain the first value and conflicts are reported.
    """
    start, end = UTCDateTime(start), UTCDateTime(end)
    midnight = UTCDateTime(start.year, start.month, start.day)
    if end <= start or end > midnight + 86400:
        raise ValueError("Interval must be nonempty and within one UTC calendar day")
    if (start.ns - midnight.ns) % SAMPLE_NS or (end.ns - midnight.ns) % SAMPLE_NS:
        raise ValueError("Start and end must fall on the 100 Hz UTC grid")
    count = (end.ns - start.ns) // SAMPLE_NS
    with Path("configs/stations.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    with Path("configs/instrument_responses.yaml").open(encoding="utf-8") as stream:
        responses = yaml.safe_load(stream)["sites"]
    if volcano not in config["volcanoes"]:
        raise ValueError(f"Unknown volcano: {volcano}")
    sites = config["volcanoes"][volcano]
    components = tuple(config["component_order"])
    slots = max(len(network) for network in config["volcanoes"].values())
    positions = dict(enumerate(sites))
    labels = tuple(sites) + (None,) * (slots - len(sites))
    root = Path(data_root) if data_root is not None else Path("data")
    if not (root / volcano).is_dir():
        raise FileNotFoundError(root / volcano)
    data = np.zeros((slots, len(components), count), dtype=np.float64)
    valid = np.zeros(data.shape, dtype=bool)
    report = []

    for slot, site in positions.items():
        calibration = responses.get(volcano, {}).get(site, {})
        for axis, component in enumerate(components):
            seed_id = sites[site].get(component)
            info = {
                "site": site,
                "component": component,
                "channel": seed_id,
                "files": [],
                "issues": [],
                "valid_samples": 0,
                "overlap_samples": 0,
                "conflicting_samples": 0,
                "max_alignment_shift_seconds": 0.0,
            }
            report.append(info)
            if seed_id is None:
                info["issues"].append("component not mapped")
                continue
            factor = calibration.get("um_per_s_per_count")
            if isinstance(factor, dict):
                factor = factor.get(component)
            valid_from = calibration.get("valid_from")
            valid_to = calibration.get("valid_to")
            if (
                calibration.get("channels", {}).get(component) != seed_id
                or not isinstance(factor, (int, float))
                or not math.isfinite(factor)
                or factor <= 0
                or not valid_from
                or start < UTCDateTime(str(valid_from))
                or (valid_to and end > UTCDateTime(str(valid_to)))
            ):
                info["issues"].append("missing or inapplicable calibration")
                continue
            station = seed_id.split(".")[1]
            paths = []
            for day in (midnight - 86400, midnight, midnight + 86400):
                directory = root / volcano / str(day.year) / station
                for ordinal in {str(day.julday), f"{day.julday:03d}"}:
                    path = directory / f"{seed_id}.D.{day.year}.{ordinal}.mseed"
                    if path.is_file():
                        paths.append(path)
            if not paths:
                info["issues"].append("no dated file found")
            for path in sorted(paths):
                info["files"].append(str(path))
                try:
                    traces = read(
                        str(path),
                        format="MSEED",
                        starttime=start - 1 / RATE,
                        endtime=end,
                        nearest_sample=False,
                    )
                except Exception as exc:
                    info["issues"].append(f"read failed: {path}: {exc}")
                    continue
                for trace in traces:
                    if (
                        trace.id != seed_id
                        or abs(trace.stats.sampling_rate - RATE) > 1e-7
                    ):
                        info["issues"].append(
                            f"incompatible trace {trace.id}, {trace.stats.sampling_rate} Hz: {path}"
                        )
                        continue
                    offset_ns = trace.stats.starttime.ns - start.ns
                    index = (offset_ns + SAMPLE_NS // 2) // SAMPLE_NS
                    shift = abs(index * SAMPLE_NS - offset_ns) / 1e9
                    info["max_alignment_shift_seconds"] = max(
                        info["max_alignment_shift_seconds"], shift
                    )
                    lo, hi = max(0, index), min(count, index + trace.stats.npts)
                    if lo >= hi:
                        continue
                    values = np.asanyarray(trace.data)[lo - index : hi - index]
                    present = ~np.ma.getmaskarray(values) & np.isfinite(
                        np.ma.getdata(values)
                    )
                    values = (
                        np.asarray(np.ma.getdata(values), dtype=np.float64) * factor
                    )
                    current = valid[slot, axis, lo:hi]
                    destination = data[slot, axis, lo:hi]
                    overlap = present & current
                    info["overlap_samples"] += int(overlap.sum())
                    info["conflicting_samples"] += int(
                        np.count_nonzero(overlap & (destination != values))
                    )
                    new = present & ~current
                    destination[new] = values[new]
                    current[new] = True
            info["valid_samples"] = int(np.count_nonzero(valid[slot, axis]))
            if info["valid_samples"] < count:
                info["issues"].append(
                    f"missing {count - info['valid_samples']} of {count} samples"
                )
            if info["overlap_samples"]:
                info["issues"].append(
                    f"{info['overlap_samples']} overlaps, {info['conflicting_samples']} conflicts; first retained"
                )
    if verbose:
        for info in report:
            if info["issues"]:
                print(
                    f"{info['site']} {info['component']}: {'; '.join(info['issues'])}"
                )
    return WaveformBlock(data, valid, labels, components, start, end, RATE, report)

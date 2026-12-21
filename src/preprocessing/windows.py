"""Create batches of complete three-component station windows."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass
class WindowBatch:
    """Windows in [batch, station, component, time] order."""

    data: np.ndarray
    station_valid: np.ndarray
    starts: tuple
    sites: tuple
    components: tuple
    sampling_rate: float


def sliding_window_batches(block, window_samples, stride_samples, batch_size,
                           *, min_stations=2):
    """Yield batches of sliding windows from one loaded waveform block.

    A station is included only when all three components are valid for the
    entire window. Other stations retain their slots and are zero-filled.
    Windows with fewer than min_stations complete stations are skipped. The
    final batch may be smaller than batch_size. Partial final windows are omitted.
    """
    for name, value in (("window_samples", window_samples),
                        ("stride_samples", stride_samples),
                        ("batch_size", batch_size),
                        ("min_stations", min_stations)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if block.data.ndim != 3 or block.valid.shape != block.data.shape:
        raise ValueError("data and valid must have matching [station, component, time] shapes")
    if block.data.shape[1] != 3 or tuple(block.components) != ("E", "N", "Z"):
        raise ValueError("block must contain E, N, Z components in that order")
    if len(block.sites) != block.data.shape[0]:
        raise ValueError("site labels must match the station axis")
    if min_stations > sum(site is not None for site in block.sites):
        raise ValueError("min_stations exceeds the number of configured stations")
    if not np.isfinite(block.sampling_rate) or block.sampling_rate <= 0:
        raise ValueError("sampling_rate must be finite and positive")

    windows, station_masks, starts = [], [], []
    configured = np.array([site is not None for site in block.sites], dtype=bool)
    for start in range(0, block.data.shape[2] - window_samples + 1, stride_samples):
        end = start + window_samples
        complete = block.valid[:, :, start:end].all(axis=(1, 2)) & configured
        if complete.sum() < min_stations:
            continue
        window = block.data[:, :, start:end].copy()
        window[~complete] = 0
        windows.append(window)
        station_masks.append(complete)
        starts.append(block.start + start / block.sampling_rate)
        if len(windows) == batch_size:
            yield WindowBatch(np.stack(windows), np.stack(station_masks), tuple(starts),
                              tuple(block.sites), tuple(block.components), block.sampling_rate)
            windows, station_masks, starts = [], [], []
    if windows:
        yield WindowBatch(np.stack(windows), np.stack(station_masks), tuple(starts),
                          tuple(block.sites), tuple(block.components), block.sampling_rate)

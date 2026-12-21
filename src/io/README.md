# MiniSEED waveform loader

Run from the repository root. `load_waveforms` reads a UTC interval contained within one calendar day from the current data archive:

```python
from src.io.mseed_parser import load_waveforms

block = load_waveforms("LDM", "2024-07-25T00:00:00Z", "2024-07-25T01:00:00Z", verbose=True)
```

The interval is start-inclusive and end-exclusive. Its endpoints must lie on the 100 Hz grid anchored at UTC midnight. The default data root is the repository's `data/`; `data_root` can select another root with the same layout. Traces with a different sampling rate are reported and omitted.

`block.data` is a float64 array of scalar-calibrated velocity in µm/s, shaped `[9, 3, samples]` for the current station configuration. The station axis is sized to the largest configured network. `block.valid` is the matching boolean sample mask. Site order comes from `configs/stations.yaml`; `block.sites` identifies each slot, with `None` for unused slots, and `block.components` gives E, N, Z. Missing samples and padded slots contain zeros and have a false mask. `block.report` contains per-component file paths, issues, coverage counts, overlaps, and maximum alignment shifts. `verbose=True` prints issues as well as returning the report.

The loader places each trace segment on the nearest point of the requested time grid, rounding half-sample ties later; it reports the maximum absolute shift for each component. It does not interpolate or change the sample rate. Adjacent dated files are also checked for data that crosses midnight. Overlapping samples keep the first encountered value and are counted, including conflicts. This is an explicit alignment policy, not a claim that the original timestamps were identical.

The loader applies the channel scalar from `configs/instrument_responses.yaml`. It does not perform frequency-dependent response correction or normalization. If normalizing later, use only samples marked valid and fill invalid values with zero afterward. A full 100 Hz day allocates about 1.74 GiB for the float64 waveform array plus about 0.22 GiB for the mask, excluding temporary arrays. Use shorter intervals when needed.

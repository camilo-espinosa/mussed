# MuSSED data exploration

The code currently indexes MiniSEED headers, reads indexed waveform intervals, computes exploratory summaries, and benchmarks a limited real-data conversion to HDF5. Waveforms and statistics are in digital counts. No model training or event labels are used.

Install dependencies with `python -m pip install -r requirements.txt`. Set `DATA_ROOT` to the directory containing `LDM` and `VCA` in the current PowerShell session:

```powershell
$env:DATA_ROOT = 'D:\DATASET\volcanoes'
python src/datasets/index_mseed.py --root $env:DATA_ROOT --output results/dataset_index
python -m experiments.benchmark_io --root $env:DATA_ROOT --index results/dataset_index/traces.csv --output results/benchmark
python -m experiments.explore --root $env:DATA_ROOT --index results/dataset_index/traces.csv --config configs/exploration.yaml --output results/exploration
python -m experiments.compare_network --root $env:DATA_ROOT --index results/dataset_index/traces.csv --config configs/exploration.yaml --output results/network_comparison
python -m experiments.plot_exploration --input results/exploration --output figures/exploration
```

The indexer inspects headers for LDM 2024-2025 and VCA September 2023-April 2024. The `--sample-per-directory` option is for exploratory samples only. The benchmark writes a small extracted MiniSEED segment and an HDF5 copy, not a converted archive. The exploration runner defaults to all indexed files; `--max-files-per-volcano` limits it and must be reported as a sample. Large runs can require substantial disk space. The runner writes summaries after each input file and requires a new output directory for each run.

`src/datasets/waveforms.py` returns aligned arrays and explicit validity masks. Without a requested sampling-rate change or bandpass filter, it copies recorded sample values and maps them to the nearest output grid position. Filtering uses a noncausal zero-phase filter before windowing and invalidates configured edge samples. Split validation is in `src/datasets/splits.py`. `notebooks/exploration.ipynb` displays previously generated summaries.

`compare_network` evaluates window-local transforms on all configured periods, plus causal and centered rolling estimates in each processing block. A fixed count scale can be supplied with `--fixed-scale`, using a value estimated beforehand from a designated reference period. The output includes changes when the largest observed sample or one available station is excluded. Its overlapping-window comparison does not compare windows across processing block boundaries. The command is computationally expensive and writes a potentially large CSV. Inspect its `errors.csv` before interpreting results. The rolling history restarts at each block. Configured scale and processing comparisons require numerical validation on the actual data before scientific use.

See `reports/initial_exploration.md` for measured sample findings and remaining work. Run tests as described in `tests/README.md`.

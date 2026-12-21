# Sliding windows

`sliding_window_batches` turns a block from `load_waveforms` into batches. Window length and stride are in samples.

```python
from src.io.mseed_parser import load_waveforms
from src.preprocessing.windows import sliding_window_batches

block = load_waveforms("LDM", "2024-07-25T00:00:00Z", "2024-07-25T01:00:00Z")
for batch in sliding_window_batches(block, window_samples=6000,
                                    stride_samples=3000, batch_size=32,
                                    min_stations=2):
    print(batch.data.shape, batch.station_valid.shape, batch.starts)
```

`batch.data` has shape `[batch, station, component, time]`. A station is valid only if its E, N, and Z samples are all present throughout that window. Incomplete stations are zero-filled, and windows below the minimum station count are skipped. `station_valid`, `sites`, `components`, and UTC `starts` preserve the association between each window and the recorded sites. The last batch can be smaller than the requested size.

Each call processes one loaded block. Windows crossing block boundaries are not generated. Normalization, filtering, and model-specific input reshaping are separate steps.

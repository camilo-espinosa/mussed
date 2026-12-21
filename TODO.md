# Current to-do list

- [x] **Choose scalar calibration factors.** Use the station CSV for the 46 retained TC channels, with a shared average for BRC.
- [x] **Audit station availability and remove the three uncalibrated VCA sites.** The archive now has 9 VCA sites and 7 LDM sites.
- [x] **Check the local files for sensor model assignments.** The files support scalar calibration. Defer frequency-dependent response removal until deployment-specific responses can be verified.
- [x] **Populate `src/io/mseed_parser.py`.** Load up to one UTC day with the shared 9-site E/N/Z layout, validity mask, and coverage report.
- [x] **Add scalar conversion in the parser.** Match channels and dates to `configs/instrument_responses.yaml`. Checked synthetic gaps and short real-data intervals from both volcanoes.
- [x] **Generate sliding-window batches.** Retain complete three-component stations, zero incomplete station slots, and require a configurable minimum station count.
- [x] **Run `scripts/A_0_dataset_inventory.ipynb`.** Reviewed daily coverage, timing, gaps, overlaps, and file issues for both volcanoes.
- [x] **Refresh the inventory** after removal of the mixed-channel VCA file. The scan reported no file issues.
- [ ] **Run `scripts/A_1_daily_signal.ipynb`.** Review representative amplitude distributions, spectra and compression candidates, then the full-dataset daily calendars for the 0.1–15 Hz band.
- [ ] **Run `scripts/A_2_usable_windows.ipynb`.** Compare the one- and two-station requirements for the selected window length and stride.
- [ ] **Test three-component model inputs.** Create a test script that passes a three-component window to each model in `models/` and reports the accepted input shapes and any implementation changes needed. The 2-D U-Net and U-Net bottleneck-attention models must include padding for inputs that cannot be divided into patches.
- [ ] **Verify QNO station metadata before a real comparison.** Find and verify latitude, longitude, and elevation for each deployment, including the missing LDM BRC and CO2 coordinates. The preliminary input test uses the existing, unverified coordinates and assumes zero elevation; stations without coordinates are excluded.
- [ ] **Evaluate additional detection and recognition competitors.** Review [MultiDLFormer](https://github.com/ShinyaKatoh/MultiDLFormer) as a joint three-component, multi-station window classifier: check how to handle nine station slots and missing stations, its fixed window length, class mapping, and window-level outputs. Review [Dilated-RNN / ML-DIGIVOLCAN](https://github.com/mmtitos/ML-DIGIVOLCAN) as a continuous volcanic event-recognition baseline: check its log-filter-bank inputs, single-channel and multi-station workflow, class mapping, and repository licensing. Add either model if it supports a meaningful comparison.

# Current to-do list

- [x] **Choose scalar calibration factors.** Use the station CSV for the 46 retained TC channels, with a shared average for BRC.
- [x] **Audit station availability and remove the three uncalibrated VCA sites.** The archive now has 9 VCA sites and 7 LDM sites.
- [x] **Check the local files for sensor model assignments.** The files support scalar calibration. Defer frequency-dependent response removal until deployment-specific responses can be verified.
- [x] **Populate `src/io/mseed_parser.py`.** Load up to one UTC day with the shared 9-site E/N/Z layout, validity mask, and coverage report.
- [x] **Add scalar conversion in the parser.** Match channels and dates to `configs/instrument_responses.yaml`. Checked synthetic gaps and short real-data intervals from both volcanoes.
- [x] **Run `scripts/A_0_dataset_inventory.ipynb`.** Reviewed daily coverage, timing, gaps, overlaps, and file issues for both volcanoes.
- [x] **Refresh the inventory** after removal of the mixed-channel VCA file. The scan reported no file issues.
- [ ] **Run `scripts/A_1_daily_signal.ipynb`.** Review representative amplitude distributions, spectra and compression candidates, then the full-dataset daily calendars for the 0.1–15 Hz band.
- [ ] **Assess usable windows.** Once window length and stride are chosen, count windows with at least one and at least two fully available three-component stations.

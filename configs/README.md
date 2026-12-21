# Configuration

- `stations.yaml` defines station slots in YAML order for each volcano, with one row per site and full MiniSEED channel IDs. The component axis follows `component_order`. An omitted component has no mapped channel. TC site groupings follow the archive's naming convention and remain inferred where deployment records are incomplete. The optional `site_metadata` section holds coordinates, group labels, and aliases that differ from the recorded channel IDs.
- `instrument_responses.yaml` contains channel scalar calibration factors and poles-and-zeros templates for several sensor models.

The inventory codes in `stations.yaml` are labels from the station inventory. The available metadata does not establish which sensor model corresponds to each code, so the response templates cannot yet be assigned to the stations. For now, the loader multiplies counts by the configured channel scalar to obtain scalar-calibrated velocity in µm/s. It does not apply frequency-dependent instrument response correction.

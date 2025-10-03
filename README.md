# Synthetic Data Simulator

This repository provides a modular synthetic vibration signal simulator that can be
used to generate diverse datasets for machine-learning-based fault detection.

## Features

The simulator exposes the following transformation modules via the
`data_simulator` Python package:

1. **Amplitude Scaling** – Adjust signal RMS to emulate fault severity.
2. **Frequency-Domain Noise Injection** – Add white noise to specific FFT bands.
3. **Harmonic Injection** – Create harmonic content at multiples of the BPFI.
4. **Sideband Modulation** – Generate sidebands around a carrier frequency.
5. **BPFI Variation** – Shift key spectral peaks within ±2%.
6. **Speed Variation Simulation** – Warp time series to reflect speed changes.
7. **Load-Based Amplitude Modulation** – Apply envelope modulation based on load.
8. **Impulse Rate Variation** – Introduce jitter to impulse spacing.
9. **Complex Artifact Injection** – Add weak, realistic spectral components.

Each transformation returns both the modified signal/spectrum and rich metadata
containing the parameters that were applied and validation metrics.

## Development

Install the dependencies and run the test-suite via `pytest`:

```bash
pip install -r requirements-dev.txt  # if needed
pytest
```

The unit tests cover all transformation modules and validate the acceptance
criteria described in the functional specification.

# Vibration Data Simulator

A comprehensive synthetic data simulator for generating high-volume, high-variety vibration signals simulating various fault severities, noise conditions, and operational scenarios. This toolkit enhances the robustness and generalizability of machine learning-based fault detection models.

## 🎯 Overview

The Vibration Data Simulator provides 9 modular transformation modules to generate realistic synthetic vibration data:

1. **Amplitude Scaling** - Simulate fault severity variations
2. **Frequency Noise Injection** - Add sensor/environmental noise
3. **Harmonic Injection** - Simulate bearing fault progression
4. **Sideband Modulation** - Model rotating component effects
5. **BPFI Variation** - Realistic frequency shifts
6. **Speed Variation** - Multi-speed operating conditions
7. **Load Modulation** - Variable load conditions
8. **Impulse Variation** - Fault evolution patterns
9. **Artifact Injection** - Complex real-world scenarios

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vibration-data-simulator.git
cd vibration-data-simulator

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

## 📖 Quick Start

```python
from vibration_simulator import VibrationSimulator

# Initialize simulator
simulator = VibrationSimulator(enable_logging=True)

# Generate base bearing fault signal
time_array, signal = simulator.generate_base_signal(
    signal_type='bearing_fault',
    duration=1.0,
    sampling_rate=10000,
    shaft_speed=30,  # Hz
    bpfi=162  # Hz
)

# Apply transformations
transformations = [
    {
        'type': 'amplitude_scaling',
        'parameters': {'scaling_factor': 1.5}
    },
    {
        'type': 'frequency_noise',
        'parameters': {
            'noise_level_percent': 3.0,
            'band_low': 80,
            'band_high': 1000
        }
    },
    {
        'type': 'harmonic_injection',
        'parameters': {
            'fundamental_freq': 162,
            'harmonic_multipliers': [2, 3, 4]
        }
    }
]

transformed_signal, results = simulator.apply_transformation_pipeline(
    signal, 
    sampling_rate=10000, 
    transformations=transformations
)

# Visualize results
simulator.visualize_transformation(
    signal, 
    transformed_signal, 
    sampling_rate=10000,
    title="Bearing Fault Simulation"
)
```

## 🔧 Module Details

### Module 1: Amplitude Scaling
Simulates different fault severity levels by scaling signal amplitude.

```python
from vibration_simulator.modules import AmplitudeScaler

scaler = AmplitudeScaler()
scaled_signal, metadata = scaler.scale_signal(
    signal, 
    scaling_factor=1.75,  # 0.5 to 2.0
    sampling_rate=10000
)
```

### Module 2: Frequency Noise Injection
Adds white noise in specific frequency bands.

```python
from vibration_simulator.modules import FrequencyNoiseInjector

injector = FrequencyNoiseInjector()
noisy_signal, metadata = injector.inject_noise(
    signal,
    sampling_rate=10000,
    noise_level_percent=4.0,  # 1-5%
    band_low=80,
    band_high=1000
)
```

### Module 3: Harmonic Injection
Simulates fault progression with harmonics.

```python
from vibration_simulator.modules import HarmonicInjector

harmonic_injector = HarmonicInjector()
signal_with_harmonics, metadata = harmonic_injector.inject_bpfi_harmonics(
    signal,
    sampling_rate=10000,
    bpfi=250,
    severity='moderate'  # 'mild', 'moderate', 'severe'
)
```

### Module 4: Sideband Modulation
Adds amplitude modulation sidebands.

```python
from vibration_simulator.modules import SidebandModulator

modulator = SidebandModulator()
modulated_signal, metadata = modulator.add_sidebands(
    signal,
    sampling_rate=10000,
    carrier_freq=600,
    modulation_freq=30,
    num_sidebands=2
)
```

### Module 5: BPFI Variation
Simulates frequency shifts due to bearing geometry variations.

```python
from vibration_simulator.modules import BPFIVariator

variator = BPFIVariator()
varied_signal, metadata = variator.vary_bpfi(
    signal,
    sampling_rate=10000,
    original_bpfi=500,
    variation_percent=1.5  # ±2% max
)
```

### Module 6: Speed Variation
Simulates different operating speeds.

```python
from vibration_simulator.modules import SpeedVariationSimulator

speed_sim = SpeedVariationSimulator()
dataset = speed_sim.generate_multi_speed_dataset(
    duration=1.0,
    sampling_rate=10000,
    speeds=[15, 20, 30, 40],  # Hz
    fault_type='bpfi',
    fault_severity=1.0
)
```

### Module 7: Load Modulation
Simulates varying load conditions.

```python
from vibration_simulator.modules import LoadModulator

load_mod = LoadModulator()
modulated_signal, metadata = load_mod.apply_load_modulation(
    signal,
    modulation_percent=20,  # 10-30%
    modulation_type='sinusoidal',  # 'constant', 'sinusoidal', 'random', 'step'
    sampling_rate=10000
)
```

### Module 8: Impulse Variation
Varies impulse timing to simulate fault evolution.

```python
from vibration_simulator.modules import ImpulseVariator

impulse_var = ImpulseVariator()
varied_signal, metadata = impulse_var.vary_impulse_timing(
    signal,
    sampling_rate=10000,
    nominal_frequency=50,
    variation_percent=3,  # 0-5%
    variation_type='progressive'  # 'random', 'progressive', 'cyclic'
)
```

### Module 9: Artifact Injection
Adds realistic artifacts for robustness testing.

```python
from vibration_simulator.modules import ArtifactInjector

artifact_inj = ArtifactInjector()
complex_signal, metadata = artifact_inj.inject_complex_scenario(
    signal,
    sampling_rate=10000,
    scenario='industrial'  # 'industrial', 'laboratory', 'field'
)
```

## 📊 Generating Datasets

### Fault Progression Dataset
```python
# Define progression stages
progression_stages = [
    {
        'name': 'early_fault',
        'transformations': [
            {'type': 'amplitude_scaling', 'parameters': {'scaling_factor': 1.2}},
            {'type': 'impulse_variation', 'parameters': {'variation_percent': 1}}
        ]
    },
    {
        'name': 'moderate_fault',
        'transformations': [
            {'type': 'harmonic_injection', 'parameters': {'fundamental_freq': 162}},
            {'type': 'impulse_variation', 'parameters': {'variation_percent': 3}}
        ]
    },
    {
        'name': 'severe_fault',
        'transformations': [
            {'type': 'amplitude_scaling', 'parameters': {'scaling_factor': 1.5}},
            {'type': 'sideband_modulation', 'parameters': {'carrier_freq': 162, 'modulation_freq': 30}}
        ]
    }
]

dataset = simulator.generate_fault_progression_dataset(
    base_config={'signal_type': 'bearing_fault', 'bpfi': 162},
    progression_stages=progression_stages
)
```

### Comprehensive Dataset
```python
# Generate large synthetic dataset
dataset_info = simulator.generate_comprehensive_dataset(
    num_samples=1000,
    base_config={
        'signal_type': 'bearing_fault',
        'duration': 1.0,
        'shaft_speed': 30.0,
        'bpfi': 162.0
    },
    variation_config={
        'severity_levels': [0.5, 1.0, 1.5, 2.0],
        'noise_levels': [1, 2, 3, 4],
        'speed_variations': [15, 20, 30, 40],
        'load_conditions': ['constant', 'sinusoidal', 'random']
    },
    output_dir='./synthetic_data'
)
```

## 🔍 Validation and Metadata

All transformations include built-in validation:

```python
# Each transformation returns metadata with validation results
scaled_signal, metadata = scaler.scale_signal(signal, 1.5)
print(metadata['validation'])
# Output: {'original_rms': 1.0, 'scaled_rms': 1.5, 'correlation': 0.99, ...}

# Get comprehensive session report
report = simulator.get_transformation_report()
print(report)
```

## 📈 Utilities

### Signal Generation
```python
from vibration_simulator.utils import SignalGenerator

# Generate custom signals
time, signal = SignalGenerator.generate_multi_component_signal(
    sampling_rate=10000,
    duration=1.0,
    components=[
        {'frequency': 100, 'amplitude': 1.0},
        {'frequency': 200, 'amplitude': 0.5},
        {'frequency': 300, 'amplitude': 0.3}
    ]
)
```

### FFT Processing
```python
from vibration_simulator.utils import FFTProcessor

# Compute FFT
frequencies, magnitude = FFTProcessor.compute_fft(signal, sampling_rate=10000)

# Find peaks
peak_freqs, peak_mags = FFTProcessor.find_peaks(
    frequencies, magnitude, num_peaks=10
)
```

### Signal Validation
```python
from vibration_simulator.utils import SignalValidator

# Compute signal metrics
rms = SignalValidator.compute_rms(signal)
snr = SignalValidator.compute_snr(signal, noise)
quality_metrics = SignalValidator.validate_signal_quality(signal)
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=vibration_simulator

# Run specific test module
pytest tests/test_amplitude_scaler.py
```

## 📝 Examples

Check the `examples/` directory for Jupyter notebooks demonstrating:

- Basic signal transformations
- Fault progression simulation
- Multi-speed dataset generation
- Complex scenario modeling
- Visualization techniques

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🔗 References

- [Bearing Fault Frequencies](https://www.skf.com/group/products/condition-monitoring/vibration-analysis)
- [Signal Processing Techniques](https://www.scipy.org/)
- [Vibration Analysis Standards](https://www.iso.org/standard/50528.html)
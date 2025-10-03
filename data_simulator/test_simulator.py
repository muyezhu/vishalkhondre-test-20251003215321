#!/usr/bin/env python
"""
Quick test script to verify the Vibration Data Simulator is working correctly
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
from vibration_simulator import VibrationSimulator
from vibration_simulator.utils import SignalValidator, FFTProcessor

def test_basic_functionality():
    """Test basic simulator functionality"""
    print("Testing Vibration Data Simulator...")
    print("="*60)
    
    # Initialize simulator
    print("\n1. Initializing simulator...")
    simulator = VibrationSimulator(enable_logging=True)
    print("✓ Simulator initialized")
    
    # Generate base signal
    print("\n2. Generating base bearing fault signal...")
    sampling_rate = 10000
    time_array, signal = simulator.generate_base_signal(
        signal_type='bearing_fault',
        duration=1.0,
        sampling_rate=sampling_rate,
        shaft_speed=30,
        bpfi=162
    )
    print(f"✓ Generated signal: {len(signal)} samples, RMS: {SignalValidator.compute_rms(signal):.3f}g")
    
    # Test each module
    print("\n3. Testing transformation modules...")
    
    # Module 1: Amplitude Scaling
    print("\n   Module 1: Amplitude Scaling")
    scaled_signal, metadata = simulator.amplitude_scaler.scale_signal(
        signal, scaling_factor=1.5, sampling_rate=sampling_rate
    )
    print(f"   ✓ Original RMS: {metadata['input_rms']:.3f}g")
    print(f"   ✓ Scaled RMS: {metadata['output_rms']:.3f}g")
    print(f"   ✓ Correlation: {metadata['validation']['correlation']:.3f}")
    
    # Module 2: Frequency Noise
    print("\n   Module 2: Frequency Noise Injection")
    noisy_signal, metadata = simulator.noise_injector.inject_noise(
        signal, sampling_rate, noise_level_percent=3.0,
        band_low=80, band_high=1000
    )
    print(f"   ✓ SNR: {metadata['validation']['snr_db']:.1f} dB")
    
    # Module 3: Harmonic Injection
    print("\n   Module 3: Harmonic Injection")
    harmonic_signal, metadata = simulator.harmonic_injector.inject_bpfi_harmonics(
        signal, sampling_rate, bpfi=162, severity='moderate'
    )
    print(f"   ✓ Harmonics injected: {len(metadata['injected_harmonics'])}")
    print(f"   ✓ Detection ratio: {metadata['validation']['detection_ratio']:.1%}")
    
    # Module 4: Sideband Modulation
    print("\n   Module 4: Sideband Modulation")
    modulated_signal, metadata = simulator.sideband_modulator.add_sidebands(
        signal, sampling_rate, carrier_freq=600, modulation_freq=30
    )
    print(f"   ✓ Sidebands added: {metadata['validation']['sidebands_added']}")
    
    # Module 5: BPFI Variation
    print("\n   Module 5: BPFI Variation")
    varied_signal, metadata = simulator.bpfi_variator.vary_bpfi(
        signal, sampling_rate, original_bpfi=162, variation_percent=1.5
    )
    print(f"   ✓ Original BPFI: {metadata['original_bpfi']} Hz")
    print(f"   ✓ New BPFI: {metadata['new_bpfi']:.1f} Hz")
    
    # Module 6: Speed Variation
    print("\n   Module 6: Speed Variation")
    speed_varied, metadata = simulator.speed_simulator.simulate_speed_variation(
        signal, base_speed=30, target_speed=40, sampling_rate=sampling_rate
    )
    print(f"   ✓ Speed ratio: {metadata['speed_ratio']:.2f}")
    
    # Module 7: Load Modulation
    print("\n   Module 7: Load Modulation")
    load_modulated, metadata = simulator.load_modulator.apply_load_modulation(
        signal, modulation_percent=20, modulation_type='sinusoidal'
    )
    print(f"   ✓ Average modulation: {metadata['validation']['average_modulation_percent']:.1f}%")
    
    # Module 8: Impulse Variation
    print("\n   Module 8: Impulse Variation")
    # Generate impulse train for this test
    _, impulse_signal = simulator.signal_generator.generate_impulse_train(
        sampling_rate, 1.0, impulse_frequency=50
    )
    impulse_varied, metadata = simulator.impulse_variator.vary_impulse_timing(
        impulse_signal, sampling_rate, nominal_frequency=50,
        variation_percent=3, variation_type='random'
    )
    print(f"   ✓ Impulses detected: {metadata['impulses_detected']}")
    print(f"   ✓ Impulses generated: {metadata['impulses_generated']}")
    
    # Module 9: Artifact Injection
    print("\n   Module 9: Artifact Injection")
    artifact_signal, metadata = simulator.artifact_injector.inject_artifacts(
        signal, sampling_rate, artifact_type='electrical_60hz'
    )
    print(f"   ✓ Artifacts injected: {metadata['validation']['artifacts_injected']}")
    print(f"   ✓ Power increase: {metadata['validation']['power_increase_percent']:.1f}%")
    
    # Test transformation pipeline
    print("\n4. Testing transformation pipeline...")
    transformations = [
        {'type': 'amplitude_scaling', 'parameters': {'scaling_factor': 1.5}},
        {'type': 'frequency_noise', 'parameters': {
            'noise_level_percent': 2, 'band_low': 100, 'band_high': 500
        }},
        {'type': 'harmonic_injection', 'parameters': {
            'fundamental_freq': 162, 'harmonic_multipliers': [2, 3]
        }}
    ]
    
    final_signal, results = simulator.apply_transformation_pipeline(
        signal, sampling_rate, transformations
    )
    print(f"✓ Applied {len(results)} transformations successfully")
    
    # Test dataset generation
    print("\n5. Testing dataset generation...")
    dataset_info = simulator.generate_comprehensive_dataset(
        num_samples=5,
        output_dir='./test_output'
    )
    print(f"✓ Generated {dataset_info['num_samples']} samples")
    
    # Clean up test output
    import shutil
    shutil.rmtree('./test_output', ignore_errors=True)
    
    print("\n" + "="*60)
    print("All tests passed! ✓")
    print("Vibration Data Simulator is working correctly.")
    
    return True


if __name__ == '__main__':
    try:
        test_basic_functionality()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
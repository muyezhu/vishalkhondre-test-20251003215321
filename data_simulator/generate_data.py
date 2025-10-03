#!/usr/bin/env python
"""
Command-line interface for Vibration Data Simulator

Example usage:
    python generate_data.py --num-samples 100 --output-dir ./synthetic_data
    python generate_data.py --signal-type bearing_fault --transformations amplitude harmonic noise
    python generate_data.py --config config.yaml
"""

import argparse
import json
import yaml
import numpy as np
from pathlib import Path
from vibration_simulator import VibrationSimulator


def load_config(config_path):
    """Load configuration from YAML or JSON file"""
    with open(config_path, 'r') as f:
        if config_path.endswith('.yaml') or config_path.endswith('.yml'):
            return yaml.safe_load(f)
        else:
            return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic vibration data',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Basic options
    parser.add_argument(
        '--num-samples', type=int, default=10,
        help='Number of samples to generate (default: 10)'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./synthetic_data',
        help='Output directory for generated data (default: ./synthetic_data)'
    )
    parser.add_argument(
        '--signal-type', type=str, default='bearing_fault',
        choices=['bearing_fault', 'sine', 'impulse_train', 'multi_component'],
        help='Type of base signal to generate'
    )
    
    # Signal parameters
    parser.add_argument(
        '--duration', type=float, default=1.0,
        help='Signal duration in seconds (default: 1.0)'
    )
    parser.add_argument(
        '--sampling-rate', type=float, default=10000,
        help='Sampling rate in Hz (default: 10000)'
    )
    parser.add_argument(
        '--shaft-speed', type=float, default=30,
        help='Shaft speed in Hz for bearing fault signals (default: 30)'
    )
    
    # Transformations
    parser.add_argument(
        '--transformations', nargs='+', 
        choices=['amplitude', 'noise', 'harmonic', 'sideband', 'bpfi_var', 
                 'speed', 'load', 'impulse', 'artifact'],
        help='Transformations to apply'
    )
    
    # Advanced options
    parser.add_argument(
        '--config', type=str,
        help='Path to configuration file (YAML or JSON)'
    )
    parser.add_argument(
        '--visualize', action='store_true',
        help='Show visualization of generated signals'
    )
    parser.add_argument(
        '--no-logging', action='store_true',
        help='Disable metadata logging'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    if args.config:
        config = load_config(args.config)
    else:
        # Build configuration from command-line arguments
        config = {
            'num_samples': args.num_samples,
            'output_dir': args.output_dir,
            'base_config': {
                'signal_type': args.signal_type,
                'duration': args.duration,
                'shaft_speed': args.shaft_speed,
                'bpfi': args.shaft_speed * 5.43  # Typical BPFI factor
            },
            'variation_config': {
                'severity_levels': [0.5, 1.0, 1.5, 2.0],
                'noise_levels': [1, 2, 3, 4],
                'speed_variations': [15, 20, 30, 40],
                'load_conditions': ['constant', 'sinusoidal', 'random']
            }
        }
    
    # Initialize simulator
    print("Initializing Vibration Data Simulator...")
    simulator = VibrationSimulator(enable_logging=not args.no_logging)
    
    # Generate single sample with transformations if specified
    if args.transformations and args.visualize:
        print("\nGenerating sample with transformations...")
        
        # Generate base signal
        time_array, signal = simulator.generate_base_signal(
            sampling_rate=args.sampling_rate,
            **config['base_config']
        )
        
        # Build transformation pipeline
        transformations = []
        
        if 'amplitude' in args.transformations:
            transformations.append({
                'type': 'amplitude_scaling',
                'parameters': {'scaling_factor': 1.5}
            })
        
        if 'noise' in args.transformations:
            transformations.append({
                'type': 'frequency_noise',
                'parameters': {
                    'noise_level_percent': 3,
                    'band_low': 80,
                    'band_high': 1000
                }
            })
        
        if 'harmonic' in args.transformations:
            transformations.append({
                'type': 'harmonic_injection',
                'parameters': {
                    'fundamental_freq': config['base_config']['bpfi'],
                    'harmonic_multipliers': [2, 3, 4]
                }
            })
        
        if 'sideband' in args.transformations:
            transformations.append({
                'type': 'sideband_modulation',
                'parameters': {
                    'carrier_freq': config['base_config']['bpfi'],
                    'modulation_freq': args.shaft_speed,
                    'num_sidebands': 2
                }
            })
        
        if 'load' in args.transformations:
            transformations.append({
                'type': 'load_modulation',
                'parameters': {
                    'modulation_percent': 20,
                    'modulation_type': 'sinusoidal'
                }
            })
        
        # Apply transformations
        transformed_signal, results = simulator.apply_transformation_pipeline(
            signal, args.sampling_rate, transformations
        )
        
        # Visualize
        simulator.visualize_transformation(
            signal, transformed_signal, args.sampling_rate,
            title="Signal Transformation Pipeline"
        )
        
        print("\nTransformation Summary:")
        for result in results:
            print(f"  - {result['transformation']}")
            if 'validation' in result['metadata'] and result['metadata']['validation']:
                for key, value in result['metadata']['validation'].items():
                    if isinstance(value, (int, float)):
                        print(f"    {key}: {value:.4f}")
    
    else:
        # Generate full dataset
        print(f"\nGenerating {args.num_samples} synthetic samples...")
        
        dataset_info = simulator.generate_comprehensive_dataset(
            num_samples=args.num_samples,
            base_config=config['base_config'],
            variation_config=config['variation_config'],
            output_dir=args.output_dir
        )
        
        print(f"\nDataset generation complete!")
        print(f"  - Samples generated: {dataset_info['num_samples']}")
        print(f"  - Output directory: {args.output_dir}")
        print(f"  - Summary saved to: {args.output_dir}/dataset_summary.json")
        
        # Show sample statistics
        print("\nSample Statistics:")
        severity_counts = {}
        for sample in dataset_info['samples']:
            severity = sample['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
        
        for severity, count in sorted(severity_counts.items()):
            print(f"  - Severity {severity}: {count} samples")
    
    # Save session report if logging enabled
    if not args.no_logging and simulator.metadata_logger:
        log_path = simulator.metadata_logger.save_session()
        print(f"\nSession metadata saved to: {log_path}")


if __name__ == '__main__':
    main()
"""
Core vibration simulator that orchestrates all transformation modules
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json
import yaml

from .modules import (
    AmplitudeScaler,
    FrequencyNoiseInjector,
    HarmonicInjector,
    SidebandModulator,
    BPFIVariator,
    SpeedVariationSimulator,
    LoadModulator,
    ImpulseVariator,
    ArtifactInjector
)
from .utils import (
    SignalGenerator,
    FFTProcessor,
    SignalValidator,
    MetadataLogger
)


class VibrationSimulator:
    """
    Main vibration signal simulator with all transformation capabilities
    """
    
    def __init__(self, enable_logging: bool = True, log_dir: Optional[Path] = None):
        """
        Initialize vibration simulator
        
        Args:
            enable_logging: Whether to enable metadata logging
            log_dir: Directory for metadata logs
        """
        # Initialize metadata logger
        self.metadata_logger = MetadataLogger(log_dir) if enable_logging else None
        
        # Initialize all modules
        self.amplitude_scaler = AmplitudeScaler(self.metadata_logger)
        self.noise_injector = FrequencyNoiseInjector(self.metadata_logger)
        self.harmonic_injector = HarmonicInjector(self.metadata_logger)
        self.sideband_modulator = SidebandModulator(self.metadata_logger)
        self.bpfi_variator = BPFIVariator(self.metadata_logger)
        self.speed_simulator = SpeedVariationSimulator(self.metadata_logger)
        self.load_modulator = LoadModulator(self.metadata_logger)
        self.impulse_variator = ImpulseVariator(self.metadata_logger)
        self.artifact_injector = ArtifactInjector(self.metadata_logger)
        
        # Signal utilities
        self.signal_generator = SignalGenerator()
        self.fft_processor = FFTProcessor()
        self.signal_validator = SignalValidator()
        
        # Transformation history
        self.transformation_history = []
    
    def generate_base_signal(
        self,
        signal_type: str = 'bearing_fault',
        duration: float = 1.0,
        sampling_rate: float = 10000.0,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate base vibration signal
        
        Args:
            signal_type: Type of signal to generate
            duration: Signal duration in seconds
            sampling_rate: Sampling rate in Hz
            **kwargs: Additional parameters for signal generation
            
        Returns:
            time_array: Time values
            signal: Generated signal
        """
        if signal_type == 'bearing_fault':
            return self.signal_generator.generate_bearing_fault_signal(
                sampling_rate=sampling_rate,
                duration=duration,
                shaft_speed=kwargs.get('shaft_speed', 30.0),
                bpfi=kwargs.get('bpfi', 162.0),
                base_amplitude=kwargs.get('base_amplitude', 0.1),
                fault_amplitude=kwargs.get('fault_amplitude', 1.0),
                noise_level=kwargs.get('noise_level', 0.05)
            )
        elif signal_type == 'sine':
            from .utils.signal_generator import SignalConfig
            config = SignalConfig(
                sampling_rate=sampling_rate,
                duration=duration,
                amplitude=kwargs.get('amplitude', 1.0),
                frequency=kwargs.get('frequency', 100.0)
            )
            return self.signal_generator.generate_sine_wave(config)
        elif signal_type == 'impulse_train':
            return self.signal_generator.generate_impulse_train(
                sampling_rate=sampling_rate,
                duration=duration,
                impulse_frequency=kwargs.get('impulse_frequency', 50.0),
                impulse_amplitude=kwargs.get('impulse_amplitude', 1.0)
            )
        elif signal_type == 'multi_component':
            return self.signal_generator.generate_multi_component_signal(
                sampling_rate=sampling_rate,
                duration=duration,
                components=kwargs.get('components', [
                    {'frequency': 100, 'amplitude': 1.0},
                    {'frequency': 200, 'amplitude': 0.5}
                ])
            )
        else:
            raise ValueError(f"Unknown signal type: {signal_type}")
    
    def apply_transformation_pipeline(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        transformations: List[Dict[str, Any]],
        validate_each: bool = True
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Apply a sequence of transformations to a signal
        
        Args:
            signal: Input signal
            sampling_rate: Sampling rate in Hz
            transformations: List of transformation configurations
            validate_each: Whether to validate after each transformation
            
        Returns:
            transformed_signal: Final transformed signal
            results: List of transformation results
        """
        current_signal = signal.copy()
        results = []
        
        for transform_config in transformations:
            transform_type = transform_config.get('type')
            params = transform_config.get('parameters', {})
            
            # Apply transformation based on type
            if transform_type == 'amplitude_scaling':
                current_signal, metadata = self.amplitude_scaler.scale_signal(
                    current_signal,
                    scaling_factor=params.get('scaling_factor', 1.5),
                    sampling_rate=sampling_rate,
                    validate=validate_each
                )
                
            elif transform_type == 'frequency_noise':
                current_signal, metadata = self.noise_injector.inject_noise(
                    current_signal,
                    sampling_rate=sampling_rate,
                    noise_level_percent=params.get('noise_level_percent', 3.0),
                    band_low=params.get('band_low', 80),
                    band_high=params.get('band_high', 1000),
                    validate=validate_each
                )
                
            elif transform_type == 'harmonic_injection':
                current_signal, metadata = self.harmonic_injector.inject_harmonics(
                    current_signal,
                    sampling_rate=sampling_rate,
                    fundamental_freq=params.get('fundamental_freq', 100),
                    harmonic_multipliers=params.get('harmonic_multipliers', [2, 3, 4]),
                    validate=validate_each
                )
                
            elif transform_type == 'sideband_modulation':
                current_signal, metadata = self.sideband_modulator.add_sidebands(
                    current_signal,
                    sampling_rate=sampling_rate,
                    carrier_freq=params.get('carrier_freq', 600),
                    modulation_freq=params.get('modulation_freq', 30),
                    num_sidebands=params.get('num_sidebands', 2),
                    validate=validate_each
                )
                
            elif transform_type == 'bpfi_variation':
                current_signal, metadata = self.bpfi_variator.vary_bpfi(
                    current_signal,
                    sampling_rate=sampling_rate,
                    original_bpfi=params.get('original_bpfi', 162),
                    variation_percent=params.get('variation_percent', 1.5),
                    validate=validate_each
                )
                
            elif transform_type == 'speed_variation':
                current_signal, metadata = self.speed_simulator.simulate_speed_variation(
                    current_signal,
                    base_speed=params.get('base_speed', 30),
                    target_speed=params.get('target_speed', 40),
                    sampling_rate=sampling_rate,
                    validate=validate_each
                )
                
            elif transform_type == 'load_modulation':
                current_signal, metadata = self.load_modulator.apply_load_modulation(
                    current_signal,
                    modulation_percent=params.get('modulation_percent', 20),
                    modulation_type=params.get('modulation_type', 'sinusoidal'),
                    sampling_rate=sampling_rate,
                    validate=validate_each
                )
                
            elif transform_type == 'impulse_variation':
                current_signal, metadata = self.impulse_variator.vary_impulse_timing(
                    current_signal,
                    sampling_rate=sampling_rate,
                    nominal_frequency=params.get('nominal_frequency', 50),
                    variation_percent=params.get('variation_percent', 3),
                    variation_type=params.get('variation_type', 'random'),
                    validate=validate_each
                )
                
            elif transform_type == 'artifact_injection':
                current_signal, metadata = self.artifact_injector.inject_artifacts(
                    current_signal,
                    sampling_rate=sampling_rate,
                    artifact_type=params.get('artifact_type', 'electrical_60hz'),
                    validate=validate_each
                )
                
            else:
                raise ValueError(f"Unknown transformation type: {transform_type}")
            
            # Store result
            result = {
                'transformation': transform_type,
                'parameters': params,
                'metadata': metadata
            }
            results.append(result)
            self.transformation_history.append(result)
        
        return current_signal, results
    
    def generate_fault_progression_dataset(
        self,
        base_config: Dict[str, Any],
        progression_stages: List[Dict[str, Any]],
        sampling_rate: float = 10000.0
    ) -> Dict[str, Tuple[np.ndarray, Dict[str, Any]]]:
        """
        Generate dataset showing fault progression
        
        Args:
            base_config: Base signal configuration
            progression_stages: List of stage configurations
            sampling_rate: Sampling rate in Hz
            
        Returns:
            dataset: Dictionary of stage_name -> (signal, metadata)
        """
        dataset = {}
        
        # Generate base healthy signal
        time_array, base_signal = self.generate_base_signal(
            sampling_rate=sampling_rate,
            **base_config
        )
        
        dataset['healthy'] = (base_signal, {'stage': 'healthy', 'severity': 0})
        
        # Apply progressive transformations for each stage
        current_signal = base_signal.copy()
        
        for i, stage in enumerate(progression_stages):
            stage_name = stage.get('name', f'stage_{i+1}')
            transformations = stage.get('transformations', [])
            
            # Apply transformations
            current_signal, results = self.apply_transformation_pipeline(
                current_signal,
                sampling_rate,
                transformations
            )
            
            # Store in dataset
            dataset[stage_name] = (current_signal.copy(), {
                'stage': stage_name,
                'severity': stage.get('severity', i + 1),
                'transformations': results
            })
        
        return dataset
    
    def generate_comprehensive_dataset(
        self,
        num_samples: int = 100,
        base_config: Dict[str, Any] = None,
        variation_config: Dict[str, Any] = None,
        output_dir: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive synthetic dataset with various conditions
        
        Args:
            num_samples: Number of samples to generate
            base_config: Base signal configuration
            variation_config: Configuration for variations
            output_dir: Directory to save generated data
            
        Returns:
            dataset_info: Information about generated dataset
        """
        if base_config is None:
            base_config = {
                'signal_type': 'bearing_fault',
                'duration': 1.0,
                'shaft_speed': 30.0,
                'bpfi': 162.0
            }
        
        if variation_config is None:
            variation_config = {
                'severity_levels': [0.5, 1.0, 1.5, 2.0],
                'noise_levels': [1, 2, 3, 4],
                'speed_variations': [15, 20, 30, 40],
                'load_conditions': ['constant', 'sinusoidal', 'random']
            }
        
        generated_samples = []
        
        for i in range(num_samples):
            # Randomly select variations
            severity = np.random.choice(variation_config['severity_levels'])
            noise_level = np.random.choice(variation_config['noise_levels'])
            speed = np.random.choice(variation_config['speed_variations'])
            load_type = np.random.choice(variation_config['load_conditions'])
            
            # Generate base signal
            sampling_rate = 10000.0
            base_config_copy = base_config.copy()
            base_config_copy['shaft_speed'] = speed
            base_config_copy['bpfi'] = speed * 5.43  # Adjust BPFI for speed
            
            time_array, signal = self.generate_base_signal(
                sampling_rate=sampling_rate,
                **base_config_copy
            )
            
            # Define transformation pipeline
            transformations = [
                {
                    'type': 'amplitude_scaling',
                    'parameters': {'scaling_factor': severity}
                },
                {
                    'type': 'frequency_noise',
                    'parameters': {
                        'noise_level_percent': noise_level,
                        'band_low': 80,
                        'band_high': 1000
                    }
                },
                {
                    'type': 'load_modulation',
                    'parameters': {
                        'modulation_percent': 20,
                        'modulation_type': load_type
                    }
                }
            ]
            
            # Add harmonics for higher severity
            if severity > 1.0:
                transformations.append({
                    'type': 'harmonic_injection',
                    'parameters': {
                        'fundamental_freq': base_config_copy['bpfi'],
                        'harmonic_multipliers': [2, 3] if severity > 1.5 else [2]
                    }
                })
            
            # Apply transformations
            transformed_signal, results = self.apply_transformation_pipeline(
                signal, sampling_rate, transformations
            )
            
            # Store sample info
            sample_info = {
                'sample_id': f'sample_{i:04d}',
                'severity': severity,
                'noise_level': noise_level,
                'speed': speed,
                'load_type': load_type,
                'transformations_applied': len(transformations),
                'signal_stats': {
                    'rms': float(self.signal_validator.compute_rms(transformed_signal)),
                    'peak': float(np.max(np.abs(transformed_signal))),
                    'duration': len(transformed_signal) / sampling_rate
                }
            }
            
            # Save if output directory specified
            if output_dir:
                output_dir = Path(output_dir)
                output_dir.mkdir(exist_ok=True, parents=True)
                
                # Save signal
                signal_path = output_dir / f"{sample_info['sample_id']}.npy"
                np.save(signal_path, transformed_signal)
                
                # Save metadata
                metadata_path = output_dir / f"{sample_info['sample_id']}_metadata.json"
                with open(metadata_path, 'w') as f:
                    json.dump(sample_info, f, indent=2)
                
                sample_info['file_path'] = str(signal_path)
            
            generated_samples.append(sample_info)
        
        # Save dataset summary
        dataset_info = {
            'num_samples': num_samples,
            'base_config': base_config,
            'variation_config': variation_config,
            'samples': generated_samples
        }
        
        if output_dir:
            summary_path = output_dir / 'dataset_summary.json'
            with open(summary_path, 'w') as f:
                json.dump(dataset_info, f, indent=2)
        
        # Save session metadata if logging enabled
        if self.metadata_logger:
            self.metadata_logger.save_session()
        
        return dataset_info
    
    def visualize_transformation(
        self,
        original_signal: np.ndarray,
        transformed_signal: np.ndarray,
        sampling_rate: float,
        title: str = "Signal Transformation"
    ) -> None:
        """
        Visualize signal transformation in time and frequency domains
        
        Args:
            original_signal: Original signal
            transformed_signal: Transformed signal
            sampling_rate: Sampling rate in Hz
            title: Plot title
        """
        import matplotlib.pyplot as plt
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(title, fontsize=16)
        
        # Time domain - original
        time_array = np.arange(len(original_signal)) / sampling_rate
        axes[0, 0].plot(time_array, original_signal)
        axes[0, 0].set_title('Original Signal - Time Domain')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Amplitude (g)')
        axes[0, 0].grid(True)
        
        # Time domain - transformed
        axes[0, 1].plot(time_array, transformed_signal)
        axes[0, 1].set_title('Transformed Signal - Time Domain')
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Amplitude (g)')
        axes[0, 1].grid(True)
        
        # Frequency domain - original
        orig_freq, orig_mag = self.fft_processor.compute_fft(original_signal, sampling_rate)
        axes[1, 0].semilogy(orig_freq, orig_mag)
        axes[1, 0].set_title('Original Signal - Frequency Domain')
        axes[1, 0].set_xlabel('Frequency (Hz)')
        axes[1, 0].set_ylabel('Magnitude')
        axes[1, 0].grid(True)
        axes[1, 0].set_xlim([0, sampling_rate/2])
        
        # Frequency domain - transformed
        trans_freq, trans_mag = self.fft_processor.compute_fft(transformed_signal, sampling_rate)
        axes[1, 1].semilogy(trans_freq, trans_mag)
        axes[1, 1].set_title('Transformed Signal - Frequency Domain')
        axes[1, 1].set_xlabel('Frequency (Hz)')
        axes[1, 1].set_ylabel('Magnitude')
        axes[1, 1].grid(True)
        axes[1, 1].set_xlim([0, sampling_rate/2])
        
        plt.tight_layout()
        plt.show()
    
    def get_transformation_report(self) -> str:
        """
        Get report of all transformations applied in current session
        
        Returns:
            report: Formatted report string
        """
        if self.metadata_logger:
            return self.metadata_logger.generate_report()
        else:
            report_lines = [
                "Transformation History",
                "=====================",
                f"Total Transformations: {len(self.transformation_history)}",
                ""
            ]
            
            for i, transform in enumerate(self.transformation_history, 1):
                report_lines.extend([
                    f"{i}. {transform['transformation']}",
                    f"   Parameters: {json.dumps(transform['parameters'], indent=6)}",
                    ""
                ])
            
            return "\n".join(report_lines)
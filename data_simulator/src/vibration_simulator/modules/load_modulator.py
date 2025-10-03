"""
Module 7: Load-Based Amplitude Modulation
"""

import numpy as np
from typing import Tuple, Dict, Optional, Union
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class LoadModulator:
    """
    Simulate varying load conditions through amplitude modulation
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize load modulator
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.min_modulation = 10.0  # 10% minimum
        self.max_modulation = 30.0  # 30% maximum
    
    def apply_load_modulation(
        self,
        signal: np.ndarray,
        modulation_percent: float,
        modulation_type: str = 'constant',
        modulation_frequency: Optional[float] = None,
        sampling_rate: float = 10000.0,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Apply load-based amplitude modulation
        
        Args:
            signal: Input time-domain signal
            modulation_percent: Modulation depth (10-30%)
            modulation_type: 'constant', 'sinusoidal', 'random', or 'step'
            modulation_frequency: Frequency for sinusoidal modulation
            sampling_rate: Sampling rate in Hz
            validate: Whether to perform validation
            
        Returns:
            modulated_signal: Load-modulated signal
            metadata: Transformation metadata
        """
        # Validate modulation percent
        if not self.min_modulation <= modulation_percent <= self.max_modulation:
            raise ValueError(
                f"Modulation must be between {self.min_modulation}% "
                f"and {self.max_modulation}%"
            )
        
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Generate modulation envelope
        n_samples = len(signal)
        time_array = np.arange(n_samples) / sampling_rate
        
        if modulation_type == 'constant':
            # Constant increase in amplitude
            envelope = 1 + modulation_percent / 100
            
        elif modulation_type == 'sinusoidal':
            # Sinusoidal load variation
            if modulation_frequency is None:
                # Default to slow variation (0.5 Hz)
                modulation_frequency = 0.5
            envelope = 1 + (modulation_percent / 100) * np.sin(
                2 * np.pi * modulation_frequency * time_array
            )
            
        elif modulation_type == 'random':
            # Random load fluctuations
            # Generate smooth random variation
            from scipy.ndimage import gaussian_filter1d
            random_variation = np.random.randn(n_samples)
            # Smooth with Gaussian filter
            smooth_variation = gaussian_filter1d(random_variation, sigma=sampling_rate/20)
            # Normalize and scale
            smooth_variation = smooth_variation / np.std(smooth_variation)
            envelope = 1 + (modulation_percent / 100) * smooth_variation * 0.5
            
        elif modulation_type == 'step':
            # Step changes in load
            # Create step function with 4 load levels
            step_duration = n_samples // 4
            envelope = np.ones(n_samples)
            load_factors = [1.0, 1 + modulation_percent/200, 
                           1 + modulation_percent/100, 1 + modulation_percent/150]
            for i, factor in enumerate(load_factors):
                start_idx = i * step_duration
                end_idx = min((i + 1) * step_duration, n_samples)
                envelope[start_idx:end_idx] = factor
                
        else:
            raise ValueError(f"Unknown modulation type: {modulation_type}")
        
        # Apply modulation
        modulated_signal = signal * envelope
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                modulated_signal, sampling_rate, "time_domain_load_modulated"
            )
        
        # Validation
        validation_results = None
        if validate:
            # Compute envelope of modulated signal
            envelope_actual = SignalValidator.compute_envelope(modulated_signal)
            envelope_original = SignalValidator.compute_envelope(signal)
            
            # Average modulation depth
            if np.mean(envelope_original) > 0:
                avg_modulation = (np.mean(envelope_actual) / np.mean(envelope_original) - 1) * 100
            else:
                avg_modulation = 0
            
            # Waveform correlation
            correlation = SignalValidator.compute_correlation(signal, modulated_signal)
            
            validation_results = {
                'target_modulation_percent': modulation_percent,
                'average_modulation_percent': avg_modulation,
                'modulation_type': modulation_type,
                'envelope_min': float(np.min(envelope)),
                'envelope_max': float(np.max(envelope)),
                'envelope_mean': float(np.mean(envelope)),
                'waveform_correlation': correlation
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="LoadModulator",
                parameters={
                    'modulation_percent': modulation_percent,
                    'modulation_type': modulation_type,
                    'modulation_frequency': modulation_frequency
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'modulation_percent': modulation_percent,
            'modulation_type': modulation_type,
            'envelope_stats': {
                'min': float(np.min(envelope)),
                'max': float(np.max(envelope)),
                'mean': float(np.mean(envelope)),
                'std': float(np.std(envelope))
            },
            'validation': validation_results
        }
        
        return modulated_signal, metadata
    
    def simulate_load_profile(
        self,
        signal: np.ndarray,
        load_profile: Union[np.ndarray, str],
        sampling_rate: float = 10000.0,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Apply custom load profile to signal
        
        Args:
            signal: Input time-domain signal
            load_profile: Array of load values or predefined profile name
            sampling_rate: Sampling rate in Hz
            validate: Whether to perform validation
            
        Returns:
            modulated_signal: Signal with load profile applied
            metadata: Transformation metadata
        """
        # Predefined load profiles
        predefined_profiles = {
            'startup': lambda n: np.concatenate([
                np.linspace(0.3, 1.0, n//3),
                np.ones(2*n//3)
            ])[:n],
            'shutdown': lambda n: np.concatenate([
                np.ones(2*n//3),
                np.linspace(1.0, 0.3, n//3)
            ])[:n],
            'cyclic': lambda n: 1 + 0.2 * np.sin(np.linspace(0, 4*np.pi, n)),
            'variable': lambda n: 1 + 0.15 * np.sin(np.linspace(0, 2*np.pi, n)) + \
                                0.1 * np.sin(np.linspace(0, 6*np.pi, n))
        }
        
        n_samples = len(signal)
        
        # Get load profile
        if isinstance(load_profile, str):
            if load_profile in predefined_profiles:
                envelope = predefined_profiles[load_profile](n_samples)
            else:
                raise ValueError(f"Unknown load profile: {load_profile}")
        else:
            # Use provided array
            envelope = np.array(load_profile)
            # Interpolate to match signal length if needed
            if len(envelope) != n_samples:
                from scipy import interpolate
                x_old = np.linspace(0, 1, len(envelope))
                x_new = np.linspace(0, 1, n_samples)
                f = interpolate.interp1d(x_old, envelope, kind='linear')
                envelope = f(x_new)
        
        # Apply load profile
        modulated_signal = signal * envelope
        
        # Validation
        validation_results = None
        if validate:
            validation_results = SignalValidator.validate_amplitude_scaling(
                signal, modulated_signal, expected_factor=np.mean(envelope)
            )
        
        metadata = {
            'load_profile_type': load_profile if isinstance(load_profile, str) else 'custom',
            'envelope_stats': {
                'min': float(np.min(envelope)),
                'max': float(np.max(envelope)),
                'mean': float(np.mean(envelope)),
                'std': float(np.std(envelope))
            },
            'validation': validation_results
        }
        
        return modulated_signal, metadata
"""
Module 1: Amplitude Scaling for Fault Severity Simulation
"""

import numpy as np
from typing import Tuple, Dict, Optional
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class AmplitudeScaler:
    """
    Scale amplitude of time-domain signals to simulate different fault severities
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize amplitude scaler
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.min_scale = 0.5
        self.max_scale = 2.0
        self.resolution = 0.01
    
    def scale_signal(
        self,
        signal: np.ndarray,
        scaling_factor: float,
        sampling_rate: float = 10000.0,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Scale signal amplitude by specified factor
        
        Args:
            signal: Input time-domain signal (g-units)
            scaling_factor: Amplitude scaling factor (0.5 to 2.0)
            sampling_rate: Sampling rate in Hz
            validate: Whether to perform validation checks
            
        Returns:
            scaled_signal: Scaled time-domain signal
            metadata: Transformation metadata and validation results
        """
        # Validate scaling factor
        if not self.min_scale <= scaling_factor <= self.max_scale:
            raise ValueError(
                f"Scaling factor must be between {self.min_scale} and {self.max_scale}"
            )
        
        # Round to resolution
        scaling_factor = round(scaling_factor / self.resolution) * self.resolution
        
        # Create metadata for input signal
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Perform scaling
        scaled_signal = signal * scaling_factor
        
        # Create metadata for output signal
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                scaled_signal, sampling_rate, "time_domain_scaled"
            )
        
        # Validate if requested
        validation_results = None
        if validate:
            validation_results = SignalValidator.validate_amplitude_scaling(
                signal, scaled_signal, scaling_factor, tolerance=0.01
            )
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="AmplitudeScaler",
                parameters={'scaling_factor': scaling_factor},
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare return metadata
        metadata = {
            'scaling_factor': scaling_factor,
            'input_rms': SignalValidator.compute_rms(signal),
            'output_rms': SignalValidator.compute_rms(scaled_signal),
            'validation': validation_results
        }
        
        return scaled_signal, metadata
    
    def scale_to_target_rms(
        self,
        signal: np.ndarray,
        target_rms: float,
        sampling_rate: float = 10000.0
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Scale signal to achieve target RMS value
        
        Args:
            signal: Input time-domain signal
            target_rms: Desired RMS value in g-units
            sampling_rate: Sampling rate in Hz
            
        Returns:
            scaled_signal: Scaled signal with target RMS
            metadata: Transformation metadata
        """
        current_rms = SignalValidator.compute_rms(signal)
        
        if current_rms == 0:
            raise ValueError("Cannot scale signal with zero RMS")
        
        scaling_factor = target_rms / current_rms
        
        # Clamp to valid range
        scaling_factor = np.clip(scaling_factor, self.min_scale, self.max_scale)
        
        return self.scale_signal(signal, scaling_factor, sampling_rate)
    
    def generate_severity_variations(
        self,
        base_signal: np.ndarray,
        severity_levels: list,
        sampling_rate: float = 10000.0
    ) -> Dict[str, Tuple[np.ndarray, Dict]]:
        """
        Generate multiple severity variations of a signal
        
        Args:
            base_signal: Base time-domain signal
            severity_levels: List of scaling factors
            sampling_rate: Sampling rate in Hz
            
        Returns:
            variations: Dictionary mapping severity to (signal, metadata)
        """
        variations = {}
        
        for i, factor in enumerate(severity_levels):
            scaled_signal, metadata = self.scale_signal(
                base_signal, factor, sampling_rate
            )
            
            severity_name = f"severity_{i+1}_factor_{factor}"
            variations[severity_name] = (scaled_signal, metadata)
        
        return variations
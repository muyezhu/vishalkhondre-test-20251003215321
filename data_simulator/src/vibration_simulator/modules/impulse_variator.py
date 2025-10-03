"""
Module 8: Impulse Rate Variation for Fault Evolution
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from scipy import signal as sp_signal
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class ImpulseVariator:
    """
    Vary impulse timing to simulate fault evolution from regular to irregular
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize impulse variator
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.max_variation_percent = 5.0  # ±5% maximum variation
    
    def vary_impulse_timing(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        nominal_frequency: float,
        variation_percent: float,
        variation_type: str = 'random',
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Vary the timing of periodic impulses
        
        Args:
            signal: Input signal with periodic impulses
            sampling_rate: Sampling rate in Hz
            nominal_frequency: Nominal impulse frequency in Hz
            variation_percent: Timing variation (0-5%)
            variation_type: 'random', 'progressive', or 'cyclic'
            validate: Whether to perform validation
            
        Returns:
            varied_signal: Signal with varied impulse timing
            metadata: Transformation metadata
        """
        # Validate variation
        if not 0 <= variation_percent <= self.max_variation_percent:
            raise ValueError(
                f"Variation must be between 0% and {self.max_variation_percent}%"
            )
        
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Detect impulses in original signal
        impulse_indices = self._detect_impulses(signal, sampling_rate, nominal_frequency)
        
        if len(impulse_indices) < 2:
            # Not enough impulses detected, return original
            return signal, {'error': 'Insufficient impulses detected'}
        
        # Calculate nominal interval
        nominal_interval = sampling_rate / nominal_frequency
        
        # Generate new impulse positions based on variation type
        new_positions = []
        
        if variation_type == 'random':
            # Random jitter around nominal positions
            for i, _ in enumerate(impulse_indices):
                expected_pos = i * nominal_interval
                max_deviation = nominal_interval * variation_percent / 100
                deviation = np.random.uniform(-max_deviation, max_deviation)
                new_pos = int(expected_pos + deviation)
                if 0 <= new_pos < len(signal):
                    new_positions.append(new_pos)
                    
        elif variation_type == 'progressive':
            # Gradually increasing variation (fault progression)
            for i, _ in enumerate(impulse_indices):
                expected_pos = i * nominal_interval
                # Variation increases with time
                progress = i / len(impulse_indices)
                current_variation = variation_percent * progress
                max_deviation = nominal_interval * current_variation / 100
                deviation = np.random.uniform(-max_deviation, max_deviation)
                new_pos = int(expected_pos + deviation)
                if 0 <= new_pos < len(signal):
                    new_positions.append(new_pos)
                    
        elif variation_type == 'cyclic':
            # Cyclic variation pattern
            cycle_length = 10  # Complete cycle every 10 impulses
            for i, _ in enumerate(impulse_indices):
                expected_pos = i * nominal_interval
                # Sinusoidal variation
                phase = 2 * np.pi * i / cycle_length
                current_variation = variation_percent * np.sin(phase)
                deviation = nominal_interval * current_variation / 100
                new_pos = int(expected_pos + deviation)
                if 0 <= new_pos < len(signal):
                    new_positions.append(new_pos)
        else:
            raise ValueError(f"Unknown variation type: {variation_type}")
        
        # Extract impulse shapes from original signal
        impulse_shape = self._extract_impulse_shape(signal, impulse_indices, sampling_rate)
        
        # Reconstruct signal with varied timing
        varied_signal = np.zeros_like(signal)
        
        # Add background noise/content (non-impulsive components)
        background = self._extract_background(signal, impulse_indices, int(0.01 * sampling_rate))
        varied_signal += background
        
        # Add impulses at new positions
        for new_pos in new_positions:
            if new_pos + len(impulse_shape) <= len(varied_signal):
                varied_signal[new_pos:new_pos + len(impulse_shape)] += impulse_shape
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                varied_signal, sampling_rate, "time_domain_impulse_varied"
            )
        
        # Calculate actual intervals
        if len(new_positions) > 1:
            actual_intervals = np.diff(new_positions)
            interval_stats = {
                'mean': float(np.mean(actual_intervals)),
                'std': float(np.std(actual_intervals)),
                'min': float(np.min(actual_intervals)),
                'max': float(np.max(actual_intervals))
            }
        else:
            interval_stats = {}
        
        # Validation
        validation_results = None
        if validate:
            # Detect impulses in output
            output_impulses = self._detect_impulses(varied_signal, sampling_rate, nominal_frequency)
            
            validation_results = {
                'original_impulses': len(impulse_indices),
                'output_impulses': len(output_impulses),
                'nominal_interval': nominal_interval,
                'interval_variation_percent': (interval_stats.get('std', 0) / nominal_interval * 100) if nominal_interval > 0 else 0
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="ImpulseVariator",
                parameters={
                    'nominal_frequency': nominal_frequency,
                    'variation_percent': variation_percent,
                    'variation_type': variation_type
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'nominal_frequency': nominal_frequency,
            'variation_percent': variation_percent,
            'variation_type': variation_type,
            'impulses_detected': len(impulse_indices),
            'impulses_generated': len(new_positions),
            'interval_stats': interval_stats,
            'validation': validation_results
        }
        
        return varied_signal, metadata
    
    def _detect_impulses(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        expected_frequency: float
    ) -> np.ndarray:
        """
        Detect impulse locations in signal
        
        Args:
            signal: Input signal
            sampling_rate: Sampling rate
            expected_frequency: Expected impulse frequency
            
        Returns:
            impulse_indices: Array of impulse positions
        """
        # Use envelope detection
        envelope = SignalValidator.compute_envelope(signal)
        
        # Find peaks in envelope
        min_distance = int(0.8 * sampling_rate / expected_frequency)  # 80% of expected interval
        peaks, _ = sp_signal.find_peaks(
            envelope,
            height=np.mean(envelope) + np.std(envelope),
            distance=min_distance
        )
        
        return peaks
    
    def _extract_impulse_shape(
        self,
        signal: np.ndarray,
        impulse_indices: np.ndarray,
        sampling_rate: float
    ) -> np.ndarray:
        """
        Extract average impulse shape from signal
        
        Args:
            signal: Input signal
            impulse_indices: Detected impulse positions
            sampling_rate: Sampling rate
            
        Returns:
            impulse_shape: Average impulse waveform
        """
        # Define impulse window (e.g., 10ms)
        window_duration = 0.01  # seconds
        window_samples = int(window_duration * sampling_rate)
        half_window = window_samples // 2
        
        impulse_shapes = []
        
        for idx in impulse_indices:
            start = max(0, idx - half_window)
            end = min(len(signal), idx + half_window)
            
            if end - start == window_samples:
                impulse_shapes.append(signal[start:end])
        
        if impulse_shapes:
            # Return average shape
            return np.mean(impulse_shapes, axis=0)
        else:
            # Return a synthetic impulse
            t = np.linspace(0, window_duration, window_samples)
            return np.exp(-1000 * t) * np.sin(2 * np.pi * 1000 * t)
    
    def _extract_background(
        self,
        signal: np.ndarray,
        impulse_indices: np.ndarray,
        window_samples: int
    ) -> np.ndarray:
        """
        Extract background signal (non-impulsive components)
        
        Args:
            signal: Input signal
            impulse_indices: Impulse positions
            window_samples: Samples to exclude around each impulse
            
        Returns:
            background: Background signal
        """
        background = signal.copy()
        
        # Zero out regions around impulses
        half_window = window_samples // 2
        for idx in impulse_indices:
            start = max(0, idx - half_window)
            end = min(len(signal), idx + half_window)
            background[start:end] = 0
        
        # Interpolate zeroed regions
        non_zero_idx = np.where(background != 0)[0]
        if len(non_zero_idx) > 1:
            from scipy import interpolate
            f = interpolate.interp1d(
                non_zero_idx,
                background[non_zero_idx],
                kind='linear',
                fill_value=0,
                bounds_error=False
            )
            background = f(np.arange(len(signal)))
        
        return background
"""
Module 6: Speed Variation Simulation
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from ..utils.signal_generator import SignalGenerator
from ..utils.fft_processor import FFTProcessor
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class SpeedVariationSimulator:
    """
    Simulate vibration signals at different operating speeds
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize speed variation simulator
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.bearing_constants = {
            'bpfi_factor': 5.43,  # Typical BPFI = shaft_speed * 5.43
            'bpfo_factor': 3.57,  # Typical BPFO = shaft_speed * 3.57
            'bsf_factor': 2.32,   # Typical BSF = shaft_speed * 2.32
            'ftf_factor': 0.40    # Typical FTF = shaft_speed * 0.40
        }
    
    def simulate_speed_variation(
        self,
        base_signal: np.ndarray,
        base_speed: float,
        target_speed: float,
        sampling_rate: float,
        method: str = 'frequency_scaling',
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Transform signal to simulate different operating speed
        
        Args:
            base_signal: Signal at base speed
            base_speed: Base shaft speed in Hz
            target_speed: Target shaft speed in Hz
            sampling_rate: Sampling rate in Hz
            method: 'frequency_scaling' or 'resampling'
            validate: Whether to perform validation
            
        Returns:
            speed_varied_signal: Signal at target speed
            metadata: Transformation metadata
        """
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                base_signal, sampling_rate, "time_domain"
            )
        
        speed_ratio = target_speed / base_speed
        
        if method == 'frequency_scaling':
            # Scale frequencies in frequency domain
            frequencies, magnitude = FFTProcessor.compute_fft(base_signal, sampling_rate)
            phase = np.angle(np.fft.fft(base_signal)[:len(frequencies)])
            
            # Create new spectrum with scaled frequencies
            new_magnitude = np.zeros_like(magnitude)
            new_phase = np.zeros_like(phase)
            
            for i, freq in enumerate(frequencies):
                if freq > 0:  # Skip DC
                    new_freq = freq * speed_ratio
                    if new_freq < sampling_rate / 2:
                        new_idx = np.argmin(np.abs(frequencies - new_freq))
                        new_magnitude[new_idx] += magnitude[i]
                        new_phase[new_idx] = phase[i]
            
            # Reconstruct signal
            n_samples = len(base_signal)
            fft_complex = FFTProcessor.create_complex_fft_from_spectrum(
                frequencies, new_magnitude, new_phase, n_samples
            )
            speed_varied_signal = FFTProcessor.compute_ifft(fft_complex, sampling_rate)
            
        elif method == 'resampling':
            # Resample signal to simulate speed change
            from scipy import signal as sp_signal
            
            # Calculate new number of samples
            new_length = int(len(base_signal) / speed_ratio)
            speed_varied_signal = sp_signal.resample(base_signal, new_length)
            
            # Pad or truncate to original length
            if len(speed_varied_signal) < len(base_signal):
                speed_varied_signal = np.pad(
                    speed_varied_signal,
                    (0, len(base_signal) - len(speed_varied_signal)),
                    mode='constant'
                )
            else:
                speed_varied_signal = speed_varied_signal[:len(base_signal)]
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Ensure same length
        speed_varied_signal = speed_varied_signal[:len(base_signal)]
        
        # Calculate expected frequency shifts
        frequency_shifts = {}
        for component, factor in self.bearing_constants.items():
            base_freq = base_speed * factor
            target_freq = target_speed * factor
            frequency_shifts[component] = {
                'base_freq': base_freq,
                'target_freq': target_freq,
                'shift_ratio': speed_ratio
            }
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                speed_varied_signal, sampling_rate, "time_domain_speed_varied"
            )
        
        # Validation
        validation_results = None
        if validate:
            # Compare spectra
            base_freqs, base_mag = FFTProcessor.compute_fft(base_signal, sampling_rate)
            new_freqs, new_mag = FFTProcessor.compute_fft(speed_varied_signal, sampling_rate)
            
            # Find dominant peaks
            base_peaks_freq, _ = FFTProcessor.find_peaks(base_freqs, base_mag, num_peaks=5)
            new_peaks_freq, _ = FFTProcessor.find_peaks(new_freqs, new_mag, num_peaks=5)
            
            validation_results = {
                'speed_ratio': speed_ratio,
                'base_dominant_freqs': base_peaks_freq.tolist(),
                'new_dominant_freqs': new_peaks_freq.tolist(),
                'method': method
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="SpeedVariationSimulator",
                parameters={
                    'base_speed': base_speed,
                    'target_speed': target_speed,
                    'speed_ratio': speed_ratio,
                    'method': method
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'base_speed': base_speed,
            'target_speed': target_speed,
            'speed_ratio': speed_ratio,
            'frequency_shifts': frequency_shifts,
            'method': method,
            'validation': validation_results
        }
        
        return speed_varied_signal, metadata
    
    def generate_multi_speed_dataset(
        self,
        duration: float,
        sampling_rate: float,
        speeds: List[float],
        fault_type: str = 'bpfi',
        fault_severity: float = 1.0,
        validate: bool = True
    ) -> Dict[str, Tuple[np.ndarray, Dict]]:
        """
        Generate synthetic signals at multiple speeds
        
        Args:
            duration: Signal duration in seconds
            sampling_rate: Sampling rate in Hz
            speeds: List of shaft speeds in Hz
            fault_type: Type of fault ('bpfi', 'bpfo', 'bsf', 'ftf')
            fault_severity: Fault amplitude
            validate: Whether to validate
            
        Returns:
            dataset: Dictionary of speed -> (signal, metadata)
        """
        if fault_type not in self.bearing_constants:
            raise ValueError(f"Unknown fault type: {fault_type}")
        
        dataset = {}
        
        for speed in speeds:
            # Calculate fault frequency
            fault_freq = speed * self.bearing_constants[f'{fault_type}_factor']
            
            # Generate bearing fault signal
            time_array, signal = SignalGenerator.generate_bearing_fault_signal(
                sampling_rate=sampling_rate,
                duration=duration,
                shaft_speed=speed,
                bpfi=fault_freq if fault_type == 'bpfi' else 0,
                base_amplitude=0.1,
                fault_amplitude=fault_severity,
                noise_level=0.05
            )
            
            # Create metadata
            metadata = {
                'shaft_speed': speed,
                'fault_type': fault_type,
                'fault_frequency': fault_freq,
                'fault_severity': fault_severity,
                'duration': duration,
                'sampling_rate': sampling_rate
            }
            
            # Add validation if requested
            if validate:
                frequencies, magnitude = FFTProcessor.compute_fft(signal, sampling_rate)
                peaks_freq, peaks_mag = FFTProcessor.find_peaks(
                    frequencies, magnitude, num_peaks=10
                )
                
                # Check if fault frequency is detected
                fault_detected = False
                if len(peaks_freq) > 0:
                    closest_peak_idx = np.argmin(np.abs(peaks_freq - fault_freq))
                    if abs(peaks_freq[closest_peak_idx] - fault_freq) < 5:
                        fault_detected = True
                
                metadata['validation'] = {
                    'fault_frequency_detected': fault_detected,
                    'detected_peaks': peaks_freq.tolist()
                }
            
            speed_key = f"speed_{speed}Hz"
            dataset[speed_key] = (signal, metadata)
        
        return dataset
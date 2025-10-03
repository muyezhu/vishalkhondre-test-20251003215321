"""
Module 9: Complex Artifact Injection for Robustness Testing
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from ..utils.fft_processor import FFTProcessor
from ..utils.validator import SignalValidator
from ..utils.metadata_logger import MetadataLogger


class ArtifactInjector:
    """
    Inject realistic artifacts and weak components for robustness testing
    """
    
    def __init__(self, metadata_logger: Optional[MetadataLogger] = None):
        """
        Initialize artifact injector
        
        Args:
            metadata_logger: Optional metadata logger instance
        """
        self.metadata_logger = metadata_logger
        self.common_artifacts = {
            'electrical_60hz': {'frequencies': [60, 120, 180], 'amplitudes': [0.1, 0.05, 0.02]},
            'electrical_50hz': {'frequencies': [50, 100, 150], 'amplitudes': [0.1, 0.05, 0.02]},
            'structural_resonance': {'frequencies': [850, 1700], 'amplitudes': [0.15, 0.08]},
            'aliasing': {'frequencies': [4800, 4900], 'amplitudes': [0.05, 0.05]},
            'mechanical_looseness': {'frequencies': [0.5, 1.0, 1.5], 'amplitudes': [0.2, 0.1, 0.05]}
        }
    
    def inject_artifacts(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        artifact_type: Optional[str] = None,
        custom_artifacts: Optional[List[Dict]] = None,
        relative_amplitude: bool = True,
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject artifacts into signal
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            artifact_type: Predefined artifact type or None for custom
            custom_artifacts: List of dicts with 'frequency' and 'amplitude'
            relative_amplitude: If True, amplitudes are relative to signal RMS
            validate: Whether to perform validation
            
        Returns:
            signal_with_artifacts: Signal containing artifacts
            metadata: Transformation metadata
        """
        # Create input metadata
        input_metadata = None
        if self.metadata_logger:
            input_metadata = self.metadata_logger.create_signal_metadata(
                signal, sampling_rate, "time_domain"
            )
        
        # Get artifact configuration
        if artifact_type and artifact_type in self.common_artifacts:
            artifact_config = self.common_artifacts[artifact_type]
            artifacts_to_add = [
                {'frequency': f, 'amplitude': a}
                for f, a in zip(artifact_config['frequencies'], artifact_config['amplitudes'])
            ]
        elif custom_artifacts:
            artifacts_to_add = custom_artifacts
        else:
            raise ValueError("Must specify either artifact_type or custom_artifacts")
        
        # Calculate reference amplitude if using relative
        if relative_amplitude:
            signal_rms = SignalValidator.compute_rms(signal)
        else:
            signal_rms = 1.0
        
        # Compute FFT
        frequencies, magnitude = FFTProcessor.compute_fft(signal, sampling_rate)
        phase = np.angle(np.fft.fft(signal)[:len(frequencies)])
        
        # Store original for validation
        original_magnitude = magnitude.copy()
        
        # Inject each artifact
        injected_artifacts = []
        for artifact in artifacts_to_add:
            freq = artifact['frequency']
            amp = artifact['amplitude'] * signal_rms
            
            # Skip if frequency exceeds Nyquist
            if freq >= sampling_rate / 2:
                continue
            
            # Find closest frequency bin
            freq_idx = np.argmin(np.abs(frequencies - freq))
            actual_freq = frequencies[freq_idx]
            
            # Add artifact (combine with existing content)
            magnitude[freq_idx] = np.sqrt(magnitude[freq_idx]**2 + amp**2)
            
            injected_artifacts.append({
                'target_frequency': freq,
                'actual_frequency': actual_freq,
                'amplitude': amp,
                'relative_amplitude': artifact['amplitude'] if relative_amplitude else amp/signal_rms
            })
        
        # Reconstruct time-domain signal
        n_samples = len(signal)
        fft_complex = FFTProcessor.create_complex_fft_from_spectrum(
            frequencies, magnitude, phase, n_samples
        )
        signal_with_artifacts = FFTProcessor.compute_ifft(fft_complex, sampling_rate)
        
        # Ensure same length
        signal_with_artifacts = signal_with_artifacts[:len(signal)]
        
        # Create output metadata
        output_metadata = None
        if self.metadata_logger:
            output_metadata = self.metadata_logger.create_signal_metadata(
                signal_with_artifacts, sampling_rate, "time_domain_artifacts"
            )
        
        # Validation
        validation_results = None
        if validate:
            # Check power increase
            original_power = np.sum(original_magnitude**2)
            new_power = np.sum(magnitude**2)
            power_increase_percent = (new_power / original_power - 1) * 100 if original_power > 0 else 0
            
            # Verify artifacts are present
            artifacts_verified = 0
            for artifact in injected_artifacts:
                idx = np.argmin(np.abs(frequencies - artifact['actual_frequency']))
                if magnitude[idx] > original_magnitude[idx] * 1.1:  # At least 10% increase
                    artifacts_verified += 1
            
            validation_results = {
                'artifacts_injected': len(injected_artifacts),
                'artifacts_verified': artifacts_verified,
                'power_increase_percent': power_increase_percent,
                'dominant_frequency_preserved': self._check_dominant_preserved(
                    original_magnitude, magnitude, frequencies
                )
            }
        
        # Log transformation
        if self.metadata_logger and input_metadata and output_metadata:
            self.metadata_logger.log_transformation(
                module_name="ArtifactInjector",
                parameters={
                    'artifact_type': artifact_type,
                    'num_artifacts': len(artifacts_to_add),
                    'relative_amplitude': relative_amplitude
                },
                input_metadata=input_metadata,
                output_metadata=output_metadata,
                validation_results=validation_results
            )
        
        # Prepare metadata
        metadata = {
            'artifact_type': artifact_type or 'custom',
            'injected_artifacts': injected_artifacts,
            'signal_rms': signal_rms,
            'validation': validation_results
        }
        
        return signal_with_artifacts, metadata
    
    def inject_complex_scenario(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        scenario: str = 'industrial',
        validate: bool = True
    ) -> Tuple[np.ndarray, Dict[str, any]]:
        """
        Inject complex real-world scenario artifacts
        
        Args:
            signal: Input time-domain signal
            sampling_rate: Sampling rate in Hz
            scenario: Predefined scenario name
            validate: Whether to perform validation
            
        Returns:
            complex_signal: Signal with complex artifacts
            metadata: Transformation metadata
        """
        scenarios = {
            'industrial': {
                'electrical': {'frequencies': [60, 120], 'amplitudes': [0.08, 0.04]},
                'mechanical': {'frequencies': [25, 50], 'amplitudes': [0.05, 0.03]},
                'structural': {'frequencies': [750], 'amplitudes': [0.1]},
                'random_peaks': 3  # Number of random weak peaks
            },
            'laboratory': {
                'electrical': {'frequencies': [50, 100], 'amplitudes': [0.05, 0.02]},
                'calibration': {'frequencies': [1000], 'amplitudes': [0.03]},
                'random_peaks': 1
            },
            'field': {
                'electrical': {'frequencies': [60], 'amplitudes': [0.15]},
                'environmental': {'frequencies': [5, 10], 'amplitudes': [0.2, 0.1]},
                'structural': {'frequencies': [850, 1700], 'amplitudes': [0.12, 0.06]},
                'random_peaks': 5
            }
        }
        
        if scenario not in scenarios:
            raise ValueError(f"Unknown scenario: {scenario}")
        
        scenario_config = scenarios[scenario]
        cumulative_signal = signal.copy()
        all_artifacts = []
        
        # Add each artifact group
        for artifact_name, artifact_data in scenario_config.items():
            if artifact_name == 'random_peaks':
                # Add random weak peaks
                num_peaks = artifact_data
                random_freqs = np.random.uniform(100, 2000, num_peaks)
                random_amps = np.random.uniform(0.02, 0.08, num_peaks)
                
                for freq, amp in zip(random_freqs, random_amps):
                    cumulative_signal, _ = self.inject_artifacts(
                        cumulative_signal,
                        sampling_rate,
                        custom_artifacts=[{'frequency': freq, 'amplitude': amp}],
                        relative_amplitude=True,
                        validate=False
                    )
                    all_artifacts.append({
                        'type': 'random',
                        'frequency': freq,
                        'amplitude': amp
                    })
            else:
                # Add predefined artifacts
                artifacts = [
                    {'frequency': f, 'amplitude': a}
                    for f, a in zip(artifact_data['frequencies'], artifact_data['amplitudes'])
                ]
                cumulative_signal, _ = self.inject_artifacts(
                    cumulative_signal,
                    sampling_rate,
                    custom_artifacts=artifacts,
                    relative_amplitude=True,
                    validate=False
                )
                for artifact in artifacts:
                    artifact['type'] = artifact_name
                    all_artifacts.append(artifact)
        
        # Validation
        validation_results = None
        if validate:
            # Compare spectra
            orig_freq, orig_mag = FFTProcessor.compute_fft(signal, sampling_rate)
            new_freq, new_mag = FFTProcessor.compute_fft(cumulative_signal, sampling_rate)
            
            # Check complexity increase
            orig_peaks, _ = FFTProcessor.find_peaks(orig_freq, orig_mag, num_peaks=20)
            new_peaks, _ = FFTProcessor.find_peaks(new_freq, new_mag, num_peaks=20)
            
            validation_results = {
                'scenario': scenario,
                'artifacts_added': len(all_artifacts),
                'original_peaks': len(orig_peaks),
                'new_peaks': len(new_peaks),
                'complexity_increase': len(new_peaks) - len(orig_peaks)
            }
        
        metadata = {
            'scenario': scenario,
            'all_artifacts': all_artifacts,
            'validation': validation_results
        }
        
        return cumulative_signal, metadata
    
    def _check_dominant_preserved(
        self,
        original_magnitude: np.ndarray,
        new_magnitude: np.ndarray,
        frequencies: np.ndarray
    ) -> bool:
        """
        Check if dominant frequencies are preserved
        
        Args:
            original_magnitude: Original spectrum
            new_magnitude: New spectrum
            frequencies: Frequency array
            
        Returns:
            preserved: Whether dominant frequencies are preserved
        """
        # Find top 3 peaks in original
        orig_peaks_idx = np.argsort(original_magnitude)[-3:]
        
        # Check if they're still dominant in new spectrum
        for idx in orig_peaks_idx:
            # Check if magnitude increased by less than 50%
            if new_magnitude[idx] < original_magnitude[idx] * 0.8:
                return False
        
        return True
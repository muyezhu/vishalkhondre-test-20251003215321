"""
Tests for Amplitude Scaler module
"""

import numpy as np
import pytest
from vibration_simulator.modules import AmplitudeScaler
from vibration_simulator.utils import SignalValidator, SignalGenerator


class TestAmplitudeScaler:
    """Test amplitude scaling functionality"""
    
    @pytest.fixture
    def scaler(self):
        """Create amplitude scaler instance"""
        return AmplitudeScaler()
    
    @pytest.fixture
    def test_signal(self):
        """Generate test signal"""
        generator = SignalGenerator()
        _, signal = generator.generate_sine_wave(
            generator.SignalConfig(
                sampling_rate=10000,
                duration=1.0,
                amplitude=1.0,
                frequency=100
            )
        )
        return signal
    
    def test_basic_scaling(self, scaler, test_signal):
        """Test basic amplitude scaling"""
        scaling_factor = 1.5
        scaled_signal, metadata = scaler.scale_signal(
            test_signal, 
            scaling_factor=scaling_factor,
            validate=True
        )
        
        # Check RMS scaling
        original_rms = SignalValidator.compute_rms(test_signal)
        scaled_rms = SignalValidator.compute_rms(scaled_signal)
        
        assert np.isclose(scaled_rms, original_rms * scaling_factor, rtol=0.01)
        assert metadata['validation']['within_tolerance']
        assert metadata['validation']['shape_preserved']
    
    def test_scaling_limits(self, scaler, test_signal):
        """Test scaling factor limits"""
        # Test below minimum
        with pytest.raises(ValueError):
            scaler.scale_signal(test_signal, scaling_factor=0.3)
        
        # Test above maximum
        with pytest.raises(ValueError):
            scaler.scale_signal(test_signal, scaling_factor=2.5)
    
    def test_scale_to_target_rms(self, scaler, test_signal):
        """Test scaling to target RMS"""
        target_rms = 2.0
        scaled_signal, metadata = scaler.scale_to_target_rms(
            test_signal,
            target_rms=target_rms
        )
        
        actual_rms = SignalValidator.compute_rms(scaled_signal)
        assert np.isclose(actual_rms, target_rms, rtol=0.01)
    
    def test_generate_severity_variations(self, scaler, test_signal):
        """Test generation of multiple severity levels"""
        severity_levels = [0.5, 1.0, 1.5, 2.0]
        variations = scaler.generate_severity_variations(
            test_signal,
            severity_levels=severity_levels
        )
        
        assert len(variations) == len(severity_levels)
        
        for severity_name, (signal, metadata) in variations.items():
            assert 'scaling_factor' in metadata
            assert 'validation' in metadata
    
    def test_waveform_preservation(self, scaler, test_signal):
        """Test that waveform shape is preserved"""
        scaling_factor = 1.75
        scaled_signal, metadata = scaler.scale_signal(
            test_signal,
            scaling_factor=scaling_factor
        )
        
        # Check correlation
        correlation = SignalValidator.compute_correlation(test_signal, scaled_signal)
        assert correlation > 0.95
        
        # Check that only amplitude changed, not frequency content
        from vibration_simulator.utils import FFTProcessor
        freq1, mag1 = FFTProcessor.compute_fft(test_signal, 10000)
        freq2, mag2 = FFTProcessor.compute_fft(scaled_signal, 10000)
        
        # Find peaks
        peak_idx1 = np.argmax(mag1)
        peak_idx2 = np.argmax(mag2)
        
        # Same peak frequency
        assert freq1[peak_idx1] == freq2[peak_idx2]
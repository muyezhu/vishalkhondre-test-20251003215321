import numpy as np
import pytest
from src.synthetic_data_simulator.impulse_rate_variation import vary_impulse_rate
from scipy.signal import find_peaks

@pytest.fixture
def periodic_impulses():
    """Generate a signal with periodic impulses."""
    fs = 10000
    signal_len = 1 * fs  # 1 second long signal
    signal = np.zeros(signal_len)
    impulse_interval_ms = 10  # 10 ms interval
    impulse_interval_samples = int(impulse_interval_ms / 1000 * fs)
    
    for i in range(impulse_interval_samples, signal_len, impulse_interval_samples):
        signal[i] = 1.0  # Simple spike impulse
        
    return signal, impulse_interval_samples

def test_impulse_rate_variation_jitter(periodic_impulses):
    """Test that inter-impulse intervals show the expected jitter."""
    signal, interval_samples = periodic_impulses
    variation_percent = 5.0
    max_jitter = int(interval_samples * variation_percent / 100.0)
    
    varied_signal = vary_impulse_rate(signal, variation_percent, interval_samples)
    
    peaks, _ = find_peaks(varied_signal, height=0.5)
    
    assert len(peaks) > 2, "Not enough peaks were found to test jitter."
    
    intervals = np.diff(peaks)
    
    # The intervals should not be perfectly periodic anymore
    assert not np.all(intervals == interval_samples)
    
    # The deviation from the ideal interval should be within the max_jitter
    # The ideal interval between peak `i` and `i-1` is `peaks[0] + i*interval - (peaks[0] + (i-1)*interval)`
    # The actual interval is `peaks[i] - peaks[i-1]`.
    # The deviation is not simply bounded by `max_jitter` because jitter can accumulate.
    # The position of peak `i` is `p_i = p_0 + i*T + sum(jitter_k for k=1..i)`
    # `p_i - p_{i-1} = T + jitter_i - jitter_{i-1}`.
    # The difference of two uniform variables in [-m, m] is a triangular distribution in [-2m, 2m].
    # So the interval difference can be up to 2 * max_jitter from the mean.
    
    # Let's check if the positions of the peaks are within the expected range around their ideal periodic locations.
    ideal_peak_locations = [peaks[0] + i * interval_samples for i in range(len(peaks))]
    
    for i in range(1, len(peaks)):
        deviation = peaks[i] - ideal_peak_locations[i]
        # This check is flawed because the random walk can go beyond max_jitter.
        # A better check is on the intervals themselves.
        # The interval between two peaks is T + jitter_i. The jitter is on the position, not the interval.
        # Let's re-read the implementation. `new_pos = ideal_next_pos + shift`.
        # `ideal_next_pos = peaks[0] + i * impulse_interval_samples`.
        # So the position of peak `i` is `p_i = p_0 + i*T + shift_i`.
        # And `p_{i-1} = p_0 + (i-1)*T + shift_{i-1}`.
        # The interval is `p_i - p_{i-1} = T + shift_i - shift_{i-1}`.
        # The difference of two random variables from [-m, m] is in [-2m, 2m].
        max_interval_deviation = 2 * max_jitter
        
    intervals = np.diff(peaks)
    deviations = np.abs(intervals - interval_samples)
    assert np.all(deviations <= max_interval_deviation)
    # And the average interval should be close to the original.
    assert np.isclose(np.mean(intervals), interval_samples, atol=max_jitter)


def test_periodicity_is_detectable(periodic_impulses):
    """Test that the overall periodicity is still detectable."""
    signal, interval_samples = periodic_impulses
    variation_percent = 5.0
    
    varied_signal = vary_impulse_rate(signal, variation_percent, interval_samples)
    
    # The average interval between impulses should be close to the original.
    peaks, _ = find_peaks(varied_signal, height=0.5)
    intervals = np.diff(peaks)
    
    assert np.isclose(np.mean(intervals), interval_samples, rtol=0.1)

def test_invalid_inputs(periodic_impulses):
    """Test that invalid inputs raise ValueErrors."""
    signal, interval_samples = periodic_impulses
    with pytest.raises(ValueError):
        vary_impulse_rate(signal, -5.0, interval_samples)
    with pytest.raises(ValueError):
        vary_impulse_rate(signal, 105.0, interval_samples)
    with pytest.raises(ValueError):
        vary_impulse_rate(signal, 5.0, -100)

def test_no_impulses(periodic_impulses):
    """Test a signal with no impulses."""
    zero_signal = np.zeros(1000)
    varied_signal = vary_impulse_rate(zero_signal, 5.0, 100)
    assert np.all(varied_signal == 0)
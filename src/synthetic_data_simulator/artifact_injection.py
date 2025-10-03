import numpy as np

def inject_artifacts(
    signal: np.ndarray,
    weak_frequencies: list,
    sampling_rate: int,
    artifact_amplitude_percent: float = 5.0
) -> np.ndarray:
    """
    Adds weak, unrelated frequency components to a signal.

    Args:
        signal (np.ndarray): The input time-domain signal.
        weak_frequencies (list): A list of frequencies (in Hz) to add as weak artifacts.
        sampling_rate (int): The sampling rate of the signal.
        artifact_amplitude_percent (float): The amplitude of the artifacts as a percentage of the dominant signal component.

    Returns:
        np.ndarray: The signal with added artifacts.
    """
    if not (0 <= artifact_amplitude_percent <= 100):
        raise ValueError("Artifact amplitude percentage must be between 0 and 100.")

    if len(weak_frequencies) == 0:
        return signal.copy()

    # Find the dominant frequency component in the original signal
    fft_signal = np.fft.rfft(signal)
    dominant_peak_amplitude = np.max(np.abs(fft_signal))

    if dominant_peak_amplitude == 0:
        # If the signal is zero, we can't determine artifact amplitude.
        # We could add them with a default small amplitude, but for now, we do nothing.
        return signal.copy()

    artifact_amplitude = dominant_peak_amplitude * (artifact_amplitude_percent / 100.0)
    
    # Convert artifact amplitude from frequency domain to time domain amplitude
    # An FFT peak of A corresponds to a sine wave of amplitude 2*A/N
    # Let's define the artifact amplitude in the time domain directly, relative to the signal's max amplitude
    max_signal_amplitude = np.max(np.abs(signal))
    time_domain_artifact_amplitude = max_signal_amplitude * (artifact_amplitude_percent / 100.0)


    t = np.arange(len(signal)) / sampling_rate
    composite_signal = signal.copy()

    for freq in weak_frequencies:
        if freq > sampling_rate / 2:
            continue
        artifact_signal = time_domain_artifact_amplitude * np.sin(2 * np.pi * freq * t)
        composite_signal += artifact_signal

    return composite_signal
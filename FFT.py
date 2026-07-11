import numpy as np
import pandas as pd
window_size = 512
overlap = 0.80
step_size = int(window_size * (1 - overlap))
print("Step Size:", step_size)
def create_windows(df, window_size=512, step_size=102):
    signal = df.values
    num_samples, num_channels = signal.shape
    windows = []
    for start in range(0, num_samples - window_size + 1, step_size):
        end = start + window_size
        windows.append(signal[start:end])
    return np.array(windows)
df_sez_windows = create_windows(df_sez_filtered, window_size, step_size)
df_sez_v_windows = create_windows(df_sez_v_filtered, window_size, step_size)
df_n_sez_windows = create_windows(df_n_sez_filtered, window_size, step_size)
df_n_sez_v_windows = create_windows(df_n_sez_v_filtered, window_size, step_size)

fs = 512          
n_fft = 512       

def compute_fft(windowed_data, fs=512, n_fft=512):
    fft_coefficients = np.fft.fft(
        windowed_data,
        n=n_fft,
        axis=1          
    )
    magnitude = np.abs(fft_coefficients)
    phase = np.angle(fft_coefficients)
    frequencies = np.fft.fftfreq(n_fft, d=1/fs)
    return fft_coefficients, magnitude, phase, frequencies
df_sez_fft, df_sez_magnitude, df_sez_phase, df_sez_frequencies = compute_fft(
    df_sez_windows, fs, n_fft
)
df_sez_v_fft, df_sez_v_magnitude, df_sez_v_phase, df_sez_v_frequencies = compute_fft(
    df_sez_v_windows, fs, n_fft
)
df_n_sez_fft, df_n_sez_magnitude, df_n_sez_phase, df_n_sez_frequencies = compute_fft(
    df_n_sez_windows, fs, n_fft
)
df_n_sez_v_fft, df_n_sez_v_magnitude, df_n_sez_v_phase, df_n_sez_v_frequencies = compute_fft(
    df_n_sez_v_windows, fs, n_fft
)

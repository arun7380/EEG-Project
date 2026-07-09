import pandas as pd
from scipy.signal import butter, filtfilt
lowcut = 13
highcut = 100
fs = 512
order = 2
nyquist = 0.5 * fs
low = lowcut / nyquist
high = highcut / nyquist
b, a = butter(order, [low, high], btype='band')

def bandpass_filter_dataframe(df, b, a, padlen=15):
    df_filtered = df.copy()
    for col in df.columns:
        df_filtered[col] = filtfilt(b, a, df[col].values, padlen=padlen)
    return df_filtered
df_sez_filtered = bandpass_filter_dataframe(df_sez, b, a)
df_sez_v_filtered = bandpass_filter_dataframe(df_sez_v, b, a)
df_n_sez_filtered = bandpass_filter_dataframe(df_n_sez, b, a)
df_n_sez_v_filtered = bandpass_filter_dataframe(df_n_sez_v, b, a)

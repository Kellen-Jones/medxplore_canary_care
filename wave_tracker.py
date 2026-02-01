#!/usr/bin/env python
# coding: utf-8

# In[2]:


#importing all files
from scipy.signal import welch
import pandas as pd
import numpy as np


# In[1]:


df = pd.read_csv("C:\\Users\\kelle\\Downloads\\EEG_Eye_State.csv")

# Drop any non-EEG columns
if 'eyeDetection' in df.columns:
    df = df.drop(['eyeDetection'], axis=1)

print(df.columns.tolist())


# In[3]:


left_hemi = [df['AF3'], df['F3'], df['F7'], df['T7'], df['FC5'], df['P7'], df['O1']]
right_hemi = [df['O2'], df['P8'], df['T8'], df['FC6'], df['F4'], df['F8'], df['AF4']]


# In[4]:


def bandpower_window(signal, sfreq, fmin, fmax):
    f, psd = welch(signal, fs=sfreq, nperseg=len(signal))
    return psd[(f >= fmin) & (f <= fmax)].mean()

sfreq = 128  # your EEG sampling rate
window = 1.0  # seconds
step = window / 2  # 50% overlap
alpha_powers = []

num_samples = len(df['AF3'])

for start_sec in np.arange(0, num_samples/sfreq - window, step):
    start_idx = int(start_sec * sfreq)
    stop_idx = start_idx + int(window * sfreq)
    
    values = np.array([
        bandpower_window(df[ch].iloc[start_idx:stop_idx].values, sfreq, 8, 12)
        for ch in df.columns
    ])
    
    alpha_powers.append(values.mean())  # mean across channels

alpha_powers = np.array(alpha_powers)


# In[6]:


def compute_bandpower(df, fmin, fmax, leads=None, sfreq=128, window=1.0, step_fraction=0.5):
    """
    Compute band power from ECG data.
    
    Parameters:
    -----------
    df : pandas DataFrame
        ECG data with channels as columns
    fmin : float
        Minimum frequency for band power
    fmax : float
        Maximum frequency for band power
    leads : list or None
        List of lead/channel names to use (e.g., ['ECG_II', 'ECG_V5'])
        If None, uses all columns
    sfreq : float
        Sampling frequency in Hz
    window : float
        Window size in seconds
    step_fraction : float
        Step size as fraction of window (0.5 = 50% overlap)
    
    Returns:
    --------
    np.array : Band power values for each window
    """
    # Use specified leads or default to all columns
    if leads is None:
        leads = df.columns.tolist()
    else:
        # Validate that requested leads exist
        missing = [lead for lead in leads if lead not in df.columns]
        if missing:
            raise ValueError(f"Leads not found in data: {missing}")
    
    step = window * step_fraction
    band_powers = []
    num_samples = len(df)
    
    for start_sec in np.arange(0, num_samples/sfreq - window, step):
        start_idx = int(start_sec * sfreq)
        stop_idx = start_idx + int(window * sfreq)
        
        # Compute band power for each selected channel
        values = np.array([
            bandpower_window(df[ch].iloc[start_idx:stop_idx].values, sfreq, fmin, fmax)
            for ch in leads
        ])
        band_powers.append(values.mean())  # mean across channels
    
    return np.array(band_powers)


# In[45]:


alpha_powers = compute_bandpower(df, 8.0, 12.0)


# In[46]:


print(alpha_powers)


# In[10]:


def peak_frequency(signal, sfreq, fmin, fmax):
    f, psd = welch(signal, fs=sfreq, nperseg=len(signal))
    # Mask for alpha band
    mask = (f >= fmin) & (f <= fmax)
    # Frequency with maximum power in alpha band
    peak_freq = f[mask][np.argmax(psd[mask])]
    return peak_freq

sfreq = 128  # your EEG sampling rate
window = 1.0  # seconds
step = window / 5  # 50% overlap
alpha_freqs = []

num_samples = len(df['AF3'])

for start_sec in np.arange(0, num_samples/sfreq - window, step):
    start_idx = int(start_sec * sfreq)
    stop_idx = start_idx + int(window * sfreq)
    
    # Compute peak alpha frequency for each channel
    values = np.array([
        peak_frequency(df[ch].iloc[start_idx:stop_idx].values, sfreq, 8.0, 12.0)
        for ch in df.columns
    ])
    
    # Take mean across channels (or store per channel if you want)
    alpha_freqs.append(values.mean())

alpha_freqs = np.array(alpha_freqs)


# In[3]:


def compute_frequencies(df, fmin, fmax, leads=None, sfreq=128, window=1.0, step_fraction=0.2):
    """
    Compute peak frequencies from ECG data.
    
    Parameters:
    -----------
    df : pandas DataFrame
        ECG data with channels as columns
    fmin : float
        Minimum frequency for analysis
    fmax : float
        Maximum frequency for analysis
    leads : list or None
        List of lead/channel names to use (e.g., ['ECG_II', 'ECG_V5'])
        If None, uses all columns
    sfreq : float
        Sampling frequency in Hz
    window : float
        Window size in seconds
    step_fraction : float
        Step size as fraction of window
    
    Returns:
    --------
    np.array : Peak frequency values for each window
    """
    # Use specified leads or default to all columns
    if leads is None:
        leads = df.columns.tolist()
    else:
        # Convert to list if it's a Series, numpy array, or Index
        if hasattr(leads, 'tolist'):
            leads = leads.tolist()
        
        # Flatten if nested list
        if len(leads) > 0 and isinstance(leads[0], list):
            leads = [item for sublist in leads for item in sublist]
        
        # Validate that requested leads exist
        missing = [lead for lead in leads if lead not in df.columns]
        if missing:
            raise ValueError(f"Leads not found in data: {missing}")
    
    step = window * step_fraction
    freqs = []
    num_samples = len(df)
    
    for start_sec in np.arange(0, num_samples/sfreq - window, step):
        start_idx = int(start_sec * sfreq)
        stop_idx = start_idx + int(window * sfreq)
        
        # Compute peak frequency for each selected channel
        values = np.array([
            peak_frequency(df[ch].iloc[start_idx:stop_idx].values, sfreq, fmin, fmax)
            for ch in leads
        ])
        freqs.append(values.mean())
    
    return np.array(freqs)


# In[13]:


alpha_freqs = compute_frequencies(df, 8.0, 12.0)


# In[14]:


def low_alpha_freq_alert(data):
    for i in range(20, len(data)):
        alert = 0
        for j in range(i-20, i):
            if data[j] <= 9.9:
                alert += 1
        if alert == 20:
            print(f'Alarm at {round(i * step, 1)} s')


# In[15]:


low_alpha_freq_alert(alpha_freqs)


# In[22]:


def compute_bandpower_array(channels_data, fmin, fmax, sfreq=128, window=1.0, step_fraction=0.5):
    """
    channels_data : np.ndarray of shape (n_channels, n_samples)
    """
    step = window * step_fraction
    band_powers = []
    n_channels, n_samples = channels_data.shape

    for start_sec in np.arange(0, n_samples / sfreq - window, step):
        start_idx = int(start_sec * sfreq)
        stop_idx = start_idx + int(window * sfreq)

        # Compute band power for each channel
        values = np.array([
            bandpower_window(
                channels_data[ch, start_idx:stop_idx],
                sfreq, fmin, fmax
            )
            for ch in range(n_channels)
        ])

        band_powers.append(values.mean())  # mean across channels

    return np.array(band_powers)


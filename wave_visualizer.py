#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
import mne
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, Video, Image

def animate_band_topomap(
    csv_path,
    band="alpha",
    sfreq=128,
    window=2.0,
    step=0.5,
    realtime=False,
    save_path=None
):
    """
    Animate EEG band power topomap over time.

    Parameters
    ----------
    csv_path : str
        Path to CSV file containing EEG channels as columns.
    band : str
        Frequency band to plot: 'delta', 'theta', 'alpha', 'beta', 'gamma'.
    sfreq : float
        Sampling rate in Hz.
    window : float
        Window size in seconds for computing band power.
    step : float
        Step size in seconds between frames.
    realtime : bool
        If True, animation runs in real time (interval = step*1000 ms).
    save_path : str or None
        If provided, saves the animation to this path (MP4 or GIF).
    """

    # --- Load data ---
    df = pd.read_csv(csv_path)
    if 'eyeDetection' in df.columns:
        df = df.drop(['eyeDetection'], axis=1)
    ch_names = df.columns.tolist()

    # --- Create MNE info ---
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
    montage = mne.channels.make_standard_montage('standard_1020')
    info.set_montage(montage)

    # --- Frequency bands ---
    bands = {
        'delta': (1,4), 'theta':(4,8),
        'alpha':(8,12), 'beta':(13,30), 'gamma':(30,45)
    }
    if band not in bands:
        raise ValueError(f"Band must be one of {list(bands.keys())}")
    fmin, fmax = bands[band]

    # --- Bandpower helper ---
    def bandpower_window(signal):
        f, psd = welch(signal, fs=sfreq, nperseg=len(signal))
        return psd[(f >= fmin) & (f <= fmax)].mean()

    # --- Time points ---
    times = np.arange(window/2, len(df)/sfreq - window/2, step)
    interval_ms = step*1000 if realtime else 200

    # --- Figure setup ---
    fig, ax = plt.subplots(figsize=(5,5))

    # --- Update function ---
    def update(time_center):
        ax.clear()
        center = int(time_center * sfreq)
        half = int(window * sfreq / 2)
        start = max(center - half, 0)
        stop = min(center + half, len(df))

        # Compute band power per channel
        values = np.array([
            bandpower_window(df[ch].iloc[start:stop].values)
            for ch in df.columns
        ])

        # Plot topomap
        mne.viz.plot_topomap(values, info, axes=ax, show=False,
                             contours=6, cmap='RdBu_r')
        ax.set_title(f"{band.capitalize()} band – t = {time_center:.1f}s")

    # --- Create animation ---
    anim = FuncAnimation(fig, update, frames=times, interval=interval_ms)

    # --- Display or save ---
    if save_path is not None:
        if save_path.endswith('.mp4'):
            anim.save(save_path, fps=int(1000/interval_ms), dpi=150)
            return Video(save_path)
        elif save_path.endswith('.gif'):
            anim.save(save_path, writer='pillow', fps=int(1000/interval_ms))
            return Image(save_path)
        else:
            raise ValueError("save_path must end with .mp4 or .gif")
    else:
        return HTML(anim.to_jshtml())


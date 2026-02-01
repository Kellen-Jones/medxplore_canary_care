#!/usr/bin/env python
# coding: utf-8

# In[35]:


from scipy.signal import welch
import numpy as np
import pandas as pd
from wave_tracker import bandpower_window, compute_bandpower, peak_frequency, compute_frequencies, low_alpha_freq_alert
import matplotlib.pyplot as plt


# In[2]:


df = pd.read_csv("C:\\Users\\kelle\\Downloads\\EEG_Eye_State.csv")

# Drop any non-EEG columns
if 'eyeDetection' in df.columns:
    df = df.drop(['eyeDetection'], axis=1)


# In[55]:


frequency_bands = {
    'alpha': [8.0, 12.0], 
    'beta': [12.0, 30.0], 
    'gamma':[30.0, 100.0], 
    'delta':[0.5, 4.0], 
    'theta':[4.0, 8.0]
}


# In[4]:


left_hemi = ['AF3', 'F3', 'F7', 'T7', 'FC5', 'P7', 'O1']
right_hemi = ['O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']


# In[43]:


def band_power_ratio(df, band1, band2, width= 1.0, step_size=0.5):
    
    #getting the parameters for the band powers
    fmin1 = frequency_bands[band1][0]
    fmax1 = frequency_bands[band1][1]
    
    fmin2 = frequency_bands[band2][0]
    fmax2 = frequency_bands[band2][1]
    
    power1 = compute_bandpower(df, fmin1, fmax1)
    power2 = compute_bandpower(df, fmin2, fmax2)
    
    #imputing the median for values which are too high for each band
    power1_normal = []
    for power in power1:
        if power < 10.0:
            power1_normal.append(power)
            
    power1_normal = np.array(power1_normal)
    
    outlier_indices = np.where(power1 >= 10.0)
    power1[outlier_indices] = np.median(power1_normal)
    
    power2_normal = []
    for power in power2:
        if power < 10.0:
            power2_normal.append(power)
            
    power2_normal = np.array(power2_normal)
    
    outlier_indices = np.where(power2 >= 10.0)
    power2[outlier_indices] = np.median(power2_normal)
    
    #ratio
        
    power_ratio = power1 / power2
    
    power_ratio_avg = np.average(power_ratio)
    
    t = np.zeros(len(power_ratio))
    for i in range(len(t)):
        t[i] = i * width * step_size
    
    PLOT = 0
    
    if PLOT == 1:
        plt.plot(t, power_ratio)
        plt.xlabel('Time (s)')
        plt.ylabel(f'Ratio of {band1}/{band2} Waves')

    return power_ratio, power_ratio_avg


# In[58]:


def hemi_ratio(df, band):
    #minimum and maximum
    fmin = frequency_bands[band][0]
    fmax = frequency_bands[band][1]
    
    left_hemi_power = compute_bandpower(df, fmin, fmax, leads=left_hemi)
    right_hemi_power = compute_bandpower(df, fmin, fmax, leads = right_hemi)
    
    power_ratio = left_hemi_power / right_hemi_power
    
    power_ratio_avg = np.average(power_ratio)
    

    
    return power_ratio, power_ratio_avg


# In[95]:


alpha_hemi_ratio, ahemi_ratio_avg = hemi_ratio(df, 'alpha')
beta_hemi_ratio, bhemi_ratio_avg = hemi_ratio(df, 'beta')
gamma_hemi_ratio, ghemi_ratio_avg = hemi_ratio(df, 'gamma')
delta_hemi_ratio, dhemi_ratio_avg = hemi_ratio(df, 'delta')
theta_hemi_ratio, themi_ratio_avg = hemi_ratio(df, 'theta')


# In[117]:


def deltatheta_over_alphabeta(df):
    alpha_power = compute_bandpower(df, 8.0, 12.0)
    beta_power = compute_bandpower(df, 12.0, 30.0)
    delta_power = compute_bandpower(df, 0.5, 4.0)
    theta_power = compute_bandpower(df, 4.0, 8.0)
    
    ratio = (delta_power + theta_power) / (alpha_power + beta_power)
    
    return ratio, np.average(ratio)


# In[118]:


dt_over_ab, dtab_avg = deltatheta_over_alphabeta(df)
print(dtab_avg)


# In[111]:


def alpha_hemiratio_tracker(df, step_size = 0.5):
    alpha_ratio, alpha_ratio_avg= hemi_ratio(df, 'alpha')
    
    for i in range(15, len(alpha_ratio)):
        swayed_index = 0
        
        for j in range(1, 16):
            if (alpha_ratio[i-j] >= 1.4) or (alpha_ratio[i-j] <= (1.4)**-1):
                swayed_index += 1
        if swayed_index >= 15:
            print(f'Alpha wave hemisphere imbalance at {i*step_size} seconds!')


# In[119]:


alpha_hemiratio_tracker(df)


# In[113]:


def animate_eeg_jupyter(data, sample_interval=0.5, interp_factor=16, noise_level=0.05, max_frames=None):
    
    # Original time points
    num_points = len(data)
    duration = (num_points - 1) * sample_interval
    t_original = np.linspace(0, duration, num_points)
    
    # Create interpolated time points
    t_interp = np.linspace(0, duration, (num_points - 1) * interp_factor + 1)
    
    # Interpolate using cubic spline
    interpolator = interp1d(t_original, data, kind='cubic')
    data_interp = interpolator(t_interp)
    
    # Add slight noise
    data_interp += np.random.normal(0, noise_level, data_interp.size)
    
    # Set up the plot
    fig, ax = plt.subplots(figsize=(10, 3), dpi=80)
    line, = ax.plot([], [], lw=1, color='blue')
    
    # Add horizontal dotted lines
    ax.axhline(y=1.4, color='red', linestyle='--', linewidth=1, label='Upper threshold (1.4)')
    ax.axhline(y=1/1.4, color='red', linestyle='--', linewidth=1, label='Lower threshold (1/1.4)')
    
    ax.set_xlim(0, duration)
    margin = (data.max() - data.min()) * 0.2
    ax.set_ylim(data.min() - margin, data.max() + margin)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude (µV)')
    ax.set_title('Real-time EEG Waveform')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    # Frame indices
    frame_indices = list(range(0, len(t_interp)))
    
    # Limit frames if specified
    if max_frames and len(frame_indices) > max_frames:
        frame_indices = frame_indices[:max_frames]
    
    total_frames = len(frame_indices)
    frame_interval = (duration * 1000) / len(t_interp)
    
    def init():
        line.set_data([], [])
        return line,
    
    def update(frame_num):
        idx = frame_indices[frame_num]
        line.set_data(t_interp[:idx+1], data_interp[:idx+1])
        return line,
    
    ani = FuncAnimation(
        fig, 
        update, 
        frames=total_frames,
        init_func=init,
        interval=frame_interval,
        blit=True,
        repeat=False
    )
    
    plt.close()
    
    return ani


# In[115]:


ani =animate_eeg_jupyter(alpha_hemi_ratio[:20])
HTML(ani.to_jshtml())


#!/usr/bin/env python
# coding: utf-8

# In[18]:


pip install vitaldb


# In[2]:


import numpy as np
import pandas as pd
import neurokit2
import wfdb
import matplotlib.pyplot as plt
from pathlib import Path
import vitaldb


# In[3]:


cases = vitaldb.find_cases(['ECG_II', 'ART_MBP'])
print(f"Found {len(cases)} cases with both ECG and MAP")


# In[4]:


# Select a case (for example, the first one)
caseid = cases[2]
print(f"Using case ID: {caseid}")


# In[5]:


# Download waveform data for ECG (Lead II) and ART_MBP (MAP)
signal = vitaldb.load_case(caseid, ['ECG_II', 'ART_MBP'], interval=0.01)  # 100 Hz


# In[6]:


ecg = signal[:, 0]
bp = signal[:, 1]


# In[7]:


t = np.zeros(len(ecg))
for i in range(len(t)):
    t[i] = i / 100


# In[8]:


print('ECG NaN count:', np.isnan(ecg).sum())
print('MAP NaN count:', np.isnan(bp).sum())
print('MAP non-NaN count:', np.isfinite(bp).sum())


# In[9]:


valid_mask = ~np.isnan(bp)

# Apply mask to both arrays
map_clean = bp[valid_mask]
time_clean = t[valid_mask]

print(f"Valid MAP samples: {len(map_clean)}")
print(f"Time range: {time_clean[0]:.2f}s to {time_clean[-1]:.2f}s")


# In[10]:


range_mask = (map_clean >= 50) & (map_clean <= 150)

# Apply to both arrays
map_filtered = map_clean[range_mask]
time_filtered = time_clean[range_mask]

print(f"Kept {len(map_filtered)} values in range 50-150 mmHg")


# In[11]:


plt.plot(time_filtered, map_filtered)


# In[13]:


def low_bp_finder(time_filtered, map_filtered):
    for i in range(len(map_filtered)):
        time_diff = 0
        t0 = time_filtered[i]
        timestamp = i
        while time_diff < 10.0:
            if map_filtered[timestamp] < 65.0:
                timestamp += 1
                time_diff = time_filtered[timestamp] - time_filtered[i]

                if time_diff > 15.0:
                    print(f'Low BP at {time_filtered[timestamp]} seconds!')
            else:
                break
       


# In[14]:


def hypotension_tracker(ecg, bp, fs):
    
    #ecg array creator
    t_ecg = np.zeros(len(ecg))
    for i in range(len(t_ecg)):
        t_ecg[i] = i / fs
        
    ecg_valid_mask = ~np.isnan(ecg)
    
    ecg_clean = ecg[ecg_valid_mask]
    ecg_time_clean = t_ecg[ecg_valid_mask]

    
    #map hypotension tracking
    t_ap = np.zeros(len(bp))
    for i in range(len(t_ap)):
        t_ap[i] = i / fs
    
    map_valid_mask = ~np.isnan(bp)
    
    map_clean = bp[valid_mask]
    time_clean = t[valid_mask]
    
    print(f"Valid MAP samples: {len(map_clean)}")
    print(f"Time range: {time_clean[0]:.2f}s to {time_clean[-1]:.2f}s")
    
    range_mask = (map_clean >= 50) & (map_clean <= 150)

    map_filtered = map_clean[range_mask]
    map_time_filtered = time_clean[range_mask]
    
    print(f"Kept {len(map_filtered)} values in range 50-150 mmHg")
    
    plt.plot(map_time_filtered, map_filtered)
    
    avg_map = np.average(map_filtered)
    
    low_bp_finder(map_time_filtered, map_filtered)
    


# In[15]:


hypotension_tracker(ecg, bp, 100)


# In[18]:


target_value = 4063.06
current_idx = np.argmin(np.abs(t - target_value))

# Desired index at 37.3 seconds (100 samples/sec)
desired_idx = int(37.3 * 100)  # 3730

# Calculate start offset
start_offset = current_idx - desired_idx

# Truncate array from start
ecg_truncated = ecg[start_offset:]
bp_truncated = bp[start_offset:]
t_truncated = t[start_offset:]
t_truncated = [t-(4063.06-37.3) for t in t_truncated]


# In[26]:





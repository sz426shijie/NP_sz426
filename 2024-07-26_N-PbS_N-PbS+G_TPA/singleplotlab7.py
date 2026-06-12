# -*- coding: utf-8 -*-
"""
Created on Wed Mar 13 17:32:28 2024
Simple plot for single partile in lab7 simpoer power seris
@author: cj
"""
import numpy as np
import matplotlib.pyplot as plt
import h5py



from scipy.signal import savgol_filter as sgFilt
from scipy.signal import butter, filtfilt

def butterLowpassFiltFilt(data, cutoff = 1500, fs = 60000, order=1):
    '''Smoothes data without shifting it'''
    nyq = 0.5 * fs
    normalCutoff = cutoff / nyq
    b, a = butter(order, normalCutoff, btype='low', analog=False)
    yFiltered = filtfilt(b, a, data)
    return yFiltered

def reduceNoise(y, factor = 10, cutoff = 1500, fs = 60000, pl = False):

    if pl == True:
        ySmooth = sgFilt(y, window_length = 221, polyorder = 7)

    ySmooth = butterLowpassFiltFilt(y, cutoff = cutoff, fs = fs)
    yNoise = y - ySmooth
    yNoise /= factor
    y = ySmooth + yNoise
    return y

def wl_mask_splitting(wl, data, low_lim, high_lim):
    wl_mask = (wl >= low_lim) & (wl <= high_lim)
    filtered_wl = wl[wl_mask]
    filtered_data = data[wl_mask]
    return filtered_wl, filtered_data

File_path = r'C:\NP_python\lab7\2024-06-13_NPbS+NpoM--NPoM_NPbS+C11\2024-06-18.h5'
data_path = 'ParticleScannerScan_0'
particle_path = 'Particle_7'

low_lim_DF = 490
high_lim_DF = 900




MainFile = h5py.File(File_path, 'r')
#mit_data_path=['/ParticleScannerScan_1']
data = MainFile[data_path][particle_path]
wl = data['power_series_3'].attrs['wavelengths'] - 10
p1_data = data['power_series_0'][()]
p2_data = data['power_series_1'][()]
p3_data = data['power_series_2'][()]
p4_data = data['power_series_3'][()]
p5_data = data['power_series_4'][()]
p6_data = data['power_series_5'][()]
p7_data = data['power_series_6'][()]
p8_data = data['power_series_7'][()]
p9_data = data['power_series_8'][()]
p10_data = data['power_series_9'][()]
p11_data = data['power_series_10'][()]
p12_data = data['power_series_11'][()]
p13_data = data['power_series_12'][()]
p14_data = data['power_series_13'][()]
p15_data = data['power_series_14'][()]
p16_data = data['power_series_15'][()]
p17_data = data['power_series_16'][()]
p18_data = data['power_series_17'][()]
p19_data = data['power_series_18'][()]


p1 = (p1_data - np.min(p1_data))/0.05
p2 = ((p2_data) - np.min(p2_data))/0.072
p3 = (p3_data - np.min(p3_data))/0.095
p4 = (p4_data - np.min(p4_data))/0.116
p5 = (p5_data - np.min(p5_data))/0.139
p6 = (p6_data - np.min(p6_data))/0.161
p7 = (p7_data - np.min(p7_data))/0.184
p8 = (p8_data - np.min(p8_data))/0.206
p9 = (p9_data - np.min(p9_data))/0.228
p10 = (p10_data - np.min(p10_data))/0.25
p11 = (p11_data - np.min(p11_data))/0.228
p12 = (p12_data - np.min(p12_data))/0.206
p13 = (p13_data - np.min(p13_data))/0.184
p14 = (p14_data - np.min(p14_data))/0.161
p15 = (p15_data - np.min(p15_data))/0.139
p16 = (p16_data - np.min(p16_data))/0.116
p17 = (p17_data - np.min(p17_data))/0.095
p18 = ((p18_data) - np.min(p18_data))/0.072
p19 = (p19_data - np.min(p19_data))/0.05




plt.figure(figsize=(10, 6))

plt.plot(wl,p1, label=' 0.05 mW')  # 为每个光谱指定标签
plt.plot(wl,p2, label=' 0.072 mW')  # 为每个光谱指定标签
plt.plot(wl,p3, label=' 0.095 mW')  # 为每个光谱指定标签
plt.plot(wl,p4, label=' 0.116 mW')  # 为每个光谱指定标签
plt.plot(wl,p5, label=' 0.139 mW')  # 为每个光谱指定标签
plt.plot(wl,p6, label=' 0.161 mW')  # 为每个光谱指定标签
plt.plot(wl,p7, label=' 0.184 mW')  # 为每个光谱指定标签
plt.plot(wl,p8, label=' 0.206 mW')  # 为每个光谱指定标签
plt.plot(wl,p9, label=' 0.228 mW')  # 为每个光谱指定标签
plt.plot(wl,p10, label=' 0.250 mW')  # 为每个光谱指定标签



#plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity (cts/mW/s)')
plt.legend()
plt.show()


#%%
plt.figure(figsize=(10, 6))

plt.plot(wl,p19, label=' 0.05 mW')  # 为每个光谱指定标签
plt.plot(wl,p18, label=' 0.072 mW')  # 为每个光谱指定标签
plt.plot(wl,p17, label=' 0.095 mW')  # 为每个光谱指定标签
plt.plot(wl,p16, label=' 0.116 mW')  # 为每个光谱指定标签
plt.plot(wl,p15, label=' 0.139 mW')  # 为每个光谱指定标签
plt.plot(wl,p14, label=' 0.161 mW')  # 为每个光谱指定标签
plt.plot(wl,p13, label=' 0.184 mW')  # 为每个光谱指定标签
plt.plot(wl,p12, label=' 0.206 mW')  # 为每个光谱指定标签
plt.plot(wl,p11, label=' 0.228 mW')  # 为每个光谱指定标签
plt.plot(wl,p10, label=' 0.250 mW')  # 为每个光谱指定标签

#plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity cts/mW/s')
plt.legend()
plt.show()




#%%

MainFile = h5py.File(File_path, 'r')
#mit_data_path=['/ParticleScannerScan_1']
data = MainFile[data_path][particle_path]
DF_data_1 = data['lab.z_scan_0']
DF_data_2 = data['lab.z_scan_1']
DF_data_1_ref = DF_data_1.attrs['reference'] 
DF_data_1_bg = DF_data_1.attrs['background'] 
DF_data_1_wl = DF_data_1.attrs['wavelengths']
DF_data_raw_1= np.max(DF_data_1, axis=0)
DF_spec_1 = (DF_data_raw_1 - DF_data_1_bg)/(DF_data_1_ref - DF_data_1_bg)
DF_data_1_wl, DF_spec_1 = wl_mask_splitting(DF_data_1_wl, DF_spec_1, low_lim_DF, high_lim_DF)



DF_data_2_ref = DF_data_2.attrs['reference'] 
DF_data_2_bg = DF_data_2.attrs['background'] 
DF_data_2_wl = DF_data_2.attrs['wavelengths']
DF_data_raw_2= np.max(DF_data_2, axis=0)
DF_spec_2 = (DF_data_raw_2 - DF_data_2_bg)/(DF_data_2_ref - DF_data_2_bg)
DF_data_2_wl, DF_spec_2 = wl_mask_splitting(DF_data_2_wl, DF_spec_2, low_lim_DF, high_lim_DF)




plt.figure(figsize=(10, 6))


plt.plot(wl,p1, label=' 0.05 mW')  # 为每个光谱指定标签
plt.plot(wl,p2, label=' 0.072 mW')  # 为每个光谱指定标签
plt.plot(wl,p3, label=' 0.095 mW')  # 为每个光谱指定标签
plt.plot(wl,p4, label=' 0.116 mW')  # 为每个光谱指定标签
plt.plot(wl,p5, label=' 0.139 mW')  # 为每个光谱指定标签
plt.plot(wl,p6, label=' 0.161 mW')  # 为每个光谱指定标签
plt.plot(wl,p7, label=' 0.184 mW')  # 为每个光谱指定标签
plt.plot(wl,p8, label=' 0.206 mW')  # 为每个光谱指定标签
plt.plot(wl,p9, label=' 0.228 mW')  # 为每个光谱指定标签
plt.plot(wl,p10, label=' 0.250 mW')  # 为每个光谱指定标签




plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity cts/s')
plt.legend()
plt.show()


#%%



fig, ax_pl = plt.subplots(figsize=(12, 8))
ax_df = ax_pl.twinx()




ax_pl.plot(wl, reduceNoise(p1), label=f'PL @ 0.05 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p2), label=f'PL @ 0.072 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p3), label=f'PL @ 0.095 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p4), label=f'PL @ 0.116 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p5), label=f'PL @ 0.139 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p6), label=f'PL @ 0.161 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p7), label=f'PL @ 0.184 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p8), label=f'PL @ 0.206 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p9), label=f'PL @ 0.228 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p10), label=f'PL @ 0.250 mW ', linestyle='-')





ax_df.plot(DF_data_1_wl, reduceNoise(DF_spec_1)*100, label=f'DF before', 
           linestyle='--')

ax_df.plot(DF_data_2_wl, reduceNoise(DF_spec_2)*100, label=f'DF after', 
           linestyle='--')


ax_pl.set_ylabel('Intensity(cts/mW/s)')
ax_pl.tick_params(axis='y')
ax_pl.tick_params('y', direction= 'in', pad =10)
ax_pl.tick_params('x', direction= 'in', pad =10)
ax_pl.legend(loc='upper right', frameon=False)
ax_df.set_xlabel('Wavelength (nm)')
ax_df.set_ylabel('Scattering intensity(%)')
ax_df.tick_params('y', direction= 'in', pad =10)
ax_df.tick_params('x', direction= 'in', pad =10)
ax_df.legend(loc='upper left', frameon=False)








#%%


fig, ax_pl = plt.subplots(figsize=(12, 8))
ax_df = ax_pl.twinx()


ax_pl.plot(wl, reduceNoise(p19), label=f'PL @ 0.05 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p18), label=f'PL @ 0.072 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p17), label=f'PL @ 0.095 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p16), label=f'PL @ 0.116 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p15), label=f'PL @ 0.139 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p14), label=f'PL @ 0.161 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p13), label=f'PL @ 0.184 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p12), label=f'PL @ 0.206 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p11), label=f'PL @ 0.228 mW ', linestyle='-')
ax_pl.plot(wl, reduceNoise(p10), label=f'PL @ 0.250 mW ', linestyle='-')





ax_df.plot(DF_data_1_wl, reduceNoise(DF_spec_1)*100, label=f'DF before', 
           linestyle='--')

ax_df.plot(DF_data_2_wl, reduceNoise(DF_spec_2)*100, label=f'DF after', 
           linestyle='--')


ax_pl.set_ylabel('Intensity(cts/mW/s)')
ax_pl.tick_params(axis='y')
ax_pl.tick_params('y', direction= 'in', pad =10)
ax_pl.tick_params('x', direction= 'in', pad =10)
ax_pl.legend(loc='upper right', frameon=False)
ax_df.set_xlabel('Wavelength (nm)')
ax_df.set_ylabel('Scattering intensity(%)')
ax_df.tick_params('y', direction= 'in', pad =10)
ax_df.tick_params('x', direction= 'in', pad =10)
ax_df.legend(loc='upper left', frameon=False)


















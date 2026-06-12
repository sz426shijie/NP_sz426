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

File_path = r'C:\NP_python\lab1\QD\1040&820\2024-08-06.h5'
data_path = 'G+NPbS_54uW_1040nm_20s_NPoM_1'
CW = 'CW'
CW1 = 'CW_0'
DF1 = 'DF_1'
DF2 = 'DF_1'
DF3 = 'DF_2'
TPA1 = '1040'


low_lim_DF = 490
high_lim_DF = 900


MainFile = h5py.File(File_path, 'r')
#mit_data_path=['/ParticleScannerScan_1']
data = MainFile[data_path]
wl = data[CW].attrs['wavelengths']
bg_20s_1040 = MainFile['Bg']['20s_bg']
bg_20s_820 =  MainFile['Bg']['Bg20s_820nm']


CW_data = data[CW][()]
TAP_data = data[TPA1][()]

DF_data_1 = data[DF1]
#DF_data_2 = data[DF2]
#DF_data_3 = data[DF3]
DF_data_1_ref = DF_data_1.attrs['reference'] 
DF_data_1_bg = DF_data_1.attrs['background'] 
DF_data_1_wl = DF_data_1.attrs['wavelengths']
DF_data_raw_1= DF_data_1
DF_spec_1 = (DF_data_raw_1 - DF_data_1_bg)/(DF_data_1_ref - DF_data_1_bg)
#DF_spec_1 = DF_data_raw_1
DF_data_1_wl, DF_spec_1 = wl_mask_splitting(DF_data_1_wl, DF_spec_1, low_lim_DF, high_lim_DF)

#DF_data_2_ref = DF_data_2.attrs['reference'] 
#DF_data_2_bg = DF_data_2.attrs['background'] 
#DF_data_2_wl = DF_data_2.attrs['wavelengths']
#DF_data_raw_2= DF_data_2
#DF_spec_2 = (DF_data_raw_2 - DF_data_2_bg)/(DF_data_2_ref - DF_data_2_bg)
#DF_data_2_wl, DF_spec_2 = wl_mask_splitting(DF_data_2_wl, DF_spec_2, low_lim_DF, high_lim_DF)

#DF_data_3_ref = DF_data_3.attrs['reference'] 
#DF_data_3_bg = DF_data_3.attrs['background'] 
#DF_data_3_wl = DF_data_3.attrs['wavelengths']
#DF_data_raw_3= DF_data_3
#DF_spec_3 = (DF_data_raw_3 - DF_data_3_bg)/(DF_data_3_ref - DF_data_3_bg)
#DF_data_3_wl, DF_spec_3 = wl_mask_splitting(DF_data_3_wl, DF_spec_3, low_lim_DF, high_lim_DF)





CW = (CW_data - bg_20s_820) /0.2
TAP = (TAP_data - bg_20s_820) 


plt.figure(figsize=(10, 6))

plt.plot(wl,CW, label=' CW633 @ 34$\mu$W ')  # 为每个光谱指定标签
plt.plot(wl,TAP, label=' Pulse 1040 @ 54$\mu$W ')  # 为每个光谱指定标签


#plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity (a.u.)')
plt.legend()
plt.show()


plt.figure(figsize=(10, 6))

#plt.plot(wl,CW, label=' CW633 @ 34$\mu$W ')  # 为每个光谱指定标签
plt.plot(wl,TAP, label=' Pulse 1040 @ 54$\mu$W ')  # 为每个光谱指定标签


#plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity (a.u.)')
plt.legend()
plt.show()



fig, ax_pl = plt.subplots(figsize=(12, 8))
ax_pl.plot(wl,CW, label=' CW633 @ 34$\mu$W ')
ax_pl.plot(wl,TAP, label=' Pulse 1040 @ 54$\mu$W ')



ax_df = ax_pl.twinx()


ax_df.plot(DF_data_1_wl, reduceNoise(DF_spec_1)*100, label=f'DF', 
           linestyle='--')

#ax_df.plot(DF_data_2_wl, reduceNoise(DF_spec_2)*100, label=f'DF after CW', 
           #linestyle='--')
#ax_df.plot(DF_data_3_wl, reduceNoise(DF_spec_3)*100, label=f'DF after Pulse', 
           #linestyle='--')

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

File_path = r'C:\NP_python\lab1\QD\1040&820\2024-08-06.h5'
data_path = 'G_ONLY_54uW_820nm_20s_NPoM_8'
CW = 'CW'
CW1 = 'CW_0'
DF1 = 'DF_0'
DF2 = 'DF_1'
DF3 = 'DF_2'
TPA1 = '820nm'


low_lim_DF = 490
high_lim_DF = 900


MainFile = h5py.File(File_path, 'r')
#mit_data_path=['/ParticleScannerScan_1']
data = MainFile[data_path]
wl = data[TPA1].attrs['wavelengths']
bg_20s_1040 = MainFile['Bg']['20s_bg']
bg_20s_820 =  MainFile['Bg']['Bg20s_820nm']


#CW_data = data[CW][()]
TAP_data = data[TPA1][()]

DF_data_1 = data[DF1]
DF_data_2 = data[DF2]
#DF_data_3 = data[DF3]
DF_data_1_ref = DF_data_1.attrs['reference'] 
DF_data_1_bg = DF_data_1.attrs['background'] 
DF_data_1_wl = DF_data_1.attrs['wavelengths']
DF_data_raw_1= DF_data_1
DF_spec_1 = (DF_data_raw_1 - DF_data_1_bg)/(DF_data_1_ref - DF_data_1_bg)
#DF_spec_1 = DF_data_raw_1
DF_data_1_wl, DF_spec_1 = wl_mask_splitting(DF_data_1_wl, DF_spec_1, low_lim_DF, high_lim_DF)

DF_data_2_ref = DF_data_2.attrs['reference'] 
DF_data_2_bg = DF_data_2.attrs['background'] 
DF_data_2_wl = DF_data_2.attrs['wavelengths']
DF_data_raw_2= DF_data_2
DF_spec_2 = (DF_data_raw_2 - DF_data_2_bg)/(DF_data_2_ref - DF_data_2_bg)
DF_data_2_wl, DF_spec_2 = wl_mask_splitting(DF_data_2_wl, DF_spec_2, low_lim_DF, high_lim_DF)
'''
DF_data_3_ref = DF_data_3.attrs['reference'] 
DF_data_3_bg = DF_data_3.attrs['background'] 
DF_data_3_wl = DF_data_3.attrs['wavelengths']
DF_data_raw_3= DF_data_3
DF_spec_3 = (DF_data_raw_3 - DF_data_3_bg)/(DF_data_3_ref - DF_data_3_bg)
DF_data_3_wl, DF_spec_3 = wl_mask_splitting(DF_data_3_wl, DF_spec_3, low_lim_DF, high_lim_DF)
'''




#CW = (CW_data - bg_20s_820) / np.max(CW_data)
TAP = (TAP_data - bg_20s_820) / np.max(TAP_data)


plt.figure(figsize=(10, 6))

#plt.plot(wl,CW, label=' CW633 @ 34$\mu$W ')  # 为每个光谱指定标签
plt.plot(wl,TAP, label=' Pulse 1040 @ 54$\mu$W ')  # 为每个光谱指定标签


#plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity (a.u.)')
plt.legend()
plt.show()


plt.figure(figsize=(10, 6))

#plt.plot(wl,CW, label=' CW633 @ 34$\mu$W ')  # 为每个光谱指定标签
plt.plot(wl,TAP, label=' Pulse 1040 @ 54$\mu$W ')  # 为每个光谱指定标签


#plt.title('Power Spectrum at Different Power Levels')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Intensity (a.u.)')
plt.legend()
plt.show()



fig, ax_pl = plt.subplots(figsize=(12, 8))
#ax_pl.plot(wl,CW, label=' CW633 @ 34$\mu$W ')
ax_pl.plot(wl,TAP, label=' Pulse 820 @ 54$\mu$W ')



ax_df = ax_pl.twinx()


ax_df.plot(DF_data_1_wl, reduceNoise(DF_spec_1)*100, label=f'DF ', 
           linestyle='--')

ax_df.plot(DF_data_2_wl, reduceNoise(DF_spec_2)*100, label=f'DF after pulsed 820', 
           linestyle='--')
#ax_df.plot(DF_data_3_wl, reduceNoise(DF_spec_3)*100, label=f'DF after Pulse', 
           #linestyle='--')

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


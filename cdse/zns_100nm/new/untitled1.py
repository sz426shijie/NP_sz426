# -*- coding: utf-8 -*-
"""
Created on Tue Nov 19 08:01:16 2024

@author: cj
"""


import numpy as np
import matplotlib.pyplot as plt
import h5py
from collections import defaultdict
from scipy.signal import savgol_filter as sgFilt
from scipy.signal import butter, filtfilt

def butterLowpassFiltFilt(data, cutoff=1500, fs=60000, order=1):
    '''Smoothes data without shifting it'''
    nyq = 0.5 * fs
    normalCutoff = cutoff / nyq
    b, a = butter(order, normalCutoff, btype='low', analog=False)
    yFiltered = filtfilt(b, a, data)
    return yFiltered

def reduceNoise(y, factor=10, cutoff=1500, fs=60000, pl=False):
    if pl:
        ySmooth = sgFilt(y, window_length=221, polyorder=7)
    
    ySmooth = butterLowpassFiltFilt(y, cutoff=cutoff, fs=fs)
    yNoise = y - ySmooth
    yNoise /= factor
    y = ySmooth + yNoise
    return y

def wl_mask_splitting(wl, data, low_lim, high_lim):
    wl_mask = (wl >= low_lim) & (wl <= high_lim)
    filtered_wl = wl[wl_mask]
    filtered_data = data[wl_mask]
    return filtered_wl, filtered_data

def print_hdf5_structure(file_path):
    """Print the structure of the HDF5 file for debugging"""
    def print_attrs(name, obj):
        print(name)
        if isinstance(obj, h5py.Dataset):
            print(f"    Shape: {obj.shape}, Type: {obj.dtype}")
            for key, val in obj.attrs.items():
                print(f"    Attribute - {key}: {val}")
    
    with h5py.File(file_path, 'r') as f:
        f.visititems(print_attrs)

def process_df(df_data, df_ref, df_bg, df_wl, low_lim_DF, high_lim_DF):
    df_data = np.max(df_data, axis=0)
    # 添加一个小数避免除零
    denominator = (df_ref - df_bg)
    denominator = np.where(denominator == 0, np.nan, denominator)  # 将零替换为 nan
    df_spec = (df_data - df_bg) / denominator
    df_spec = np.nan_to_num(df_spec, nan=0.0)  # 将 nan 替换为 0
    df_wl, df_spec = wl_mask_splitting(df_wl, df_spec, low_lim_DF, high_lim_DF)
    df_spec = reduceNoise(df_spec) * 100
    return df_wl, df_spec


def process_pl(pl_data, powers, wavelengths=None, wavelength_type=None):
    """
    Process PL data with different integration times for 532nm and 820nm
    
    Parameters:
    -----------
    pl_data : list
        List of PL spectra
    powers : list
        List of corresponding powers
    wavelengths : array
        Wavelength array
    wavelength_type : str
        Either '532' or '820' to specify which wavelength filtering to apply
    """
    processed_pl = []
    filtered_wavelengths = wavelengths
    
    # Set different integration times for 532nm and 820nm
    int_time_532 = 1  # 设置532nm的积分时间
    int_time_820 = 5  # 设置820nm的积分时间
    
    for pl, power in zip(pl_data, powers):
        processed = pl - np.min(pl)  # 先减去最小值确保没有负值
        processed = processed / power  # 功率归一化
        processed = reduceNoise(processed)  # 降噪
        
        # 根据波长使用不同的积分时间归一化
        if wavelength_type == '532':
            processed = processed / int_time_532
        elif wavelength_type == '820':
            processed = processed / int_time_820
        
        # Apply wavelength filtering for 820nm data
        if wavelength_type == '820' and wavelengths is not None:
            filtered_wavelengths, processed = wl_mask_splitting(wavelengths, processed, 550, 700)
            processed = reduceNoise(processed)
            
        # 再次确保没有负值
        processed = processed - np.min(processed)
        
        processed_pl.append(processed)
    
    return processed_pl, filtered_wavelengths

def load_and_process_data(file_path, scan_folder='scan2_z532-820z', particle_range=(0, 1)):
    """
    Load and process data with updated data structure
    - Added Power_Series532_0 after 820nm measurements
    - Added angle_300.0_0 to 820nm measurements
    """
    with h5py.File(file_path, 'r') as f:
        scan_group = f[scan_folder]
        particles = {}
        
        # Power correction factors
        POWER_CORRECTION_532 = 0.051
        POWER_CORRECTION_820 = 0.097
        
        for i in range(particle_range[0], particle_range[1] + 1):
            particle_name = f'Particle_{i}'
            if particle_name in scan_group:
                print(f"Processing {particle_name}")
                particle_data = scan_group[particle_name]
                
                # Load DF data
                df_before = particle_data['z_scan_0']
                df_after = particle_data['z_scan_1']
                df_ref = particle_data['z_scan_0'].attrs['reference']
                df_bg = particle_data['z_scan_0'].attrs['background']
                df_wl = particle_data['z_scan_0'].attrs['wavelengths']
                
                # Process DF data
                df_wl_before, df_before_processed = process_df(df_before, df_ref, df_bg, df_wl, low_lim_DF, high_lim_DF)
                df_wl_after, df_after_processed = process_df(df_after, df_ref, df_bg, df_wl, low_lim_DF, high_lim_DF)
                
                pl_wavelengths = None
                
                # Process first 532nm power series with correction
                pl_532_data = []
                pl_532_powers = []
                if 'Power_Series532' in particle_data:
                    power_group = particle_data['Power_Series532']
                    for angle_name in ['angle_10.0_0', 'angle_30.0', 'angle_50.0', 
                                     'angle_30.0_0', 'angle_10.0_0']:
                        if angle_name in power_group:
                            pl_series = power_group[angle_name][()]
                            power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_532
                            pl_532_data.append(pl_series)
                            pl_532_powers.append(power)
                            
                            # Get wavelengths from first dataset
                            if pl_wavelengths is None:
                                pl_wavelengths = power_group[angle_name].attrs.get('wavelengths', None)
                
                # Process 820nm power series with correction
                pl_820_data = []
                pl_820_powers = []
                if 'Power_Series820' in particle_data:
                    power_group = particle_data['Power_Series820']
                    for angle_name in ['angle_340.0', 'angle_0.0', 'angle_20.0', 'angle_30.0', 
                                     'angle_40.0', 'angle_30.0_0', 'angle_20.0_0', 'angle_0.0_0', 
                                     'angle_340.0_0', 'angle_300.0_0']:  # 添加了 angle_300.0_0
                        if angle_name in power_group:
                            pl_series = power_group[angle_name][()]
                            power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_820
                            pl_820_data.append(pl_series)
                            pl_820_powers.append(power)
                
                # Process second 532nm power series (Power_Series532_0)
                pl_532_0_data = []
                pl_532_0_powers = []
                if 'Power_Series532_0' in particle_data:
                    power_group = particle_data['Power_Series532_0']
                    for angle_name in ['angle_10.0_0', 'angle_30.0', 'angle_50.0', 
                                     'angle_30.0_0', 'angle_10.0_0']:
                        if angle_name in power_group:
                            pl_series = power_group[angle_name][()]
                            power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_532
                            pl_532_0_data.append(pl_series)
                            pl_532_0_powers.append(power)
                
                # Process PL data with wavelength filtering
                pl_532_processed, wl_532 = process_pl(pl_532_data, pl_532_powers, pl_wavelengths, '532') if pl_532_data else ([], None)
                pl_820_processed, wl_820 = process_pl(pl_820_data, pl_820_powers, pl_wavelengths, '820') if pl_820_data else ([], None)
                pl_532_0_processed, wl_532_0 = process_pl(pl_532_0_data, pl_532_0_powers, pl_wavelengths, '532') if pl_532_0_data else ([], None)
                
                # Store processed data
                particles[particle_name] = {
                    'df_before': df_before_processed,
                    'df_after': df_after_processed,
                    'df_wavelengths': df_wl_before,
                    'pl_532': pl_532_processed,
                    'pl_532_powers': np.array(pl_532_powers) if pl_532_powers else None,
                    'pl_532_wavelengths': wl_532,
                    'pl_820': pl_820_processed,
                    'pl_820_powers': np.array(pl_820_powers) if pl_820_powers else None,
                    'pl_820_wavelengths': wl_820,
                    'pl_532_0': pl_532_0_processed,
                    'pl_532_0_powers': np.array(pl_532_0_powers) if pl_532_0_powers else None,
                    'pl_532_0_wavelengths': wl_532_0
                }
                
            else:
                print(f"{particle_name} not found in the file")
                print('Total available particle number:', len(list(scan_group.keys())))
                
    return particles

def plot_data(particles):
    """
    Plot the processed data including both 532nm series and 820nm series
    """
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14
    })
    
    for particle_name, data in particles.items():
        # 创建4个子图：DF、第一次532nm、820nm、第二次532nm
        fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 20), sharex=True)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump')
        ax1.plot(x_df, data['df_after'], label='After Laser Pump')
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.legend(frameon=False)
        
        # Plot first 532nm PL data
        if data['pl_532']:
            x_pl_532 = data['pl_532_wavelengths']
            for i, (pl, power) in enumerate(zip(data['pl_532'], data['pl_532_powers'])):
                label = f'532nm Power: {power:.1f} µW'
                ax2.plot(x_pl_532, pl, label=label)
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.legend(frameon=False)
            #ax2.set_yscale('log')
        
        # Plot 820nm PL data
        if data['pl_820']:
            x_pl_820 = data['pl_820_wavelengths']
            for i, (pl, power) in enumerate(zip(data['pl_820'], data['pl_820_powers'])):
                label = f'820nm Power: {power:.1f} µW'
                ax3.plot(x_pl_820, pl, label=label)
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False)
            #ax3.set_yscale('log')
        
        # Plot second 532nm PL data (Power_Series532_0)
        if data['pl_532_0']:
            x_pl_532_0 = data['pl_532_0_wavelengths']
            for i, (pl, power) in enumerate(zip(data['pl_532_0'], data['pl_532_0_powers'])):
                label = f'532nm_2 Power: {power:.1f} µW'
                ax4.plot(x_pl_532_0, pl, label=label)
            ax4.set_xlabel('Wavelength (nm)')
            ax4.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax4.legend(frameon=False)
            #ax4.set_yscale('log')
        
        # Set shared x-axis range
        x_min = min(x_df.min(), min(
            data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
            data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf'),
            data['pl_532_0_wavelengths'].min() if data['pl_532_0'] else float('inf')
        ))
        x_max = max(x_df.max(), max(
            data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
            data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf'),
            data['pl_532_0_wavelengths'].max() if data['pl_532_0'] else float('-inf')
        ))
        ax1.set_xlim(x_min, x_max)
        
        # Remove x-axis labels from top subplots
        ax1.tick_params(labelbottom=False)
        ax2.tick_params(labelbottom=False)
        ax3.tick_params(labelbottom=False)
        
        plt.tight_layout()
        plt.show()
        
def analyze_power_dependence(particles, wavelength=532):
    """
    Analyze power dependence for either 532nm or 820nm series
    """
    def calculate_area(pl_spectrum, wavelengths):
        # 确保波长是升序排列的
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wavelengths))  # 取积分的绝对值
    
    plt.figure(figsize=(10, 7))
    
    all_intensities = []
    powers = None
    
    for particle_name, data in particles.items():
        pl_data = data[f'pl_{wavelength}']
        wavelengths = data[f'pl_{wavelength}_wavelengths']
        current_powers = data[f'pl_{wavelength}_powers']
        
        if powers is None:
            powers = current_powers
        
        if pl_data and wavelengths is not None:
            integrated_intensities = [calculate_area(spectrum, wavelengths) 
                                    for spectrum in pl_data]
            
            plt.plot(powers, integrated_intensities, 'o-', alpha=0.3, label=particle_name)
            all_intensities.append(integrated_intensities)
    
    if all_intensities:
        # Calculate and plot average
        all_intensities = np.array(all_intensities)
        mean_intensities = np.mean(all_intensities, axis=0)
        std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))
        
        plt.errorbar(powers, mean_intensities, yerr=std_error,
                    fmt='o-', color='black', linewidth=2, label='Average',
                    markersize=8, capsize=5)
        
        plt.xlabel('Laser Power (µW)')
        plt.ylabel('Integrated PL Intensity (a.u.)')
        plt.title(f'{wavelength}nm Power Dependence')
        #plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Print statistics
        print(f"\n{wavelength}nm Power Dependence Statistics:")
        print("Power (µW) | Mean Intensity | Std Error")
        print("-" * 45)
        for p, m, s in zip(powers, mean_intensities, std_error):
            print(f"{p:9.1f} | {m:.2e} | {s:.2e}")
        
        return powers, mean_intensities, std_error
    else:
        print(f"No valid data found for {wavelength}nm analysis")
        plt.close()
        return None, None, None

def analyze_sequence_dependence(particles, wavelength=532):
    """
    Analyze sequence dependence for either 532nm or 820nm series
    """
    def calculate_area(pl_spectrum, wavelengths):
        return np.trapz(pl_spectrum, wavelengths)
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })
    
    for particle_name, data in particles.items():
        pl_data = data[f'pl_{wavelength}']
        powers = data[f'pl_{wavelength}_powers']  # Convert to µW
        wavelengths = data['pl_wavelengths']
        
        # Calculate integrated intensities
        integrated_intensities = [calculate_area(spectrum, wavelengths) 
                                for spectrum in pl_data]
        
        # Create sequence numbers
        sequence = list(range(1, len(powers) + 1))
        
        plt.figure(figsize=(8, 6))
        plt.plot(sequence, integrated_intensities, 'o-', color='blue', markersize=8)
        
        # Label points with power values
        for i, (seq, intensity, power) in enumerate(zip(sequence, integrated_intensities, powers)):
            plt.annotate(f'{power:.1f} µW', 
                        (seq, intensity),
                        xytext=(0, 10), 
                        textcoords='offset points',
                        ha='center',
                        fontsize=9)
        
        plt.xticks(sequence)
        plt.xlabel('Measurement Sequence')
        plt.ylabel('Integrated PL Intensity (a.u.)')
        plt.title(f'{particle_name} - {wavelength}nm Sequential Analysis')
        #plt.yscale('log')
        
        # Add arrows showing measurement sequence
        for i in range(len(sequence)-1):
            plt.annotate('', 
                        xy=(sequence[i+1], integrated_intensities[i+1]),
                        xytext=(sequence[i], integrated_intensities[i]),
                        arrowprops=dict(arrowstyle='->',
                                      color='gray',
                                      alpha=0.5))
        
        plt.tight_layout()
        plt.show()

    """
    Analyze power dependence with optional series specification
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    wavelength : int
        Either 532 or 820 to specify which wavelength to analyze
    series : str, optional
        For 532nm data, specify None for first series or '0' for second series
    """
    def calculate_area(pl_spectrum, wavelengths):
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wavelengths))
    
    plt.figure(figsize=(10, 7))
    
    all_intensities = []
    normalized_intensities = []
    powers = None
    
    # 确定要使用的数据键
    data_key = f'pl_{wavelength}'
    if wavelength == 532 and series == '0':
        data_key = 'pl_532_0'
        title_suffix = ' (Second Series)'
    else:
        title_suffix = ''
    
    wavelengths_key = f'{data_key}_wavelengths'
    powers_key = f'{data_key}_powers'
    
    for particle_name, data in particles.items():
        pl_data = data[data_key]
        wavelengths = data[wavelengths_key]
        current_powers = data[powers_key]
        
        if powers is None:
            powers = current_powers
        
        if pl_data and wavelengths is not None:
            integrated_intensities = [calculate_area(spectrum, wavelengths) 
                                    for spectrum in pl_data]
            
            # Normalize to first power point
            normalized = np.array(integrated_intensities) / integrated_intensities[0]
            normalized_intensities.append(normalized)
            
            plt.plot(powers, normalized, 'o-', alpha=0.3, label=particle_name)
    
    if normalized_intensities:
        normalized_intensities = np.array(normalized_intensities)
        mean_intensities = np.mean(normalized_intensities, axis=0)
        std_dev = np.std(normalized_intensities, axis=0)
        
        plt.errorbar(powers, mean_intensities, yerr=std_dev,
                    fmt='o-', color='black', linewidth=2, label='Average',
                    markersize=8, capsize=5)
        
        plt.xlabel('Laser Power (µW)')
        plt.ylabel('Normalized PL Intensity')
        plt.title(f'{wavelength}nm Power Dependence{title_suffix}')
        #plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Print statistics
        print(f"\n{wavelength}nm Power Dependence{title_suffix} Statistics:")
        print("Power (µW) | Mean Norm. Intensity | Std Dev")
        print("-" * 45)
        for p, m, s in zip(powers, mean_intensities, std_dev):
            print(f"{p:9.1f} | {m:18.2f} | {s:.2f}")
        
        return powers, mean_intensities, std_dev
    else:
        print(f"No valid data found for {wavelength}nm analysis{title_suffix}")
        plt.close()
        return None, None, None
def analyze_power_dependence_norm_with_new532(particles, wavelength=532, series=None):
    """
    Analyze power dependence with standard error
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    wavelength : int
        Either 532 or 820 to specify which wavelength to analyze
    series : str, optional
        For 532nm data, specify None for first series or '0' for second series
    """
    def calculate_area(pl_spectrum, wavelengths):
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wavelengths))
    
    plt.figure(figsize=(10, 7))
    
    all_intensities = []
    normalized_intensities = []
    powers = None
    
    # 确定要使用的数据键
    data_key = f'pl_{wavelength}'
    if wavelength == 532 and series == '0':
        data_key = 'pl_532_0'
        title_suffix = ' (Second Series)'
    else:
        title_suffix = ''
    
    wavelengths_key = f'{data_key}_wavelengths'
    powers_key = f'{data_key}_powers'
    
    for particle_name, data in particles.items():
        pl_data = data[data_key]
        wavelengths = data[wavelengths_key]
        current_powers = data[powers_key]
        
        if powers is None:
            powers = current_powers
        
        if pl_data and wavelengths is not None:
            integrated_intensities = [calculate_area(spectrum, wavelengths) 
                                    for spectrum in pl_data]
            
            # Normalize to first power point
            normalized = np.array(integrated_intensities) / integrated_intensities[0]
            normalized_intensities.append(normalized)
            
            plt.plot(powers, normalized, 'o-', alpha=0.3, label=particle_name)
    
    if normalized_intensities:
        normalized_intensities = np.array(normalized_intensities)
        mean_intensities = np.mean(normalized_intensities, axis=0)
        # 计算标准误差 (standard error)
        std_error = np.std(normalized_intensities, axis=0) / np.sqrt(len(normalized_intensities))
        
        plt.errorbar(powers, mean_intensities, yerr=std_error,
                    fmt='o-', color='black', linewidth=2, label='Average',
                    markersize=8, capsize=5)
        
        plt.xlabel('Laser Power (µW)')
        plt.ylabel('Normalized PL Intensity')
        plt.title(f'{wavelength}nm Power Dependence{title_suffix}')
        #plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 打印统计信息，包括粒子数量
        n_particles = len(normalized_intensities)
        print(f"\n{wavelength}nm Power Dependence{title_suffix} Statistics:")
        print(f"Number of particles analyzed: {n_particles}")
        print("Power (µW) | Mean Norm. Intensity | Std Error")
        print("-" * 50)
        for p, m, s in zip(powers, mean_intensities, std_error):
            print(f"{p:9.1f} | {m:18.2f} | {s:.3f}")
        
        return powers, mean_intensities, std_error
    else:
        print(f"No valid data found for {wavelength}nm analysis{title_suffix}")
        plt.close()
        return None, None, None
# Parameters
low_lim_DF = 490
high_lim_DF = 900
int_time = 1

# Example usage
file_path = 'C:/NP_python/lab1/new/2024-11-13_NEW_TRACKING.h5' 

# Print file structure (optional)
# print_hdf5_structure(file_path)

# Load and process data
particles_data = load_and_process_data(file_path, 
                                     scan_folder='scan4_z532-820-z532z', 
                                     particle_range=(0, 50))

# Generate plots
#plot_data(particles_data)

# Analyze power dependence
analyze_power_dependence(particles_data, wavelength=532)
analyze_power_dependence(particles_data, wavelength=820)
analyze_power_dependence_norm_with_new532(particles_data, wavelength=532)
analyze_power_dependence_norm_with_new532(particles_data, wavelength=820)
analyze_power_dependence_norm_with_new532(particles_data, wavelength=532, series='0')  # 第二次532nm

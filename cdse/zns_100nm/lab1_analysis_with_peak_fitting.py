# -*- coding: utf-8 -*-
"""
Created on Wed Mar 13 17:32:28 2024
Simple plot for single partile in lab7 simpoer power seris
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

def load_and_process_data(file_path, scan_folder='scan2_z532-820z', particle_range=(0, 1)):
    with h5py.File(file_path, 'r') as f:
        scan_group = f[scan_folder]
        particles = {}
        
        # Background mapping dictionary
        bg_mapping = {
            '5s': 'bg_laser_off_5s',
            '10s': 'bg_laser_off_10',
            '15s': 'bg_laser_off_15s'
        }
        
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
                
                # Load backgrounds from scan_1/Particle_0/Power_Series820
                backgrounds = {}
                try:
                    bg_group = f['AndorData']
                    for int_time, bg_name in bg_mapping.items():
                        if bg_name in bg_group:
                            backgrounds[int_time] = bg_group[bg_name][()]
                except KeyError as e:
                    print(f"Warning: Could not load backgrounds: {e}")
                
                # Process 532nm power series
                pl_532_data = []
                pl_532_powers = []
                pl_532_int_times = []
                if 'Power_Series532' in particle_data:
                    power_group = particle_data['Power_Series532']
                    for angle_name in ['angle_10.0_0', 'angle_30.0', 'angle_50.0', 
                                     'angle_30.0_0', 'angle_10.0_0']:
                        if isinstance(power_group[angle_name], h5py.Dataset):
                            pl_series = power_group[angle_name][()]
                            power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_532
                            int_time = power_group[angle_name].attrs['integration_time']
                            
                            pl_532_data.append(pl_series)
                            pl_532_powers.append(power)
                            pl_532_int_times.append(int_time)
                            
                            if 'wavelengths' in power_group[angle_name].attrs:
                                pl_wavelengths = power_group[angle_name].attrs['wavelengths']
                                
                # Process 820nm power series with corresponding backgrounds
                pl_820_data = []
                pl_820_powers = []
                pl_820_int_times = []
                if 'Power_Series820' in particle_data:
                    power_group = particle_data['Power_Series820']
                    for angle_name in  ['angle_240.0', 'angle_330.0', 'angle_0.0', 'angle_20.0', 'angle_30.0', 
                                     'angle_40.0', 'angle_50.0', 'angle_60.0', 'angle_80.0', 'angle_100.0',
                                     'angle_80.0_0', 'angle_60.0_0', 'angle_50.0_0', 'angle_40.0_0', 
                                     'angle_30.0_0', 'angle_20.0_0', 'angle_0.0_0', 
                                     'angle_330.0_0','angle_240.0_0']:
                        if isinstance(power_group[angle_name], h5py.Dataset):
                            pl_series = power_group[angle_name][()]
                            power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_820
                            int_time = power_group[angle_name].attrs['integration_time']
                            
                            # Match with appropriate background
                            int_time_str = f"{int(int_time)}s"
                            if int_time_str in backgrounds:
                                # Subtract corresponding background
                                pl_series = pl_series - backgrounds[int_time_str]
                            else:
                                print(f"Warning: No matching background for integration time {int_time_str}")
                            
                            pl_820_data.append(pl_series)
                            pl_820_powers.append(power)
                            pl_820_int_times.append(int_time)
                
                # Process PL data with wavelength filtering
                pl_532_processed, wl_532 = process_pl(pl_532_data, pl_532_powers, pl_wavelengths, '532', pl_532_int_times) if pl_532_data else ([], None)
                pl_820_processed, wl_820 = process_pl(pl_820_data, pl_820_powers, pl_wavelengths, '820', pl_820_int_times) if pl_820_data else ([], None)
                
                # Store processed data
                particles[particle_name] = {
                    'df_before': df_before_processed,
                    'df_after': df_after_processed,
                    'df_wavelengths': df_wl_before,
                    'pl_532': pl_532_processed,
                    'pl_532_powers': np.array(pl_532_powers) if pl_532_powers else None,
                    'pl_532_wavelengths': wl_532,
                    'pl_532_int_times': np.array(pl_532_int_times) if pl_532_int_times else None,
                    'pl_820': pl_820_processed,
                    'pl_820_powers': np.array(pl_820_powers) if pl_820_powers else None,
                    'pl_820_wavelengths': wl_820,
                    'pl_820_int_times': np.array(pl_820_int_times) if pl_820_int_times else None
                }
                
            else:
                print(f"{particle_name} not found in the file")
                print('Total available particle number:', len(list(scan_group.keys())))
                
    return particles



def process_pl(pl_data, powers, wavelengths=None, wavelength_type=None, int_times=None):
    """
    Process PL data with individual integration times for each spectrum
    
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
    int_times : list
        List of integration times for each spectrum
    """
    processed_pl = []
    filtered_wavelengths = wavelengths
    
    for pl, power, int_time in zip(pl_data, powers, int_times):
        processed = pl - np.min(pl)  # Background subtraction
        processed = processed / power  # Power normalization
        processed = processed / int_time  # Integration time normalization
        processed = reduceNoise(processed)  # Noise reduction
        
        # Apply wavelength filtering for 820nm data
        if wavelength_type == '820' and wavelengths is not None:
            filtered_wavelengths, processed = wl_mask_splitting(wavelengths, processed, 600, 700)
            processed = reduceNoise(processed)
            
        # Ensure no negative values
        processed = processed - np.min(processed)
        
        processed_pl.append(processed)
    
    return processed_pl, filtered_wavelengths


def plot_data(particles):
    """
    Plot the processed data including both 532nm and 820nm power series
    """
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 11,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14
    })
    
    for particle_name, data in particles.items():
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15), sharex=True)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump')
        ax1.plot(x_df, data['df_after'], label='After Laser Pump')
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.legend(frameon=False)
        
        # Plot 532nm PL data
        if data['pl_532'] is not None and len(data['pl_532']) > 0:  # 检查数据是否存在
            x_pl_532 = data['pl_532_wavelengths']
            for i, (pl, power) in enumerate(zip(data['pl_532'], data['pl_532_powers'])):
                label = f'532nm Power: {power:.1f} µW'
                ax2.plot(x_pl_532, pl, label=label)
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.legend(frameon=False)
            #ax2.set_yscale('log')
        
        # Plot 820nm PL data
        if data['pl_820'] is not None and len(data['pl_820']) > 0:  # 检查数据是否存在
            x_pl_820 = data['pl_820_wavelengths']
            for i, (pl, power) in enumerate(zip(data['pl_820'], data['pl_820_powers'])):
                label = f'820nm Power: {power:.1f} µW'
                ax3.plot(x_pl_820, pl, label=label)
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False)
            #ax3.set_yscale('log')
        
        # Set shared x-axis range
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        
        # Remove x-axis labels from top subplots
        ax1.tick_params(labelbottom=False)
        ax2.tick_params(labelbottom=False)
        
        plt.tight_layout()
        plt.show()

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


def check_intensity_in_range(spectrum, wavelengths, range_limits):
    """Helper function to check max intensity within specified range"""
    if range_limits:
        min_wl, max_wl = range_limits
        mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
        return np.max(spectrum[mask])
    return np.max(spectrum)

def analyze_power_dependence(particles, wavelength=532, integration_range=None, noise_threshold=0.25):
    """
    Analyze power dependence with optional wavelength integration range
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    wavelength : int
        Excitation wavelength (532 or 820)
    integration_range : tuple, optional
        (min_wavelength, max_wavelength) for integration range
    noise_threshold : float
        Threshold for filtering out noisy data (in cts mW^-1 s^-1)
    """
    def calculate_area(pl_spectrum, wavelengths, range_limits=None):
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            wavelengths = wavelengths[mask]
            pl_spectrum = pl_spectrum[mask]
        
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wavelengths))

    plt.figure(figsize=(10, 7))
    
    all_intensities = []
    powers = None
    valid_particles = 0
    total_particles = 0
    
    for particle_name, data in particles.items():
        total_particles += 1
        pl_data = data[f'pl_{wavelength}']
        wavelengths = data[f'pl_{wavelength}_wavelengths']
        current_powers = data[f'pl_{wavelength}_powers']
        
        if powers is None:
            powers = current_powers
        
        if pl_data and wavelengths is not None:
            # Check highest intensity in the spectrum within integration range
            max_pl_intensity = max([check_intensity_in_range(spectrum, wavelengths, integration_range) 
                                  for spectrum in pl_data])
            if wavelength == 820 and max_pl_intensity <= noise_threshold:
                print(f"Skipping {particle_name}: Max PL intensity in range ({max_pl_intensity:.3f}) below threshold")
                continue
            
            integrated_intensities = [calculate_area(spectrum, wavelengths, integration_range) 
                                    for spectrum in pl_data]
            
            valid_particles += 1
            plt.plot(powers, integrated_intensities, 'o-', alpha=0.3, label=particle_name)
            all_intensities.append(integrated_intensities)
    
    if all_intensities:
        all_intensities = np.array(all_intensities)
        mean_intensities = np.mean(all_intensities, axis=0)
        std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))
        
        plt.errorbar(powers, mean_intensities, yerr=std_error,
                    fmt='o-', color='black', linewidth=2, label='Average',
                    markersize=8, capsize=5)
        
        plt.xlabel('Laser Power (µW)')
        plt.ylabel('Integrated PL intensity\n(cts mW$^{-1}$s$^{-1}$)')
        plt.xscale('log')
        plt.yscale('log')
        integration_range_text = f" ({integration_range[0]}-{integration_range[1]}nm)" if integration_range else ""
        plt.title(f'{wavelength}nm Power Dependence{integration_range_text}\n'
                 f'Valid particles: {valid_particles}/{total_particles}')
        plt.grid(True, alpha=0.3)
        
        print(f"\n{wavelength}nm Power Dependence Statistics{integration_range_text}:")
        print(f"Analyzed {valid_particles} out of {total_particles} particles")
        print("Power (µW) | Mean Intensity | Std Error")
        print("-" * 45)
        for p, m, s in zip(powers, mean_intensities, std_error):
            print(f"{p:9.1f} | {m:.2e} | {s:.2e}")
        
        return powers, mean_intensities, std_error
    else:
        print(f"No valid data found for {wavelength}nm analysis")
        plt.close()
        return None, None, None

def analyze_power_dependence_norm1(particles, wavelength=532, integration_range=None, noise_threshold=0.25):
    """
    Analyze power dependence with normalization to the first (lowest) power point
    with optional wavelength integration range
    """
    def calculate_area(pl_spectrum, wavelengths, range_limits=None):
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            wavelengths = wavelengths[mask]
            pl_spectrum = pl_spectrum[mask]
            
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wavelengths))
    
    plt.figure(figsize=(10, 7))
    
    all_intensities = []
    normalized_intensities = []
    powers = None
    valid_particles = 0
    total_particles = 0
    
    for particle_name, data in particles.items():
        total_particles += 1
        pl_data = data[f'pl_{wavelength}']
        wavelengths = data[f'pl_{wavelength}_wavelengths']
        current_powers = data[f'pl_{wavelength}_powers']
        
        if powers is None:
            powers = current_powers
        
        if pl_data and wavelengths is not None:
            # Check highest intensity in the spectrum within integration range
            max_pl_intensity = max([check_intensity_in_range(spectrum, wavelengths, integration_range) 
                                  for spectrum in pl_data])
            if wavelength == 820 and max_pl_intensity <= noise_threshold:
                print(f"Skipping {particle_name}: Max PL intensity in range ({max_pl_intensity:.3f}) below threshold")
                continue
            
            integrated_intensities = [calculate_area(spectrum, wavelengths, integration_range) 
                                    for spectrum in pl_data]
            
            valid_particles += 1
            all_intensities.append(integrated_intensities)
            
            normalized = np.array(integrated_intensities) / integrated_intensities[0]
            normalized_intensities.append(normalized)
            
            plt.plot(powers, normalized, 'o-', alpha=0.3, label=particle_name)
    
    if normalized_intensities:
        normalized_intensities = np.array(normalized_intensities)
        mean_intensities = np.mean(normalized_intensities, axis=0)
        std_error = np.std(normalized_intensities, axis=0) / np.sqrt(len(normalized_intensities))
        
        plt.errorbar(powers, mean_intensities, yerr=std_error,
                    fmt='o-', color='black', linewidth=2, label='Average',
                    markersize=8, capsize=5)
        
        plt.xlabel('Laser Power (µW)')
        plt.ylabel('Normalized PL Intensity (a.u.)')
        integration_range_text = f" ({integration_range[0]}-{integration_range[1]}nm)" if integration_range else ""
        plt.title(f'{wavelength}nm Power Dependence{integration_range_text}\n'
                 f'Valid particles: {valid_particles}/{total_particles}')
        plt.grid(True, alpha=0.3)
        
        print(f"\n{wavelength}nm Power Dependence Statistics{integration_range_text}:")
        print(f"Analyzed {valid_particles} out of {total_particles} particles")
        print("Power (µW) | Normalized Intensity | Std Error")
        print("-" * 50)
        for p, m, s in zip(powers, mean_intensities, std_error):
            print(f"{p:9.1f} | {m:18.2f} | {s:.2e}")
        
        return powers, mean_intensities, std_error
    else:
        print(f"No valid data found for {wavelength}nm analysis")
        plt.close()
        return None, None, None

# Parameters
low_lim_DF = 490
high_lim_DF = 900

# Power correction factors
POWER_CORRECTION_532 = 0.035381750465549346
POWER_CORRECTION_820 = 0.097

# Example usage
file_path = r'C:\NP_python\lab1\cdse-100NpoM\new.h5' 

# Print file structure (optional)
# print_hdf5_structure(file_path)

# Load and process data
particles_data = load_and_process_data(file_path, 
                                     scan_folder='scan_1', 
                                     particle_range=(0, 10))

# Generate plots
#plot_data(particles_data)

# Analyze power dependence
analyze_power_dependence(particles_data, wavelength=532)
analyze_power_dependence(particles_data, wavelength=820, integration_range=(600, 680), noise_threshold=0.4)
#analyze_power_dependence_norm1(particles_data, wavelength=532)
#analyze_power_dependence_norm1(particles_data, wavelength=820, integration_range=(600, 680), noise_threshold=0.45)


#%%




'''
statistical all results


'''
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from collections import defaultdict

def gaussian(x, amp, cen, wid):
    """Simple Gaussian function"""
    return amp * np.exp(-(x - cen)**2 / (2 * wid**2))

def multi_gaussian_shared_width(x, *params):
    """
    Multiple Gaussian peaks with shared width
    First parameter is the shared width, followed by (amplitude, center) pairs
    """
    y = np.zeros_like(x)
    shared_width = params[0]
    for i in range(1, len(params), 2):
        amp = params[i]
        cen = params[i + 1]
        y = y + gaussian(x, amp, cen, shared_width)
    return y

def analyze_power_series_statistics(particles, integration_range=(600, 680), 
                                  target_width=6.0, width_range=2.0,
                                  noise_threshold=0.4, plot_indivi = True):
    """
    Analyze power series with noise filtering and generate statistics across particles
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    integration_range : tuple
        (min_wavelength, max_wavelength) for analysis
    target_width : float
        Target peak width in nm
    width_range : float
        Allow width to vary by ±width_range nm around target_width
    noise_threshold : float
        Threshold for filtering out noisy particles
    """
    def fit_all_powers(all_wavelengths, all_intensities, powers, shared_width):
        """Helper function to fit all power levels with a single width parameter"""
        total_residual = 0
        all_fits = []
        
        for wavelengths, intensity in zip(all_wavelengths, all_intensities):
            # Normalize intensity
            intensity_norm = intensity / np.max(intensity)
            
            # Get the wavelength at maximum intensity as a reference
            max_intensity_idx = np.argmax(intensity_norm)
            center_wavelength = wavelengths[max_intensity_idx]
            
            # Initial parameters for this power (excluding width)
            initial_params = [
                0.6, center_wavelength - 8,  # peak 1
                1.0, center_wavelength,      # peak 2
                0.6, center_wavelength + 8   # peak 3
            ]
            
            # Set bounds for the parameters (excluding width)
            lower_bounds = [
                0.1, center_wavelength - 15,  # peak 1
                0.1, center_wavelength - 10,  # peak 2
                0.1, center_wavelength + 3    # peak 3
            ]
            
            upper_bounds = [
                2.0, center_wavelength - 3,   # peak 1
                2.0, center_wavelength + 10,  # peak 2
                2.0, center_wavelength + 15   # peak 3
            ]
            
            try:
                def fitting_function(x, *params):
                    """Local function using the shared width"""
                    return multi_gaussian_shared_width(x, shared_width, *params)
                
                # Perform the fit with fixed width
                popt, _ = curve_fit(fitting_function, wavelengths, intensity_norm,
                                  p0=initial_params,
                                  bounds=(lower_bounds, upper_bounds))
                
                # Calculate fit and residual
                fit_result = fitting_function(wavelengths, *popt)
                residual = np.sum((intensity_norm - fit_result)**2)
                total_residual += residual
                
                # Store results
                all_fits.append((popt, fit_result))
                
            except RuntimeError:
                return float('inf'), None
        
        # Add penalty for deviating from target width
        width_penalty = ((shared_width - target_width) / width_range) ** 2
        total_residual = total_residual * (1 + width_penalty)
        
        return total_residual, all_fits

    all_results = {}
    all_peak_positions = defaultdict(lambda: defaultdict(list))  # {power: {peak_idx: [positions]}}
    all_peak_areas = defaultdict(lambda: defaultdict(list))      # {power: {peak_idx: [areas]}}
    valid_particle_count = 0
    total_particle_count = 0
    
    for particle_name, data in particles.items():
        total_particle_count += 1
        pl_data = data['pl_820']
        wavelengths = data['pl_820_wavelengths']
        powers = data['pl_820_powers']
        
        if pl_data and wavelengths is not None:
            # Apply wavelength range filter
            mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
            wl_filtered = wavelengths[mask]
            
            # Check maximum intensity against threshold
            max_pl_intensity = max([np.max(spec[mask]) for spec in pl_data])
            if max_pl_intensity <= noise_threshold:
                print(f"Skipping {particle_name}: Max PL intensity ({max_pl_intensity:.3f}) below threshold")
                continue
                
            valid_particle_count += 1
            print(f"\nAnalyzing {particle_name}")
            
            # Prepare valid power data
            valid_powers = []
            valid_wavelengths = []
            valid_intensities = []
            
            for pl_spectrum, power in zip(pl_data, powers):
                pl_filtered = pl_spectrum[mask]
                if np.max(pl_filtered) >= 0.05 * np.max([np.max(spec[mask]) for spec in pl_data]):
                    valid_powers.append(power)
                    valid_wavelengths.append(wl_filtered)
                    valid_intensities.append(pl_filtered)
            
            # Find optimal global width
            width_values = np.linspace(target_width - width_range, 
                                     target_width + width_range, 
                                     41)  # Fine steps within range
            
            best_width = target_width
            best_residual = float('inf')
            best_fits = None
            
            for width in width_values:
                residual, fits = fit_all_powers(valid_wavelengths, valid_intensities, 
                                              valid_powers, width)
                if residual < best_residual:
                    best_residual = residual
                    best_width = width
                    best_fits = fits
            
            print(f"Optimal global width: {best_width:.1f} nm")
            
            # Process results
            particle_results = []
            
            for idx, ((popt, fit_result), power, wavelengths, intensity) in enumerate(
                    zip(best_fits, valid_powers, valid_wavelengths, valid_intensities)):
                
                # Normalize intensit
                # Normalize intensity for plotting
                intensity_norm = intensity / np.max(intensity)
                
                # Calculate R-squared
                residuals = intensity_norm - fit_result
                r_squared = 1 - np.sum(residuals**2) / np.sum((intensity_norm - np.mean(intensity_norm))**2)
                
                # Organize peak information and sort by center wavelength
                peaks_info = []
                for i in range(0, len(popt), 2):
                    peaks_info.append({
                        'amplitude': popt[i],
                        'center': popt[i+1],
                        'width': best_width,
                        'area': popt[i] * best_width * np.sqrt(2*np.pi)
                    })
                
                # Sort peaks by center wavelength
                peaks_info.sort(key=lambda x: x['center'])
                
                # Store sorted peak information
                for peak_idx, peak in enumerate(peaks_info):
                    all_peak_positions[power][peak_idx].append(peak['center'])
                    all_peak_areas[power][peak_idx].append(peak['area'])
                
                results = {
                    'power': power,
                    'peaks': peaks_info,
                    'shared_width': best_width,
                    'r_squared': r_squared,
                    'fitted_curve': fit_result
                }
                
                particle_results.append(results)
                
                if plot_indivi == True:
                    # Plot individual fits
                    plt.figure(figsize=(10, 6))
                    plt.plot(wavelengths, intensity_norm, 'b-', label='Data')
                    plt.plot(wavelengths, fit_result, 'r--', label='Total Fit')
                    
                    for i, peak in enumerate(peaks_info):
                        single_gaussian = gaussian(wavelengths, 
                                                peak['amplitude'],
                                                peak['center'],
                                                peak['width'])
                        plt.plot(wavelengths, single_gaussian, '--',
                                label=f'Peak {i+1}: {peak["center"]:.1f}nm')
                    
                    plt.xlabel('Wavelength (nm)')
                    plt.ylabel('Normalized PL Intensity')
                    plt.title(f'{particle_name} - Power: {power:.1f} µW\n'
                             f'R² = {r_squared:.3f}, Width = {best_width:.1f}nm')
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.show()
                    
                    # Print results
                    print(f"\nPower: {power:.1f} µW")
                    print("-" * 30)
                    for i, peak in enumerate(peaks_info):
                        print(f"Peak {i+1}:")
                        print(f"  Center: {peak['center']:.1f} nm")
                        print(f"  Relative Area: {peak['area']:.3f}")
                    print(f"R-squared: {r_squared:.3f}")
                
            all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")
    
    # Generate summary statistics plots

    if all_results:
        # 收集所有粒子在每个时间点的数据
        temporal_stats = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        # Structure: {measurement_idx: {peak_idx: {'positions': [], 'areas': []}}}
        
        # 获取最大的测量点数量
        max_measurements = max(len(results) for results in all_results.values())
        
        # 按测量顺序收集每个时间点的所有粒子数据
        for particle_results in all_results.values():
            for measurement_idx, result in enumerate(particle_results):
                power = result['power']
                for peak_idx, peak in enumerate(result['peaks']):
                    temporal_stats[measurement_idx][peak_idx]['powers'].append(power)
                    temporal_stats[measurement_idx][peak_idx]['positions'].append(peak['center'])
                    temporal_stats[measurement_idx][peak_idx]['areas'].append(peak['area'])
        
        # 计算每个时间点的统计量
        temporal_data = {
            'measurement_idx': [],
            'powers': [],
            'power_std': [],
            'positions': {i: {'mean': [], 'std': []} for i in range(3)},
            'areas': {i: {'mean': [], 'std': []} for i in range(3)}
        }
        
        # 计算统计量
        for idx in range(max_measurements):
            if idx in temporal_stats:
                temporal_data['measurement_idx'].append(idx)
                
                # 计算功率的平均值和标准差
                all_powers = []
                for peak_idx in range(3):
                    all_powers.extend(temporal_stats[idx][peak_idx]['powers'])
                temporal_data['powers'].append(np.mean(all_powers))
                temporal_data['power_std'].append(np.std(all_powers) / np.sqrt(len(all_powers)))
                
                # 计算每个峰的位置和面积的统计量
                for peak_idx in range(3):
                    positions = temporal_stats[idx][peak_idx]['positions']
                    areas = temporal_stats[idx][peak_idx]['areas']
                    
                    temporal_data['positions'][peak_idx]['mean'].append(np.mean(positions))
                    temporal_data['positions'][peak_idx]['std'].append(np.std(positions) / np.sqrt(len(positions)))
                    
                    temporal_data['areas'][peak_idx]['mean'].append(np.mean(areas))
                    temporal_data['areas'][peak_idx]['std'].append(np.std(areas) / np.sqrt(len(areas)))
        
        # Plot statistical summary with temporal order
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = ['b', 'g', 'r']
        for peak_idx in range(3):
            # Plot peak positions
            ax1.errorbar(temporal_data['powers'], 
                        temporal_data['positions'][peak_idx]['mean'],
                        yerr=temporal_data['positions'][peak_idx]['std'],
                        xerr=temporal_data['power_std'],
                        fmt='o-', color=colors[peak_idx],
                        label=f'Peak {peak_idx+1}',
                        capsize=5,
                        markersize=8)
            
            # Plot relative areas
            ax2.errorbar(temporal_data['powers'], 
                        temporal_data['areas'][peak_idx]['mean'],
                        yerr=temporal_data['areas'][peak_idx]['std'],
                        xerr=temporal_data['power_std'],
                        fmt='o-', color=colors[peak_idx],
                        label=f'Peak {peak_idx+1}',
                        capsize=5,
                        markersize=8)
        
        ax1.set_xlabel('Power (µW)')
        ax1.set_ylabel('Peak Position (nm)')
        ax1.set_title('Average Peak Positions vs Power')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlabel('Power (µW)')
        ax2.set_ylabel('Relative Area')
        ax2.set_title('Average Peak Areas vs Power')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle('Statistical Summary Across Particles', fontsize=14)
        plt.tight_layout()
        plt.show()
        
        # Print statistical summary
        print("\nStatistical Summary (Temporal Order):")
        print("-" * 50)
        for idx, power in enumerate(temporal_data['powers']):
            print(f"\nMeasurement {idx+1} - Power: {power:.1f} ± {temporal_data['power_std'][idx]:.1f} µW")
            print("Peak Positions (nm):")
            for peak_idx in range(3):
                pos_mean = temporal_data['positions'][peak_idx]['mean'][idx]
                pos_std = temporal_data['positions'][peak_idx]['std'][idx]
                area_mean = temporal_data['areas'][peak_idx]['mean'][idx]
                area_std = temporal_data['areas'][peak_idx]['std'][idx]
                print(f"  Peak {peak_idx+1}: {pos_mean:.1f} ± {pos_std:.1f} nm")
                print(f"    Area: {area_mean:.3f} ± {area_std:.3f}")
    if all_results:
        # 整理统计数据为字典格式
        statistics = {
            'temporal_data': temporal_data,
            'measurement_info': {
                'n_particles': len(all_results),
                'n_measurements': len(temporal_data['powers']),
            }
        }
    else:
        statistics = None

    return all_results, statistics


results, statistics = analyze_power_series_statistics(
    particles_data,
    integration_range=(600, 680),
    target_width=6.0,        # 目标峰宽
    width_range=2.0,         # 允许的峰宽变化范围
    noise_threshold=0.4,      # 噪声阈值
    plot_indivi=False
)
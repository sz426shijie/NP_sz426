# -*- coding: utf-8 -*-
"""
Created on Wed May  7 17:59:41 2025

@author: cj
"""

import numpy as np
import matplotlib.pyplot as plt
import h5py
from scipy.signal import butter, filtfilt, find_peaks
from collections import defaultdict
import os
from tqdm import tqdm
import cv2 as cv
import matplotlib
from scipy.optimize import curve_fit

# Reusing your existing functions
def butterLowpassFiltFilt(data, cutoff=1500, fs=60000, order=1):
    '''Apply Butterworth low-pass filter'''
    nyq = 0.5 * fs
    normalCutoff = cutoff / nyq
    b, a = butter(order, normalCutoff, btype='low', analog=False)
    yFiltered = filtfilt(b, a, data)
    return yFiltered

def reduceNoise(y, factor=10, cutoff=1500, fs=60000):
    '''Noise reduction processing'''
    ySmooth = butterLowpassFiltFilt(y, cutoff=cutoff, fs=fs)
    yNoise = y - ySmooth
    yNoise /= factor
    y = ySmooth + yNoise
    return y

def integrate_spectrum(spectrum, wavelengths, wl_min=600, wl_max=675):
    '''Integrate spectrum within specified wavelength range'''
    mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
    return np.abs(np.trapz(spectrum[mask], wavelengths[mask]))

# Helper function from DF code
def cmap_map(function, cmap):
    """ Applies function (which should operate on vectors of shape 3: [r, g, b]), on colormap cmap.
    This routine will break any discontinuous points in a colormap.
    """
    cdict = cmap._segmentdata
    step_dict = {}
    # Firt get the list of points where the segments start or end
    for key in ('red', 'green', 'blue'):
        step_dict[key] = list(map(lambda x: x[0], cdict[key]))
    step_list = sum(list(step_dict.values()), [])
    step_list = np.array(list(set(step_list)))
    # Then compute the LUT, and apply the function to the LUT
    reduced_cmap = lambda step : np.array(cmap(step)[0:3])
    old_LUT = np.array(list(map(reduced_cmap, step_list)))
    new_LUT = np.array(list(map(function, old_LUT)))
    # Now try to make a minimal segment definition of the new LUT
    cdict = {}
    for i, key in enumerate(['red','green','blue']):
        this_cdict = {}
        for j, step in enumerate(step_list):
            if step in step_dict[key]:
                this_cdict[step] = new_LUT[j, i]
            elif new_LUT[j,i] != old_LUT[j, i]:
                this_cdict[step] = new_LUT[j, i]
        colorvector = list(map(lambda x: x + (x[1], ), sorted(this_cdict.items())))
        cdict[key] = colorvector
    return matplotlib.colors.LinearSegmentedColormap('colormap',cdict,1024)

# Gaussian function from DF code
def Gaussian(y, x): 
    """
    Fits data with a Gaussian function
    Returns (center, fwhm, best_fit_amplitude, x_array, std)
    """
    mean = sum(x*y)/sum(y)
    sigma = np.sqrt(sum(y*(x-mean)**2)/sum(y))
    
    def Gauss(x, a, x0, sigma):
        return a*np.exp(-(x-x0)**2/(2*sigma**2))
    
    popt, pcov = curve_fit(Gauss, x, y, p0=[max(y), mean, sigma])
    best_fit = Gauss(x, *popt)
    
    center = popt[1]
    fwhm = 2.355*popt[2]  # FWHM = 2.355 * sigma
    
    # Create a higher resolution x-array for smooth plotting
    x_array = np.linspace(min(x), max(x), 1000)
    best_fit_plot = Gauss(x_array, *popt)
    
    return center, fwhm, best_fit, x_array, popt[2]

class CombinedDFPLAnalysis:
    """
    Combined class to analyze darkfield and PL spectra together
    """
    def __init__(self, df_file_path=None, pl_file_path=None, bg_file_path=None):
        # DF parameters
        self.df_file_path = df_file_path
        self.df_wavelength_range = (500, 950)
        self.bin_width = 10  # Width of each bin in nm
        self.bin_threshold = 3  # Minimum particles in a bin to analyze
        self.prominence = 0.0005  # For peak finding
        self.width_find_peak = 35
        self.peak_cutoff = (600, 900)
        
        # PL parameters
        self.pl_file_path = pl_file_path
        self.bg_file_path = bg_file_path
        self.pl_wl_range_820 = (600, 675)
        self.pl_wl_range_532 = (600, 675)
        self.power_correction_820 = 0.097
        self.power_correction_532 = 0.035381750465549346
        
        # Results containers
        self.particles = {}
        self.df_bins = {}
        self.bin_peak_wavelengths = []
        self.bin_spectra = []
        self.bin_particle_names = []
        self.pl_results_by_bin = {}
    
    def load_and_process_data(self, particle_range=(0, 100)):
        """Load and process both DF and PL data"""
        # Load background data first if provided
        background_full = None
        bg_wavelengths = None
        
        if self.bg_file_path:
            try:
                with h5py.File(self.bg_file_path, 'r') as f_bg:
                    background_frames = f_bg['ParticleScannerScan_0']['bg7s'][()]
                    bg_wavelengths = f_bg['ParticleScannerScan_0']['bg7s'].attrs['wavelengths']
                    background_avg = np.mean(background_frames, axis=0)
                    
                    # Apply wavelength range filtering
                    bg_wl_mask = (bg_wavelengths >= self.pl_wl_range_820[0]) & (bg_wavelengths <= self.pl_wl_range_820[1])
                    background_full = background_avg[bg_wl_mask]
                    bg_wavelengths = bg_wavelengths[bg_wl_mask]
                    
                    print("Successfully loaded background data")
            except Exception as e:
                print(f"Warning: Could not load background data: {e}")
        
        # Process the main data file
        with h5py.File(self.pl_file_path, 'r') as f:
            particles = {}
            
            for i in range(particle_range[0], particle_range[1] + 1):
                particle_name = f'NPoM_{i}'
                if particle_name not in f:
                    continue
                    
                print(f"\nProcessing {particle_name}")
                particle_data = f[particle_name]
                
                # Create particle entry
                particles[particle_name] = {
                    'df_before_spec': None,
                    'df_after_spec': None,
                    'df_wl': None,
                    'kinetics_820': None,
                    'kinetics_820_wavelengths': None,
                    'kinetics_820_power': None,
                    'kinetics_820_int_time': None,
                    'kinetics_532': None,
                    'kinetics_532_wavelengths': None,
                    'kinetics_532_power': None,
                    'kinetics_532_int_time': None,
                }
                
                # Load dark field data
                try:
                    # Load before data (z_scan_0)
                    df_before_data = particle_data['z_scan_0'][()]
                    df_ref = particle_data['z_scan_0'].attrs['reference']
                    df_bg = particle_data['z_scan_0'].attrs['background']
                    df_wl = particle_data['z_scan_0'].attrs['wavelengths']
                    
                    # Load after data (z_scan_1) if available
                    if 'z_scan_1' in particle_data:
                        df_after_data = particle_data['z_scan_1'][()]
                    else:
                        df_after_data = None
                    
                    # Process before data
                    df_before = np.max(df_before_data, axis=0)
                    denominator = (df_ref - df_bg)
                    denominator = np.where(denominator == 0, np.nan, denominator)
                    df_before_spec = (df_before - df_bg) / denominator
                    df_before_spec = np.nan_to_num(df_before_spec, nan=0.0)
                    df_before_spec = df_before_spec * 100  # Convert to percentage
                    df_before_spec = reduceNoise(df_before_spec)
                    
                    # Process after data if available
                    if df_after_data is not None:
                        df_after = np.max(df_after_data, axis=0)
                        df_after_spec = (df_after - df_bg) / denominator
                        df_after_spec = np.nan_to_num(df_after_spec, nan=0.0)
                        df_after_spec = df_after_spec * 100  # Convert to percentage
                        df_after_spec = reduceNoise(df_after_spec)
                    else:
                        df_after_spec = None
                    
                    # Filter to specified wavelength range
                    df_wl_mask = (df_wl >= self.df_wavelength_range[0]) & (df_wl <= self.df_wavelength_range[1])
                    df_wl = df_wl[df_wl_mask]
                    df_before_spec = df_before_spec[df_wl_mask]
                    if df_after_spec is not None:
                        df_after_spec = df_after_spec[df_wl_mask]
                    
                    # Update dark field data
                    particles[particle_name].update({
                        'df_before_spec': df_before_spec,
                        'df_after_spec': df_after_spec,
                        'df_wl': df_wl,
                    })
                    
                    # Find peaks in DF spectrum for binning
                    peaks, _ = find_peaks(df_before_spec, prominence=self.prominence, width=self.width_find_peak)
                    if len(peaks) > 0:
                        # Get the peak with highest intensity
                        peak_idx = peaks[np.argmax(df_before_spec[peaks])]
                        peak_wavelength = df_wl[peak_idx]
                        particles[particle_name]['df_peak_wavelength'] = peak_wavelength
                        print(f"Found DF peak at {peak_wavelength:.1f} nm")
                    else:
                        particles[particle_name]['df_peak_wavelength'] = None
                        print("No DF peak found")
                
                except KeyError as e:
                    print(f"Warning: Could not load dark field data: {e}")
                
                # Process 820nm kinetics data
                if 'Power_Series820' in particle_data:
                    power_group = particle_data['Power_Series820']
                    angle_name = 'angle_85.0'
                    if angle_name in power_group:
                        # Get raw data
                        pl_series = power_group[angle_name][()]
                        power = power_group[angle_name].attrs['measured_power'] * self.power_correction_820
                        int_time = power_group[angle_name].attrs['integration_time']
                        wavelengths = power_group[angle_name].attrs['wavelengths']
                        
                        print(f"820nm PL data shape: {pl_series.shape}")
                        
                        # Filter wavelength range
                        wl_mask = (wavelengths >= self.pl_wl_range_820[0]) & (wavelengths <= self.pl_wl_range_820[1])
                        wavelengths = wavelengths[wl_mask]
                        pl_series = pl_series[:, wl_mask]
                        
                        # Process data
                        processed_data = pl_series.copy()
                        
                        # Background processing
                        if background_full is not None:
                            processed_data = processed_data - background_full
                        
                        # Baseline correction for each spectrum
                        for j in range(processed_data.shape[0]):
                            spectrum_min = np.min(processed_data[j])
                            processed_data[j] = processed_data[j] - spectrum_min
                        
                        # Power and integration time normalization
                        processed_data_not_power_norm = processed_data / int_time
                        processed_data = processed_data_not_power_norm / power
                        
                        # Noise reduction for each time point
                        processed_spectra = np.zeros_like(processed_data)
                        for j in range(processed_data.shape[0]):
                            processed_spectra[j] = reduceNoise(processed_data[j])
                        
                        # Update 820nm data
                        particles[particle_name].update({
                            'kinetics_820': processed_spectra,
                            'kinetics_820_wavelengths': wavelengths,
                            'kinetics_820_power': power,
                            'kinetics_820_int_time': int_time,
                        })
                
                # Process 532nm kinetics data
                if 'Power_Series532' in particle_data:
                    power_group = particle_data['Power_Series532']
                    angle_name = 'angle_3.0'
                    if angle_name in power_group:
                        # Get raw data
                        pl_series = power_group[angle_name][()]
                        power = power_group[angle_name].attrs['measured_power'] * self.power_correction_532
                        int_time = power_group[angle_name].attrs['integration_time']
                        wavelengths = power_group[angle_name].attrs['wavelengths']
                        
                        print(f"532nm PL data shape: {pl_series.shape}")
                        
                        # Filter wavelength range
                        wl_mask = (wavelengths >= self.pl_wl_range_532[0]) & (wavelengths <= self.pl_wl_range_532[1])
                        wavelengths = wavelengths[wl_mask]
                        pl_series = pl_series[:, wl_mask]
                        
                        # Process data
                        processed_data = pl_series.copy()
                        
                        # Background processing
                        if background_full is not None:
                            processed_data = processed_data - background_full
                        
                        # Baseline correction for each spectrum
                        for j in range(processed_data.shape[0]):
                            spectrum_min = np.min(processed_data[j])
                            processed_data[j] = processed_data[j] - spectrum_min
                        
                        # Power and integration time normalization
                        processed_data_not_power_norm = processed_data / int_time
                        processed_data = processed_data_not_power_norm / power
                        
                        # Noise reduction for each time point
                        processed_spectra = np.zeros_like(processed_data)
                        for j in range(processed_data.shape[0]):
                            processed_spectra[j] = reduceNoise(processed_data[j])
                        
                        # Update 532nm data
                        particles[particle_name].update({
                            'kinetics_532': processed_spectra,
                            'kinetics_532_wavelengths': wavelengths,
                            'kinetics_532_power': power,
                            'kinetics_532_int_time': int_time,
                        })
        
        self.particles = particles
        return particles
    
    def create_df_bins(self):
        """Group particles into bins based on their DF peak positions"""
        # Get all valid peak wavelengths
        peaks = []
        particles_with_peaks = []
        for name, data in self.particles.items():
            if data['df_peak_wavelength'] is not None:
                # Check if within peak cutoff range
                if self.peak_cutoff[0] <= data['df_peak_wavelength'] <= self.peak_cutoff[1]:
                    peaks.append(data['df_peak_wavelength'])
                    particles_with_peaks.append(name)
        
        if not peaks:
            print("No valid DF peaks found for binning.")
            return {}
        
        # Determine bin edges
        min_peak = min(peaks)
        max_peak = max(peaks)
        bin_edges = np.arange(min_peak, max_peak + self.bin_width, self.bin_width)
        print(f"Created {len(bin_edges)-1} bins from {min_peak:.1f} to {max_peak:.1f} nm")
        
        # Assign particles to bins
        bins = {i: [] for i in range(len(bin_edges)-1)}
        bin_centers = []
        
        for i in range(len(bin_edges)-1):
            bin_center = (bin_edges[i] + bin_edges[i+1]) / 2
            bin_centers.append(bin_center)
            
            for name, data in self.particles.items():
                if data['df_peak_wavelength'] is not None:
                    peak = data['df_peak_wavelength']
                    if bin_edges[i] <= peak < bin_edges[i+1]:
                        bins[i].append(name)
        
        # Clean up bins with too few particles
        valid_bins = {}
        for bin_idx, particle_names in bins.items():
            if len(particle_names) >= self.bin_threshold:
                valid_bins[bin_idx] = {
                    'center': bin_centers[bin_idx],
                    'particles': particle_names,
                    'count': len(particle_names)
                }
                print(f"Bin {bin_idx} (center: {bin_centers[bin_idx]:.1f} nm): {len(particle_names)} particles")
        
        self.df_bins = valid_bins
        return valid_bins
    
    def analyze_pl_by_bins(self, num_peaks=3, peak_type='lorentzian', shared_width=False, initial_width=6.0):
        """Analyze PL data grouped by DF spectral bins"""
        if not self.df_bins:
            print("No DF bins created. Run create_df_bins() first.")
            return
        
        # Create results container for each bin
        for bin_idx, bin_data in self.df_bins.items():
            bin_center = bin_data['center']
            particle_names = bin_data['particles']
            
            print(f"\n{'='*50}")
            print(f"Analyzing PL for bin centered at {bin_center:.1f} nm ({len(particle_names)} particles)")
            print(f"{'='*50}")
            
            # Filter particles for this bin
            bin_particles = {}
            for name in particle_names:
                if name in self.particles:
                    bin_particles[name] = self.particles[name]
            
            # Skip bins with no valid particles
            if not bin_particles:
                print(f"No valid particles in bin {bin_idx}")
                continue
            
            # Create results dictionary for this bin
            self.pl_results_by_bin[bin_idx] = {
                'bin_center': bin_center,
                'particle_count': len(bin_particles),
                'particle_names': particle_names,
                'pl_820_results': None,
                'pl_532_results': None,
                'avg_peak_positions_820': None,
                'avg_peak_positions_532': None,
                'avg_spectra_820': None,
                'avg_spectra_532': None,
            }
            
            # Analyze 820nm PL data with flexible peak fitting
            results_820 = self.analyze_kinetics_flexible(
                bin_particles,
                use_820=True,
                num_peaks=num_peaks,
                peak_type=peak_type,
                shared_width=shared_width,
                initial_width=initial_width
            )
            
            # Analyze 532nm PL data with flexible peak fitting
            results_532 = self.analyze_kinetics_flexible(
                bin_particles, 
                use_820=False,
                num_peaks=num_peaks,
                peak_type=peak_type,
                shared_width=shared_width,
                initial_width=initial_width
            )
            
            # Store results in bin data
            self.pl_results_by_bin[bin_idx]['pl_820_results'] = results_820
            self.pl_results_by_bin[bin_idx]['pl_532_results'] = results_532
            
            # Calculate average peak positions for this bin
            if results_820:
                avg_positions_820 = []
                for i in range(num_peaks):
                    peak_positions = []
                    for particle_name, time_points in results_820.items():
                        if time_points:  # Check if particle has valid data
                            for time_data in time_points:
                                if i < len(time_data['peaks']):
                                    peak_positions.append(time_data['peaks'][i]['center'])
                    
                    if peak_positions:
                        avg_positions_820.append({
                            'mean': np.mean(peak_positions),
                            'std': np.std(peak_positions),
                            'min': np.min(peak_positions),
                            'max': np.max(peak_positions)
                        })
                self.pl_results_by_bin[bin_idx]['avg_peak_positions_820'] = avg_positions_820
            
            if results_532:
                avg_positions_532 = []
                for i in range(num_peaks):
                    peak_positions = []
                    for particle_name, time_points in results_532.items():
                        if time_points:  # Check if particle has valid data
                            for time_data in time_points:
                                if i < len(time_data['peaks']):
                                    peak_positions.append(time_data['peaks'][i]['center'])
                    
                    if peak_positions:
                        avg_positions_532.append({
                            'mean': np.mean(peak_positions),
                            'std': np.std(peak_positions),
                            'min': np.min(peak_positions),
                            'max': np.max(peak_positions)
                        })
                self.pl_results_by_bin[bin_idx]['avg_peak_positions_532'] = avg_positions_532
            
            # Calculate average spectrum for this bin
            avg_spectra_820 = []
            avg_spectra_532 = []
            
            for particle_name, particle_data in bin_particles.items():
                if 'kinetics_820' in particle_data and particle_data['kinetics_820'] is not None:
                    # Take first time point
                    avg_spectra_820.append(particle_data['kinetics_820'][0])
                
                if 'kinetics_532' in particle_data and particle_data['kinetics_532'] is not None:
                    # Take first time point
                    avg_spectra_532.append(particle_data['kinetics_532'][0])
            
            if avg_spectra_820:
                self.pl_results_by_bin[bin_idx]['avg_spectra_820'] = np.mean(avg_spectra_820, axis=0)
                self.pl_results_by_bin[bin_idx]['wl_820'] = bin_particles[particle_names[0]]['kinetics_820_wavelengths']
            
            if avg_spectra_532:
                self.pl_results_by_bin[bin_idx]['avg_spectra_532'] = np.mean(avg_spectra_532, axis=0)
                self.pl_results_by_bin[bin_idx]['wl_532'] = bin_particles[particle_names[0]]['kinetics_532_wavelengths']
    
    def analyze_kinetics_flexible(self, particles, use_820=True, num_peaks=3, peak_type='gaussian', 
                                 shared_width=True, initial_width=6.0, width_range=2.0,
                                 initial_centers=None, center_ranges=None, plot_fits=False):
        """Analyze PL kinetics data with flexible peak fitting options"""
        # Set data keys
        data_key = 'kinetics_820' if use_820 else 'kinetics_532'
        wavelength_key = f'{data_key}_wavelengths'
        
        # Define PL integration range
        integration_range = self.pl_wl_range_820 if use_820 else self.pl_wl_range_532
        
        # Define fitting functions
        def gaussian(x, amp, cen, wid):
            """Simple Gaussian function"""
            return amp * np.exp(-(x - cen)**2 / (2 * wid**2))

        def lorentzian(x, amp, cen, wid):
            """Simple Lorentzian function"""
            return amp * wid**2 / ((x - cen)**2 + wid**2)

        def multi_peak_shared_width(x, *params, peak_type='gaussian'):
            """Multiple peaks with shared width"""
            y = np.zeros_like(x)
            shared_width = params[0]
            
            if peak_type == 'gaussian':
                peak_func = gaussian
            elif peak_type == 'lorentzian':
                peak_func = lorentzian
            else:
                raise ValueError("peak_type must be 'gaussian' or 'lorentzian'")
            
            for i in range(1, len(params), 2):
                amp = params[i]
                cen = params[i + 1]
                y = y + peak_func(x, amp, cen, shared_width)
            return y

        def multi_peak_individual_width(x, *params, peak_type='gaussian'):
            """Multiple peaks with individual widths"""
            y = np.zeros_like(x)
            
            if peak_type == 'gaussian':
                peak_func = gaussian
            elif peak_type == 'lorentzian':
                peak_func = lorentzian
            else:
                raise ValueError("peak_type must be 'gaussian' or 'lorentzian'")
            
            for i in range(0, len(params), 3):
                amp = params[i]
                cen = params[i + 1]
                wid = params[i + 2]
                y = y + peak_func(x, amp, cen, wid)
            return y
        
        # Function to fit spectrum at a single time point
        def fit_spectrum(wavelengths, spectrum_norm, widths, centers, center_ranges):
            # Get maximum intensity position as reference if no centers are provided
            max_intensity_idx = np.argmax(spectrum_norm)
            max_center_wavelength = wavelengths[max_intensity_idx]
            
            # Prepare initial parameters and bounds
            if shared_width:
                # For shared width: [width, amp1, cen1, amp2, cen2, ...]
                initial_params = [widths]
                lower_bounds = [widths - width_range]
                upper_bounds = [widths + width_range]
                
                # Add amplitude and center for each peak
                for i in range(num_peaks):
                    # Get center value
                    if centers is not None and i < len(centers):
                        center = centers[i]
                    else:
                        # Auto-estimate centers if not provided
                        offset = (i - num_peaks // 2) * 8  # Space peaks by 8nm
                        center = max_center_wavelength + offset
                    
                    # Get center range
                    if center_ranges is not None and i < len(center_ranges):
                        min_center, max_center = center_ranges[i]
                    else:
                        # Auto-estimate center ranges if not provided
                        range_width = 10
                        min_center = center - range_width
                        max_center = center + range_width
                    
                    # Add amplitude and center to parameters
                    initial_params.extend([1.0, center])
                    lower_bounds.extend([0.1, min_center])
                    upper_bounds.extend([2.0, max_center])
                
                try:
                    def fitting_function(x, *params):
                        return multi_peak_shared_width(x, *params, peak_type=peak_type)
                    
                    # Perform fitting
                    popt, _ = curve_fit(fitting_function, wavelengths, spectrum_norm,
                                     p0=initial_params,
                                     bounds=(lower_bounds, upper_bounds))
                    
                    # Calculate fit result
                    fit_result = fitting_function(wavelengths, *popt)
                    
                    return popt, fit_result
                    
                except RuntimeError:
                    return None, None
            else:
                # For individual widths: [amp1, cen1, wid1, amp2, cen2, wid2, ...]
                initial_params = []
                lower_bounds = []
                upper_bounds = []
                
                # Add parameters for each peak
                for i in range(num_peaks):
                    # Get center value
                    if centers is not None and i < len(centers):
                        center = centers[i]
                    else:
                        # Auto-estimate centers if not provided
                        offset = (i - num_peaks // 2) * 8  # Space peaks by 8nm
                        center = max_center_wavelength + offset
                    
                    # Get center range
                    if center_ranges is not None and i < len(center_ranges):
                        min_center, max_center = center_ranges[i]
                    else:
                        # Auto-estimate center ranges if not provided
                        range_width = 10
                        min_center = center - range_width
                        max_center = center + range_width
                    
                    # Get width value and range
                    if isinstance(initial_width, (list, tuple)) and i < len(initial_width):
                        width = initial_width[i]
                    else:
                        width = initial_width
                        
                    if isinstance(width_range, (list, tuple)) and i < len(width_range):
                        w_range = width_range[i]
                    else:
                        w_range = width_range
                    

                    # Add amplitude, center, and width to parameters
                    initial_params.extend([1.0, center, width])
                    lower_bounds.extend([0.1, min_center, width - w_range])
                    upper_bounds.extend([2.0, max_center, width + w_range])
                
                try:
                    def fitting_function(x, *params):
                        return multi_peak_individual_width(x, *params, peak_type=peak_type)
                    
                    # Perform fitting
                    popt, _ = curve_fit(fitting_function, wavelengths, spectrum_norm,
                                     p0=initial_params,
                                     bounds=(lower_bounds, upper_bounds))
                    
                    # Calculate fit result
                    fit_result = fitting_function(wavelengths, *popt)
                    
                    return popt, fit_result
                    
                except RuntimeError:
                    return None, None
        
        # Process all particles
        all_results = {}
        
        for particle_name, data in particles.items():
            print(f"\nProcessing {particle_name} for {data_key}")
            
            if data_key not in data or data[data_key] is None:
                print(f"No {data_key} data found")
                continue
            
            kinetics_data = data[data_key]
            if len(kinetics_data) == 0:
                print(f"Empty {data_key} data")
                continue
                
            wavelengths = data[wavelength_key]
            
            # Apply wavelength range filter
            mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
            wl_filtered = wavelengths[mask]
            
            # Process spectra for fitting
            spectra_for_fitting = [spec[mask] for spec in kinetics_data]
            
            # Skip if no valid data
            if len(spectra_for_fitting) == 0 or len(wl_filtered) == 0:
                print(f"No valid spectra found for {particle_name}")
                continue
            
            # Find optimal width for shared width case
            if shared_width:
                width_values = np.linspace(initial_width - width_range, 
                                         initial_width + width_range, 
                                         11)  # Reduced for efficiency
                
                best_width = initial_width
                best_residual = float('inf')
                
                # Test different widths
                for width in width_values:
                    total_residual = 0
                    
                    for spectrum in spectra_for_fitting:
                        # Normalize spectrum
                        spectrum_norm = spectrum / np.max(spectrum)
                        
                        popt, fit_result = fit_spectrum(wl_filtered, spectrum_norm, 
                                                     width, initial_centers, center_ranges)
                        
                        if popt is not None and fit_result is not None:
                            residual = np.sum((spectrum_norm - fit_result)**2)
                            total_residual += residual
                    
                    if total_residual < best_residual:
                        best_residual = total_residual
                        best_width = width
                
                print(f"Optimal width: {best_width:.1f} nm")
                widths_for_fitting = best_width
            else:
                # Use individual widths directly
                widths_for_fitting = initial_width
            
            # Fit all time points with optimal width
            particle_results = []
            
            for time_idx, spectrum in enumerate(spectra_for_fitting):
                # Normalize spectrum
                spectrum_norm = spectrum / np.max(spectrum)
                
                # Fit the spectrum
                popt, fit_result = fit_spectrum(wl_filtered, spectrum_norm, 
                                             widths_for_fitting, initial_centers, center_ranges)
                
                if popt is None or fit_result is None:
                    print(f"Fitting failed for time point {time_idx}")
                    continue
                
                # Calculate R-squared
                residuals = spectrum_norm - fit_result
                r_squared = 1 - np.sum(residuals**2) / np.sum((spectrum_norm - np.mean(spectrum_norm))**2)
                
                # Organize peak information
                peaks_info = []
                
                if shared_width:
                    shared_width_value = popt[0]
                    for i in range(num_peaks):
                        amp_idx = 1 + i*2
                        cen_idx = 2 + i*2
                        
                        # Calculate area based on peak type
                        if peak_type == 'gaussian':
                            area = popt[amp_idx] * shared_width_value * np.sqrt(2*np.pi)
                        else:  # lorentzian
                            area = popt[amp_idx] * np.pi * shared_width_value
                        
                        peaks_info.append({
                            'amplitude': popt[amp_idx],
                            'center': popt[cen_idx],
                            'width': shared_width_value,
                            'area': area
                        })
                else:
                    for i in range(num_peaks):
                        amp_idx = i*3
                        cen_idx = i*3 + 1
                        wid_idx = i*3 + 2
                        
                        # Calculate area based on peak type
                        if peak_type == 'gaussian':
                            area = popt[amp_idx] * popt[wid_idx] * np.sqrt(2*np.pi)
                        else:  # lorentzian
                            area = popt[amp_idx] * np.pi * popt[wid_idx]
                        
                        peaks_info.append({
                            'amplitude': popt[amp_idx],
                            'center': popt[cen_idx],
                            'width': popt[wid_idx],
                            'area': area
                        })
                
                # Sort by center wavelength
                peaks_info.sort(key=lambda x: x['center'])
                
                results = {
                    'time': time_idx,
                    'peaks': peaks_info,
                    'shared_width': shared_width,
                    'peak_type': peak_type,
                    'r_squared': r_squared,
                    'fitted_curve': fit_result
                }
                
                particle_results.append(results)
                
                # Plot fits if requested
                if plot_fits:
                    plt.figure(figsize=(10, 6))
                    plt.plot(wl_filtered, spectrum_norm, 'b-', label='Data')
                    plt.plot(wl_filtered, fit_result, 'r--', label='Total Fit')
                    
                    # Plot individual peaks
                    for i, peak in enumerate(peaks_info):
                        if peak_type == 'gaussian':
                            single_peak = gaussian(wl_filtered, 
                                               peak['amplitude'],
                                               peak['center'],
                                               peak['width'])
                        else:  # lorentzian
                            single_peak = lorentzian(wl_filtered, 
                                                peak['amplitude'],
                                                peak['center'],
                                                peak['width'])
                        
                        plt.plot(wl_filtered, single_peak, '--',
                               label=f'Peak {i+1}: {peak["center"]:.1f}nm')
                    
                    plt.xlabel('Wavelength (nm)')
                    plt.ylabel('Normalized PL Intensity')
                    plt.title(f'{particle_name} - Time: {time_idx}\n'
                            f'{peak_type.capitalize()} fit, R² = {r_squared:.3f}')
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    plt.show()
            
            if particle_results:
                all_results[particle_name] = particle_results
        
        return all_results
    
    def plot_pl_peaks_by_bin(self):
        """Plot PL peak positions for each DF spectral bin"""
        if not self.pl_results_by_bin:
            print("No PL results by bin available. Run analyze_pl_by_bins() first.")
            return
        
        # Set up figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Sort bins by bin center
        sorted_bins = sorted(self.pl_results_by_bin.items(), key=lambda x: x[1]['bin_center'])
        
        # Set up x positions for bars
        bar_width = 0.35
        x_pos = np.arange(len(sorted_bins))
        
        # Plot DF bin centers
        ax.bar(x_pos, [bin_data['bin_center'] for _, bin_data in sorted_bins], 
              width=bar_width, alpha=0.3, color='gray', label='DF Bin Center')
        
        # Plot 820nm peak positions
        color_820 = 'blue'
        for i, (bin_idx, bin_data) in enumerate(sorted_bins):
            if bin_data['avg_peak_positions_820'] is not None:
                for j, peak_stats in enumerate(bin_data['avg_peak_positions_820']):
                    x = x_pos[i] + bar_width * 0.5 + j * 0.1  # Offset for each peak
                    y = peak_stats['mean']
                    yerr = peak_stats['std']
                    
                    ax.errorbar(x, y, yerr=yerr, fmt='o', color=color_820, alpha=0.7,
                              label=f'820nm Peak {j+1}' if i==0 else "")
        
        # Plot 532nm peak positions
        color_532 = 'green'
        for i, (bin_idx, bin_data) in enumerate(sorted_bins):
            if bin_data['avg_peak_positions_532'] is not None:
                for j, peak_stats in enumerate(bin_data['avg_peak_positions_532']):
                    x = x_pos[i] - bar_width * 0.5 + j * 0.1  # Offset for each peak
                    y = peak_stats['mean']
                    yerr = peak_stats['std']
                    
                    ax.errorbar(x, y, yerr=yerr, fmt='s', color=color_532, alpha=0.7,
                              label=f'532nm Peak {j+1}' if i==0 else "")
        
        # Set labels and title
        ax.set_xlabel('DF Spectral Bin')
        ax.set_ylabel('Wavelength (nm)')
        ax.set_title('PL Peak Positions by DF Spectral Bin')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{bin_data['bin_center']:.0f}nm" for _, bin_data in sorted_bins])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_avg_spectra_by_bin(self):
        """Plot average PL spectra for each DF spectral bin"""
        if not self.pl_results_by_bin:
            print("No PL results by bin available. Run analyze_pl_by_bins() first.")
            return
        
        # Set up colormap for bins
        cmap = plt.cm.viridis
        norm = plt.Normalize(vmin=min(bin_data['bin_center'] for bin_data in self.pl_results_by_bin.values()),
                          vmax=max(bin_data['bin_center'] for bin_data in self.pl_results_by_bin.values()))
        
        # Plot 820nm spectra
        plt.figure(figsize=(12, 6))
        for bin_idx, bin_data in sorted(self.pl_results_by_bin.items(), key=lambda x: x[1]['bin_center']):
            if bin_data['avg_spectra_820'] is not None and bin_data['wl_820'] is not None:
                color = cmap(norm(bin_data['bin_center']))
                plt.plot(bin_data['wl_820'], bin_data['avg_spectra_820'], 
                       color=color, label=f"DF: {bin_data['bin_center']:.0f}nm (n={bin_data['particle_count']})")
        
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('PL Intensity (a.u.)')
        plt.title('Average 820nm PL Spectra by DF Spectral Bin')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Plot 532nm spectra
        plt.figure(figsize=(12, 6))
        for bin_idx, bin_data in sorted(self.pl_results_by_bin.items(), key=lambda x: x[1]['bin_center']):
            if bin_data['avg_spectra_532'] is not None and bin_data['wl_532'] is not None:
                color = cmap(norm(bin_data['bin_center']))
                plt.plot(bin_data['wl_532'], bin_data['avg_spectra_532'], 
                       color=color, label=f"DF: {bin_data['bin_center']:.0f}nm (n={bin_data['particle_count']})")
        
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('PL Intensity (a.u.)')
        plt.title('Average 532nm PL Spectra by DF Spectral Bin')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def calculate_peak_ratios_by_bin(self):
        """Calculate peak area ratios for each bin and compare between 820nm and 532nm excitation"""
        if not self.pl_results_by_bin:
            print("No PL results by bin available. Run analyze_pl_by_bins() first.")
            return
        
        # Define ratio types to compute
        ratio_types = ['area', 'amplitude']
        
        results = {}
        
        for bin_idx, bin_data in self.pl_results_by_bin.items():
            bin_center = bin_data['bin_center']
            results[bin_idx] = {'bin_center': bin_center, 'ratios': {}}
            
            for ratio_type in ratio_types:
                results[bin_idx]['ratios'][ratio_type] = {
                    '820': [],
                    '532': []
                }
                
                # Process 820nm data
                if bin_data['pl_820_results']:
                    for particle_name, time_points in bin_data['pl_820_results'].items():
                        if time_points and len(time_points) > 0:
                            # Use first time point
                            time_data = time_points[0]
                            
                            # Need at least two peaks to calculate ratio
                            if len(time_data['peaks']) >= 2:
                                # Calculate ratio of first to second peak
                                ratio = time_data['peaks'][0][ratio_type] / time_data['peaks'][1][ratio_type]
                                results[bin_idx]['ratios'][ratio_type]['820'].append(ratio)
                
                # Process 532nm data
                if bin_data['pl_532_results']:
                    for particle_name, time_points in bin_data['pl_532_results'].items():
                        if time_points and len(time_points) > 0:
                            # Use first time point
                            time_data = time_points[0]
                            
                            # Need at least two peaks to calculate ratio
                            if len(time_data['peaks']) >= 2:
                                # Calculate ratio of first to second peak
                                ratio = time_data['peaks'][0][ratio_type] / time_data['peaks'][1][ratio_type]
                                results[bin_idx]['ratios'][ratio_type]['532'].append(ratio)
        
        # Plot ratios
        for ratio_type in ratio_types:
            plt.figure(figsize=(12, 6))
            
            x_values = [bin_data['bin_center'] for bin_idx, bin_data in sorted(results.items(), key=lambda x: x[1]['bin_center'])]
            
            # Calculate mean and std for 820nm data
            y_820 = []
            yerr_820 = []
            
            for bin_idx, bin_data in sorted(results.items(), key=lambda x: x[1]['bin_center']):
                ratios = bin_data['ratios'][ratio_type]['820']
                if ratios:
                    y_820.append(np.mean(ratios))
                    yerr_820.append(np.std(ratios) / np.sqrt(len(ratios)))  # Standard error
                else:
                    y_820.append(np.nan)
                    yerr_820.append(np.nan)
            
            # Calculate mean and std for 532nm data
            y_532 = []
            yerr_532 = []
            
            for bin_idx, bin_data in sorted(results.items(), key=lambda x: x[1]['bin_center']):
                ratios = bin_data['ratios'][ratio_type]['532']
                if ratios:
                    y_532.append(np.mean(ratios))
                    yerr_532.append(np.std(ratios) / np.sqrt(len(ratios)))  # Standard error
                else:
                    y_532.append(np.nan)
                    yerr_532.append(np.nan)
            
            # Plot data
            plt.errorbar(x_values, y_820, yerr=yerr_820, fmt='o-', color='blue', capsize=5, label='820nm')
            plt.errorbar(x_values, y_532, yerr=yerr_532, fmt='s-', color='green', capsize=5, label='532nm')
            
            plt.xlabel('DF Peak Position (nm)')
            plt.ylabel(f'Peak {ratio_type.capitalize()} Ratio (P1/P2)')
            plt.title(f'Peak {ratio_type.capitalize()} Ratio vs. DF Peak Position')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
        
        return results
    
    def run_complete_analysis(self, particle_range=(0, 100), num_peaks=3, peak_type='lorentzian',
                           shared_width=False, initial_width=6.0):
        """Run the complete analysis pipeline"""
        print("Starting combined DF-PL analysis...")
        
        # 1. Load and process data
        print("\nStep 1: Loading and processing data...")
        self.load_and_process_data(particle_range=particle_range)
        
        # 2. Create DF bins
        print("\nStep 2: Creating DF spectral bins...")
        self.create_df_bins()
        
        # 3. Analyze PL data by bins
        print("\nStep 3: Analyzing PL data by DF spectral bins...")
        self.analyze_pl_by_bins(num_peaks=num_peaks, peak_type=peak_type,
                             shared_width=shared_width, initial_width=initial_width)
        
        # 4. Generate plots
        print("\nStep 4: Generating plots...")
        self.plot_pl_peaks_by_bin()
        self.plot_avg_spectra_by_bin()
        self.calculate_peak_ratios_by_bin()
        
        print("\nAnalysis complete!")
        
#%%

def main():
    # Set file paths
    pl_file_path = "2024-09-09_PROVA.h5"
    bg_file_path = "2024-09-09_PROVA.h5"
    
    # Create analyzer
    analyzer = CombinedDFPLAnalysis(
        pl_file_path=pl_file_path,
        bg_file_path=bg_file_path
    )
    
    # Run the complete analysis with flexible parameters
    analyzer.run_complete_analysis(
        particle_range=(0, 150),  # Analyze first 150 particles
        num_peaks=3,              # Fit 3 peaks
        peak_type='lorentzian',   # Use Lorentzian peaks
        shared_width=False,       # Use individual peak widths
        initial_width=[6.0, 6.0, 6.0]  # Initial widths for each peak
    )

if __name__ == "__main__":
    main()
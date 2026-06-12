# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 13:35:11 2025

@author: cj
"""

from matplotlib.ticker import MaxNLocator

#%%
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
                    for angle_name in  [ 'angle_330.0', 'angle_0.0', 'angle_20.0', 'angle_30.0', 
                                     'angle_40.0', 'angle_50.0', 'angle_60.0', 'angle_80.0', 'angle_100.0',
                                     'angle_80.0_0', 'angle_60.0_0', 'angle_50.0_0', 'angle_40.0_0', 
                                     'angle_30.0_0', 'angle_20.0_0', 'angle_0.0_0', 
                                     'angle_330.0_0']:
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
        processed = processed / (power*(10**(-3)))  # Power normalization
        processed = processed / int_time  # Integration time normalization
        processed = reduceNoise(processed)  # Noise reduction
        
        # Apply wavelength filtering for 820nm data
        if wavelength_type == '820' and wavelengths is not None:
            filtered_wavelengths, processed = wl_mask_splitting(wavelengths, processed, 600, 800)
            processed = reduceNoise(processed)
            
        # Ensure no negative values
        processed = processed - np.min(processed)
        
        processed_pl.append(processed)
    
    return processed_pl, filtered_wavelengths

def plot_data(particles, particle_selection=None):
    """
    Plot the processed data including both 532nm and 820nm power series
    with direction-based colors
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    particle_selection : None, tuple, list, str, optional
        - None: plot all particles (default)
        - tuple (start, end): plot particles by index range, e.g., (0, 150)
        - list: plot specific particles by index or name, e.g., [0, 5, 10] or ['particle_1', 'particle_5']
        - str: plot single particle by name, e.g., 'particle_42'
    """
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        import numpy as np
        
        # 选择颜色方案
        if use_820:
            up_cmap = cm.Purples      # 820nm: 上升用紫色系
            down_cmap = cm.Oranges    # 820nm: 下降用橙色系
        else:
            up_cmap = cm.Blues        # 532nm: 上升用蓝色系
            down_cmap = cm.Greens     # 532nm: 下降用绿色系
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        direction_symbols = []
        
        for i, power in enumerate(powers):
            # 判断变化方向
            is_ascending = True
            direction_symbol = ""
            
            if i > 0:
                prev_power = powers[i - 1]
                if power > prev_power:
                    is_ascending = True
                    direction_symbol = " ↑"
                elif power < prev_power:
                    is_ascending = False
                    direction_symbol = " ↓"
                else:
                    direction_symbol = " ="
            elif i == 0:
                direction_symbol = " ●"  # 起始点
            
            # 选择colormap
            colormap = up_cmap if is_ascending else down_cmap
            
            # 计算颜色深度
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            # 映射到colormap的0.4-0.9范围
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
            direction_symbols.append(direction_symbol)
        
        return colors, direction_symbols
    
    def get_selected_particles(particles, selection):
        """Get selected particles based on selection criteria"""
        particle_list = list(particles.items())
        
        if selection is None:
            # Plot all particles
            return particle_list
        elif isinstance(selection, tuple):
            # Plot by index range
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            # Plot specific particles
            selected = []
            for item in selection:
                if isinstance(item, int):
                    # Selection by index
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    # Selection by name
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            # Plot single particle by name
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'xtick.direction': 'in',  # tick方向向内
        'ytick.direction': 'in',  # tick方向向内
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
    })
    
    # Get selected particles
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected for plotting!")
        return
    
    print(f"Plotting {len(selected_particles)} particle(s)...")
    
    for particle_name, data in selected_particles:
        fig = plt.figure(figsize=(12, 14))
        
        # 创建第一个子图（DF数据，矩形）
        ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
        
        # 创建第二和第三个子图（PL数据，更扁的正方形，共享x轴）
        ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
        ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2)
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2)
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False)
        ax1.tick_params(direction='in', which='both')
        ax1.set_title(f'Particle: {particle_name}', fontsize=16, pad=10)
        
        # Plot 532nm PL data (左侧正方形) - 方向颜色系
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532 = data['pl_532_wavelengths']
            powers_532 = data['pl_532_powers']
            
            # 获取方向颜色
            colors_532, direction_symbols_532 = get_direction_colors(powers_532, use_820=False)
            
            for i, (pl, power, color, symbol) in enumerate(zip(data['pl_532'], powers_532, colors_532, direction_symbols_532)):
                label = f'{power:.1f} µW{symbol}'
                ax2.plot(x_pl_532, pl, label=label, color=color, linewidth=2.5)
            
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_xlabel('Wavelength (nm)')
            ax2.legend(frameon=False, title='532nm Power\n(Blue↑ Green↓)')
            ax2.set_xlim(600, 700)
            ax2.set_title('532nm Excitation')
            ax2.tick_params(direction='in', which='both')
            #ax2.set_yscale('log')
        
        # Plot 820nm PL data (右侧正方形) - 方向颜色系
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820 = data['pl_820_wavelengths']
            powers_820 = data['pl_820_powers']
            
            # 获取方向颜色
            colors_820, direction_symbols_820 = get_direction_colors(powers_820, use_820=True)
            
            for i, (pl, power, color, symbol) in enumerate(zip(data['pl_820'], powers_820, colors_820, direction_symbols_820)):
                label = f'{power:.1f} µW{symbol}'
                ax3.plot(x_pl_820, pl, label=label, color=color, linewidth=2.5)
            
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False, title='820nm Power\n(Purple↑ Orange↓)')
            ax3.set_xlim(600, 700)
            ax3.set_title('820nm Excitation')
            ax3.tick_params(direction='in', which='both')
        
        # 为DF图设置x轴范围（保持原来的全范围）
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        
        # 确保所有子图的ticks都向内
        for ax in [ax1, ax2, ax3]:
            ax.tick_params(direction='in', which='both', top=True, right=True)
        
        plt.tight_layout()
        plt.show()


def plot_data_simple_legend(particles, particle_selection=None):
    """
    Plot the processed data with direction colors but simpler legend
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    particle_selection : None, tuple, list, str, optional
        - None: plot all particles (default)
        - tuple (start, end): plot particles by index range, e.g., (0, 150)
        - list: plot specific particles by index or name, e.g., [0, 5, 10] or ['particle_1', 'particle_5']
        - str: plot single particle by name, e.g., 'particle_42'
    """
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        import numpy as np
        
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    def get_selected_particles(particles, selection):
        """Get selected particles based on selection criteria"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'legend.fontsize': 12,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.minor.size': 0,
        'ytick.minor.size': 0,
    })
    
    # Get selected particles
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected for plotting!")
        return
    
    print(f"Plotting {len(selected_particles)} particle(s) with simple legend...")
    
    for particle_name, data in selected_particles:
        fig = plt.figure(figsize=(12, 14))
        
        ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
        ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
        ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2)
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2)
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False)
        ax1.tick_params(direction='in')
        ax1.set_title(f'Particle: {particle_name}', fontsize=16, pad=10)
        
        # Plot 532nm PL data
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532 = data['pl_532_wavelengths']
            powers_532 = data['pl_532_powers']
            colors_532 = get_direction_colors(powers_532, use_820=False)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_532'], powers_532, colors_532)):
                # 只显示每隔几个功率的标签，避免图例太拥挤
                if i % max(1, len(powers_532)//5) == 0 or i == len(powers_532)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax2.plot(x_pl_532, pl, color=color, linewidth=2.5, label=label)
            
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_xlabel('Wavelength (nm)')
            ax2.legend(frameon=False)#, title='532nm (Blue↑ Green↓)')
            ax2.set_xlim(600, 700)
            #ax2.set_title('532nm Excitation')
            ax2.tick_params(direction='in')
        
        # Plot 820nm PL data
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820 = data['pl_820_wavelengths']
            powers_820 = data['pl_820_powers']
            colors_820 = get_direction_colors(powers_820, use_820=True)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_820'], powers_820, colors_820)):
                # 只显示每隔几个功率的标签
                if i % max(1, len(powers_820)//5) == 0 or i == len(powers_820)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax3.plot(x_pl_820, pl, color=color, linewidth=2.5, label=label)
            
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False)#, title='820nm (Purple↑ Orange↓)')
            ax3.set_xlim(600, 700)
            #ax3.set_title('820nm Excitation')
            ax3.tick_params(direction='in')
        
        # 设置DF图x轴范围
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        
        for ax in [ax1, ax2, ax3]:
            ax.tick_params(direction='in', which='both', top=True, right=True)
        
        plt.tight_layout()
        plt.show()


# 便捷函数：显示可用的粒子列表
def list_particles(particles, show_count=20):
    """
    List available particles with their indices
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    show_count : int
        Number of particles to show (default: 20)
    """
    particle_names = list(particles.keys())
    total_count = len(particle_names)
    
    print(f"Total particles: {total_count}")
    print(f"Showing first {min(show_count, total_count)} particles:")
    print("-" * 40)
    
    for i, name in enumerate(particle_names[:show_count]):
        print(f"Index {i:3d}: {name}")
    
    if total_count > show_count:
        print(f"... and {total_count - show_count} more particles")
    
    print(f"\nUsage examples:")
    print(f"plot_data(particles, (0, 10))           # Plot first 10 particles")
    print(f"plot_data(particles, [0, 5, 42])        # Plot specific indices")
    print(f"plot_data(particles, '{particle_names[0]}')  # Plot single particle by name")
    print(f"plot_data(particles)                     # Plot all particles")
    """
    Plot the processed data including both 532nm and 820nm power series
    with direction-based colors
    """
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        import numpy as np
        
        # 选择颜色方案
        if use_820:
            up_cmap = cm.Purples      # 820nm: 上升用紫色系
            down_cmap = cm.Oranges    # 820nm: 下降用橙色系
        else:
            up_cmap = cm.Blues        # 532nm: 上升用蓝色系
            down_cmap = cm.Greens     # 532nm: 下降用绿色系
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        direction_symbols = []
        
        for i, power in enumerate(powers):
            # 判断变化方向
            is_ascending = True
            direction_symbol = ""
            
            if i > 0:
                prev_power = powers[i - 1]
                if power > prev_power:
                    is_ascending = True
                    direction_symbol = " ↑"
                elif power < prev_power:
                    is_ascending = False
                    direction_symbol = " ↓"
                else:
                    direction_symbol = " ="
            elif i == 0:
                direction_symbol = " ●"  # 起始点
            
            # 选择colormap
            colormap = up_cmap if is_ascending else down_cmap
            
            # 计算颜色深度
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            # 映射到colormap的0.4-0.9范围
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
            direction_symbols.append(direction_symbol)
        
        return colors, direction_symbols
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 11,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'xtick.direction': 'in',  # tick方向向内
        'ytick.direction': 'in',  # tick方向向内
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
    })
    
    for particle_name, data in particles.items():
        fig = plt.figure(figsize=(12, 14))
        
        # 创建第一个子图（DF数据，矩形）
        ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
        
        # 创建第二和第三个子图（PL数据，更扁的正方形，共享x轴）
        ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
        ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2)
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2)
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False)
        ax1.tick_params(direction='in', which='both')
        
        # Plot 532nm PL data (左侧正方形) - 方向颜色系
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532 = data['pl_532_wavelengths']
            powers_532 = data['pl_532_powers']
            
            # 获取方向颜色
            colors_532, direction_symbols_532 = get_direction_colors(powers_532, use_820=False)
            
            for i, (pl, power, color, symbol) in enumerate(zip(data['pl_532'], powers_532, colors_532, direction_symbols_532)):
                label = f'{power:.1f} µW{symbol}'
                ax2.plot(x_pl_532, pl, label=label, color=color, linewidth=2.5)
            
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_xlabel('Wavelength (nm)')
            ax2.legend(frameon=False, title='532nm Power\n(Blue↑ Green↓)')
            ax2.set_xlim(600, 700)
            ax2.set_title('532nm Excitation')
            ax2.tick_params(direction='in', which='both')
            #ax2.set_yscale('log')
        
        # Plot 820nm PL data (右侧正方形) - 方向颜色系
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820 = data['pl_820_wavelengths']
            powers_820 = data['pl_820_powers']
            
            # 获取方向颜色
            colors_820, direction_symbols_820 = get_direction_colors(powers_820, use_820=True)
            
            for i, (pl, power, color, symbol) in enumerate(zip(data['pl_820'], powers_820, colors_820, direction_symbols_820)):
                label = f'{power:.1f} µW{symbol}'
                ax3.plot(x_pl_820, pl, label=label, color=color, linewidth=2.5)
            
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False, title='820nm Power\n(Purple↑ Orange↓)')
            ax3.set_xlim(600, 700)
            ax3.set_title('820nm Excitation')
            ax3.tick_params(direction='in', which='both')
        
        # 为DF图设置x轴范围（保持原来的全范围）
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        
        # 确保所有子图的ticks都向内
        for ax in [ax1, ax2, ax3]:
            ax.tick_params(direction='in', which='both', top=True, right=True)
        
        plt.tight_layout()
        plt.show()

    """
    Plot the processed data with direction colors but simpler legend
    """
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        import numpy as np
        
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
    })
    
    for particle_name, data in particles.items():
        fig = plt.figure(figsize=(12, 14))
        
        ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
        ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
        ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2)
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2)
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False)
        ax1.tick_params(direction='in', which='both')
        
        # Plot 532nm PL data
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532 = data['pl_532_wavelengths']
            powers_532 = data['pl_532_powers']
            colors_532 = get_direction_colors(powers_532, use_820=False)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_532'], powers_532, colors_532)):
                # 只显示每隔几个功率的标签，避免图例太拥挤
                if i % max(1, len(powers_532)//5) == 0 or i == len(powers_532)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax2.plot(x_pl_532, pl, color=color, linewidth=2.5, label=label)
            
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_xlabel('Wavelength (nm)')
            ax2.legend(frameon=False, title='532nm (Blue↑ Green↓)')
            ax2.set_xlim(600, 700)
            ax2.set_title('532nm Excitation')
            ax2.tick_params(direction='in', which='both')
        
        # Plot 820nm PL data
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820 = data['pl_820_wavelengths']
            powers_820 = data['pl_820_powers']
            colors_820 = get_direction_colors(powers_820, use_820=True)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_820'], powers_820, colors_820)):
                # 只显示每隔几个功率的标签
                if i % max(1, len(powers_820)//5) == 0 or i == len(powers_820)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax3.plot(x_pl_820, pl, color=color, linewidth=2.5, label=label)
            
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False, title='820nm (Purple↑ Orange↓)')
            ax3.set_xlim(600, 700)
            ax3.set_title('820nm Excitation')
            ax3.tick_params(direction='in', which='both')
        
        # 设置DF图x轴范围
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        
        for ax in [ax1, ax2, ax3]:
            ax.tick_params(direction='in', which='both', top=True, right=True)
        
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
        'font.size': 16,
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
                                     particle_range=(0, 160))


#%% DF_peak_auto
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter, peak_widths
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

def improved_peak_detection_with_baseline(wavelengths, spectrum, 
                                        smoothing=True,
                                        baseline_smoothness=1000,
                                        prominence_factor=0.05,
                                        shoulder_prominence_factor=0.02,
                                        min_peak_height_ratio=0.2,      # 改名，适用于所有峰
                                        wavelength_range=None,
                                        plot_debug=False):
    """
    Improved peak detection with better baseline correction and shoulder detection
    
    Parameters:
    -----------
    wavelengths : array
        Wavelength array
    spectrum : array
        Spectrum intensity
    smoothing : bool
        Whether to smooth the spectrum
    baseline_smoothness : float
        Smoothness parameter for baseline spline (higher = smoother)
    prominence_factor : float
        Factor for main peak prominence threshold
    shoulder_prominence_factor : float
        Factor for shoulder peak prominence threshold (typically smaller)
    min_peak_height_ratio : float
        Minimum height ratio for all peaks relative to max intensity (0-1)
    wavelength_range : tuple or None
        (min_wavelength, max_wavelength) to limit peak detection range
    plot_debug : bool
        If True, plot debugging information
    """
    
    # Ensure proper order
    if wavelengths[0] > wavelengths[-1]:
        wavelengths = wavelengths[::-1]
        spectrum = spectrum[::-1]
    
    # Apply wavelength range if specified
    if wavelength_range is not None:
        min_wl, max_wl = wavelength_range
        mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
        wavelengths_work = wavelengths[mask]
        spectrum_work = spectrum[mask]
        mask_indices = np.where(mask)[0]
    else:
        wavelengths_work = wavelengths
        spectrum_work = spectrum
        mask_indices = np.arange(len(wavelengths))
    
    # Smooth if requested
    if smoothing and len(spectrum_work) > 21:
        spectrum_smooth = savgol_filter(spectrum_work, window_length=21, polyorder=3)
    else:
        spectrum_smooth = spectrum_work.copy()
    
    # Improved baseline estimation using iterative approach
    def estimate_baseline(x, y, smoothness=1000, n_iter=5):
        """Iterative baseline estimation"""
        baseline = y.copy()
        
        for _ in range(n_iter):
            # Fit spline to current baseline estimate
            spl = UnivariateSpline(x, baseline, s=smoothness)
            baseline_fit = spl(x)
            
            # Update baseline: keep points below the fit
            mask = y < baseline_fit
            baseline = np.where(mask, y, baseline_fit)
        
        return baseline_fit
    
    # Estimate baseline
    baseline = estimate_baseline(wavelengths_work, spectrum_smooth, baseline_smoothness)
    
    # Subtract baseline
    spectrum_corrected = spectrum_smooth - baseline
    spectrum_corrected = np.maximum(spectrum_corrected, 0)
    
    # Get maximum intensity for height threshold
    max_intensity = np.max(spectrum_work if wavelength_range else spectrum)
    min_height_threshold = max_intensity * min_peak_height_ratio
    
    # Step 1: Find main peaks on baseline-corrected spectrum
    std_corrected = np.std(spectrum_corrected[spectrum_corrected > 0]) if np.any(spectrum_corrected > 0) else 1
    main_prominence = std_corrected * prominence_factor
    
    # Also use a minimum height threshold for main peaks
    min_height = spectrum_corrected.max() * 0.2  # At least 20% of max height
    
    main_peaks, main_properties = find_peaks(spectrum_corrected, 
                                            prominence=main_prominence,
                                            distance=len(spectrum_corrected)//10,  # Increased minimum distance
                                            height=min_height)
    
    # Filter main peaks by original spectrum height
    filtered_main_peaks = []
    for peak in main_peaks:
        peak_height = spectrum[peak] if wavelength_range is None else spectrum[mask_indices[peak]]
        if peak_height >= min_height_threshold:
            filtered_main_peaks.append(peak)
    main_peaks = np.array(filtered_main_peaks)
    
    # Step 2: Find potential shoulder peaks with lower threshold
    shoulder_prominence = std_corrected * shoulder_prominence_factor
    all_peaks, all_properties = find_peaks(spectrum_corrected,
                                         prominence=shoulder_prominence,
                                         distance=10)
    
    # Step 3: Classify peaks
    shoulder_peaks = []
    
    for peak in all_peaks:
        # Skip if it's already a main peak
        if peak in main_peaks:
            continue
        
        # Check if the peak is too low (using original spectrum, not baseline-corrected)
        peak_height = spectrum[peak] if wavelength_range is None else spectrum[mask_indices[peak]]
        if peak_height < min_height_threshold:
            continue  # Skip this peak if it's too low
        
        # Check if it's a shoulder of a main peak
        if len(main_peaks) > 0:
            # Find nearest main peak
            distances = np.abs(main_peaks - peak)
            nearest_main_idx = np.argmin(distances)
            nearest_main = main_peaks[nearest_main_idx]
            distance_to_main = distances[nearest_main_idx]
            
            # Criteria for shoulder peak:
            # 1. Close to a main peak (within certain wavelength range)
            # 2. Lower than the main peak
            # 3. Has sufficient prominence
            wavelength_distance = abs(wavelengths_work[peak] - wavelengths_work[nearest_main])
            
            if (wavelength_distance < 100 and  # Within 100nm of main peak
                spectrum_corrected[peak] < spectrum_corrected[nearest_main] and
                all_properties['prominences'][np.where(all_peaks == peak)[0][0]] >= shoulder_prominence):
                shoulder_peaks.append(peak)
    
    # Convert back to original indices if wavelength range was applied
    if wavelength_range is not None:
        if len(main_peaks) > 0:
            main_peaks = mask_indices[main_peaks]
        if len(shoulder_peaks) > 0:
            shoulder_peaks = mask_indices[np.array(shoulder_peaks)]
        
        # Extend baseline arrays to full size
        baseline_full = np.zeros_like(spectrum)
        baseline_full[mask] = baseline
        baseline = baseline_full
        
        spectrum_corrected_full = np.zeros_like(spectrum)
        spectrum_corrected_full[mask] = spectrum_corrected
        spectrum_corrected = spectrum_corrected_full
    
    # Ensure peaks are numpy arrays with integer dtype
    main_peaks = np.array(main_peaks, dtype=int) if len(main_peaks) > 0 else np.array([], dtype=int)
    shoulder_peaks = np.array(shoulder_peaks, dtype=int) if len(shoulder_peaks) > 0 else np.array([], dtype=int)
    
    # Debug plotting
    if plot_debug:
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        
        # Top panel: Original and baseline
        axes[0].plot(wavelengths_work if wavelength_range else wavelengths, 
                    spectrum_work if wavelength_range else spectrum, 
                    'b-', label='Original', linewidth=2)
        axes[0].plot(wavelengths_work if wavelength_range else wavelengths,
                    baseline[mask] if wavelength_range else baseline,
                    'r--', label='Baseline', linewidth=2)
        axes[0].set_ylabel('Intensity')
        axes[0].legend()
        axes[0].set_title('Original Spectrum with Baseline')
        axes[0].grid(True, alpha=0.3)
        
        # Bottom panel: Baseline-corrected with peaks
        axes[1].plot(wavelengths_work if wavelength_range else wavelengths,
                    spectrum_corrected[mask] if wavelength_range else spectrum_corrected,
                    'g-', label='Baseline-corrected', linewidth=2)
        
        # Plot peaks
        if len(main_peaks) > 0:
            if wavelength_range:
                main_peaks_plot = main_peaks - mask_indices[0]
                main_peaks_plot = main_peaks_plot[(main_peaks_plot >= 0) & (main_peaks_plot < len(wavelengths_work))]
                axes[1].plot(wavelengths_work[main_peaks_plot], 
                           spectrum_corrected[mask][main_peaks_plot], 
                           'ro', markersize=10, label='Main peaks')
            else:
                axes[1].plot(wavelengths[main_peaks], spectrum_corrected[main_peaks], 
                           'ro', markersize=10, label='Main peaks')
        
        if len(shoulder_peaks) > 0:
            if wavelength_range:
                shoulder_peaks_plot = shoulder_peaks - mask_indices[0]
                shoulder_peaks_plot = shoulder_peaks_plot[(shoulder_peaks_plot >= 0) & (shoulder_peaks_plot < len(wavelengths_work))]
                axes[1].plot(wavelengths_work[shoulder_peaks_plot], 
                           spectrum_corrected[mask][shoulder_peaks_plot], 
                           'g^', markersize=10, label='Shoulder peaks')
            else:
                axes[1].plot(wavelengths[shoulder_peaks], spectrum_corrected[shoulder_peaks], 
                           'g^', markersize=10, label='Shoulder peaks')
        
        # Show thresholds
        axes[1].axhline(y=main_prominence, color='r', linestyle=':', alpha=0.5, label=f'Main threshold ({main_prominence:.2f})')
        axes[1].axhline(y=shoulder_prominence, color='g', linestyle=':', alpha=0.5, label=f'Shoulder threshold ({shoulder_prominence:.2f})')
        
        axes[1].set_ylabel('Baseline-corrected Intensity')
        axes[1].set_xlabel('Wavelength (nm)')
        axes[1].legend()
        axes[1].set_title('Baseline-corrected Spectrum with Detected Peaks')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    return {
        'main_peaks': main_peaks,
        'shoulder_peaks': np.array(shoulder_peaks),
        'all_peaks': np.concatenate([main_peaks, shoulder_peaks]),
        'peak_types': ['main'] * len(main_peaks) + ['shoulder'] * len(shoulder_peaks),
        'baseline': baseline,
        'spectrum_corrected': spectrum_corrected
    }


def plot_data_improved_peaks(particles, particle_selection=None,
                           smoothing=True,
                           baseline_smoothness=1000,
                           prominence_factor=0.2,              
                           shoulder_prominence_factor=0.05,    
                           min_peak_height_ratio=0.2,         
                           wavelength_range_before=None,
                           wavelength_range_after=None,
                           debug_first_particle=True,
                           plot=True):  # 新增参数
    """
    Plot particles with improved peak detection including better baseline and shoulders
    
    Parameters:
    -----------
    plot : bool
        If False, only detect peaks without plotting
    """
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    def get_selected_particles(particles, selection):
        """Get selected particles based on selection criteria"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    # Set plotting parameters
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 14,
        'legend.fontsize': 11,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })
    
    # Get selected particles
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected for plotting!")
        return
    
    print(f"Plotting {len(selected_particles)} particle(s) with improved peak detection...")
    
    all_peak_results = {}
    
    for i, (particle_name, data) in enumerate(selected_particles):
        # Debug plot for first particle (only if plotting is enabled)
        plot_debug = debug_first_particle and i == 0 and plot
        
        if plot:
            fig = plt.figure(figsize=(12, 14))
            
            ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
            ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
            ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
            
            # Plot DF data
            x_df = data['df_wavelengths']
            ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2, color='blue')
            ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2, color='red')
        else:
            x_df = data['df_wavelengths']
        
        # Detect peaks with improved method
        peak_results = {'before': {}, 'after': {}}
        
        for spectrum_type, spectrum_data, color, marker_color, wl_range in [
            ('before', data['df_before'], 'blue', 'darkblue', wavelength_range_before),
            ('after', data['df_after'], 'red', 'darkred', wavelength_range_after)
        ]:
            result = improved_peak_detection_with_baseline(
                x_df, spectrum_data,
                smoothing=smoothing,
                baseline_smoothness=baseline_smoothness,
                prominence_factor=prominence_factor,
                shoulder_prominence_factor=shoulder_prominence_factor,
                min_peak_height_ratio=min_peak_height_ratio,
                wavelength_range=wl_range,
                plot_debug=plot_debug and spectrum_type=='before'
            )
            
            # Plot all peaks if plotting is enabled
            if plot and len(result['all_peaks']) > 0:
                # Sort peaks by wavelength for consistent display
                sorted_indices = np.argsort([x_df[int(p)] for p in result['all_peaks']])
                sorted_peaks = [result['all_peaks'][i] for i in sorted_indices]
                sorted_types = [result['peak_types'][i] for i in sorted_indices]
                
                for peak_idx, peak_type in zip(sorted_peaks, sorted_types):
                    peak_idx = int(peak_idx)  # Ensure integer index
                    if peak_type == 'main':
                        ax1.plot(x_df[peak_idx], spectrum_data[peak_idx], '*', 
                                color=marker_color, markersize=15,
                                markeredgecolor='white', markeredgewidth=1)
                        label_text = f'{x_df[peak_idx]:.0f}nm'
                    else:  # shoulder
                        ax1.plot(x_df[peak_idx], spectrum_data[peak_idx], 'D', 
                                color=marker_color, markersize=10,
                                markeredgecolor='white', markeredgewidth=1)
                        label_text = f'{x_df[peak_idx]:.0f}nm (s)'
                    
                    # Add annotation
                    y_offset = 15 if spectrum_type == 'before' else -25
                    ax1.annotate(label_text, 
                               xy=(x_df[peak_idx], spectrum_data[peak_idx]), 
                               xytext=(0, y_offset), 
                               textcoords='offset points',
                               ha='center',
                               fontsize=10,
                               color=marker_color,
                               bbox=dict(boxstyle='round,pad=0.3', 
                                       facecolor='white', 
                                       alpha=0.8,
                                       edgecolor=marker_color))
            
            # Store results
            peak_results[spectrum_type] = {
                'all_wavelengths': [x_df[int(p)] for p in result['all_peaks']] if len(result['all_peaks']) > 0 else [],
                'main_wavelengths': [x_df[int(p)] for p in result['main_peaks']] if len(result['main_peaks']) > 0 else [],
                'shoulder_wavelengths': [x_df[int(p)] for p in result['shoulder_peaks']] if len(result['shoulder_peaks']) > 0 else [],
                'n_peaks': len(result['all_peaks']),
                'n_main': len(result['main_peaks']),
                'n_shoulders': len(result['shoulder_peaks'])
            }
            
            print(f"\n{particle_name} - {spectrum_type}:")
            print(f"  Main peaks: {len(result['main_peaks'])} at {[f'{x_df[int(p)]:.1f}' for p in result['main_peaks']]} nm")
            print(f"  Shoulder peaks: {len(result['shoulder_peaks'])} at {[f'{x_df[int(p)]:.1f}' for p in result['shoulder_peaks']]} nm")
        
        all_peak_results[particle_name] = peak_results
        
        if plot:
            # Add legend with peak symbols
            ax1.plot([], [], '*', color='black', markersize=15, label='Main peak')
            ax1.plot([], [], 'D', color='black', markersize=10, label='Shoulder peak')
            
            ax1.set_ylabel('Scattering intensity(%)')
            ax1.set_xlabel('Wavelength (nm)')
            ax1.legend(frameon=False, loc='best')
            ax1.tick_params(direction='in', which='both', top=True, right=True)
            ax1.set_title(f'Particle: {particle_name}', fontsize=16, pad=10)
            
            # Plot 532nm PL data
            if data['pl_532'] is not None and len(data['pl_532']) > 0:
                x_pl_532 = data['pl_532_wavelengths']
                powers_532 = data['pl_532_powers']
                colors_532 = get_direction_colors(powers_532, use_820=False)
                
                for i, (pl, power, color) in enumerate(zip(data['pl_532'], powers_532, colors_532)):
                    if i % max(1, len(powers_532)//5) == 0 or i == len(powers_532)-1:
                        label = f'{power:.1f} µW'
                    else:
                        label = None
                    ax2.plot(x_pl_532, pl, color=color, linewidth=2.5, label=label)
                
                ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
                ax2.set_xlabel('Wavelength (nm)')
                ax2.legend(frameon=False)
                ax2.set_xlim(600, 700)
                ax2.tick_params(direction='in', which='both', top=True, right=True)
            
            # Plot 820nm PL data
            if data['pl_820'] is not None and len(data['pl_820']) > 0:
                x_pl_820 = data['pl_820_wavelengths']
                powers_820 = data['pl_820_powers']
                colors_820 = get_direction_colors(powers_820, use_820=True)
                
                for i, (pl, power, color) in enumerate(zip(data['pl_820'], powers_820, colors_820)):
                    if i % max(1, len(powers_820)//5) == 0 or i == len(powers_820)-1:
                        label = f'{power:.1f} µW'
                    else:
                        label = None
                    ax3.plot(x_pl_820, pl, color=color, linewidth=2.5, label=label)
                
                ax3.set_xlabel('Wavelength (nm)')
                ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
                ax3.legend(frameon=False)
                ax3.set_xlim(600, 700)
                ax3.tick_params(direction='in', which='both', top=True, right=True)
            
            # Set DF x-axis range
            x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                      data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
            x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                      data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
            ax1.set_xlim(x_min, x_max)
            
            plt.tight_layout()
            plt.show()
    
    return all_peak_results

peak_results = plot_data_improved_peaks(
    particles_data,
    (0, 150),
    baseline_smoothness=1000,          # 基线平滑度
    prominence_factor=0.05,            # 主峰灵敏度
    shoulder_prominence_factor=0.2,
    min_peak_height_ratio=0.3,# 肩峰灵敏度（更低）
    wavelength_range_before=(600, 800),
    wavelength_range_after=(600, 800),
    debug_first_particle=True,
    plot=False
)


# Analyze power dependence
#analyze_power_dependence(particles_data, wavelength=532)
#analyze_power_dependence(particles_data, wavelength=820, integration_range=(600, 680), noise_threshold=1)
#analyze_power_dependence_norm1(particles_data, wavelength=532)
#analyze_power_dependence_norm1(particles_data, wavelength=820, integration_range=(600, 680), noise_threshold=0.45)

#%% DF derivative
'''
Derivative of DF calculation 

'''
def calculate_derivative(wavelengths, spectrum, method='savgol', smooth_window=21):
    """
    Calculate the derivative of the spectrum
    
    Parameters:
    -----------
    wavelengths : array
        Wavelength array
    spectrum : array
        Spectrum intensity
    method : str
        'savgol' for Savitzky-Golay, 'spline' for spline derivative
    smooth_window : int
        Window size for smoothing
    """
    # Ensure proper order
    if wavelengths[0] > wavelengths[-1]:
        wavelengths = wavelengths[::-1]
        spectrum = spectrum[::-1]
    
    if method == 'savgol':
        # Savitzky-Golay filter can compute derivatives directly
        if len(spectrum) > smooth_window:
            derivative = savgol_filter(spectrum, smooth_window, polyorder=3, deriv=1)
            # Scale by wavelength spacing
            dwl = np.mean(np.diff(wavelengths))
            derivative = derivative / dwl
        else:
            # Simple numerical derivative
            derivative = np.gradient(spectrum, wavelengths)
    
    elif method == 'spline':
        # Fit a smoothing spline and compute its derivative
        spl = UnivariateSpline(wavelengths, spectrum, s=len(spectrum)*0.01)
        derivative = spl.derivative()(wavelengths)
    
    else:
        # Simple numerical derivative
        derivative = np.gradient(spectrum, wavelengths)
    
    return derivative


def plot_data_with_derivative(particles, particle_selection=None, 
                             show_peaks=True, show_derivative=True,
                             derivative_method='savgol',
                             smooth_window=21,
                             smoothing=True,
                             prominence_factor=0.1,
                             wavelength_range_before=None,
                             wavelength_range_after=None):
    """
    Plot data with derivative analysis and peak detection
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    particle_selection : tuple, list, str, or None
        Selection of particles to plot
    show_peaks : bool
        Whether to detect and show peaks in original spectrum
    show_derivative : bool
        Whether to show derivative and its peaks
    derivative_method : str
        Method for derivative calculation ('savgol' or 'spline')
    smooth_window : int
        Window size for derivative smoothing
    smoothing : bool
        Whether to smooth spectrum before peak detection (for consistency with simple_peak_detection)
    prominence_factor : float
        Factor for peak prominence threshold
    wavelength_range_before/after : tuple or None
        (min_wl, max_wl) to limit peak detection range
    """
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    def get_selected_particles(particles, selection):
        """Get selected particles based on selection criteria"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    # Import the simple_peak_detection function from your existing code
    from scipy.signal import find_peaks, savgol_filter as sgFilt
    from scipy.interpolate import UnivariateSpline
    
    # Use the same simple_peak_detection function from plot_data_simple_with_peaks
    def simple_peak_detection(wavelengths, spectrum, smoothing=True, prominence_factor=0.1, wavelength_range=None):
        """
        Simple but robust peak detection (same as in plot_data_simple_with_peaks)
        """
        # Ensure proper order
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            spectrum = spectrum[::-1]
        
        # Apply wavelength range mask if specified
        if wavelength_range is not None:
            min_wl, max_wl = wavelength_range
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            wavelengths_masked = wavelengths[mask]
            spectrum_masked = spectrum[mask]
            
            # Keep track of the offset for converting back to original indices
            mask_indices = np.where(mask)[0]
        else:
            wavelengths_masked = wavelengths
            spectrum_masked = spectrum
            mask_indices = np.arange(len(wavelengths))
        
        # Smooth if requested
        if smoothing and len(spectrum_masked) > 21:
            spectrum_smooth = savgol_filter(spectrum_masked, window_length=21, polyorder=3)
        else:
            spectrum_smooth = spectrum_masked.copy()
        
        # Remove baseline using spline
        baseline_points = []
        percentiles = [5, 25, 75, 95]
        for p in percentiles:
            idx = int(len(spectrum_smooth) * p / 100)
            baseline_points.append((wavelengths_masked[idx], spectrum_smooth[idx]))
        
        # Fit spline through baseline points
        baseline_x = [p[0] for p in baseline_points]
        baseline_y = [p[1] for p in baseline_points]
        spline = UnivariateSpline(baseline_x, baseline_y, s=0, k=1)
        baseline = spline(wavelengths_masked)
        
        # Subtract baseline
        spectrum_corrected = spectrum_smooth - baseline
        spectrum_corrected = np.maximum(spectrum_corrected, 0)
        
        # Find peaks
        prominence = np.std(spectrum_corrected) * prominence_factor
        peaks, properties = find_peaks(spectrum_corrected, 
                                     prominence=prominence,
                                     distance=len(spectrum_corrected)//20,
                                     height=spectrum_corrected.max() * 0.1)
        
        # Convert peaks back to original indices
        if wavelength_range is not None:
            peaks = mask_indices[peaks]
            # Create full baseline array
            baseline_full = np.zeros_like(spectrum)
            baseline_full[mask] = baseline
            baseline = baseline_full
            # Create full corrected spectrum
            spectrum_corrected_full = np.zeros_like(spectrum)
            spectrum_corrected_full[mask] = spectrum_corrected
            spectrum_corrected = spectrum_corrected_full
        
        return peaks, spectrum_corrected, baseline
    
    def detect_peaks_in_range(wavelengths, data, prominence_factor=0.1, wavelength_range=None):
        """Simple peak detection within a wavelength range (for derivative peaks)"""
        if wavelength_range is not None:
            min_wl, max_wl = wavelength_range
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            wl_masked = wavelengths[mask]
            data_masked = data[mask]
            
            if len(data_masked) < 3:
                return [], []
            
            # Find peaks
            prominence = np.std(data_masked) * prominence_factor
            peaks, _ = find_peaks(np.abs(data_masked), 
                                prominence=prominence,
                                distance=len(data_masked)//10)
            
            # Convert back to original indices
            original_indices = np.where(mask)[0]
            peaks = original_indices[peaks]
        else:
            # Find peaks in full spectrum
            prominence = np.std(data) * prominence_factor
            peaks, _ = find_peaks(np.abs(data), 
                                prominence=prominence,
                                distance=len(data)//20)
        
        return peaks, wavelengths[peaks] if len(peaks) > 0 else []
    
    # Set plotting parameters
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'legend.fontsize': 10,
        'axes.labelsize': 12,
        'axes.titlesize': 16,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })
    
    # Get selected particles
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected for plotting!")
        return
    
    print(f"Plotting {len(selected_particles)} particle(s) with derivative analysis...")
    
    # Store all results
    all_results = {}
    
    for particle_name, data in selected_particles:
        # Adjust figure size based on what we're showing
        n_rows = 5 if show_derivative else 4
        fig = plt.figure(figsize=(12, 2.8 * n_rows))
        
        # Create subplots
        if show_derivative:
            ax1 = plt.subplot2grid((n_rows, 2), (0, 0), colspan=2, fig=fig)
            ax_deriv = plt.subplot2grid((n_rows, 2), (1, 0), colspan=2, fig=fig, sharex=ax1)
            ax2 = plt.subplot2grid((n_rows, 2), (2, 0), rowspan=2, fig=fig)
            ax3 = plt.subplot2grid((n_rows, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        else:
            ax1 = plt.subplot2grid((n_rows, 2), (0, 0), colspan=2, fig=fig)
            ax2 = plt.subplot2grid((n_rows, 2), (1, 0), rowspan=2, fig=fig)
            ax3 = plt.subplot2grid((n_rows, 2), (1, 1), rowspan=2, sharex=ax2, fig=fig)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2, color='blue')
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2, color='red')
        
        # Initialize results storage
        results = {
            'before': {'peaks': [], 'derivative_peaks': []},
            'after': {'peaks': [], 'derivative_peaks': []}
        }
        
        # Analyze before and after spectra
        for spectrum_type, spectrum_data, color, marker_color, wl_range in [
            ('before', data['df_before'], 'blue', 'darkblue', wavelength_range_before),
            ('after', data['df_after'], 'red', 'darkred', wavelength_range_after)
        ]:
            # Original spectrum peak detection using simple_peak_detection
            if show_peaks:
                peaks, spectrum_corrected, baseline = simple_peak_detection(
                    x_df, spectrum_data, smoothing, prominence_factor, wl_range
                )
                
                if len(peaks) > 0:
                    peak_wavelengths = x_df[peaks]
                    peak_intensities = spectrum_data[peaks]
                    
                    ax1.plot(peak_wavelengths, peak_intensities, '*', 
                            color=marker_color, markersize=15,
                            markeredgecolor='white', markeredgewidth=1,
                            label=f'Peaks {spectrum_type} ({len(peaks)})')
                    
                    # Add annotations
                    for wl, intensity in zip(peak_wavelengths, peak_intensities):
                        y_offset = 15 if spectrum_type == 'before' else -25
                        ax1.annotate(f'{wl:.0f}nm', 
                                   xy=(wl, intensity), 
                                   xytext=(0, y_offset), 
                                   textcoords='offset points',
                                   ha='center',
                                   fontsize=10,
                                   color=marker_color,
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='white', 
                                           alpha=0.8,
                                           edgecolor=marker_color))
                
                results[spectrum_type]['peaks'] = x_df[peaks].tolist() if len(peaks) > 0 else []
                results[spectrum_type]['n_peaks'] = len(peaks)
            
            # Derivative analysis
            if show_derivative:
                # Calculate derivative
                derivative = calculate_derivative(x_df, spectrum_data, 
                                                derivative_method, smooth_window)
                
                # Plot derivative
                ax_deriv.plot(x_df, derivative, color=color, linewidth=2, 
                            label=f'Derivative {spectrum_type}')
                
                # Find peaks in derivative (both positive and negative)
                deriv_peaks_pos, _ = detect_peaks_in_range(x_df, derivative, 
                                                          prominence_factor*0.5, wl_range)
                deriv_peaks_neg, _ = detect_peaks_in_range(x_df, -derivative, 
                                                          prominence_factor*0.5, wl_range)
                
                # Plot derivative peaks
                if len(deriv_peaks_pos) > 0:
                    ax_deriv.plot(x_df[deriv_peaks_pos], derivative[deriv_peaks_pos], 
                                'o', color=marker_color, markersize=6,
                                label=f'd+/dλ peaks {spectrum_type}')
                
                if len(deriv_peaks_neg) > 0:
                    ax_deriv.plot(x_df[deriv_peaks_neg], derivative[deriv_peaks_neg], 
                                's', color=marker_color, markersize=6,
                                label=f'd-/dλ peaks {spectrum_type}')
                
                results[spectrum_type]['derivative_peaks'] = {
                    'positive': x_df[deriv_peaks_pos].tolist() if len(deriv_peaks_pos) > 0 else [],
                    'negative': x_df[deriv_peaks_neg].tolist() if len(deriv_peaks_neg) > 0 else []
                }
                
                print(f"\n{particle_name} - {spectrum_type}:")
                if show_peaks:
                    print(f"  Detection range: {wl_range if wl_range else 'Full spectrum'}")
                    print(f"  Original peaks: {results[spectrum_type]['n_peaks']} at {[f'{wl:.1f}' for wl in results[spectrum_type]['peaks']]} nm")
                if show_derivative and 'derivative_peaks' in results[spectrum_type]:
                    print(f"  Derivative peaks (+): {len(results[spectrum_type]['derivative_peaks']['positive'])} at {[f'{wl:.1f}' for wl in results[spectrum_type]['derivative_peaks']['positive']]} nm")
                    print(f"  Derivative peaks (-): {len(results[spectrum_type]['derivative_peaks']['negative'])} at {[f'{wl:.1f}' for wl in results[spectrum_type]['derivative_peaks']['negative']]} nm")
        
        # Add wavelength range indicators
        if wavelength_range_before is not None:
            ax1.axvspan(wavelength_range_before[0], wavelength_range_before[1], 
                       alpha=0.05, color='blue')
            if show_derivative:
                ax_deriv.axvspan(wavelength_range_before[0], wavelength_range_before[1], 
                               alpha=0.05, color='blue')
        
        if wavelength_range_after is not None:
            ax1.axvspan(wavelength_range_after[0], wavelength_range_after[1], 
                       alpha=0.05, color='red')
            if show_derivative:
                ax_deriv.axvspan(wavelength_range_after[0], wavelength_range_after[1], 
                               alpha=0.05, color='red')
        
        # Format DF plot
        ax1.set_ylabel('Scattering intensity (%)')
        if not show_derivative:
            ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False, loc='best', ncol=2, fontsize=9)
        ax1.tick_params(direction='in', which='both', top=True, right=True)
        ax1.set_title(f'Particle: {particle_name} - Original Spectrum', fontsize=14)
        
        # Format derivative plot
        if show_derivative:
            ax_deriv.set_ylabel('dI/dλ (a.u.)')
            ax_deriv.set_xlabel('Wavelength (nm)')
            ax_deriv.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax_deriv.legend(frameon=False, loc='best', ncol=2, fontsize=9)
            ax_deriv.tick_params(direction='in', which='both', top=True, right=True)
            ax_deriv.set_title('Derivative Analysis', fontsize=14)
        
        # Plot 532nm PL data
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532 = data['pl_532_wavelengths']
            powers_532 = data['pl_532_powers']
            colors_532 = get_direction_colors(powers_532, use_820=False)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_532'], powers_532, colors_532)):
                if i % max(1, len(powers_532)//5) == 0 or i == len(powers_532)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax2.plot(x_pl_532, pl, color=color, linewidth=2, label=label)
            
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_xlabel('Wavelength (nm)')
            ax2.legend(frameon=False, fontsize=9)
            ax2.set_xlim(600, 700)
            ax2.tick_params(direction='in', which='both', top=True, right=True)
            ax2.set_title('532nm Excitation', fontsize=12)
        
        # Plot 820nm PL data
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820 = data['pl_820_wavelengths']
            powers_820 = data['pl_820_powers']
            colors_820 = get_direction_colors(powers_820, use_820=True)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_820'], powers_820, colors_820)):
                if i % max(1, len(powers_820)//5) == 0 or i == len(powers_820)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax3.plot(x_pl_820, pl, color=color, linewidth=2, label=label)
            
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False, fontsize=9)
            ax3.set_xlim(600, 700)
            ax3.tick_params(direction='in', which='both', top=True, right=True)
            ax3.set_title('820nm Excitation', fontsize=12)
        
        # Set x-axis range
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        if show_derivative:
            ax_deriv.set_xlim(x_min, x_max)
        
        all_results[particle_name] = results
        
        plt.tight_layout()
        plt.show()
    
    return all_results

'''
derivative_result = plot_data_with_derivative(
    particles_data,
    (0, 30),
    show_peaks=True,
    show_derivative=True,
    smoothing=True,  # 新增参数，保持一致性
    prominence_factor=0.1,
    wavelength_range_before=(500, 750),
    wavelength_range_after=(500, 750)
)
'''


#%% Filtering NPoMs
'''

Filtering NPoMs

'''

def filter_particles_with_peaks(particles_data, peak_results, 
                               pl_820_threshold=1.0,
                               require_df_peaks_before=True,
                               require_df_peaks_after=False,
                               require_main_peaks_only=False,
                               add_peaks_to_data=True):
    """
    Filter particles based on PL intensity and DF peaks using existing peak results
    
    Parameters:
    -----------
    particles_data : dict
        Original particle data from load_and_process_data()
    peak_results : dict
        Peak detection results from plot_data_improved_peaks()
    pl_820_threshold : float
        Minimum PL intensity threshold for 820nm at maximum power (cts mW^-1 s^-1)
    require_df_peaks_before : bool
        If True, exclude particles without DF peaks (before laser)
    require_df_peaks_after : bool
        If True, exclude particles without DF peaks (after laser)
    require_main_peaks_only : bool
        If True, only count main peaks (ignore shoulder peaks)
    add_peaks_to_data : bool
        If True, add peak information to particle data
    
    Returns:
    --------
    dict : Filtered particles with peak information optionally added
    """
    
    # Create a new dictionary for filtered particles
    filtered_particles = {}
    
    # Statistics
    total_particles = len(particles_data)
    excluded_low_pl = 0
    excluded_no_peaks_before = 0
    excluded_no_peaks_after = 0
    included_particles = 0
    
    print(f"\nFiltering {total_particles} particles...")
    print(f"PL 820nm threshold: {pl_820_threshold} cts mW^-1 s^-1")
    print(f"Require peaks before: {require_df_peaks_before}")
    print(f"Require peaks after: {require_df_peaks_after}")
    print(f"Require main peaks only: {require_main_peaks_only}")
    print("-" * 60)
    
    for particle_name, data in particles_data.items():
        exclude = False
        exclusion_reasons = []
        
        # Check 820nm PL intensity at maximum power
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            # Find maximum power index
            max_power_idx = np.argmax(data['pl_820_powers'])
            max_power_pl = data['pl_820'][max_power_idx]
            max_pl_intensity = np.max(max_power_pl)
            
            if max_pl_intensity < pl_820_threshold:
                exclude = True
                exclusion_reasons.append(f"Low 820nm PL ({max_pl_intensity:.2f} < {pl_820_threshold})")
                excluded_low_pl += 1
        
        # Check for DF peaks
        if particle_name in peak_results and not exclude:
            particle_peaks = peak_results[particle_name]
            
            # Check before laser peaks
            if require_df_peaks_before and 'before' in particle_peaks:
                if require_main_peaks_only:
                    n_peaks = particle_peaks['before'].get('n_main', 0)
                else:
                    n_peaks = particle_peaks['before'].get('n_peaks', 0)
                
                if n_peaks == 0:
                    exclude = True
                    exclusion_reasons.append(f"No DF peaks before laser")
                    excluded_no_peaks_before += 1
            
            # Check after laser peaks
            if require_df_peaks_after and 'after' in particle_peaks and not exclude:
                if require_main_peaks_only:
                    n_peaks = particle_peaks['after'].get('n_main', 0)
                else:
                    n_peaks = particle_peaks['after'].get('n_peaks', 0)
                
                if n_peaks == 0:
                    exclude = True
                    exclusion_reasons.append(f"No DF peaks after laser")
                    excluded_no_peaks_after += 1
        elif not exclude:
            # If particle not in peak_results, assume no peaks
            if require_df_peaks_before or require_df_peaks_after:
                exclude = True
                exclusion_reasons.append(f"No peak data available")
                if require_df_peaks_before:
                    excluded_no_peaks_before += 1
        
        # Add particle if not excluded
        if not exclude:
            # Copy particle data
            filtered_particles[particle_name] = data.copy()
            
            # Add peak information if requested
            if add_peaks_to_data and particle_name in peak_results:
                filtered_particles[particle_name]['df_peaks'] = peak_results[particle_name]
            
            included_particles += 1
            print(f"  ✓ {particle_name}: Included")
        else:
            print(f"  ✗ {particle_name}: Excluded - {', '.join(exclusion_reasons)}")
    
    # Print summary
    print("\n" + "="*60)
    print("FILTERING SUMMARY:")
    print(f"Total particles: {total_particles}")
    print(f"Included: {included_particles} ({included_particles/total_particles*100:.1f}%)")
    print(f"Excluded: {total_particles - included_particles} ({(total_particles - included_particles)/total_particles*100:.1f}%)")
    print(f"  - Low 820nm PL: {excluded_low_pl}")
    print(f"  - No DF peaks before: {excluded_no_peaks_before}")
    print(f"  - No DF peaks after: {excluded_no_peaks_after}")
    print("="*60 + "\n")
    
    return filtered_particles


def get_peak_statistics(filtered_particles):
    """
    Get statistics about peaks in filtered particles (updated for new structure)
    
    Parameters:
    -----------
    filtered_particles : dict
        Filtered particles with peak information
    
    Returns:
    --------
    dict : Statistics about peaks
    """
    stats = {
        'total_particles': len(filtered_particles),
        'particles_with_peaks_before': 0,
        'particles_with_peaks_after': 0,
        'particles_with_main_peaks_before': 0,
        'particles_with_main_peaks_after': 0,
        'particles_with_shoulder_peaks_before': 0,
        'particles_with_shoulder_peaks_after': 0,
        'average_peaks_before': 0,
        'average_peaks_after': 0,
        'average_main_peaks_before': 0,
        'average_main_peaks_after': 0,
        'peak_wavelengths_before': [],
        'peak_wavelengths_after': [],
        'main_peak_wavelengths_before': [],
        'main_peak_wavelengths_after': [],
        'shoulder_peak_wavelengths_before': [],
        'shoulder_peak_wavelengths_after': [],
        'peak_shifts': []
    }
    
    total_peaks_before = 0
    total_peaks_after = 0
    total_main_before = 0
    total_main_after = 0
    
    for particle_name, data in filtered_particles.items():
        if 'df_peaks' in data:
            peaks = data['df_peaks']
            
            # Count peaks before
            if 'before' in peaks:
                if peaks['before'].get('n_peaks', 0) > 0:
                    stats['particles_with_peaks_before'] += 1
                    total_peaks_before += peaks['before']['n_peaks']
                    stats['peak_wavelengths_before'].extend(peaks['before'].get('all_wavelengths', []))
                
                if peaks['before'].get('n_main', 0) > 0:
                    stats['particles_with_main_peaks_before'] += 1
                    total_main_before += peaks['before']['n_main']
                    stats['main_peak_wavelengths_before'].extend(peaks['before'].get('main_wavelengths', []))
                
                if peaks['before'].get('n_shoulders', 0) > 0:
                    stats['particles_with_shoulder_peaks_before'] += 1
                    stats['shoulder_peak_wavelengths_before'].extend(peaks['before'].get('shoulder_wavelengths', []))
            
            # Count peaks after
            if 'after' in peaks:
                if peaks['after'].get('n_peaks', 0) > 0:
                    stats['particles_with_peaks_after'] += 1
                    total_peaks_after += peaks['after']['n_peaks']
                    stats['peak_wavelengths_after'].extend(peaks['after'].get('all_wavelengths', []))
                
                if peaks['after'].get('n_main', 0) > 0:
                    stats['particles_with_main_peaks_after'] += 1
                    total_main_after += peaks['after']['n_main']
                    stats['main_peak_wavelengths_after'].extend(peaks['after'].get('main_wavelengths', []))
                
                if peaks['after'].get('n_shoulders', 0) > 0:
                    stats['particles_with_shoulder_peaks_after'] += 1
                    stats['shoulder_peak_wavelengths_after'].extend(peaks['after'].get('shoulder_wavelengths', []))
            
            # Calculate shifts if same number of main peaks
            if ('before' in peaks and 'after' in peaks and 
                peaks['before'].get('n_main', 0) == peaks['after'].get('n_main', 0) and 
                peaks['before'].get('n_main', 0) > 0):
                
                before_wls = sorted(peaks['before'].get('main_wavelengths', []))
                after_wls = sorted(peaks['after'].get('main_wavelengths', []))
                
                for b_wl, a_wl in zip(before_wls, after_wls):
                    stats['peak_shifts'].append(a_wl - b_wl)
    
    # Calculate averages
    if stats['particles_with_peaks_before'] > 0:
        stats['average_peaks_before'] = total_peaks_before / stats['particles_with_peaks_before']
    
    if stats['particles_with_peaks_after'] > 0:
        stats['average_peaks_after'] = total_peaks_after / stats['particles_with_peaks_after']
    
    if stats['particles_with_main_peaks_before'] > 0:
        stats['average_main_peaks_before'] = total_main_before / stats['particles_with_main_peaks_before']
    
    if stats['particles_with_main_peaks_after'] > 0:
        stats['average_main_peaks_after'] = total_main_after / stats['particles_with_main_peaks_after']
    
    # Print statistics
    print("\nPEAK STATISTICS FOR FILTERED PARTICLES:")
    print(f"Total particles: {stats['total_particles']}")
    print(f"\nBefore laser:")
    print(f"  Particles with any peaks: {stats['particles_with_peaks_before']} ({stats['particles_with_peaks_before']/stats['total_particles']*100:.1f}%)")
    print(f"  Particles with main peaks: {stats['particles_with_main_peaks_before']} ({stats['particles_with_main_peaks_before']/stats['total_particles']*100:.1f}%)")
    print(f"  Particles with shoulder peaks: {stats['particles_with_shoulder_peaks_before']} ({stats['particles_with_shoulder_peaks_before']/stats['total_particles']*100:.1f}%)")
    print(f"  Average total peaks per particle: {stats['average_peaks_before']:.2f}")
    print(f"  Average main peaks per particle: {stats['average_main_peaks_before']:.2f}")
    
    print(f"\nAfter laser:")
    print(f"  Particles with any peaks: {stats['particles_with_peaks_after']} ({stats['particles_with_peaks_after']/stats['total_particles']*100:.1f}%)")
    print(f"  Particles with main peaks: {stats['particles_with_main_peaks_after']} ({stats['particles_with_main_peaks_after']/stats['total_particles']*100:.1f}%)")
    print(f"  Particles with shoulder peaks: {stats['particles_with_shoulder_peaks_after']} ({stats['particles_with_shoulder_peaks_after']/stats['total_particles']*100:.1f}%)")
    print(f"  Average total peaks per particle: {stats['average_peaks_after']:.2f}")
    print(f"  Average main peaks per particle: {stats['average_main_peaks_after']:.2f}")
    
    if stats['main_peak_wavelengths_before']:
        print(f"\nMain peak wavelength range (before): {min(stats['main_peak_wavelengths_before']):.1f} - {max(stats['main_peak_wavelengths_before']):.1f} nm")
        print(f"Mean main peak wavelength (before): {np.mean(stats['main_peak_wavelengths_before']):.1f} ± {np.std(stats['main_peak_wavelengths_before']):.1f} nm")
    
    if stats['main_peak_wavelengths_after']:
        print(f"\nMain peak wavelength range (after): {min(stats['main_peak_wavelengths_after']):.1f} - {max(stats['main_peak_wavelengths_after']):.1f} nm")
        print(f"Mean main peak wavelength (after): {np.mean(stats['main_peak_wavelengths_after']):.1f} ± {np.std(stats['main_peak_wavelengths_after']):.1f} nm")
    
    if stats['peak_shifts']:
        print(f"\nAverage main peak shift: {np.mean(stats['peak_shifts']):.1f} ± {np.std(stats['peak_shifts']):.1f} nm")
    
    return stats


def plot_particles_with_peak(particles, particle_selection=None, figsize=(12, 14)):
    """
    General plotting function for any particle data (updated for new peak structure)
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing particle data (can be original or filtered)
    particle_selection : None, tuple, list, str, optional
        - None: plot all particles (default)
        - tuple (start, end): plot particles by index range, e.g., (0, 10)
        - list: plot specific particles by index or name, e.g., [0, 5, 10] or ['Particle_1', 'Particle_5']
        - str: plot single particle by name, e.g., 'Particle_42'
    figsize : tuple
        Figure size (width, height)
    
    Returns:
    --------
    None (displays plots)
    """
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    def get_selected_particles(particles, selection):
        """Get selected particles based on selection criteria"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    # Set plotting parameters
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'legend.fontsize': 11,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
    })
    
    # Get selected particles
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected for plotting!")
        return
    
    print(f"Plotting {len(selected_particles)} particle(s)...")
    
    for particle_name, data in selected_particles:
        fig = plt.figure(figsize=figsize)
        
        # Check if peak information is available
        has_peaks = 'df_peaks' in data
        
        # Create subplots
        ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
        ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
        ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        
        
        #axis tick number
        ax1.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax1.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax2.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax3.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax3.yaxis.set_major_locator(MaxNLocator(nbins=4))
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2, color='blue')
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2, color='red')

        # If peak data is available, plot it
        if has_peaks:
            peak_data = data['df_peaks']
            
            # Plot peaks for before
            if 'before' in peak_data:
                # Get peak data from new structure
                all_wls = peak_data['before'].get('all_wavelengths', [])
                main_wls = peak_data['before'].get('main_wavelengths', [])
                shoulder_wls = peak_data['before'].get('shoulder_wavelengths', [])
                
                # Plot main peaks
                if main_wls:
                    # Find intensities at peak wavelengths
                    main_ints = []
                    for wl in main_wls:
                        idx = np.argmin(np.abs(x_df - wl))
                        main_ints.append(data['df_before'][idx])
                    
                    ax1.plot(main_wls, main_ints, '*', 
                            color='darkblue', markersize=15,
                            markeredgecolor='white', markeredgewidth=1,
                            label=f'Main peaks before ({len(main_wls)})')
                    
                    # Add annotations
                    for wl, intensity in zip(main_wls, main_ints):
                        ax1.annotate(f'{wl:.0f}nm', 
                                   xy=(wl, intensity), 
                                   xytext=(0, 15), 
                                   textcoords='offset points',
                                   ha='center',
                                   fontsize=10,
                                   color='darkblue',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='white', 
                                           alpha=0.8,
                                           edgecolor='darkblue'))
                
                # Plot shoulder peaks
                if shoulder_wls:
                    shoulder_ints = []
                    for wl in shoulder_wls:
                        idx = np.argmin(np.abs(x_df - wl))
                        shoulder_ints.append(data['df_before'][idx])
                    
                    ax1.plot(shoulder_wls, shoulder_ints, 'D', 
                            color='darkblue', markersize=10,
                            markeredgecolor='white', markeredgewidth=1,
                            label=f'Shoulder peaks before ({len(shoulder_wls)})')
                    
                    # Add annotations
                    for wl, intensity in zip(shoulder_wls, shoulder_ints):
                        ax1.annotate(f'{wl:.0f}nm(s)', 
                                   xy=(wl, intensity), 
                                   xytext=(0, 15), 
                                   textcoords='offset points',
                                   ha='center',
                                   fontsize=9,
                                   color='darkblue',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='lightblue', 
                                           alpha=0.8,
                                           edgecolor='darkblue'))
            
            # Plot peaks for after
            if 'after' in peak_data:
                # Get peak data from new structure
                all_wls = peak_data['after'].get('all_wavelengths', [])
                main_wls = peak_data['after'].get('main_wavelengths', [])
                shoulder_wls = peak_data['after'].get('shoulder_wavelengths', [])
                
                # Plot main peaks
                if main_wls:
                    main_ints = []
                    for wl in main_wls:
                        idx = np.argmin(np.abs(x_df - wl))
                        main_ints.append(data['df_after'][idx])
                    
                    ax1.plot(main_wls, main_ints, '*', 
                            color='darkred', markersize=15,
                            markeredgecolor='white', markeredgewidth=1,
                            label=f'Main peaks after ({len(main_wls)})')
                    
                    # Add annotations
                    for wl, intensity in zip(main_wls, main_ints):
                        ax1.annotate(f'{wl:.0f}nm', 
                                   xy=(wl, intensity), 
                                   xytext=(0, -25), 
                                   textcoords='offset points',
                                   ha='center',
                                   fontsize=10,
                                   color='darkred',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='white', 
                                           alpha=0.8,
                                           edgecolor='darkred'))
                
                # Plot shoulder peaks
                if shoulder_wls:
                    shoulder_ints = []
                    for wl in shoulder_wls:
                        idx = np.argmin(np.abs(x_df - wl))
                        shoulder_ints.append(data['df_after'][idx])
                    
                    ax1.plot(shoulder_wls, shoulder_ints, 'D', 
                            color='darkred', markersize=10,
                            markeredgecolor='white', markeredgewidth=1,
                            label=f'Shoulder peaks after ({len(shoulder_wls)})')
                    
                    # Add annotations
                    for wl, intensity in zip(shoulder_wls, shoulder_ints):
                        ax1.annotate(f'{wl:.0f}nm(s)', 
                                   xy=(wl, intensity), 
                                   xytext=(0, -25), 
                                   textcoords='offset points',
                                   ha='center',
                                   fontsize=9,
                                   color='darkred',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='lightcoral', 
                                           alpha=0.8,
                                           edgecolor='darkred'))
        
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False, loc='best', ncol=2)
        ax1.tick_params(direction='in', which='both', top=True, right=True)
        ax1.set_title(f'Particle: {particle_name}', fontsize=16, pad=10)
        
        # Plot 532nm PL data
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532 = data['pl_532_wavelengths']
            powers_532 = data['pl_532_powers']
            colors_532 = get_direction_colors(powers_532, use_820=False)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_532'], powers_532, colors_532)):
                if i % max(1, len(powers_532)//5) == 0 or i == len(powers_532)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax2.plot(x_pl_532, pl, color=color, linewidth=2.5, label=label)
            
            ax2.set_ylabel('PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_xlabel('Wavelength (nm)')
            ax2.legend(frameon=False)
            ax2.set_xlim(600, 700)
            ax2.tick_params(direction='in', which='both', top=True, right=True)
            ax2.set_title('532nm Excitation', fontsize=12)
        
        # Plot 820nm PL data
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820 = data['pl_820_wavelengths']
            powers_820 = data['pl_820_powers']
            colors_820 = get_direction_colors(powers_820, use_820=True)
            
            for i, (pl, power, color) in enumerate(zip(data['pl_820'], powers_820, colors_820)):
                if i % max(1, len(powers_820)//5) == 0 or i == len(powers_820)-1:
                    label = f'{power:.1f} µW'
                else:
                    label = None
                ax3.plot(x_pl_820, pl**(1/2), color=color, linewidth=2.5, label=label)
            
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('PL intensity\n(cts$^{2}$ mW$^{-1}$ s$^{-1}$)')
            ax3.legend(frameon=False)
            ax3.set_xlim(600, 700)
            ax3.tick_params(direction='in', which='both', top=True, right=True)
            ax3.set_title('820nm Excitation', fontsize=12)
        
        # Set DF x-axis range
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        
        plt.tight_layout()
        plt.show()

def downsample_filtered_particles(filtered_particles, downsample_532=False, downsample_820=True):
    """
    Downsample power sweep data from already filtered particles
    
    Parameters:
    -----------
    filtered_particles : dict
        Already filtered particle data (output from filter_particles_with_peaks)
    downsample_532 : bool
        Whether to downsample 532nm data (default: False)
    downsample_820 : bool
        Whether to downsample 820nm data (default: True)
    
    Returns:
    --------
    dict : Particle data with downsampled power sweeps
    """
    import copy
    import numpy as np
    
    # Create a deep copy to avoid modifying original data
    downsampled_data = copy.deepcopy(filtered_particles)
    
    print(f"\nDownsampling power sweep data for {len(filtered_particles)} filtered particles...")
    print(f"532nm downsampling: {downsample_532}")
    print(f"820nm downsampling: {downsample_820}")
    print("-" * 60)
    
    total_532_original = 0
    total_532_new = 0
    total_820_original = 0
    total_820_new = 0
    
    for particle_name, data in downsampled_data.items():
        original_532_points = 0
        original_820_points = 0
        new_532_points = 0
        new_820_points = 0
        
        # Process 532nm data
        if downsample_532 and data['pl_532'] is not None and len(data['pl_532']) > 0:
            original_532_points = len(data['pl_532'])
            
            if original_532_points > 2:
                # Get indices to keep
                indices_to_keep = get_smart_downsample_indices(data['pl_532_powers'])
                
                # Filter the data
                data['pl_532'] = [data['pl_532'][i] for i in indices_to_keep]
                data['pl_532_powers'] = [data['pl_532_powers'][i] for i in indices_to_keep]
                
                new_532_points = len(data['pl_532'])
            else:
                new_532_points = original_532_points
            
            total_532_original += original_532_points
            total_532_new += new_532_points
        
        # Process 820nm data
        if downsample_820 and data['pl_820'] is not None and len(data['pl_820']) > 0:
            original_820_points = len(data['pl_820'])
            
            if original_820_points > 2:
                # Get indices to keep
                indices_to_keep = get_smart_downsample_indices(data['pl_820_powers'])
                
                # Filter the data
                data['pl_820'] = [data['pl_820'][i] for i in indices_to_keep]
                data['pl_820_powers'] = [data['pl_820_powers'][i] for i in indices_to_keep]
                
                new_820_points = len(data['pl_820'])
            else:
                new_820_points = original_820_points
            
            total_820_original += original_820_points
            total_820_new += new_820_points
        
        # Print particle-specific info for significant changes
        if (downsample_532 and original_532_points > 0 and new_532_points < original_532_points) or \
           (downsample_820 and original_820_points > 0 and new_820_points < original_820_points):
            print(f"{particle_name}:")
            if downsample_532 and original_532_points > 0:
                print(f"  532nm: {original_532_points} → {new_532_points} points ({new_532_points/original_532_points*100:.0f}% retained)")
            if downsample_820 and original_820_points > 0:
                print(f"  820nm: {original_820_points} → {new_820_points} points ({new_820_points/original_820_points*100:.0f}% retained)")
    
    # Print summary
    print("\n" + "="*60)
    print("DOWNSAMPLING SUMMARY:")
    if downsample_532 and total_532_original > 0:
        print(f"532nm total points: {total_532_original} → {total_532_new} ({total_532_new/total_532_original*100:.1f}% retained)")
    if downsample_820 and total_820_original > 0:
        print(f"820nm total points: {total_820_original} → {total_820_new} ({total_820_new/total_820_original*100:.1f}% retained)")
    print("="*60 + "\n")
    
    return downsampled_data


def get_smart_downsample_indices(powers):
    """
    Get indices to keep when downsampling power data
    Keeps: first, last, turning points, and every other point in between
    
    Parameters:
    -----------
    powers : list
        List of power values
    
    Returns:
    --------
    list : Indices to keep
    """
    import numpy as np
    
    if len(powers) <= 2:
        return list(range(len(powers)))
    
    indices_to_keep = set()
    
    # Always keep first and last
    indices_to_keep.add(0)
    indices_to_keep.add(len(powers) - 1)
    
    # Find direction changes (turning points)
    for i in range(1, len(powers) - 1):
        # Check if this is a local maximum or minimum
        if (powers[i] > powers[i-1] and powers[i] > powers[i+1]) or \
           (powers[i] < powers[i-1] and powers[i] < powers[i+1]):
            indices_to_keep.add(i)
    
    # Find segments between fixed points
    fixed_points = sorted(list(indices_to_keep))
    
    # For each segment, keep every other point
    for j in range(len(fixed_points) - 1):
        start_idx = fixed_points[j]
        end_idx = fixed_points[j + 1]
        
        # Get indices in this segment (excluding endpoints)
        segment_indices = list(range(start_idx + 1, end_idx))
        
        # Keep every other point in the segment
        for k, idx in enumerate(segment_indices):
            if k % 2 == 0:  # Keep even-indexed points
                indices_to_keep.add(idx)
    
    # Return sorted list of indices
    return sorted(list(indices_to_keep))

filtered_particles = filter_particles_with_peaks(
    particles_data,
    peak_results,
    pl_820_threshold=400,
    require_df_peaks_before=True,
    require_df_peaks_after=True,
    add_peaks_to_data=True
)

#filtered_particles = downsample_filtered_particles(
#    filtered_particles,
#    downsample_532=False,  # Keep all 532nm data
#    downsample_820=True    # Downsample 820nm data
#)


plot_particles_with_peak(filtered_particles, (0, 10))

def plot_particles_average(particles, particle_selection=None, figsize=(12, 6), n_legend_items=5):
    """
    Plot average PL data across all selected particles for both 532nm and 820nm excitation
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing particle data
    particle_selection : None, tuple, list, str, optional
        Selection criteria for particles to include in average
    figsize : tuple
        Figure size (width, height)
    n_legend_items : int
        Number of power levels to show in legend (default: 5)
    
    Returns:
    --------
    None (displays plots)
    """
    
    def get_selected_particles(particles, selection):
        """Get selected particles based on selection criteria"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    def get_legend_indices(n_total, n_legend):
        """Get indices for legend items evenly distributed across the range"""
        if n_total <= n_legend:
            return list(range(n_total))
        
        # Always include first and last
        indices = [0, n_total - 1]
        
        # Add evenly spaced indices in between
        if n_legend > 2:
            step = (n_total - 1) / (n_legend - 1)
            for i in range(1, n_legend - 1):
                indices.insert(i, int(i * step))
        
        return sorted(list(set(indices)))
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction (from original function)"""
        import matplotlib.cm as cm
        
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    # Set plotting parameters
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 16,
        'legend.fontsize': 12,
        'axes.labelsize': 16,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
    })
    
    # Get selected particles
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected for plotting!")
        return
    
    print(f"Calculating average across {len(selected_particles)} particles...")
    
    # Collect data from all particles
    all_532_data = []
    all_820_data = []
    particles_with_532 = []
    particles_with_820 = []
    
    # Reference wavelengths and powers (from first valid particle)
    x_532_ref = None
    x_820_ref = None
    powers_532_ref = None
    powers_820_ref = None
    
    for particle_name, data in selected_particles:
        # Check and collect 532nm data
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            if x_532_ref is None:
                x_532_ref = data['pl_532_wavelengths']
                powers_532_ref = data['pl_532_powers']
            all_532_data.append(data['pl_532'])
            particles_with_532.append(particle_name)
        
        # Check and collect 820nm data
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            if x_820_ref is None:
                x_820_ref = data['pl_820_wavelengths']
                powers_820_ref = data['pl_820_powers']
            all_820_data.append(data['pl_820'])
            particles_with_820.append(particle_name)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    
    # Plot 532nm average
    if all_532_data:
        print(f"Averaging 532nm data from {len(particles_with_532)} particles")
        
        # Calculate average for each power level
        avg_532_by_power = []
        for power_idx in range(len(powers_532_ref)):
            # Collect all PL data at this power level
            pl_at_power = []
            for particle_data in all_532_data:
                if power_idx < len(particle_data):
                    pl_at_power.append(particle_data[power_idx])
            
            # Calculate average
            if pl_at_power:
                avg_pl = np.mean(pl_at_power, axis=0)
                avg_532_by_power.append(avg_pl)
        
        # Get colors
        colors_532 = get_direction_colors(powers_532_ref, use_820=False)
        legend_indices = get_legend_indices(len(powers_532_ref), n_legend_items)
        
        # Plot averaged data
        for i, (avg_pl, power, color) in enumerate(zip(avg_532_by_power, powers_532_ref, colors_532)):
            if i in legend_indices:
                label = f'{power:.1f} µW'
            else:
                label = None
            ax1.plot(x_532_ref, avg_pl, color=color, linewidth=2.5, label=label)
        
        ax1.set_ylabel('Average PL intensity\n(cts mW$^{-1}$ s$^{-1}$)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False, loc='best', title='Power')
        ax1.set_xlim(600, 700)
        ax1.tick_params(direction='in', which='both', top=True, right=True)
        ax1.set_title(f'532nm Excitation\n(Average of {len(particles_with_532)} particles)', fontsize=14)
        ax1.grid(True, alpha=0.3, linestyle='--')
    else:
        ax1.text(0.5, 0.5, 'No 532nm data available', 
                transform=ax1.transAxes, ha='center', va='center')
        ax1.set_title('532nm Excitation', fontsize=14)
    
    # Plot 820nm average
    if all_820_data:
        print(f"Averaging 820nm data from {len(particles_with_820)} particles")
        
        # Calculate average for each power level
        avg_820_by_power = []
        for power_idx in range(len(powers_820_ref)):
            # Collect all PL data at this power level
            pl_at_power = []
            for particle_data in all_820_data:
                if power_idx < len(particle_data):
                    pl_at_power.append(particle_data[power_idx])
            
            # Calculate average
            if pl_at_power:
                avg_pl = np.mean(pl_at_power, axis=0)
                avg_820_by_power.append(avg_pl)
        
        # Get colors
        colors_820 = get_direction_colors(powers_820_ref, use_820=True)
        legend_indices = get_legend_indices(len(powers_820_ref), n_legend_items)
        
        # Plot averaged data
        for i, (avg_pl, power, color) in enumerate(zip(avg_820_by_power, powers_820_ref, colors_820)):
            if i in legend_indices:
                label = f'{power:.1f} µW'
            else:
                label = None
            ax2.plot(x_820_ref, avg_pl, color=color, linewidth=2.5, label=label)
        
        ax2.set_xlabel('Wavelength (nm)')
        ax2.legend(frameon=False, loc='best', title='Power')
        ax2.set_xlim(600, 700)
        ax2.tick_params(direction='in', which='both', top=True, right=True)
        ax2.set_title(f'820nm Excitation\n(Average of {len(particles_with_820)} particles)', fontsize=14)
        ax2.grid(True, alpha=0.3, linestyle='--')
    else:
        ax2.text(0.5, 0.5, 'No 820nm data available', 
                transform=ax2.transAxes, ha='center', va='center')
        ax2.set_title('820nm Excitation', fontsize=14)
    
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print(f"\nSummary:")
    print(f"532nm: {len(particles_with_532)} particles averaged")
    if particles_with_532:
        print(f"  Particles: {', '.join(particles_with_532[:5])}", end="")
        if len(particles_with_532) > 5:
            print(f" ... and {len(particles_with_532)-5} more")
        else:
            print()
    
    print(f"820nm: {len(particles_with_820)} particles averaged")
    if particles_with_820:
        print(f"  Particles: {', '.join(particles_with_820[:5])}", end="")
        if len(particles_with_820) > 5:
            print(f" ... and {len(particles_with_820)-5} more")
        else:
            print()


#plot_particles_average(filtered_particles, n_legend_items=5)

#%%Fig 3 power dependence quadratic thing

'''

Fig 3 power dependence quadratic thing

'''
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
def analyze_combined_power_dependence_dual_axis(particles, integration_range_820=(600, 680),
                                                noise_threshold_820=0.25, show_individual=True,
                                                power_rtol_820=0.02, power_rtol_532=0.05,
                                                weighted_fit=True, ylim_532=None,
                                                unit='cts/mW/s', save_path=None,
                                                figsize=(5, 6),
                                                ylim_820=(10e5, 10e7),
                                                log_scale=True,
                                                wavelengths=(532, 820)):
    """
    Dual-axis power dependence: 532nm (left, green) and 820nm (right, orange).

    Parameters
    ----------
    wavelengths : tuple/list of {532, 820}
        Which wavelengths to plot. (532, 820) for both, (820,) for 820 only,
        (532,) for 532 only.
    log_scale : bool
        If True, both axes are log-log. If False, linear-linear.
    unit : {'cts/mW/s', 'cts/s'}
        Y-axis intensity unit.
    """
    if unit not in ('cts/mW/s', 'cts/s'):
        raise ValueError("unit must be 'cts/mW/s' or 'cts/s'")
    wavelengths = tuple(wavelengths)
    for wl in wavelengths:
        if wl not in (532, 820):
            raise ValueError(f"Invalid wavelength {wl}; must be 532 or 820")
    if not wavelengths:
        raise ValueError("wavelengths must contain at least one of 532, 820")

    def calculate_area(pl_spectrum, wls, range_limits=None):
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wls >= min_wl) & (wls <= max_wl)
            wls = wls[mask]
            pl_spectrum = pl_spectrum[mask]
        if wls[0] > wls[-1]:
            wls = wls[::-1]
            pl_spectrum = pl_spectrum[::-1]
        return abs(np.trapz(pl_spectrum, wls))

    def check_intensity_in_range(spectrum, wls, range_limits):
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wls >= min_wl) & (wls <= max_wl)
            return np.max(spectrum[mask])
        return np.max(spectrum)

    def cluster_close_powers(powers, intensities, rtol=0.02):
        p_arr = np.array(powers, dtype=float)
        i_arr = np.array(intensities, dtype=float)
        if len(p_arr) == 0:
            return [], []
        order = np.argsort(p_arr)
        p_sorted, i_sorted = p_arr[order], i_arr[order]
        avg_p, avg_i = [], []
        start = 0
        for k in range(1, len(p_sorted) + 1):
            if k == len(p_sorted) or (p_sorted[k] - p_sorted[start]) / p_sorted[start] > rtol:
                avg_p.append(p_sorted[start:k].mean())
                avg_i.append(i_sorted[start:k].mean())
                start = k
        return avg_p, avg_i

    def trim_and_cluster(powers, intensities, rtol=0.02):
        return cluster_close_powers(powers[1:-1], intensities[1:-1], rtol=rtol)

    def fit_power_law(powers, intensities, errors=None):
        powers = np.asarray(powers, dtype=float)
        intensities = np.asarray(intensities, dtype=float)
        log_p = np.log10(powers)
        log_i = np.log10(intensities)
        if errors is not None and np.all(np.asarray(errors) > 0):
            log_err = np.asarray(errors) / (intensities * np.log(10))
            coeffs, cov = np.polyfit(log_p, log_i, 1, w=1.0 / log_err, cov=True)
        else:
            coeffs, cov = np.polyfit(log_p, log_i, 1, cov=True)
        n, log_A = coeffs
        n_err = np.sqrt(cov[0, 0])
        return n, n_err, log_A

    plt.rcParams.update({
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.size': 6, 'ytick.major.size': 6,
        'font.family': 'Arial', 'font.size': 16,
    })

    fig, ax1 = plt.subplots(figsize=figsize)
    # ★ Only create twin axis if both wavelengths are plotted
    ax2 = ax1.twinx() if (532 in wavelengths and 820 in wavelengths) else None
    ax1_color = '#1fb45c'   # 532nm
    ax2_color = '#db732b'   # 820nm

    data_532, data_820 = None, None

    for wavelength in wavelengths:
        all_intensities = []
        powers_current = None
        valid_particles, total_particles = 0, 0

        integration_range = None if wavelength == 532 else integration_range_820
        noise_threshold = 0 if wavelength == 532 else noise_threshold_820
        rtol_current = power_rtol_532 if wavelength == 532 else power_rtol_820
        fit_color = ax1_color if wavelength == 532 else ax2_color

        # ★ Pick the axis to draw on
        if ax2 is None:
            current_ax = ax1   # only one wavelength → everything on ax1
        else:
            current_ax = ax1 if wavelength == 532 else ax2

        print(f"\n处理 {wavelength}nm 数据...")

        for particle_name, data in particles.items():
            total_particles += 1
            pl_data = data[f'pl_{wavelength}']
            wls = data[f'pl_{wavelength}_wavelengths']
            current_powers = data[f'pl_{wavelength}_powers']

            if pl_data and wls is not None:
                max_power_index = np.argmax(current_powers)
                max_pl_intensity = check_intensity_in_range(
                    pl_data[max_power_index], wls, integration_range)
                if wavelength == 820 and max_pl_intensity <= noise_threshold:
                    print(f"Skipping {particle_name} for {wavelength}nm: "
                          f"Max PL intensity in range ({max_pl_intensity:.3f}) below threshold")
                    continue

                integrated_intensities = [calculate_area(spectrum, wls, integration_range)
                                          for spectrum in pl_data]

                if wavelength == 820:
                    particle_powers, integrated_intensities = trim_and_cluster(
                        current_powers, integrated_intensities, rtol=rtol_current)
                else:
                    particle_powers, integrated_intensities = cluster_close_powers(
                        current_powers, integrated_intensities, rtol=rtol_current)

                if powers_current is None:
                    powers_current = particle_powers
                    print(f"{wavelength}nm 功率序列: "
                          f"{[f'{p:.2f}' for p in powers_current]}")

                valid_particles += 1

                if show_individual:
                    current_ax.plot(particle_powers, integrated_intensities, 'o-',
                                    alpha=0.15, color='gray', linewidth=1, markersize=3)

                all_intensities.append(integrated_intensities)

        if all_intensities:
            all_intensities = np.array(all_intensities)
            mean_intensities = np.mean(all_intensities, axis=0)
            std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))

            if unit == 'cts/s':
                p_arr = np.asarray(powers_current, dtype=float)
                mean_intensities = mean_intensities * p_arr
                std_error = std_error * p_arr

            integration_range_text = (f" ({integration_range[0]}-{integration_range[1]}nm)"
                                      if integration_range else "")

            for power, mean_int, std_err in zip(powers_current, mean_intensities, std_error):
                current_ax.errorbar(power, mean_int, yerr=std_err, fmt='none',
                                    color='black', linewidth=1.5, capsize=3, alpha=0.7)
                current_ax.scatter(power, mean_int, color=fit_color, s=120,
                                   edgecolors='black', linewidths=1.5, zorder=5)

            n, n_err, log_A = fit_power_law(
                powers_current, mean_intensities,
                errors=std_error if weighted_fit else None)
            A = 10 ** log_A

            if log_scale:
                p_line = np.logspace(np.log10(min(powers_current) * 0.9),
                                     np.log10(max(powers_current) * 1.1), 100)
            else:
                p_line = np.linspace(0, max(powers_current) * 1.1, 300)
                p_line[0] = max(p_line[1] * 1e-3, 1e-12)
            i_line = A * p_line ** n
            current_ax.plot(p_line, i_line, '--', color=fit_color,
                            linewidth=1.8, alpha=0.9, zorder=3)

            print(f"\n  Fitted line (log-log space):")
            print(f"    log10(I) = {n:.4f} * log10(P) + {log_A:.4f}")
            print(f"  Equivalent power-law form:")
            print(f"    I = {A:.4e} * P^{n:.4f}")
            print(f"    (a = {n:.4f} ± {n_err:.4f},  c = {log_A:.4f})")

            # Annotation: 532 right, 820 left (avoids right axis when both shown)
            if wavelength == 532:
                x_anno = max(powers_current)
                y_anno = A * x_anno ** n
                current_ax.annotate(f'n = {n:.2f} ± {n_err:.2f}',
                                    xy=(x_anno, y_anno),
                                    xytext=(8, -4), textcoords='offset points',
                                    color=fit_color, fontsize=14,
                                    fontweight='bold', ha='left', va='top')
            else:
                x_anno = min(powers_current)
                y_anno = A * x_anno ** n
                current_ax.annotate(f'n = {n:.2f} ± {n_err:.2f}',
                                    xy=(x_anno, y_anno),
                                    xytext=(-8, 6), textcoords='offset points',
                                    color=fit_color, fontsize=14,
                                    fontweight='bold', ha='right', va='bottom')

            store = {
                'powers': powers_current,
                'mean_intensities': mean_intensities,
                'std_error': std_error,
                'valid_particles': valid_particles,
                'total_particles': total_particles,
                'integration_range_text': integration_range_text,
                'fit': {'n': n, 'n_err': n_err, 'log10_A': log_A},
                'unit': unit,
            }
            if wavelength == 532:
                data_532 = store
            else:
                data_820 = store

            print(f"\n{wavelength}nm Power Dependence Statistics{integration_range_text} [{unit}]:")
            print(f"Analyzed {valid_particles} out of {total_particles} particles")
            print(f"Power-law fit: I ∝ P^n,  n = {n:.3f} ± {n_err:.3f}  "
                  f"({'weighted' if weighted_fit else 'unweighted'})")
            print("Power (µW) | Mean Intensity | Std Error")
            print("-" * 45)
            for p, m, s in zip(powers_current, mean_intensities, std_error):
                print(f"{p:9.2f} | {m:.2e} | {s:.2e}")

    # ★ Axis formatting depends on which wavelengths are shown
    unit_label = 'cts s$^{-1}$' if unit == 'cts/s' else 'cts mW$^{-1}$ s$^{-1}$'

    ax1.set_xlabel('Laser Power (µW)')
    if log_scale:
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        if ax2 is not None:
            ax2.set_yscale('log')
    else:
        ax1.set_xscale('linear')
        ax1.set_yscale('linear')
        if ax2 is not None:
            ax2.set_yscale('linear')
    ax1.tick_params(direction='in')

    # Single-wavelength mode: label & color ax1 according to that wavelength
    if ax2 is None:
        only_wl = wavelengths[0]
        only_color = ax1_color if only_wl == 532 else ax2_color
        ax1.set_ylabel(f'{only_wl}nm Integrated PL Intensity\n({unit_label})',
                       color=only_color)
        ax1.tick_params(axis='y', labelcolor=only_color, colors=only_color)
        ax1.spines['left'].set_color(only_color)
        ax1.spines['left'].set_linewidth(2)
        # Apply whichever ylim was given
        applicable_ylim = ylim_532 if only_wl == 532 else ylim_820
        if applicable_ylim is not None:
            ax1.set_ylim(applicable_ylim)
    else:
        ax1.set_ylabel(f'532nm Integrated PL Intensity\n({unit_label})', color=ax1_color)
        ax1.tick_params(axis='y', labelcolor=ax1_color, colors=ax1_color)
        ax1.spines['left'].set_color(ax1_color)
        ax1.spines['left'].set_linewidth(2)
        if ylim_532 is not None:
            ax1.set_ylim(ylim_532)

        ax2.set_ylabel(f'820nm Integrated PL Intensity\n({unit_label})', 
               color=ax2_color, rotation=270,  labelpad=40)
        ax2.tick_params(axis='y', labelcolor=ax2_color, colors=ax2_color,
                        direction='in', which='both')
        ax2.spines['right'].set_color(ax2_color)
        ax2.spines['right'].set_linewidth(2)
        if ylim_820 is not None:
            ax2.set_ylim(ylim_820)

    all_powers = []
    if data_532: all_powers.extend(data_532['powers'])
    if data_820: all_powers.extend(data_820['powers'])
    if all_powers:
        if log_scale:
            ax1.set_xlim(min(all_powers) * 0.5, max(all_powers) * 1.5)
        else:
            ax1.set_xlim(0, max(all_powers) * 1.05)

    if save_path is not None:
        from pathlib import Path
        base = Path(save_path).with_suffix('')
        base.parent.mkdir(parents=True, exist_ok=True)
        pdf_path = base.with_suffix('.pdf')
        png_path = base.with_suffix('.png')
        fig.savefig(pdf_path, bbox_inches='tight')
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        print(f"\nSaved: {pdf_path}")
        print(f"Saved: {png_path}")

    return fig


# 用法


# 只画 820

analyze_combined_power_dependence_dual_axis(filtered_particles,
                                            integration_range_820=(600, 680),
                                            noise_threshold_820=1.3,
                                            show_individual=False,
                                            power_rtol_820=0.2,
                                            power_rtol_532=0.2,   # 调这里 merge 532 的近邻 power
                                            weighted_fit=True,
                                            ylim_532=(1e7,1e9),
                                            ylim_820=(1e5,1e7),
                                            unit='cts/s',
                                            #unit='cts/s',
                                            figsize=(5,5),
                                            log_scale=True,
                                            wavelengths=[820,532],
                                            save_path=r'C:\NP_python\figures\power_dep_dual_axis')




#%%DF hand fit Qt
'''
DF hand fit Qt
'''
'''
%matplotlib qt
exec(open(r'C:\np_python\lab1\df_peak_picker.py', encoding='utf-8').read())

picker = DFPeakPicker(
    filtered_particles,                          # 你的原始数据
    save_path='df_peaks_handfit.json',       # 保存文件 (.json 或 .csv)
    wavelength_range=(550, 850),
    particle_selection=(0, 150)              # 或 None / list of names
)

'''
exec(open(r'C:\np_python\lab1\df_peak_picker.py', encoding='utf-8').read())

from df_peak_picker import load_handfit_peaks, inject_handfit_into_filtered_particles

# 方法A: 直接替换 peak_results 变量
peak_results = load_handfit_peaks('df_peaks_handfit.json')

# 方法B: 注入到 filtered_particles['df_peaks']，让后续的 dominance_analysis 等可以直接用
filtered_particles = inject_handfit_into_filtered_particles(filtered_particles, 'df_peaks_handfit.json')




#%%ploting df putting them into different folder depending on no. of peaks

def plot_and_sort_by_peaks(particles_data, peak_results,
                           save_path='./sorted_by_peaks',
                           spectrum_type='before',   # 'before', 'after', or 'both'
                           peak_count_source='main', # 'main', 'all', or 'shoulders'
                           figsize=(10, 5),
                           dpi=150):
    """
    Plot DF spectra for each particle and save to folders sorted by peak count.

    Parameters:
    -----------
    particles_data : dict
        Particle data from load_and_process_data()
    peak_results : dict
        Peak detection results from plot_data_improved_peaks()
    save_path : str
        Root directory for sorted output
    spectrum_type : str
        Which spectrum to base folder sorting on: 'before', 'after', or 'both'
        'both' uses before+after combined peak count
    peak_count_source : str
        Which peaks to count for sorting: 'main', 'all', or 'shoulders'
    figsize : tuple
        Figure size
    dpi : int
        DPI for saved PNGs
    """
    import os

    plt.rcParams.update({
        'font.family':              'Arial',
        'font.size':                16,
        'axes.labelsize':           16,
        'axes.titlesize':           18,
        'xtick.labelsize':          14,
        'ytick.labelsize':          14,
        'legend.fontsize':          13,
        'xtick.direction':          'in',
        'ytick.direction':          'in',
        'xtick.major.size':         6,
        'ytick.major.size':         6,
        'xtick.minor.visible':      True,
        'ytick.minor.visible':      True,
        'xtick.minor.size':         3,
        'ytick.minor.size':         3,
    })

    # ── helper: count peaks for a particle ──────────────────────────────
    def count_peaks(particle_name):
        if particle_name not in peak_results:
            return -1  # unknown → separate folder

        p = peak_results[particle_name]
        key = {'main': 'n_main', 'all': 'n_peaks', 'shoulders': 'n_shoulders'}[peak_count_source]

        if spectrum_type == 'before':
            return p.get('before', {}).get(key, 0)
        elif spectrum_type == 'after':
            return p.get('after', {}).get(key, 0)
        else:  # 'both'
            n_before = p.get('before', {}).get(key, 0)
            n_after  = p.get('after',  {}).get(key, 0)
            return n_before + n_after

    # ── helper: folder name ──────────────────────────────────────────────
    def folder_name(n):
        if n < 0:
            return 'no_peak_data'
        label = 'peak' if peak_count_source == 'main' else peak_count_source.rstrip('s') + '_peak'
        return f'{n}_{label}s' if n != 1 else f'{n}_{label}'

    # ── pre-create all needed folders ───────────────────────────────────
    os.makedirs(save_path, exist_ok=True)
    counts = {name: count_peaks(name) for name in particles_data}
    unique_counts = sorted(set(counts.values()))
    folder_map = {}
    for n in unique_counts:
        fd = os.path.join(save_path, folder_name(n))
        os.makedirs(fd, exist_ok=True)
        folder_map[n] = fd

    print(f"\nSorting {len(particles_data)} particles into {len(unique_counts)} folder(s):")
    for n in unique_counts:
        n_particles = sum(1 for v in counts.values() if v == n)
        print(f"  {folder_name(n)}: {n_particles} particle(s)")
    print()

    # ── main loop ────────────────────────────────────────────────────────
    for idx, (particle_name, data) in enumerate(particles_data.items()):
        print(f"[{idx+1}/{len(particles_data)}] {particle_name}...", end=' ')

        fig, ax = plt.subplots(figsize=figsize)

        x_df = data['df_wavelengths']

        # ── DF lines ─────────────────────────────────────────────────────
        ax.plot(x_df, data['df_before'],
                color='#1f77b4', linewidth=2.5, label='Before laser', alpha=0.9)
        ax.plot(x_df, data['df_after'],
                color='#d62728', linewidth=2.5, label='After laser',  alpha=0.9)

        # ── peak annotations ─────────────────────────────────────────────
        if particle_name in peak_results:
            p = peak_results[particle_name]

            for stype, spectrum_arr, marker_color, y_offset_main, y_offset_shoulder in [
                ('before', data['df_before'], '#003f7f', +18, +30),
                ('after',  data['df_after'],  '#7f0000', -25, -38),
            ]:
                pdata = p.get(stype, {})

                # main peaks  ★
                for wl in pdata.get('main_wavelengths', []):
                    idx_wl = np.argmin(np.abs(x_df - wl))
                    intensity = spectrum_arr[idx_wl]
                    ax.plot(wl, intensity, '*',
                            color=marker_color, markersize=14,
                            markeredgecolor='white', markeredgewidth=0.8, zorder=5)
                    ax.annotate(f'{wl:.0f} nm',
                                xy=(wl, intensity),
                                xytext=(0, y_offset_main),
                                textcoords='offset points',
                                ha='center', fontsize=11, color=marker_color,
                                bbox=dict(boxstyle='round,pad=0.25',
                                          facecolor='white', alpha=0.75,
                                          edgecolor=marker_color, linewidth=0.8))

                # shoulder peaks  ◆
                for wl in pdata.get('shoulder_wavelengths', []):
                    idx_wl = np.argmin(np.abs(x_df - wl))
                    intensity = spectrum_arr[idx_wl]
                    ax.plot(wl, intensity, 'D',
                            color=marker_color, markersize=9,
                            markeredgecolor='white', markeredgewidth=0.8, zorder=5)
                    ax.annotate(f'{wl:.0f} nm (s)',
                                xy=(wl, intensity),
                                xytext=(0, y_offset_shoulder),
                                textcoords='offset points',
                                ha='center', fontsize=10, color=marker_color,
                                bbox=dict(boxstyle='round,pad=0.25',
                                          facecolor='white', alpha=0.75,
                                          edgecolor=marker_color, linewidth=0.8))

        # ── peak count summary in title ───────────────────────────────────
        n = counts[particle_name]
        if particle_name in peak_results:
            p = peak_results[particle_name]
            nb = p.get('before', {}).get('n_main', 0)
            na = p.get('after',  {}).get('n_main', 0)
            title_suffix = f'  |  main peaks: {nb} before / {na} after'
        else:
            title_suffix = '  |  no peak data'

        ax.set_title(f'{particle_name}{title_suffix}', pad=12)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Scattering intensity (%)')
        ax.set_xlim(x_df.min(), x_df.max())
        ax.tick_params(which='both', top=True, right=True)

        # dummy legend entries for peak markers
        ax.plot([], [], '*', color='gray', markersize=12, label='Main peak')
        ax.plot([], [], 'D', color='gray', markersize=8,  label='Shoulder peak')
        ax.legend(frameon=False, loc='upper right', ncol=2)

        plt.tight_layout()

        # ── save ──────────────────────────────────────────────────────────
        dest = folder_map[n]
        fig.savefig(os.path.join(dest, f'{particle_name}_DF.png'),
                    dpi=dpi, bbox_inches='tight')
        fig.savefig(os.path.join(dest, f'{particle_name}_DF.pdf'),
                    bbox_inches='tight')
        plt.close(fig)
        print(f"→ {folder_name(n)}/")

    print(f"\nDone. All figures saved to: {save_path}/")
    
def plot_and_sort_by_peaks_simple(particles_data, peak_results,
                                  save_path='./sorted_by_peaks_simple',
                                  spectrum_type='before',
                                  peak_count_source='main',
                                  plot_spectra='both',    # 'before', 'after', 'both'
                                  figsize=(10, 5),
                                  dpi=150):
    """
    Plot DF spectra (no peak markers) sorted into folders by peak count.

    Parameters:
    -----------
    particles_data : dict
        Particle data from load_and_process_data()
    peak_results : dict
        Peak detection results from plot_data_improved_peaks()
        
        
        
        
    
    save_path : str
        Root directory for sorted output
    spectrum_type : str
        Which spectrum's peak count to use for folder sorting:
        'before', 'after', or 'both' (before + after combined)
    peak_count_source : str
        Which peaks to count: 'main', 'all', or 'shoulders'
    plot_spectra : str
        Which spectra to draw in the figure: 'before', 'after', or 'both'
    figsize : tuple
        Figure size
    dpi : int
        DPI for saved PNGs
    """
    import os

    plt.rcParams.update({
        'font.family':           'Arial',
        'font.size':             16,
        'axes.labelsize':        16,
        'axes.titlesize':        18,
        'xtick.labelsize':       14,
        'ytick.labelsize':       14,
        'legend.fontsize':       13,
        'xtick.direction':       'in',
        'ytick.direction':       'in',
        'xtick.major.size':      6,
        'ytick.major.size':      6,
        'xtick.minor.visible':   False,
        'ytick.minor.visible':   False,
        'xtick.minor.size':      3,
        'ytick.minor.size':      3,
    })

    # ── peak counting for folder sorting ────────────────────────────────
    def count_peaks(particle_name):
        if particle_name not in peak_results:
            return -1
        p   = peak_results[particle_name]
        key = {'main': 'n_main', 'all': 'n_peaks', 'shoulders': 'n_shoulders'}[peak_count_source]
        if spectrum_type == 'before':
            return p.get('before', {}).get(key, 0)
        elif spectrum_type == 'after':
            return p.get('after',  {}).get(key, 0)
        else:  # 'both'
            return p.get('before', {}).get(key, 0) + p.get('after', {}).get(key, 0)

    def folder_name(n):
        if n < 0:
            return 'no_peak_data'
        label = 'peak' if peak_count_source == 'main' else peak_count_source.rstrip('s') + '_peak'
        return f'{n}_{label}s' if n != 1 else f'{n}_{label}'

    # ── create folders ───────────────────────────────────────────────────
    os.makedirs(save_path, exist_ok=True)
    counts        = {name: count_peaks(name) for name in particles_data}
    unique_counts = sorted(set(counts.values()))
    folder_map    = {}
    for n in unique_counts:
        fd = os.path.join(save_path, folder_name(n))
        os.makedirs(fd, exist_ok=True)
        folder_map[n] = fd

    print(f"\nSorting {len(particles_data)} particles into {len(unique_counts)} folder(s):")
    for n in unique_counts:
        print(f"  {folder_name(n)}: {sum(1 for v in counts.values() if v == n)} particle(s)")
    print()

    # ── main loop ────────────────────────────────────────────────────────
    for idx, (particle_name, data) in enumerate(particles_data.items()):
        print(f"[{idx+1}/{len(particles_data)}] {particle_name}...", end=' ')

        fig, ax = plt.subplots(figsize=figsize)
        x_df = data['df_wavelengths']

        # ── draw spectra based on plot_spectra ───────────────────────────
        if plot_spectra in ('before', 'both'):
            ax.plot(x_df, data['df_before'],
                    color='#1f77b4', linewidth=2.5, label='Before laser', alpha=0.9)

        if plot_spectra in ('after', 'both'):
            ax.plot(x_df, data['df_after'],
                    color='#d62728', linewidth=2.5, label='After laser', alpha=0.9)

        # ── title: show peak counts for reference ────────────────────────
        if particle_name in peak_results:
            p  = peak_results[particle_name]
            nb = p.get('before', {}).get('n_main', 0)
            na = p.get('after',  {}).get('n_main', 0)
            title_suffix = f'  |  main peaks: {nb} before / {na} after'
        else:
            title_suffix = '  |  no peak data'

        ax.set_title(f'{particle_name}{title_suffix}', pad=12)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Scattering intensity (%)')
        ax.set_xlim(x_df.min(), x_df.max())
        ax.tick_params(which='both', top=True, right=True)
        ax.legend(frameon=False, loc='upper right')

        plt.tight_layout()

        # ── save PNG + PDF ────────────────────────────────────────────────
        dest = folder_map[counts[particle_name]]
        fig.savefig(os.path.join(dest, f'{particle_name}_DF.png'),
                    dpi=dpi, bbox_inches='tight')
        fig.savefig(os.path.join(dest, f'{particle_name}_DF.pdf'),
                    bbox_inches='tight')
        plt.close(fig)
        print(f"→ {folder_name(counts[particle_name])}/")

    print(f"\nDone. All figures saved to: {save_path}/")
# 按 before 的 main peak 数量分类（最常用）

plot_and_sort_by_peaks(
    filtered_particles,
    peak_results,
    save_path='./df_sorted',
    spectrum_type='before',      # 'before' / 'after' / 'both'
    peak_count_source='main',    # 'main' / 'all' / 'shoulders'
    figsize=(11, 5),
    dpi=300
)

plot_and_sort_by_peaks_simple(
    filtered_particles,
    peak_results,
    save_path='./df_sorted_simple',
    spectrum_type='before',      # 分文件夹的依据
    plot_spectra='before',       # 只画 before 这条线
    peak_count_source='main',
    figsize=(10, 5),
    dpi=300)

#%%ploting 820 532 PL of a single nanoparticle in same plot
'''
plotting 820 and 532 in same plot

'''
import matplotlib.ticker as ticker
from matplotlib.ticker import MaxNLocator

def plot_532_820_individual(particles, particle_selection=None,
                           indices_532=None, indices_820=None,
                           figsize=(10, 8), normalize_820=True,
                           show_power_direction=False,
                           save_path=None, dpi=300):

    def get_selected_particles(particles, selection):
        particle_list = list(particles.items())
        if selection is None:
            return particle_list
        elif isinstance(selection, int):
            return [particle_list[selection]] if 0 <= selection < len(particle_list) else []
        elif isinstance(selection, tuple):
            return particle_list[selection[0]:selection[1]]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int) and 0 <= item < len(particle_list):
                    selected.append(particle_list[item])
                elif isinstance(item, str) and item in particles:
                    selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            return [(selection, particles[selection])] if selection in particles else []
        return []

    def process_indices(requested_indices, max_length):
        if requested_indices is None:
            return list(range(max_length))
        if isinstance(requested_indices, int):
            requested_indices = [requested_indices]
        return [idx for idx in requested_indices if 0 <= idx < max_length]

    COLOR_532 = '#1f77b4'
    COLOR_820 = '#9467bd'

    plt.rcParams.update({
        'font.family':           'Arial',
        'font.size':             16,
        'axes.labelsize':        16,
        'axes.titlesize':        18,
        'xtick.labelsize':       14,
        'ytick.labelsize':       14,
        'legend.fontsize':       13,
        'legend.title_fontsize': 11,
        'xtick.direction':       'in',
        'ytick.direction':       'in',
        'xtick.major.size':      6,
        'ytick.major.size':      6,
        'xtick.minor.visible':   False,
        'ytick.minor.visible':   False,
        'xtick.minor.size':      3,
        'ytick.minor.size':      3,
    })

    selected_particles = get_selected_particles(particles, particle_selection)
    if not selected_particles:
        print("No particles selected!")
        return [], []

    n_particles = len(selected_particles)
    print(f"\nCreating {n_particles} individual plot(s)...")

    if save_path:
        import os
        png_dir = os.path.join(save_path, 'png')
        pdf_dir = os.path.join(save_path, 'pdf')
        os.makedirs(png_dir, exist_ok=True)
        os.makedirs(pdf_dir, exist_ok=True)

    figures, axes_list = [], []

    for particle_idx, (particle_name, data) in enumerate(selected_particles):
        print(f"\nPlotting {particle_name} ({particle_idx + 1}/{n_particles})...")

        fig, ax1 = plt.subplots(figsize=figsize)
        ax2 = ax1.twinx()
        figures.append(fig)
        axes_list.append((ax1, ax2))

        # ── 532 nm (left axis) ───────────────────────────────────────────
        plotted_532 = False
        if data['pl_532'] is not None and len(data['pl_532']) > 0:
            x_pl_532       = data['pl_532_wavelengths']
            all_powers_532 = data['pl_532_powers']
            valid_idx_532  = process_indices(indices_532, len(all_powers_532))
            selected_powers_532 = [all_powers_532[i] for i in valid_idx_532]

            if show_power_direction:
                colors_532, symbols_532 = get_power_based_colors(
                    selected_powers_532, all_powers_532, use_820=False)
            else:
                cmap = plt.cm.Blues
                colors_532  = [cmap(0.35 + 0.55 * i / max(1, len(valid_idx_532) - 1))
                                for i in range(len(valid_idx_532))]
                symbols_532 = ['' for _ in valid_idx_532]

            SCALE_532 = 1e5   # ★ 532nm y轴缩放因子

            for idx, color, sym in zip(valid_idx_532, colors_532, symbols_532):
                power = all_powers_532[idx]
                ax1.plot(x_pl_532, data['pl_532'][idx] / SCALE_532,   # ★ 除以 1e5
                         color=color,
                         linewidth=3,
                         linestyle='-',
                         label=f'532 nm – {power:.1f} µW{sym}',
                         alpha=0.85)
            plotted_532 = True

        # ── 820 nm (right axis) ──────────────────────────────────────────
        plotted_820 = False
        if data['pl_820'] is not None and len(data['pl_820']) > 0:
            x_pl_820       = data['pl_820_wavelengths']
            all_powers_820 = data['pl_820_powers']
            valid_idx_820  = process_indices(indices_820, len(all_powers_820))
            selected_powers_820 = [all_powers_820[i] for i in valid_idx_820]

            if show_power_direction:
                colors_820, symbols_820 = get_power_based_colors(
                    selected_powers_820, all_powers_820, use_820=True)
            else:
                cmap = plt.cm.Purples
                colors_820  = [cmap(0.35 + 0.55 * i / max(1, len(valid_idx_820) - 1))
                                for i in range(len(valid_idx_820))]
                symbols_820 = ['' for _ in valid_idx_820]

            for idx, color, sym in zip(valid_idx_820, colors_820, symbols_820):
                power   = all_powers_820[idx]
                pl_data = data['pl_820'][idx] ** 0.5 if normalize_820 else data['pl_820'][idx]
                ax2.plot(x_pl_820, pl_data,
                         color=color,
                         linewidth=3,
                         linestyle='-',
                         label=f'820 nm – {power:.1f} µW{sym}',
                         alpha=0.85)
            plotted_820 = True

        # ── Labels & spines ───────────────────────────────────────────────
        ax1.set_xlabel('Wavelength (nm)')

        if plotted_532:
            ax1.set_ylabel('532 nm PL intensity\n'
                           r'($\times10^{5}$ cts mW$^{-1}$ s$^{-1}$)',   # ★ 单位更新
                           color=COLOR_532)
            ax1.tick_params(axis='y', labelcolor=COLOR_532)
            ax1.spines['left'].set_color(COLOR_532)
            ax1.spines['left'].set_linewidth(2)
        else:
            ax1.set_ylabel('No 532 nm data', color='gray')

        if plotted_820:
            ylabel_820 = ('820 nm PL intensity\n'
                          r'(cts mW$^{-1}$ s$^{-1}$)'
                          if normalize_820 else
                          '820 nm PL intensity\n'
                          r'(cts mW$^{-1}$ s$^{-1}$)')
            ax2.set_ylabel(ylabel_820, color=COLOR_820)
            ax2.tick_params(axis='y', labelcolor=COLOR_820)
            ax2.spines['right'].set_color(COLOR_820)
            ax2.spines['right'].set_linewidth(2)
        else:
            ax2.set_ylabel('No 820 nm data', color='gray')

        # ── x-axis: 少量整数刻度 ★ ────────────────────────────────────────
        ax1.set_xlim(600, 690)
        ax1.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        # ── y-axis: 532nm 侧也控制刻度数量 ★ ─────────────────────────────
        ax1.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))

        ax1.set_title(f'PL Spectra – {particle_name}', pad=15)

        # ── Legends ───────────────────────────────────────────────────────
        if plotted_532:
            lines1, labels1 = ax1.get_legend_handles_labels()
            ax1.legend(lines1, labels1, loc='upper left', frameon=False)

        if plotted_820:
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax2.legend(lines2, labels2, loc='upper right', frameon=False)

        ax1.tick_params(which='both', top=True)
        ax2.tick_params(which='both')

        plt.tight_layout()

        if save_path:
            fig.savefig(os.path.join(png_dir, f'{particle_name}_PL.png'),
                        dpi=dpi, bbox_inches='tight')
            fig.savefig(os.path.join(pdf_dir, f'{particle_name}_PL.pdf'),
                        bbox_inches='tight')
            print(f"  Saved: png/ and pdf/")

        plt.show()
        if particle_idx < n_particles - 1:
            plt.pause(0.1)

    print(f"\nCompleted plotting {n_particles} particle(s)")
    return figures, axes_list


def plot_532_820_dual_axis(particles, particle_name,
                          indices_532=None, indices_820=None,
                          figsize=(10, 8), normalize_820=True,
                          show_power_direction=False):
    figures, axes = plot_532_820_individual(
        particles, particle_selection=particle_name,
        indices_532=indices_532, indices_820=indices_820,
        figsize=figsize, normalize_820=normalize_820,
        show_power_direction=show_power_direction)
    return (figures[0], axes[0]) if figures else (None, (None, None))
fig, axes = plot_532_820_individual(
    particles_data,
    particle_selection=(144, 145),
    indices_532=2,          # 第3个532nm功率
    indices_820=5,          # 第6个820nm功率
    figsize=(8, 5),
    #save_path='./figures_individual_plot_6-6size'   # 自动存到 figures/png/ 和 figures/pdf/
    save_path='./new_paper_grade_figure'
)








#%% PL+DF Plot fig 1
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, LogLocator, LogFormatter

def plot_pl_and_df_combined(particles, peak_results=None,
                            particle_selection=None,
                            indices_532=None, indices_820=None,
                            normalize_820=True,
                            show_power_direction=False,
                            plot_df_spectra='both',
                            log_scale_532=False,   # ★ 新增
                            log_scale_820=False,   # ★ 新增
                            figsize_pl=(10, 5),
                            figsize_df=(10, 4),
                            save_path=None,
                            dpi=300):

    def get_selected_particles(particles, selection):
        particle_list = list(particles.items())
        if selection is None:
            return particle_list
        elif isinstance(selection, int):
            return [particle_list[selection]] if 0 <= selection < len(particle_list) else []
        elif isinstance(selection, tuple):
            return particle_list[selection[0]:selection[1]]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int) and 0 <= item < len(particle_list):
                    selected.append(particle_list[item])
                elif isinstance(item, str) and item in particles:
                    selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            return [(selection, particles[selection])] if selection in particles else []
        return []

    def process_indices(requested_indices, max_length):
        if requested_indices is None:
            return list(range(max_length))
        if isinstance(requested_indices, int):
            requested_indices = [requested_indices]
        return [idx for idx in requested_indices if 0 <= idx < max_length]

    COLOR_532 = '#1fb45c'
    COLOR_820 = '#db732b'
    SCALE_532 = 1e5

    plt.rcParams.update({
        'font.family':           'Arial',
        'font.size':             16,
        'axes.labelsize':        16,
        'axes.titlesize':        18,
        'xtick.labelsize':       14,
        'ytick.labelsize':       14,
        'legend.fontsize':       13,
        'legend.title_fontsize': 11,
        'legend.frameon':        False,
        'xtick.direction':       'in',
        'ytick.direction':       'in',
        'xtick.major.size':      6,
        'ytick.major.size':      6,
        'xtick.minor.visible':   False,
        'ytick.minor.visible':   False,
    })

    selected_particles = get_selected_particles(particles, particle_selection)
    if not selected_particles:
        print("No particles selected!")
        return

    if save_path:
        png_dir = os.path.join(save_path, 'png')
        pdf_dir = os.path.join(save_path, 'pdf')
        os.makedirs(png_dir, exist_ok=True)
        os.makedirs(pdf_dir, exist_ok=True)

    n_particles = len(selected_particles)
    print(f"\nCreating {n_particles} combined plot(s)...")

    total_h  = figsize_pl[1] + figsize_df[1]
    fig_w    = max(figsize_pl[0], figsize_df[0])
    ratio_pl = figsize_pl[1] / total_h
    ratio_df = figsize_df[1] / total_h

    figures = []

    for p_idx, (particle_name, data) in enumerate(selected_particles):
        print(f"\n[{p_idx+1}/{n_particles}] {particle_name}")

        fig = plt.figure(figsize=(fig_w, total_h), constrained_layout=True)
        gs  = fig.add_gridspec(2, 1, height_ratios=[ratio_pl, ratio_df])

        ax_pl1 = fig.add_subplot(gs[0])
        ax_pl2 = ax_pl1.twinx()
        ax_df  = fig.add_subplot(gs[1])
        figures.append(fig)

        # ══════════════════════════════════════════════════════════════════
        # TOP: PL panel
        # ══════════════════════════════════════════════════════════════════

        plotted_532 = False
        if data.get('pl_532') is not None and len(data['pl_532']) > 0:
            x532       = data['pl_532_wavelengths']
            all_pow532 = data['pl_532_powers']
            vidx532    = process_indices(indices_532, len(all_pow532))
            sel_pow532 = [all_pow532[i] for i in vidx532]

            if show_power_direction:
                cols532, syms532 = get_power_based_colors(
                    sel_pow532, all_pow532, use_820=False)
            else:
                cols532 = [COLOR_532 for _ in vidx532]
                syms532 = ['' for _ in vidx532]

            for idx, col, sym in zip(vidx532, cols532, syms532):
                pw = all_pow532[idx]
                ax_pl1.plot(x532, data['pl_532'][idx] / SCALE_532,
                            color=col, linewidth=2.5, linestyle='-',
                            label=f'532 nm – {pw:.1f} µW{sym}',
                            alpha=0.85)
            plotted_532 = True

        plotted_820 = False
        if data.get('pl_820') is not None and len(data['pl_820']) > 0:
            x820       = data['pl_820_wavelengths']
            all_pow820 = data['pl_820_powers']
            vidx820    = process_indices(indices_820, len(all_pow820))
            sel_pow820 = [all_pow820[i] for i in vidx820]

            if show_power_direction:
                cols820, syms820 = get_power_based_colors(
                    sel_pow820, all_pow820, use_820=True)
            else:
                cols820 = [COLOR_820 for _ in vidx820]
                syms820 = ['' for _ in vidx820]

            for idx, col, sym in zip(vidx820, cols820, syms820):
                pw      = all_pow820[idx]
                pl_data = data['pl_820'][idx] ** 0.5 if normalize_820 else data['pl_820'][idx]
                ax_pl2.plot(x820, pl_data,
                            color=col, linewidth=2.5, linestyle='--',
                            label=f'820 nm – {pw:.1f} µW{sym}',
                            alpha=0.85)
            plotted_820 = True

        # ── labels & spines ───────────────────────────────────────────────
        ax_pl1.set_xlabel('Wavelength (nm)')

        if plotted_532:
            # ylabel: unit changes with scale
            if log_scale_532:
                ylabel_532 = r'532 nm PL (cts mW$^{-1}$ s$^{-1}$)'  # log: no ×10^5 scaling
            else:
                ylabel_532 = r'532 nm PL ($\times10^{5}$ cts mW$^{-1}$ s$^{-1}$)'
            ax_pl1.set_ylabel(ylabel_532, color=COLOR_532)
            ax_pl1.tick_params(axis='y', labelcolor=COLOR_532)
            ax_pl1.spines['left'].set_color(COLOR_532)
            ax_pl1.spines['left'].set_linewidth(2)
        else:
            ax_pl1.set_ylabel('No 532 nm data', color='gray')

        if plotted_820:
            yl820 = (r'820 nm PL (cts mW$^{-1}$ s$^{-1}$)'
                     if normalize_820 else
                     r'820 nm PL (cts mW$^{-1}$ s$^{-1}$)')
            ax_pl2.set_ylabel(yl820, color=COLOR_820)
            ax_pl2.tick_params(axis='y', labelcolor=COLOR_820)
            ax_pl2.spines['right'].set_color(COLOR_820)
            ax_pl2.spines['right'].set_linewidth(2)
        else:
            ax_pl2.set_ylabel('No 820 nm data', color='gray')

        # ── x axis ───────────────────────────────────────────────────────
        ax_pl1.set_xlim(600, 690)
        ax_pl1.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        # ── y axis: log or linear ★ ───────────────────────────────────────
        if log_scale_532:
            ax_pl1.set_yscale('log')
            # log scale: don't apply SCALE_532 division — replot raw values
            # (easier: just set yscale, ticks handled automatically)
        else:
            ax_pl1.yaxis.set_major_locator(MaxNLocator(nbins=4))

        if log_scale_820:
            ax_pl2.set_yscale('log')
        else:
            ax_pl2.yaxis.set_major_locator(MaxNLocator(nbins=4))

        ax_pl1.tick_params(which='major', top=True)
        ax_pl2.tick_params(which='major')

        # ── legends ───────────────────────────────────────────────────────
        if plotted_532:
            l1, lb1 = ax_pl1.get_legend_handles_labels()
            ax_pl1.legend(l1, lb1, loc='upper left')
        if plotted_820:
            l2, lb2 = ax_pl2.get_legend_handles_labels()
            ax_pl2.legend(l2, lb2, loc='upper right')

        # ══════════════════════════════════════════════════════════════════
        # BOTTOM: DF panel
        # ══════════════════════════════════════════════════════════════════

        x_df = data['df_wavelengths']

        if plot_df_spectra in ('before', 'both'):
            ax_df.plot(x_df, data['df_before'],
                       color='#1f77b4', linewidth=2.5,
                       label='Before laser', alpha=0.9)

        if plot_df_spectra in ('after', 'both'):
            ax_df.plot(x_df, data['df_after'],
                       color='#d62728', linewidth=2.5,
                       label='After laser', alpha=0.9)

        if peak_results is not None and particle_name in peak_results:
            pr = peak_results[particle_name]

            for stype, spec_arr, mcol, yo_main, yo_shldr in [
                ('before', data['df_before'], '#003f7f', +18, +30),
                ('after',  data['df_after'],  '#7f0000', -25, -38),
            ]:
                if plot_df_spectra != 'both' and stype != plot_df_spectra:
                    continue

                pd_ = pr.get(stype, {})

                for wl in pd_.get('main_wavelengths', []):
                    i_wl = np.argmin(np.abs(x_df - wl))
                    ax_df.plot(wl, spec_arr[i_wl], '*',
                               color=mcol, markersize=13,
                               markeredgecolor='white', markeredgewidth=0.8,
                               zorder=5)
                    ax_df.annotate(f'{wl:.0f} nm',
                                   xy=(wl, spec_arr[i_wl]),
                                   xytext=(0, yo_main),
                                   textcoords='offset points',
                                   ha='center', fontsize=10, color=mcol,
                                   bbox=dict(boxstyle='round,pad=0.25',
                                             facecolor='white', alpha=0.75,
                                             edgecolor=mcol, linewidth=0.8))

                for wl in pd_.get('shoulder_wavelengths', []):
                    i_wl = np.argmin(np.abs(x_df - wl))
                    ax_df.plot(wl, spec_arr[i_wl], 'D',
                               color=mcol, markersize=8,
                               markeredgecolor='white', markeredgewidth=0.8,
                               zorder=5)
                    ax_df.annotate(f'{wl:.0f} nm (s)',
                                   xy=(wl, spec_arr[i_wl]),
                                   xytext=(0, yo_shldr),
                                   textcoords='offset points',
                                   ha='center', fontsize=9, color=mcol,
                                   bbox=dict(boxstyle='round,pad=0.25',
                                             facecolor='white', alpha=0.75,
                                             edgecolor=mcol, linewidth=0.8))

        ax_df.set_xlabel('Wavelength (nm)')
        ax_df.set_ylabel('Scattering intensity (%)')
        ax_df.set_xlim(x_df.min(), 880)
        ax_df.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax_df.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_df.tick_params(which='major', top=True, right=True)

        # ── save ──────────────────────────────────────────────────────────
        if save_path:
            fig.savefig(os.path.join(png_dir, f'{particle_name}_combined.png'),
                        dpi=dpi, bbox_inches='tight')
            fig.savefig(os.path.join(pdf_dir, f'{particle_name}_combined.pdf'),
                        bbox_inches='tight')
            print(f"  Saved → png/ and pdf/")

        plt.show()
        if p_idx < n_particles - 1:
            plt.pause(0.1)

    print(f"\nDone. {n_particles} figure(s) created.")
    return figures
# 有 peak markers

'''
plot_pl_and_df_combined(
    filtered_particles,
    peak_results=peak_results,       # 传 None 则 DF 不显示 peak 标记
    particle_selection=(1, 148),
    indices_532=2,
    indices_820=5,
    normalize_820=True,
    figsize_pl=(10, 5),              # PL 面板大小
    figsize_df=(10, 3),              # DF 面板大小
    save_path='./combined_figures',
    dpi=300
)
'''
# 没有 peak markers，只看 before DF + PL
plot_pl_and_df_combined(
    filtered_particles,
    peak_results=None,
    particle_selection=(1, 148),
    log_scale_532=False,
    log_scale_820=False,
    plot_df_spectra='before',
    indices_532=1,
    indices_820=3,
    figsize_pl=(6, 5),
    figsize_df=(6, 1.5),
    save_path='./combined_figures_PL+DF'
)
#%% fig 1 PL with hBn ref
exec(open(r'C:\np_python\lab1\plot_pl_df_combined.py', encoding='utf-8').read())

# 带 hBN reference，用nm
plot_pl_and_df_combined(
    filtered_particles,
    particle_selection=(14, 15),
    indices_532=1,
    indices_820=3,
    ref_df_csv=r'C:\NP_python\lab1\hbn_10nm.csv',
    ref_df_smooth=30,
    ref_df_color='gray',
    ref_df_alpha=0.5,
    ref_df_label='hBN 10nm',
    plot_df_spectra='before',
    figsize_pl=(6, 5),
    figsize_df=(6, 1.5),
    save_path='./combined_PL_DF',
    #x_unit='eV',      
)


#%%subtracting 532 from 820
'''
subtracting 532 from 820

'''

def plot_pl_difference(particles, particle_selection=None,
                      index_532=0, index_820=0,
                      normalize_method='peak',  # 'peak' or 'area'
                      wavelength_range=(630, 680),  # 限定波长范围
                      figsize=(10, 9),  # 增加高度以容纳第三个子图
                      save_path=None, dpi=300):
    """
    计算并绘制 820nm PL - 532nm PL 的差谱，包含darkfield光谱
    
    Parameters:
    -----------
    normalize_method : str
        'peak': 按峰值归一化
        'area': 按积分面积归一化
    wavelength_range : tuple
        用于归一化和计算的波长范围
    """
    
    import numpy as np
    from scipy.interpolate import interp1d
    import matplotlib.pyplot as plt
    
    def normalize_spectrum(wavelengths, spectrum, method='peak', wave_range=None):
        """归一化光谱"""
        if wave_range:
            mask = (wavelengths >= wave_range[0]) & (wavelengths <= wave_range[1])
            spec_in_range = spectrum[mask]
        else:
            spec_in_range = spectrum
            
        if method == 'peak':
            norm_factor = np.max(spec_in_range)
        elif method == 'area':
            norm_factor = np.trapz(spec_in_range)
        else:
            norm_factor = 1.0
            
        return spectrum / norm_factor if norm_factor > 0 else spectrum
    
    def get_selected_particles(particles, selection):
        """获取选定的粒子"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, int):
            if 0 <= selection < len(particle_list):
                return [particle_list[selection]]
            else:
                print(f"Index {selection} out of range!")
                return []
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                print(f"Particle '{selection}' not found!")
                return []
        else:
            print(f"Invalid selection: {selection}")
            return []
    
    # 设置绘图参数
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
    })
    
    selected_particles = get_selected_particles(particles, particle_selection)
    
    if not selected_particles:
        print("No particles selected!")
        return []
    
    figures = []
    
    print(f"Processing {len(selected_particles)} particles...")
    
    for particle_name, data in selected_particles:
        # 检查数据可用性
        if (data['pl_532'] is None or len(data['pl_532']) <= index_532 or
            data['pl_820'] is None or len(data['pl_820']) <= index_820):
            print(f"Skipping {particle_name}: insufficient data")
            continue
            
        # 获取数据
        wave_532 = data['pl_532_wavelengths']
        pl_532 = data['pl_532'][index_532]
        power_532 = data['pl_532_powers'][index_532]
        
        wave_820 = data['pl_820_wavelengths']
        pl_820 = data['pl_820'][index_820]
        power_820 = data['pl_820_powers'][index_820]
        
        # 检查是否有darkfield数据
        has_darkfield = False
        if 'df_after' in data and data['df_after'] is not None:
            df_spectrum = data['df_after']
            df_wavelengths = data['df_wavelengths']
            has_darkfield = True
        elif 'darkfield' in data and data['darkfield'] is not None:
            df_spectrum = data['darkfield']
            df_wavelengths = data['darkfield_wavelengths']
            has_darkfield = True
        
        # 归一化PL光谱
        pl_532_norm = normalize_spectrum(wave_532, pl_532, 
                                       method=normalize_method, 
                                       wave_range=wavelength_range)
        pl_820_norm = normalize_spectrum(wave_820, pl_820, 
                                       method=normalize_method, 
                                       wave_range=wavelength_range)
        
        # 插值到共同的波长网格
        common_wave_min = max(wave_532.min(), wave_820.min())
        common_wave_max = min(wave_532.max(), wave_820.max())
        mask_532 = (wave_532 >= common_wave_min) & (wave_532 <= common_wave_max)
        common_wavelengths = wave_532[mask_532]
        
        interp_820 = interp1d(wave_820, pl_820_norm, kind='cubic', 
                            bounds_error=False, fill_value=0)
        pl_820_interp = interp_820(common_wavelengths)
        pl_532_common = pl_532_norm[mask_532]
        
        # 计算差谱
        difference = pl_820_interp - pl_532_common
        
        # 绘图 - 3个子图
        if has_darkfield:
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=figsize, 
                                          gridspec_kw={'height_ratios': [2, 1, 1.5]})
        else:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), 
                                          gridspec_kw={'height_ratios': [2, 1]})
        
        # 子图1：归一化的PL光谱
        ax1.plot(common_wavelengths, pl_532_common, 'b-', 
                linewidth=2, label=f'532nm ({power_532:.1f} µW)')
        ax1.plot(common_wavelengths, pl_820_interp, 'r-', 
                linewidth=2, label=f'820nm ({power_820:.1f} µW)')
        ax1.fill_between(common_wavelengths, pl_532_common, pl_820_interp,
                        where=(pl_820_interp >= pl_532_common), 
                        facecolor='red', alpha=0.3, label='820 > 532')
        ax1.fill_between(common_wavelengths, pl_532_common, pl_820_interp,
                        where=(pl_820_interp < pl_532_common), 
                        facecolor='blue', alpha=0.3, label='532 > 820')
        
        ax1.set_ylabel('Normalized PL Intensity')
        ax1.set_title(f'{particle_name} - Normalized PL Comparison\n'
                     f'({normalize_method} normalization)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(wavelength_range)
        
        # 子图2：差谱
        ax2.plot(common_wavelengths, difference, 'k-', linewidth=2)
        ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax2.fill_between(common_wavelengths, 0, difference,
                        where=(difference > 0), facecolor='red', alpha=0.3)
        ax2.fill_between(common_wavelengths, 0, difference,
                        where=(difference < 0), facecolor='blue', alpha=0.3)
        
        ax2.set_ylabel('Difference\n(820 - 532)')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(wavelength_range)
        
        # 子图3：Darkfield光谱
        if has_darkfield:
            # 归一化darkfield光谱（如果需要）
            df_norm = normalize_spectrum(df_wavelengths, df_spectrum, 
                                       method=normalize_method, 
                                       wave_range=wavelength_range)
            ax3.plot(df_wavelengths, df_norm, 'g-', linewidth=2, label='Darkfield')
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('Normalized DF Intensity')
            ax3.set_title('Darkfield Spectrum')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            ax3.set_xlim(500,800)
        else:
            ax2.set_xlabel('Wavelength (nm)')
        
        plt.tight_layout()
        
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            filename = os.path.join(save_path, 
                                  f'{particle_name}_difference.png')
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
            print(f"Saved to: {filename}")
        
        plt.show()
        figures.append(fig)
        
        # 统计信息
        print(f"\n{particle_name} statistics:")
        print(f"  Max positive difference: {difference.max():.3f} @ {common_wavelengths[np.argmax(difference)]:.1f} nm")
        print(f"  Max negative difference: {difference.min():.3f} @ {common_wavelengths[np.argmin(difference)]:.1f} nm")
        print(f"  Mean difference: {difference.mean():.3f}")
        print(f"  RMS difference: {np.sqrt(np.mean(difference**2)):.3f}")
        
        if has_darkfield:
            # 找到darkfield峰值位置
            df_mask = (df_wavelengths >= wavelength_range[0]) & (df_wavelengths <= wavelength_range[1])
            df_peak_idx = np.argmax(df_spectrum[df_mask])
            df_peak_wavelength = df_wavelengths[df_mask][df_peak_idx]
            print(f"  Darkfield peak: {df_peak_wavelength:.1f} nm")
    
    return figures



plot_pl_difference(filtered_particles, particle_selection=(0,20),
                      index_532=1, index_820=9,
                      normalize_method='peak',  # 'peak' or 'area'
                      wavelength_range=(600, 700),  # 限定波长范围
                      figsize=(10, 6),
                      save_path=None, dpi=300)
#%%subtracting 532 from 820 plot
'''
subtracted spp532 820 plot

'''

def plot_pl_difference_corrected(particles, particle_selection=None,
                                index_532=0, index_820=0,
                                scaling_method='peak_match',
                                contribution_factor=0.8,  # 新增：532nm贡献因子
                                wavelength_range=(630, 680),
                                background_wavelength=720,
                                constrain_positive=True,
                                figsize=(10, 8),  # 增加高度以容纳darkfield
                                save_path=None, dpi=300):
    """
    Subtract 532nm PL contribution from background-corrected 820nm PL
    
    Parameters:
    -----------
    contribution_factor : float
        Fraction of 532nm contribution (0-1), e.g., 0.8 means 80% contribution
    """
    
    import numpy as np
    from scipy.interpolate import interp1d
    from scipy.optimize import minimize_scalar
    import matplotlib.pyplot as plt
    
    def get_selected_particles(particles, selection):
        """Get selected particles"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, int):
            if 0 <= selection < len(particle_list):
                return [particle_list[selection]]
            else:
                return []
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                return []
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
    })
    
    selected_particles = get_selected_particles(particles, particle_selection)
    figures = []
    
    for particle_name, data in selected_particles:
        if (data['pl_532'] is None or len(data['pl_532']) <= index_532 or
            data['pl_820'] is None or len(data['pl_820']) <= index_820):
            continue
            
        # Get data
        wave_532 = data['pl_532_wavelengths']
        pl_532 = data['pl_532'][index_532]
        power_532 = data['pl_532_powers'][index_532]
        
        wave_820 = data['pl_820_wavelengths']
        pl_820_raw = data['pl_820'][index_820]
        power_820 = data['pl_820_powers'][index_820]
        
        # Check for darkfield data
        has_darkfield = False
        if 'df_after' in data and data['df_after'] is not None:
            df_spectrum = data['df_after']
            df_wavelengths = data['df_wavelengths']
            has_darkfield = True
        elif 'darkfield' in data and data['darkfield'] is not None:
            df_spectrum = data['darkfield']
            df_wavelengths = data['darkfield_wavelengths']
            has_darkfield = True
        
        # Background subtraction for 820nm
        bg_idx = np.argmin(np.abs(wave_820 - background_wavelength))
        background_level = pl_820_raw[bg_idx]
        pl_820 = pl_820_raw - background_level
        
        print(f"\n{particle_name}:")
        print(f"  Background at {background_wavelength}nm: {background_level:.0f} counts")
        print(f"  Contribution factor: {contribution_factor:.1%}")
        
        # Find 532nm peak position
        mask_range = (wave_532 >= wavelength_range[0]) & (wave_532 <= wavelength_range[1])
        pl_532_in_range = pl_532[mask_range]
        wave_532_in_range = wave_532[mask_range]
        peak_idx = np.argmax(pl_532_in_range)
        peak_wavelength = wave_532_in_range[peak_idx]
        peak_intensity_532 = pl_532_in_range[peak_idx]
        
        print(f"  532nm peak position: {peak_wavelength:.1f} nm")
        print(f"  532nm peak intensity: {peak_intensity_532:.0f}")
        
        # Interpolate to common wavelength grid
        common_wave_min = max(wave_532.min(), wave_820.min())
        common_wave_max = min(wave_532.max(), wave_820.max())
        common_wavelengths = np.linspace(common_wave_min, common_wave_max, 500)
        
        interp_532 = interp1d(wave_532, pl_532, kind='cubic', 
                            bounds_error=False, fill_value=0)
        interp_820 = interp1d(wave_820, pl_820, kind='cubic', 
                            bounds_error=False, fill_value=0)
        interp_820_raw = interp1d(wave_820, pl_820_raw, kind='cubic', 
                                bounds_error=False, fill_value=0)
        
        pl_532_interp = interp_532(common_wavelengths)
        pl_820_interp = interp_820(common_wavelengths)
        pl_820_raw_interp = interp_820_raw(common_wavelengths)
        
        # Find intensity at peak wavelength in 820nm spectrum
        peak_idx_common = np.argmin(np.abs(common_wavelengths - peak_wavelength))
        intensity_820_at_peak = pl_820_interp[peak_idx_common]
        intensity_532_at_peak = pl_532_interp[peak_idx_common]
        
        # Determine scaling factor
        if scaling_method == 'peak_match':
            if intensity_532_at_peak > 0:
                raw_scaling = intensity_820_at_peak / intensity_532_at_peak
                scaling_factor = raw_scaling * contribution_factor
            else:
                scaling_factor = 0
        elif scaling_method == 'least_squares':
            peak_region = np.abs(common_wavelengths - peak_wavelength) < 5
            def residual(scale):
                return np.sum((pl_820_interp[peak_region] - scale * pl_532_interp[peak_region])**2)
            result = minimize_scalar(residual, bounds=(0, 2), method='bounded')
            scaling_factor = result.x * contribution_factor
        else:
            scaling_factor = contribution_factor
            
        print(f"  Scaling factor: {scaling_factor:.4f}")
        
        # Calculate corrected 820nm spectrum
        pl_532_scaled = scaling_factor * pl_532_interp
        pl_820_corrected = pl_820_interp - pl_532_scaled
        
        # Apply positive constraint if requested
        if constrain_positive:
            pl_820_corrected = np.maximum(pl_820_corrected, 0)
        
        # Normalization for display
        pl_532_norm = pl_532_interp / np.max(pl_532_interp) if np.max(pl_532_interp) > 0 else pl_532_interp
        pl_820_norm = pl_820_interp / np.max(pl_820_interp) if np.max(pl_820_interp) > 0 else pl_820_interp
        pl_820_corrected_norm = pl_820_corrected / np.max(pl_820_corrected) if np.max(pl_820_corrected) > 0 else pl_820_corrected
        
        # Plotting - 3 panels if darkfield available, 2 otherwise
        if has_darkfield:
            fig = plt.figure(figsize=figsize)
            n_plots = 3
        else:
            fig = plt.figure(figsize=(10, 6))
            n_plots = 2
        
        # Panel 1: Raw spectra with dual y-axes
        ax1 = plt.subplot(n_plots, 1, 1)
        ax1_right = ax1.twinx()
        
        # Left y-axis for original 532nm
        line1 = ax1.plot(common_wavelengths, pl_532_interp, 'b-', 
                        linewidth=2, label=f'532nm ({power_532:.1f} µW)')
        
        # Right y-axis for 820nm and scaled 532nm
        line2 = ax1_right.plot(common_wavelengths, pl_820_raw_interp, 'r:', 
                              linewidth=2, alpha=0.5, label=f'820nm raw ({power_820:.1f} µW)')
        line3 = ax1_right.plot(common_wavelengths, pl_820_interp, 'r-', 
                              linewidth=2, label='820nm bg-subtracted')
        line4 = ax1_right.plot(common_wavelengths, pl_532_scaled, 'b--', 
                              linewidth=2, alpha=0.7, 
                              label=f'532nm scaled (×{scaling_factor:.3f}, {contribution_factor:.0%})')
        ax1_right.axhline(background_level, color='gray', linestyle='--', alpha=0.5, 
                         label=f'Background level')
        
        ax1.axvline(peak_wavelength, color='gray', linestyle=':', alpha=0.5)
        
        # Labels and formatting
        ax1.set_ylabel('532nm PL Intensity (counts)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1_right.set_ylabel('820nm PL Intensity (counts)', color='red')
        ax1_right.tick_params(axis='y', labelcolor='red')
        ax1.set_title(f'{particle_name} - Raw Spectra and Scaling')
        
        # Combined legend
        lines = line1 + line2 + line3 + line4
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper right', fontsize=9)
        
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(wavelength_range[0], max(wavelength_range[1], background_wavelength+5))
        
        # Panel 2: Normalized comparison
        ax2 = plt.subplot(n_plots, 1, 2)
        ax2.plot(common_wavelengths, pl_532_norm, 'b-', 
                linewidth=2, label='532nm normalized')
        ax2.plot(common_wavelengths, pl_820_norm, 'r--', 
                linewidth=2, alpha=0.7, label='820nm bg-sub normalized')
        ax2.plot(common_wavelengths, pl_820_corrected_norm, 'darkred', 
                linewidth=2.5, label='820nm corrected normalized')
        ax2.set_ylabel('Normalized Intensity')
        ax2.set_title('Normalized Spectra Comparison')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(wavelength_range)
        
        if not has_darkfield:
            ax2.set_xlabel('Wavelength (nm)')
        
        # Panel 3: Darkfield spectrum (if available)
        if has_darkfield:
            ax3 = plt.subplot(n_plots, 1, 3)
            ax3.plot(df_wavelengths, df_spectrum, 'g-', linewidth=2, label='Darkfield')
            ax3.set_xlabel('Wavelength (nm)')
            ax3.set_ylabel('Darkfield Intensity (counts)')
            ax3.set_title('Darkfield Spectrum')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            ax3.set_xlim(500,800)
            
            # Find darkfield peak
            df_mask = (df_wavelengths >= wavelength_range[0]) & (df_wavelengths <= wavelength_range[1])
            df_peak_idx = np.argmax(df_spectrum[df_mask])
            df_peak_wavelength = df_wavelengths[df_mask][df_peak_idx]
            ax3.axvline(df_peak_wavelength, color='green', linestyle=':', alpha=0.5,
                       label=f'DF peak: {df_peak_wavelength:.1f} nm')
        
        plt.tight_layout()
        
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            filename = os.path.join(save_path, 
                                  f'{particle_name}_corrected.png')
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        
        plt.show()
        figures.append(fig)
        
        # Statistics
        reduction_at_peak = (intensity_820_at_peak - pl_820_corrected[peak_idx_common]) / intensity_820_at_peak * 100 if intensity_820_at_peak > 0 else 0
        print(f"  Peak position intensity reduction: {reduction_at_peak:.1f}%")
        
        if has_darkfield:
            df_mask = (df_wavelengths >= wavelength_range[0]) & (df_wavelengths <= wavelength_range[1])
            df_peak_idx = np.argmax(df_spectrum[df_mask])
            df_peak_wavelength = df_wavelengths[df_mask][df_peak_idx]
            print(f"  Darkfield peak: {df_peak_wavelength:.1f} nm")
        
    return figures

# 使用示例
for i in range(17):
    plot_pl_difference_corrected(filtered_particles, particle_selection='Particle_20',
                                    index_532=1, index_820=i,
                                    scaling_method='peak_match',
                                    contribution_factor=0.8,  # 新增：532nm贡献因子
                                    wavelength_range=(600, 700),
                                    background_wavelength=600,
                                    constrain_positive=False,
                                    figsize=(10, 8),  # 增加高度以容纳darkfield
                                    save_path=None, dpi=300)


#%%subtracted 532 spp 820 power dependence
'''
subtracted spp 820 power dependence
'''

def plot_820_power_dependence_corrected(particles, particle_selection=None,
                                       index_532=0,  # 固定的532nm index
                                       indices_820=None,  # 820nm的indices，默认0-17
                                       scaling_method='peak_match',
                                       contribution_factor=0.8,
                                       wavelength_range=(630, 680),
                                       background_wavelength=720,
                                       constrain_positive=True,
                                       include_darkfield=True,
                                       show_power_direction=True,  # 使用方向颜色
                                       figsize=(12, 8),
                                       save_path=None, dpi=300):
    """
    Plot power-dependent 820nm corrected spectra with direction-based colors
    
    Parameters:
    -----------
    indices_820 : list or None
        List of 820nm power indices to plot. If None, uses range(18) for indices 0-17
    show_power_direction : bool
        Use direction-based color scheme (purple for ascending, orange for descending)
    """
    
    import numpy as np
    from scipy.interpolate import interp1d
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
        min_power = min(powers)
        max_power = max(powers)
        
        colors = []
        
        for i, power in enumerate(powers):
            is_ascending = True
            if i > 0:
                prev_power = powers[i - 1]
                if power < prev_power:
                    is_ascending = False
            
            colormap = up_cmap if is_ascending else down_cmap
            
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            color_intensity = 0.4 + 0.5 * normalized_power
            colors.append(colormap(color_intensity))
        
        return colors
    
    def get_selected_particles(particles, selection):
        """Get selected particles"""
        particle_list = list(particles.items())
        
        if selection is None:
            return particle_list
        elif isinstance(selection, int):
            if 0 <= selection < len(particle_list):
                return [particle_list[selection]]
            else:
                return []
        elif isinstance(selection, tuple):
            start, end = selection
            return particle_list[start:end]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int):
                    if 0 <= item < len(particle_list):
                        selected.append(particle_list[item])
                elif isinstance(item, str):
                    if item in particles:
                        selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            if selection in particles:
                return [(selection, particles[selection])]
            else:
                return []
    
    # Default indices if not specified
    if indices_820 is None:
        indices_820 = list(range(18))  # 0-17
    
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
    })
    
    selected_particles = get_selected_particles(particles, particle_selection)
    figures = []
    
    for particle_name, data in selected_particles:
        # Check data availability
        if (data['pl_532'] is None or len(data['pl_532']) <= index_532):
            print(f"Skipping {particle_name}: insufficient 532nm data")
            continue
            
        if data['pl_820'] is None:
            print(f"Skipping {particle_name}: no 820nm data")
            continue
            
        # Get 532nm reference data
        wave_532 = data['pl_532_wavelengths']
        pl_532 = data['pl_532'][index_532]
        power_532 = data['pl_532_powers'][index_532]
        
        # Find 532nm peak position
        mask_range = (wave_532 >= wavelength_range[0]) & (wave_532 <= wavelength_range[1])
        pl_532_in_range = pl_532[mask_range]
        wave_532_in_range = wave_532[mask_range]
        peak_idx = np.argmax(pl_532_in_range)
        peak_wavelength = wave_532_in_range[peak_idx]
        peak_intensity_532 = pl_532_in_range[peak_idx]
        
        # Check for darkfield
        has_darkfield = False
        if include_darkfield:
            if 'df' in data and data['df'] is not None:
                df_spectrum = data['df']
                df_wavelengths = data['df_wavelengths']
                has_darkfield = True
            elif 'darkfield' in data and data['darkfield'] is not None:
                df_spectrum = data['darkfield']
                df_wavelengths = data['darkfield_wavelengths']
                has_darkfield = True
        
        # Get available 820nm powers for the selected indices
        available_powers = []
        valid_indices = []
        for idx in indices_820:
            if idx < len(data['pl_820_powers']):
                available_powers.append(data['pl_820_powers'][idx])
                valid_indices.append(idx)
        
        if not available_powers:
            print(f"No valid 820nm data for {particle_name}")
            continue
            
        # Get colors based on power direction
        if show_power_direction:
            colors_820 = get_direction_colors(available_powers, use_820=True)
        else:
            # Simple gradient if not using direction colors
            colors_820 = cm.Reds(np.linspace(0.3, 0.9, len(valid_indices)))
        
        print(f"\n{particle_name}:")
        print(f"  532nm reference: index {index_532}, power {power_532:.1f} µW")
        print(f"  532nm peak at {peak_wavelength:.1f} nm")
        print(f"  Processing {len(valid_indices)} different 820nm powers")
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot darkfield first if available (as background reference)
        if has_darkfield:
            # Normalize darkfield for display
            df_max = np.max(df_spectrum)
            df_norm = df_spectrum / df_max if df_max > 0 else df_spectrum
            ax.plot(df_wavelengths, df_norm, 'k-', linewidth=2, 
                   alpha=0.5, label='Darkfield (normalized)', zorder=1)
            
            # Find darkfield peak
            df_mask = (df_wavelengths >= wavelength_range[0]) & (df_wavelengths <= wavelength_range[1])
            df_peak_idx = np.argmax(df_spectrum[df_mask])
            df_peak_wavelength = df_wavelengths[df_mask][df_peak_idx]
            ax.axvline(df_peak_wavelength, color='gray', linestyle='--', 
                      alpha=0.3, label=f'DF peak: {df_peak_wavelength:.1f} nm')
        
        # Process each 820nm power
        max_intensity = 0
        
        for i, (idx_820, power_820, color) in enumerate(zip(valid_indices, available_powers, colors_820)):
            # Get 820nm data
            wave_820 = data['pl_820_wavelengths']
            pl_820_raw = data['pl_820'][idx_820]
            
            # Background subtraction
            bg_idx = np.argmin(np.abs(wave_820 - background_wavelength))
            background_level = pl_820_raw[bg_idx]
            pl_820 = pl_820_raw - background_level
            
            # Interpolate to common grid
            common_wave_min = max(wave_532.min(), wave_820.min())
            common_wave_max = min(wave_532.max(), wave_820.max())
            common_wavelengths = np.linspace(common_wave_min, common_wave_max, 500)
            
            interp_532 = interp1d(wave_532, pl_532, kind='cubic', 
                                bounds_error=False, fill_value=0)
            interp_820 = interp1d(wave_820, pl_820, kind='cubic', 
                                bounds_error=False, fill_value=0)
            
            pl_532_interp = interp_532(common_wavelengths)
            pl_820_interp = interp_820(common_wavelengths)
            
            # Calculate scaling factor
            peak_idx_common = np.argmin(np.abs(common_wavelengths - peak_wavelength))
            intensity_820_at_peak = pl_820_interp[peak_idx_common]
            intensity_532_at_peak = pl_532_interp[peak_idx_common]
            
            if intensity_532_at_peak > 0:
                scaling_factor = (intensity_820_at_peak / intensity_532_at_peak) * contribution_factor
            else:
                scaling_factor = 0
            
            # Calculate corrected spectrum
            pl_532_scaled = scaling_factor * pl_532_interp
            pl_820_corrected = pl_820_interp - pl_532_scaled
            
            if constrain_positive:
                pl_820_corrected = np.maximum(pl_820_corrected, 0)
            
            # Determine line style based on power direction
            if show_power_direction and i > 0:
                if power_820 < available_powers[i-1]:
                    linestyle = '--'  # Descending power
                else:
                    linestyle = '-'   # Ascending power
            else:
                linestyle = '-'
            
            # Plot
            ax.plot(common_wavelengths, pl_820_corrected, 
                   color=color, linewidth=2, linestyle=linestyle,
                   label=f'[{idx_820}] {power_820:.1f} µW', zorder=2+i)
            
            max_intensity = max(max_intensity, np.max(pl_820_corrected))
        
        print(f"  Plotted {len(valid_indices)} spectra")
        
        # Formatting
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Corrected 820nm PL Intensity (counts)')
        ax.set_title(f'{particle_name} - 820nm Power Dependence\n' + 
                    f'(532nm contribution subtracted with {contribution_factor:.0%} factor)\n' +
                    f'Purple: ascending power, Orange: descending power' if show_power_direction else '')
        
        # Legend
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', 
                 title='820nm Power', ncol=2 if len(valid_indices) > 10 else 1,
                 fontsize=10)
        
        ax.grid(True, alpha=0.3)
        ax.set_xlim(wavelength_range)
        
        # Add vertical line for 532nm peak reference
        ax.axvline(peak_wavelength, color='blue', linestyle=':', 
                  alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            filename = os.path.join(save_path, 
                                  f'{particle_name}_820power_dependence.png')
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
        
        plt.show()
        figures.append(fig)
        
    return figures

# 使用示例
# plot_820_power_dependence_corrected(filtered_particles,
#                                   particle_selection=0,  # 单个粒子
#                                   index_532=1,  # 532nm参考index
#                                   indices_820=list(range(18)),  # 0-17
#                                   contribution_factor=0.8,
#                                   show_power_direction=True,  # 使用方向颜色
#                                   wavelength_range=(630, 680))


plot_820_power_dependence_corrected(filtered_particles, particle_selection=(0,10),
                                       index_532=0,  # 固定的532nm index
                                       indices_820=list(range(1, 17, 2)),  # 820nm的indices，默认0-17
                                       scaling_method='peak_match',
                                       contribution_factor=0.8,
                                       wavelength_range=(600, 700),
                                       background_wavelength=720,
                                       constrain_positive=True,
                                       include_darkfield=True,
                                       figsize=(12, 8),
                                       save_path=None, dpi=300)

#%%DF peak analysis
'''
DF peak analysis 
'''
from collections import Counter

def plot_df_peaks_analysis(filtered_particles, figsize=(14, 10)):
    """
    Plot analysis of DF peaks focusing on:
    1. Distribution of all peak positions
    2. Number of peaks per particle
    
    Parameters:
    -----------
    filtered_particles : dict
        Dictionary containing particle data
    figsize : tuple
        Figure size
    """
    # Collect data
    all_peaks_before = []
    all_peaks_after = []
    n_peaks_before = []
    n_peaks_after = []
    particle_names = []
    
    # Iterate through all particles
    for particle_name, particle_data in filtered_particles.items():
        if 'df_peaks' in particle_data:
            particle_names.append(particle_name)
            
            # Before laser
            if 'before' in particle_data['df_peaks']:
                before_data = particle_data['df_peaks']['before']
                peaks = before_data.get('all_wavelengths', [])
                all_peaks_before.extend(peaks)
                n_peaks_before.append(len(peaks))
            else:
                n_peaks_before.append(0)
            
            # After laser
            if 'after' in particle_data['df_peaks']:
                after_data = particle_data['df_peaks']['after']
                peaks = after_data.get('all_wavelengths', [])
                all_peaks_after.extend(peaks)
                n_peaks_after.append(len(peaks))
            else:
                n_peaks_after.append(0)
    
    # Convert to numpy arrays
    all_peaks_before = np.array(all_peaks_before)
    all_peaks_after = np.array(all_peaks_after)
    n_peaks_before = np.array(n_peaks_before)
    n_peaks_after = np.array(n_peaks_after)
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], width_ratios=[1, 1, 1])
    
    # Title
    fig.suptitle('DF Peak Analysis - All Peaks', fontsize=16, fontweight='bold')
    
    # 1. Peak position distribution (before vs after)
    ax1 = fig.add_subplot(gs[0, :2])
    if len(all_peaks_before) > 0 and len(all_peaks_after) > 0:
        # Determine bin range
        all_peaks = np.concatenate([all_peaks_before, all_peaks_after])
        bins = np.linspace(all_peaks.min() - 5, all_peaks.max() + 5, 30)
        
        ax1.hist(all_peaks_before, bins=bins, alpha=0.6, label=f'Before laser (n={len(all_peaks_before)} peaks)', 
                 color='#3498db', edgecolor='black', linewidth=1.2)
        ax1.hist(all_peaks_after, bins=bins, alpha=0.6, label=f'After laser (n={len(all_peaks_after)} peaks)', 
                 color='#e74c3c', edgecolor='black', linewidth=1.2)
        
        # Add mean lines
        ax1.axvline(all_peaks_before.mean(), color='#3498db', linestyle='--', linewidth=2,
                    label=f'Mean before: {all_peaks_before.mean():.1f} nm')
        ax1.axvline(all_peaks_after.mean(), color='#e74c3c', linestyle='--', linewidth=2,
                    label=f'Mean after: {all_peaks_after.mean():.1f} nm')
    
    ax1.set_xlabel('Wavelength (nm)', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Distribution of All Peak Positions', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Number of peaks per particle (before laser)
    ax2 = fig.add_subplot(gs[1, 0])
    peak_counts_before = Counter(n_peaks_before)
    x_before = sorted(peak_counts_before.keys())
    y_before = [peak_counts_before[k] for k in x_before]
    
    bars1 = ax2.bar(x_before, y_before, color='#3498db', edgecolor='black', linewidth=1.2, alpha=0.7)
    
    # Add value labels on bars
    for bar, count in zip(bars1, y_before):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom', fontsize=10)
    
    ax2.set_xlabel('Number of peaks per particle', fontsize=12)
    ax2.set_ylabel('Number of particles', fontsize=12)
    ax2.set_title('Before Laser', fontsize=14)
    ax2.set_xticks(range(int(min(x_before)), int(max(x_before))+1))
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add statistics text
    total_particles = len(n_peaks_before)
    particles_with_peaks = np.sum(n_peaks_before > 0)
    avg_peaks = n_peaks_before[n_peaks_before > 0].mean() if particles_with_peaks > 0 else 0
    
    stats_text = f'Total particles: {total_particles}\n'
    stats_text += f'With peaks: {particles_with_peaks}\n'
    stats_text += f'Avg peaks/particle: {avg_peaks:.2f}'
    
    ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
             verticalalignment='top', horizontalalignment='right', fontsize=10)
    
    # 3. Number of peaks per particle (after laser)
    ax3 = fig.add_subplot(gs[1, 1])
    peak_counts_after = Counter(n_peaks_after)
    x_after = sorted(peak_counts_after.keys())
    y_after = [peak_counts_after[k] for k in x_after]
    
    bars2 = ax3.bar(x_after, y_after, color='#e74c3c', edgecolor='black', linewidth=1.2, alpha=0.7)
    
    # Add value labels on bars
    for bar, count in zip(bars2, y_after):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom', fontsize=10)
    
    ax3.set_xlabel('Number of peaks per particle', fontsize=12)
    ax3.set_ylabel('Number of particles', fontsize=12)
    ax3.set_title('After Laser', fontsize=14)
    ax3.set_xticks(range(int(min(x_after)), int(max(x_after))+1))
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add statistics text
    particles_with_peaks_after = np.sum(n_peaks_after > 0)
    avg_peaks_after = n_peaks_after[n_peaks_after > 0].mean() if particles_with_peaks_after > 0 else 0
    
    stats_text = f'Total particles: {total_particles}\n'
    stats_text += f'With peaks: {particles_with_peaks_after}\n'
    stats_text += f'Avg peaks/particle: {avg_peaks_after:.2f}'
    
    ax3.text(0.95, 0.95, stats_text, transform=ax3.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5),
             verticalalignment='top', horizontalalignment='right', fontsize=10)
    
    # 4. Change in number of peaks
    ax4 = fig.add_subplot(gs[1, 2])
    peak_change = n_peaks_after - n_peaks_before
    change_counts = Counter(peak_change)
    x_change = sorted(change_counts.keys())
    y_change = [change_counts[k] for k in x_change]
    
    colors = ['#2ecc71' if x > 0 else '#e74c3c' if x < 0 else '#95a5a6' for x in x_change]
    bars3 = ax4.bar(x_change, y_change, color=colors, edgecolor='black', linewidth=1.2, alpha=0.7)
    
    # Add value labels on bars
    for bar, count in zip(bars3, y_change):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}', ha='center', va='bottom', fontsize=10)
    
    ax4.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Change in number of peaks', fontsize=12)
    ax4.set_ylabel('Number of particles', fontsize=12)
    ax4.set_title('Peak Count Change (After - Before)', fontsize=14)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add statistics
    gained_peaks = np.sum(peak_change > 0)
    lost_peaks = np.sum(peak_change < 0)
    unchanged = np.sum(peak_change == 0)
    
    stats_text = f'Gained peaks: {gained_peaks}\n'
    stats_text += f'Lost peaks: {lost_peaks}\n'
    stats_text += f'Unchanged: {unchanged}'
    
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             verticalalignment='top', fontsize=10)
    
    # 5. Detailed peak count table
    ax5 = fig.add_subplot(gs[0, 2])
    ax5.axis('off')
    
    # Create summary table
    peak_summary = []
    max_peaks = max(max(x_before) if x_before else 0, max(x_after) if x_after else 0)
    
    for n in range(0, int(max_peaks) + 1):
        before_count = peak_counts_before.get(n, 0)
        after_count = peak_counts_after.get(n, 0)
        peak_summary.append([n, before_count, after_count])
    
    # Create table
    table_data = [['# Peaks', 'Before', 'After']]
    for row in peak_summary:
        table_data.append([str(row[0]), str(row[1]), str(row[2])])
    
    table = ax5.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.5)
    
    # Style the header
    for i in range(3):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color code the cells
    for i in range(1, len(table_data)):
        for j in range(3):
            if j == 0:  # Peak number column
                table[(i, j)].set_facecolor('#ecf0f1')
            elif j == 1:  # Before column
                table[(i, j)].set_facecolor('#e3f2fd')
            else:  # After column
                table[(i, j)].set_facecolor('#ffebee')
    
    ax5.set_title('Peak Count Summary', fontsize=14, pad=20)
    
    plt.tight_layout()
    return fig

# Usage examples:
fig = plot_df_peaks_analysis(filtered_particles)
plt.show()

#%% DF bin particle auto
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec
from scipy.signal import find_peaks

def bin_particles_by_peaks(filtered_particles, 
                          peak_type='before',  # 'before' or 'after'
                          peak_count_range=(1, 10),  # (min, max) number of peaks to include
                          bin_edges=None,      # e.g., [650, 660, 670, 680, 690, 700, 750]
                          bin_size=10,         # Used if bin_edges is None
                          wavelength_range=(650, 750),  # Used if bin_edges is None
                          use_first_peak=True,  # Use wavelength-sorted first peak for binning
                          plot_overview=True,
                          figsize=(16, 10)):
    """
    Bin particles based on their DF peak characteristics with peak count filtering
    
    Parameters:
    -----------
    filtered_particles : dict
        Dictionary containing particle data
    peak_type : str
        'before' or 'after' - which DF peaks to use
    peak_count_range : tuple
        (min, max) - only include particles with peak counts in this range
        e.g., (2, 3) for particles with 2 or 3 peaks
        e.g., (1, 1) for particles with exactly 1 peak
    bin_edges : list or None
        Custom bin edges. If None, creates uniform bins using bin_size
    bin_size : float
        Size of bins in nm (used if bin_edges is None)
    wavelength_range : tuple
        (min, max) wavelength range for binning (used if bin_edges is None)
    use_first_peak : bool
        If True, use wavelength-sorted first peak for binning
        If False, use all peaks (particle can be in multiple bins)
    plot_overview : bool
        Whether to create overview plots
    figsize : tuple
        Figure size
    
    Returns:
    --------
    grouped_particles : dict
        Dictionary with binned particles and statistics
    """
    
    print(f"\n分析 {peak_type} 激光的DF峰...")
    print(f"只包含有 {peak_count_range[0]} 到 {peak_count_range[1]} 个峰的粒子")
    
    # Create bins if not provided
    if bin_edges is None:
        bin_edges = np.arange(wavelength_range[0], wavelength_range[1] + bin_size, bin_size)
    else:
        bin_edges = np.array(bin_edges)
    
    # Initialize data structures
    particle_classifications = {}
    all_peaks = []
    filtered_particle_count = 0
    total_particle_count = 0
    
    # Classify each particle
    for particle_name, particle_data in filtered_particles.items():
        total_particle_count += 1
        
        if 'df_peaks' in particle_data and peak_type in particle_data['df_peaks']:
            peaks = particle_data['df_peaks'][peak_type].get('all_wavelengths', [])
            n_peaks = len(peaks)
            
            # Filter by peak count
            if peak_count_range[0] <= n_peaks <= peak_count_range[1]:
                filtered_particle_count += 1
                
                # Sort peaks by wavelength
                sorted_peaks = sorted(peaks) if peaks else []
                
                # Determine which peak to use for binning
                binning_peak = sorted_peaks[0] if sorted_peaks and use_first_peak else None
                
                # Store classification
                particle_classifications[particle_name] = {
                    'peaks': peaks,
                    'sorted_peaks': sorted_peaks,
                    'n_peaks': n_peaks,
                    'binning_peak': binning_peak,
                    'bin_indices': []
                }
                
                if use_first_peak and binning_peak is not None:
                    # Only use first peak for binning
                    bin_idx = np.digitize(binning_peak, bin_edges) - 1
                    if 0 <= bin_idx < len(bin_edges) - 1:
                        particle_classifications[particle_name]['bin_indices'].append(bin_idx)
                        all_peaks.append(binning_peak)
                else:
                    # Use all peaks for binning
                    for peak in sorted_peaks:
                        bin_idx = np.digitize(peak, bin_edges) - 1
                        if 0 <= bin_idx < len(bin_edges) - 1:
                            particle_classifications[particle_name]['bin_indices'].append(bin_idx)
                            all_peaks.append(peak)
    
    print(f"总粒子数: {total_particle_count}")
    print(f"符合峰数条件的粒子数: {filtered_particle_count}")
    
    # Create bin labels
    bin_labels = [f'{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}nm' for i in range(len(bin_edges)-1)]
    
    # Group particles by their characteristics
    grouped_particles = {
        'by_bin': {label: [] for label in bin_labels},
        'by_peak_count': {},
        'statistics': {
            'total_particles': total_particle_count,
            'filtered_particles': filtered_particle_count,
            'particles_with_peaks': len(particle_classifications),
            'bin_edges': bin_edges,
            'bin_labels': bin_labels,
            'peak_type': peak_type,
            'peak_count_range': peak_count_range,
            'use_first_peak': use_first_peak
        }
    }
    
    # Group particles
    for particle_name, info in particle_classifications.items():
        # Group by peak count
        n_peaks = info['n_peaks']
        if n_peaks not in grouped_particles['by_peak_count']:
            grouped_particles['by_peak_count'][n_peaks] = []
        grouped_particles['by_peak_count'][n_peaks].append(particle_name)
        
        # Group by bin (using binning peak)
        if use_first_peak and info['binning_peak'] is not None:
            bin_idx = np.digitize(info['binning_peak'], bin_edges) - 1
            if 0 <= bin_idx < len(bin_labels):
                grouped_particles['by_bin'][bin_labels[bin_idx]].append(particle_name)
        elif not use_first_peak:
            # Particle can be in multiple bins
            for peak in info['sorted_peaks']:
                bin_idx = np.digitize(peak, bin_edges) - 1
                if 0 <= bin_idx < len(bin_labels):
                    if particle_name not in grouped_particles['by_bin'][bin_labels[bin_idx]]:
                        grouped_particles['by_bin'][bin_labels[bin_idx]].append(particle_name)
    
    # Store full particle data for easy access
    grouped_particles['particle_data'] = filtered_particles
    grouped_particles['particle_classifications'] = particle_classifications
    
    # Print bin statistics
    print("\n各bin中的粒子数:")
    for bin_label, particles in grouped_particles['by_bin'].items():
        if particles:
            print(f"{bin_label}: {len(particles)} 个粒子")
    
    # Create overview plots if requested
    if plot_overview:
        fig = create_binning_overview(grouped_particles, all_peaks, figsize)
        return grouped_particles, fig
    
    return grouped_particles

def create_binning_overview(grouped_particles, all_peaks, figsize=(16, 10)):
    """Create overview visualization of the binning results"""
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 1.2])
    
    peak_type = grouped_particles['statistics']['peak_type']
    peak_range = grouped_particles['statistics']['peak_count_range']
    use_first = grouped_particles['statistics']['use_first_peak']
    
    title_text = f'Particle Binning Overview (Using {peak_type.upper()} laser DF peaks)\n'
    title_text += f'Peak count filter: {peak_range[0]}-{peak_range[1]} peaks, '
    title_text += f'Binning by: {"first peak (wavelength sorted)" if use_first else "all peaks"}'
    fig.suptitle(title_text, fontsize=16, fontweight='bold')
    
    # 1. Peak distribution histogram
    ax1 = fig.add_subplot(gs[0, :2])
    if all_peaks:
        bin_edges = grouped_particles['statistics']['bin_edges']
        counts, _, patches = ax1.hist(all_peaks, bins=bin_edges, color='skyblue', 
                                     edgecolor='black', alpha=0.7)
        
        # Highlight bins with data
        for i, count in enumerate(counts):
            if count > 0:
                patches[i].set_facecolor('darkblue')
                patches[i].set_alpha(0.8)
        
        ax1.set_xlabel('Wavelength (nm)', fontsize=12)
        ax1.set_ylabel('Number of peaks', fontsize=12)
        binning_type = "First Peaks" if use_first else "All Peaks"
        ax1.set_title(f'Distribution of {binning_type} ({peak_type})', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Add mean line
        ax1.axvline(np.mean(all_peaks), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(all_peaks):.1f} nm')
        ax1.legend()
    
    # 2. Peak count distribution (within selected range)
    ax2 = fig.add_subplot(gs[0, 2])
    peak_counts = grouped_particles['by_peak_count']
    if peak_counts:
        x_counts = sorted(peak_counts.keys())
        y_counts = [len(peak_counts[k]) for k in x_counts]
        
        bars = ax2.bar(x_counts, y_counts, color='lightcoral', edgecolor='black', alpha=0.7)
        
        # Add value labels
        for bar, count in zip(bars, y_counts):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom', fontsize=10)
        
        ax2.set_xlabel('Number of peaks', fontsize=12)
        ax2.set_ylabel('Number of particles', fontsize=12)
        ax2.set_title(f'Particles by Peak Count\n(Range: {peak_range[0]}-{peak_range[1]})', fontsize=14)
        ax2.set_xticks(x_counts)
        ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Particles per wavelength bin
    ax3 = fig.add_subplot(gs[1, :])
    bin_labels = grouped_particles['statistics']['bin_labels']
    particles_per_bin = [len(grouped_particles['by_bin'][label]) for label in bin_labels]
    
    x_pos = np.arange(len(bin_labels))
    bars = ax3.bar(x_pos, particles_per_bin, color='lightgreen', edgecolor='black', alpha=0.7)
    
    # Highlight non-empty bins
    for i, (bar, count) in enumerate(zip(bars, particles_per_bin)):
        if count > 0:
            bar.set_facecolor('darkgreen')
            bar.set_alpha(0.8)
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom', fontsize=10)
    
    ax3.set_xlabel('Wavelength bins', fontsize=12)
    ax3.set_ylabel('Number of particles', fontsize=12)
    ax3.set_title('Particles per Wavelength Bin', fontsize=14)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bin_labels, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Detailed particle information table
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')
    
    # Create summary table
    summary_text = "Summary Statistics:\n" + "="*50 + "\n"
    summary_text += f"Total particles analyzed: {grouped_particles['statistics']['total_particles']}\n"
    summary_text += f"Particles matching peak count criteria: {grouped_particles['statistics']['filtered_particles']}\n"
    summary_text += f"Peak count range: {peak_range[0]}-{peak_range[1]} peaks\n"
    summary_text += f"Binning method: {'First peak only' if use_first else 'All peaks'}\n"
    summary_text += f"Number of bins with particles: {sum(1 for count in particles_per_bin if count > 0)}\n\n"
    
    # Add bin details
    summary_text += "Non-empty bins:\n" + "-"*30 + "\n"
    for bin_label, particles in grouped_particles['by_bin'].items():
        if particles:
            summary_text += f"{bin_label}: {len(particles)} particles\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
             fontsize=11, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    return fig


def bin_particles_by_peak_intensity(filtered_particles, 
                                   peak_type='before',  # 'before' or 'after'
                                   peak_count_range=(1, 10),  # (min, max) number of peaks to include
                                   bin_edges=None,      # e.g., [650, 660, 670, 680, 690, 700, 750]
                                   bin_size=10,         # Used if bin_edges is None
                                   wavelength_range=(650, 750),  # Used if bin_edges is None
                                   binning_method='highest_intensity',  # 'highest_intensity', 'first_peak', 'all_peaks'
                                   plot_overview=True,
                                   figsize=(16, 10)):
    """
    Bin particles based on their DF peak characteristics with peak count filtering
    
    Parameters:
    -----------
    filtered_particles : dict
        Dictionary containing particle data
    peak_type : str
        'before' or 'after' - which DF peaks to use
    peak_count_range : tuple
        (min, max) - only include particles with peak counts in this range
        e.g., (2, 3) for particles with 2 or 3 peaks
        e.g., (1, 1) for particles with exactly 1 peak
    bin_edges : list or None
        Custom bin edges. If None, creates uniform bins using bin_size
    bin_size : float
        Size of bins in nm (used if bin_edges is None)
    wavelength_range : tuple
        (min, max) wavelength range for binning (used if bin_edges is None)
    binning_method : str
        'highest_intensity' - use peak with highest intensity for binning
        'first_peak' - use wavelength-sorted first peak for binning
        'all_peaks' - use all peaks (particle can be in multiple bins)
    plot_overview : bool
        Whether to create overview plots
    figsize : tuple
        Figure size
    
    Returns:
    --------
    grouped_particles : dict
        Dictionary with binned particles and statistics
    """
    
    print(f"\n分析 {peak_type} 激光的DF峰...")
    print(f"只包含有 {peak_count_range[0]} 到 {peak_count_range[1]} 个峰的粒子")
    print(f"Binning方法: {binning_method}")
    
    # Create bins if not provided
    if bin_edges is None:
        bin_edges = np.arange(wavelength_range[0], wavelength_range[1] + bin_size, bin_size)
    else:
        bin_edges = np.array(bin_edges)
    
    # Initialize data structures
    particle_classifications = {}
    all_binning_peaks = []  # Only peaks used for binning
    filtered_particle_count = 0
    total_particle_count = 0
    
    # Classify each particle
    for particle_name, particle_data in filtered_particles.items():
        total_particle_count += 1
        
        if 'df_peaks' in particle_data and peak_type in particle_data['df_peaks']:
            peaks = particle_data['df_peaks'][peak_type].get('all_wavelengths', [])
            n_peaks = len(peaks)
            
            # Filter by peak count
            if peak_count_range[0] <= n_peaks <= peak_count_range[1]:
                filtered_particle_count += 1
                
                # Sort peaks by wavelength
                sorted_peaks = sorted(peaks) if peaks else []
                
                # Get peak intensities if using highest intensity method
                peak_intensities = {}
                highest_intensity_peak = None
                highest_intensity = -np.inf
                
                if binning_method == 'highest_intensity' and peaks:
                    # Get the actual spectrum
                    df_key = f'df_{peak_type}'
                    df_spectrum = particle_data.get(df_key, None)
                    df_wavelengths = particle_data.get('df_wavelengths', None)
                    
                    if df_spectrum is not None and df_wavelengths is not None:
                        # Find intensity at each peak wavelength
                        for peak_wl in peaks:
                            # Find closest wavelength index
                            idx = np.argmin(np.abs(df_wavelengths - peak_wl))
                            intensity = df_spectrum[idx]
                            peak_intensities[peak_wl] = intensity
                            
                            if intensity > highest_intensity:
                                highest_intensity = intensity
                                highest_intensity_peak = peak_wl
                
                # Determine which peak to use for binning
                if binning_method == 'highest_intensity':
                    binning_peak = highest_intensity_peak
                elif binning_method == 'first_peak':
                    binning_peak = sorted_peaks[0] if sorted_peaks else None
                else:  # all_peaks
                    binning_peak = None
                
                # Store classification
                particle_classifications[particle_name] = {
                    'peaks': peaks,
                    'sorted_peaks': sorted_peaks,
                    'n_peaks': n_peaks,
                    'peak_intensities': peak_intensities,
                    'highest_intensity_peak': highest_intensity_peak,
                    'highest_intensity': highest_intensity,
                    'binning_peak': binning_peak,
                    'bin_indices': []
                }
                
                if binning_method in ['highest_intensity', 'first_peak'] and binning_peak is not None:
                    # Only use selected peak for binning
                    bin_idx = np.digitize(binning_peak, bin_edges) - 1
                    if 0 <= bin_idx < len(bin_edges) - 1:
                        particle_classifications[particle_name]['bin_indices'].append(bin_idx)
                        all_binning_peaks.append(binning_peak)
                elif binning_method == 'all_peaks':
                    # Use all peaks for binning
                    for peak in sorted_peaks:
                        bin_idx = np.digitize(peak, bin_edges) - 1
                        if 0 <= bin_idx < len(bin_edges) - 1:
                            particle_classifications[particle_name]['bin_indices'].append(bin_idx)
                            all_binning_peaks.append(peak)
    
    print(f"总粒子数: {total_particle_count}")
    print(f"符合峰数条件的粒子数: {filtered_particle_count}")
    
    # Create bin labels
    bin_labels = [f'{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}nm' for i in range(len(bin_edges)-1)]
    
    # Group particles by their characteristics
    grouped_particles = {
        'by_bin': {label: [] for label in bin_labels},
        'by_peak_count': {},
        'statistics': {
            'total_particles': total_particle_count,
            'filtered_particles': filtered_particle_count,
            'particles_with_peaks': len(particle_classifications),
            'bin_edges': bin_edges,
            'bin_labels': bin_labels,
            'peak_type': peak_type,
            'peak_count_range': peak_count_range,
            'binning_method': binning_method
        }
    }
    
    # Group particles
    for particle_name, info in particle_classifications.items():
        # Group by peak count
        n_peaks = info['n_peaks']
        if n_peaks not in grouped_particles['by_peak_count']:
            grouped_particles['by_peak_count'][n_peaks] = []
        grouped_particles['by_peak_count'][n_peaks].append(particle_name)
        
        # Group by bin
        if binning_method in ['highest_intensity', 'first_peak'] and info['binning_peak'] is not None:
            bin_idx = np.digitize(info['binning_peak'], bin_edges) - 1
            if 0 <= bin_idx < len(bin_labels):
                grouped_particles['by_bin'][bin_labels[bin_idx]].append(particle_name)
        elif binning_method == 'all_peaks':
            # Particle can be in multiple bins
            for peak in info['sorted_peaks']:
                bin_idx = np.digitize(peak, bin_edges) - 1
                if 0 <= bin_idx < len(bin_labels):
                    if particle_name not in grouped_particles['by_bin'][bin_labels[bin_idx]]:
                        grouped_particles['by_bin'][bin_labels[bin_idx]].append(particle_name)
    
    # Store full particle data for easy access
    grouped_particles['particle_data'] = filtered_particles
    grouped_particles['particle_classifications'] = particle_classifications
    
    # Print bin statistics
    print("\n各bin中的粒子数:")
    for bin_label, particles in grouped_particles['by_bin'].items():
        if particles:
            print(f"{bin_label}: {len(particles)} 个粒子")
    
    # Create overview plots if requested
    if plot_overview:
        fig = create_binning_overview_with_intensity(grouped_particles, all_binning_peaks, figsize)
        return grouped_particles, fig
    
    return grouped_particles


def create_binning_overview_with_intensity(grouped_particles, all_binning_peaks, figsize=(16, 12)):
    """Create overview visualization of the binning results with intensity information"""
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(4, 3, figure=fig, height_ratios=[1, 1, 1, 1.2])
    
    peak_type = grouped_particles['statistics']['peak_type']
    peak_range = grouped_particles['statistics']['peak_count_range']
    binning_method = grouped_particles['statistics']['binning_method']
    
    title_text = f'Particle Binning Overview (Using {peak_type.upper()} laser DF peaks)\n'
    title_text += f'Peak count filter: {peak_range[0]}-{peak_range[1]} peaks, '
    title_text += f'Binning by: {binning_method.replace("_", " ")}'
    fig.suptitle(title_text, fontsize=16, fontweight='bold')
    
    # 1. Peak distribution histogram
    ax1 = fig.add_subplot(gs[0, :2])
    if all_binning_peaks:
        bin_edges = grouped_particles['statistics']['bin_edges']
        counts, _, patches = ax1.hist(all_binning_peaks, bins=bin_edges, color='skyblue', 
                                     edgecolor='black', alpha=0.7)
        
        # Highlight bins with data
        for i, count in enumerate(counts):
            if count > 0:
                patches[i].set_facecolor('darkblue')
                patches[i].set_alpha(0.8)
        
        ax1.set_xlabel('Wavelength (nm)', fontsize=12)
        ax1.set_ylabel('Number of particles', fontsize=12)
        binning_type = {
            'highest_intensity': 'Highest Intensity Peaks',
            'first_peak': 'First Peaks',
            'all_peaks': 'All Peaks'
        }.get(binning_method, 'Peaks')
        ax1.set_title(f'Distribution of {binning_type} ({peak_type})', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Add mean line
        ax1.axvline(np.mean(all_binning_peaks), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(all_binning_peaks):.1f} nm')
        ax1.legend()
    
    # 2. Peak count distribution (within selected range)
    ax2 = fig.add_subplot(gs[0, 2])
    peak_counts = grouped_particles['by_peak_count']
    if peak_counts:
        x_counts = sorted(peak_counts.keys())
        y_counts = [len(peak_counts[k]) for k in x_counts]
        
        bars = ax2.bar(x_counts, y_counts, color='lightcoral', edgecolor='black', alpha=0.7)
        
        # Add value labels
        for bar, count in zip(bars, y_counts):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom', fontsize=10)
        
        ax2.set_xlabel('Number of peaks', fontsize=12)
        ax2.set_ylabel('Number of particles', fontsize=12)
        ax2.set_title(f'Particles by Peak Count\n(Range: {peak_range[0]}-{peak_range[1]})', fontsize=14)
        ax2.set_xticks(x_counts)
        ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Particles per wavelength bin
    ax3 = fig.add_subplot(gs[1, :])
    bin_labels = grouped_particles['statistics']['bin_labels']
    particles_per_bin = [len(grouped_particles['by_bin'][label]) for label in bin_labels]
    
    x_pos = np.arange(len(bin_labels))
    bars = ax3.bar(x_pos, particles_per_bin, color='lightgreen', edgecolor='black', alpha=0.7)
    
    # Highlight non-empty bins
    for i, (bar, count) in enumerate(zip(bars, particles_per_bin)):
        if count > 0:
            bar.set_facecolor('darkgreen')
            bar.set_alpha(0.8)
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom', fontsize=10)
    
    ax3.set_xlabel('Wavelength bins', fontsize=12)
    ax3.set_ylabel('Number of particles', fontsize=12)
    ax3.set_title('Particles per Wavelength Bin', fontsize=14)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bin_labels, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Intensity vs wavelength scatter plot (if using highest intensity)
    ax4 = fig.add_subplot(gs[2, :])
    if binning_method == 'highest_intensity':
        wavelengths = []
        intensities = []
        colors = []
        
        for particle_name, info in grouped_particles['particle_classifications'].items():
            if info['highest_intensity_peak'] is not None:
                wavelengths.append(info['highest_intensity_peak'])
                intensities.append(info['highest_intensity'])
                # Color by number of peaks
                colors.append(info['n_peaks'])
        
        if wavelengths:
            scatter = ax4.scatter(wavelengths, intensities, c=colors, cmap='viridis', 
                                 alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
            cbar = plt.colorbar(scatter, ax=ax4)
            cbar.set_label('Number of peaks', fontsize=10)
            
            ax4.set_xlabel('Wavelength of highest intensity peak (nm)', fontsize=12)
            ax4.set_ylabel('Peak intensity', fontsize=12)
            ax4.set_title('Highest Intensity Peak Distribution', fontsize=14)
            ax4.grid(True, alpha=0.3)
            
            # Add bin boundaries
            for edge in bin_edges:
                ax4.axvline(edge, color='gray', linestyle='--', alpha=0.5, linewidth=0.5)
    else:
        ax4.axis('off')
        ax4.text(0.5, 0.5, f'Intensity plot only available for\n"highest_intensity" binning method', 
                ha='center', va='center', transform=ax4.transAxes, fontsize=14,
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    # 5. Detailed particle information table
    ax5 = fig.add_subplot(gs[3, :])
    ax5.axis('off')
    
    # Create summary table
    summary_text = "Summary Statistics:\n" + "="*50 + "\n"
    summary_text += f"Total particles analyzed: {grouped_particles['statistics']['total_particles']}\n"
    summary_text += f"Particles matching peak count criteria: {grouped_particles['statistics']['filtered_particles']}\n"
    summary_text += f"Peak count range: {peak_range[0]}-{peak_range[1]} peaks\n"
    summary_text += f"Binning method: {binning_method.replace('_', ' ')}\n"
    summary_text += f"Number of bins with particles: {sum(1 for count in particles_per_bin if count > 0)}\n\n"
    
    # Add bin details
    summary_text += "Non-empty bins:\n" + "-"*30 + "\n"
    for bin_label, particles in grouped_particles['by_bin'].items():
        if particles:
            summary_text += f"{bin_label}: {len(particles)} particles\n"
    
    ax5.text(0.1, 0.9, summary_text, transform=ax5.transAxes,
             fontsize=11, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    return fig

# Usage examples:


#自定义bins和峰数范围
'''
use_first_peak=False：用所有峰，如果一个粒子在660nm和740nm都有峰，它会同时出现在660-670nm和740-750nm两个bins中
'''
grouped_bins_by_1st_peak_no_1peak, fig = bin_particles_by_peaks(filtered_particles, 
                                     peak_type='before',
                                     peak_count_range=(2, 4),  # 2-4个峰
                                     bin_size=10, wavelength_range=(600, 750))
grouped_bins_by_1st_peak__1peak, fig = bin_particles_by_peaks(filtered_particles, 
                                     peak_type='before',
                                     peak_count_range=(0, 1),  # 2-4个峰
                                     bin_size=10, wavelength_range=(600, 750))

grouped_bins_by_intensity_2to4_peaks, fig = bin_particles_by_peak_intensity(
    filtered_particles, 
    peak_type='before',
    peak_count_range=(0, 1),  # 只要3-4个峰的粒子
    binning_method='highest_intensity'
)
#note:this function can also do bin with 1st peak, but its now separated for clarity


#%% plot average by bin


import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import matplotlib.cm as cm

def get_power_based_colors(power_values, power_sequence, use_820=True):
    """
    Generate colors based on power change direction
    
    Parameters:
    -----------
    power_values : list
        List of power values
    power_sequence : list
        Power sequence in measurement order
    use_820 : bool
        True for 820nm (purple up, orange down), False for 532nm (blue up, green down)
    
    Returns:
    --------
    colors : list
        List of colors
    direction_symbols : list
        List of direction symbols
    """
    if not power_values:
        return [], []
    
    # Choose color scheme
    if use_820:
        up_cmap = cm.Purples
        down_cmap = cm.Oranges
    else:
        up_cmap = cm.Blues
        down_cmap = cm.Greens
    
    min_power = min(power_values)
    max_power = max(power_values)
    
    colors = []
    direction_symbols = []
    
    for i, power in enumerate(power_values):
        # Determine direction
        is_ascending = True
        direction_symbol = ""
        
        if i > 0:
            prev_power = power_sequence[i - 1]
            if power > prev_power:
                is_ascending = True
                direction_symbol = " ↑"
            elif power < prev_power:
                is_ascending = False
                direction_symbol = " ↓"
            else:
                direction_symbol = " ="
        elif i == 0:
            direction_symbol = " ●"  # Starting point
        
        # Choose colormap
        colormap = up_cmap if is_ascending else down_cmap
        
        # Calculate color intensity
        if max_power > min_power:
            normalized_power = (power - min_power) / (max_power - min_power)
        else:
            normalized_power = 0.5
        
        # Map to colormap range 0.4-0.9
        color_intensity = 0.4 + 0.5 * normalized_power
        colors.append(colormap(color_intensity))
        direction_symbols.append(direction_symbol)
    
    return colors, direction_symbols


def plot_pl_spectra_by_power(grouped_particles, bin_name=None, wavelength='820', 
                           apply_noise_reduction=True, show_error_bars=True, 
                           figsize=(16, 6)):
    """
    Plot PL spectra at different powers for a specific bin
    
    Parameters:
    -----------
    grouped_particles : dict
        Output from bin_particles_by_peaks
    bin_name : str
        Name of bin (e.g., '660-670nm'). If None, uses bin with most particles
    wavelength : str
        '532' or '820' for excitation wavelength
    apply_noise_reduction : bool
        Whether to apply noise reduction
    show_error_bars : bool
        Whether to show error bars (SEM) on average spectra plot
    figsize : tuple
        Figure size (width, height)
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import numpy as np
    
    # Get bin
    if bin_name is None:
        bins = grouped_particles['by_bin']
        non_empty_bins = {k: v for k, v in bins.items() if v}
        if not non_empty_bins:
            print("No bins with particles found")
            return None
        bin_name = max(non_empty_bins.keys(), key=lambda k: len(non_empty_bins[k]))
    
    particles = grouped_particles['by_bin'].get(bin_name, [])
    if not particles:
        print(f"No particles found in bin {bin_name}")
        return None
    
    # Extract data
    particle_data = grouped_particles['particle_data']
    pl_key = f'pl_{wavelength}'
    wl_key = f'pl_{wavelength}_wavelengths'
    power_key = f'pl_{wavelength}_powers'
    
    # Collect all powers and create power index mapping
    all_powers = []
    power_indices = []
    
    for particle_name in particles:
        if particle_name in particle_data and pl_key in particle_data[particle_name]:
            powers = particle_data[particle_name][power_key]
            n_powers = len(particle_data[particle_name][pl_key])
            
            for i in range(n_powers):
                if i < len(powers):
                    power_val = powers[i]
                    if i not in power_indices:
                        power_indices.append(i)
                        all_powers.append(power_val)
    
    if not power_indices:
        print(f"No PL data found for {wavelength}nm")
        return None
    
    # Sort by power index to maintain measurement order
    sorted_indices = sorted(enumerate(power_indices), key=lambda x: x[1])
    power_indices = [x[1] for x in sorted_indices]
    all_powers = [all_powers[x[0]] for x in sorted_indices]
    
    # Get colors based on power direction
    colors, direction_symbols = get_power_based_colors(all_powers, all_powers, wavelength == '820')
    
    # Set up plot
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 16,
    })
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
    # Process each power
    power_data = {}
    
    for idx, (power_idx, power_val, color, direction) in enumerate(zip(power_indices, all_powers, colors, direction_symbols)):
        spectra = []
        wavelengths = None
        
        # Collect spectra at this power
        for particle_name in particles:
            if particle_name in particle_data and pl_key in particle_data[particle_name]:
                pl_spectra = particle_data[particle_name][pl_key]
                if power_idx < len(pl_spectra):
                    spectrum = pl_spectra[power_idx]
                    if wavelengths is None:
                        wavelengths = particle_data[particle_name][wl_key]
                    
                    # Apply noise reduction if requested
                    if apply_noise_reduction:
                        spectrum = reduceNoise(spectrum, factor=10)
                    
                    spectra.append(spectrum)
        
        if spectra and wavelengths is not None:
            power_data[power_idx] = {
                'spectra': spectra,
                'wavelengths': wavelengths,
                'power': power_val,
                'color': color,
                'direction': direction
            }
            
            # Plot individual spectra (semi-transparent)
            for spectrum in spectra:
                ax1.plot(wavelengths, spectrum, color=color, alpha=0.3, linewidth=1.2)
            
            # Plot one representative spectrum for legend
            label = f'{power_val:.1f} µW{direction} (n={len(spectra)})'
            ax1.plot(wavelengths, spectra[0], color=color, alpha=0.8, linewidth=2.5, label=label)
            
            # Plot average spectrum
            mean_spectrum = np.mean(spectra, axis=0)
            
            if show_error_bars:
                # Calculate SEM and plot with error bars
                sem_spectrum = np.std(spectra, axis=0) / np.sqrt(len(spectra))
                ax2.plot(wavelengths, mean_spectrum, color=color, linewidth=3, label=label)
                ax2.fill_between(wavelengths, 
                               mean_spectrum - sem_spectrum, 
                               mean_spectrum + sem_spectrum,
                               color=color, alpha=0.2)
            else:
                # Plot just the mean without error bars
                ax2.plot(wavelengths, mean_spectrum, color=color, linewidth=3, label=label)
    
    # Customize plots
    title_prefix = f'{wavelength}nm'
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('PL Intensity (cts/mW/s)')
    ax1.set_title(f'{title_prefix} Individual Spectra in {bin_name} Bin')
    ax1.set_xlim(600, 700)
    ax1.tick_params(direction='in', which='both', top=True, right=True)
    
    # Legend with color scheme info
    if wavelength == '820':
        legend_title = 'Laser Power\n(Purple↑ Orange↓)'
    else:
        legend_title = 'Laser Power\n(Blue↑ Green↓)'
    
    ax1.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylabel('PL Intensity (cts/mW/s)')
    
    # Update title based on error bar setting
    if show_error_bars:
        ax2.set_title(f'{title_prefix} Average Spectra at Different Powers (with SEM)\n{bin_name} Bin')
    else:
        ax2.set_title(f'{title_prefix} Average Spectra at Different Powers\n{bin_name} Bin')
    
    ax2.set_xlim(600, 700)
    ax2.legend(title=legend_title, fontsize=10)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    
    plt.tight_layout()
    
    # Print statistics
    print(f"\n{title_prefix} {bin_name} bin power dependence statistics:")
    print(f"Error bars: {'Enabled' if show_error_bars else 'Disabled'}")
    print("-" * 50)
    for power_idx in power_indices:
        if power_idx in power_data:
            data = power_data[power_idx]
            n_spectra = len(data['spectra'])
            power_val = data['power']
            direction = data['direction']
            print(f"Power {power_val:.1f} µW{direction}: {n_spectra} spectra")
    
    return fig


def plot_multiple_bins_comparison(grouped_particles, bin_names, power_index=0, 
                                wavelength='820', apply_noise_reduction=True, 
                                show_error_bars=True, error_bar_mode='sem',
                                figsize=(16, 6)):
    """
    Compare PL spectra from multiple bins at a specific power
    
    Parameters:
    -----------
    grouped_particles : dict
        Output from bin_particles_by_peaks
    bin_names : list
        List of bin names to compare (e.g., ['660-670nm', '670-680nm'])
    power_index : int
        Power index to use
    wavelength : str
        '532' or '820' for excitation wavelength
    apply_noise_reduction : bool
        Whether to apply noise reduction
    show_error_bars : bool
        Whether to show error bars on average spectra
    error_bar_mode : str
        'sem' - standard error of mean
        'std' - standard deviation
        'minmax' - min/max range
    figsize : tuple
        Figure size (width, height)
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    if len(bin_names) < 2:
        print("Error: Need at least 2 bins for comparison")
        return None
    
    # Verify bins exist
    valid_bins = []
    bin_centers = []
    
    for bin_name in bin_names:
        if bin_name in grouped_particles['by_bin'] and grouped_particles['by_bin'][bin_name]:
            valid_bins.append(bin_name)
            # Extract center wavelength from bin name
            center = float(bin_name.split('-')[0]) + 5  # Approximate center
            bin_centers.append(center)
        else:
            print(f"Warning: Bin {bin_name} not found or empty")
    
    if len(valid_bins) < 2:
        print("Error: Less than 2 valid bins found")
        return None
    
    print(f"Comparing bins: {', '.join(valid_bins)} at power index {power_index}")
    
    # Create color mapping based on bin centers
    min_center = min(bin_centers)
    max_center = max(bin_centers)
    
    def get_bin_color(center):
        if max_center > min_center:
            normalized = (center - min_center) / (max_center - min_center)
        else:
            normalized = 0.5
        return plt.cm.plasma(0.2 + 0.7 * normalized)
    
    # Set up plot
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 14,
    })
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
    # Extract data
    particle_data = grouped_particles['particle_data']
    pl_key = f'pl_{wavelength}'
    wl_key = f'pl_{wavelength}_wavelengths'
    power_key = f'pl_{wavelength}_powers'
    
    bins_data = {}
    power_value = None
    
    # Process each bin
    for bin_name, bin_center in zip(valid_bins, bin_centers):
        color = get_bin_color(bin_center)
        particles = grouped_particles['by_bin'][bin_name]
        
        spectra = []
        wavelengths = None
        
        for particle_name in particles:
            if particle_name in particle_data and pl_key in particle_data[particle_name]:
                pl_spectra = particle_data[particle_name][pl_key]
                if power_index < len(pl_spectra):
                    spectrum = pl_spectra[power_index]
                    
                    if wavelengths is None:
                        wavelengths = particle_data[particle_name][wl_key]
                    
                    # Get power value
                    if power_value is None and power_index < len(particle_data[particle_name][power_key]):
                        power_value = particle_data[particle_name][power_key][power_index]
                    
                    # Apply noise reduction if requested
                    if apply_noise_reduction:
                        spectrum = reduceNoise(spectrum, factor=10)
                    
                    spectra.append(spectrum)
        
        if spectra and wavelengths is not None:
            bins_data[bin_name] = {
                'spectra': spectra,
                'wavelengths': wavelengths,
                'color': color,
                'center': bin_center
            }
            
            # Plot individual spectra
            for spectrum in spectra:
                ax1.plot(wavelengths, spectrum, color=color, alpha=0.15, linewidth=1.2)
            
            # Plot representative spectrum for legend
            ax1.plot(wavelengths, spectra[0], color=color, alpha=0.8, linewidth=2.5,
                    label=f'{bin_name} (n={len(spectra)})')
            
            # Calculate statistics
            spectra_array = np.array(spectra)
            mean_spectrum = np.mean(spectra_array, axis=0)
            
            # Plot average spectrum
            ax2.plot(wavelengths, mean_spectrum, color=color, linewidth=3,
                    label=f'{bin_name} (n={len(spectra)})')
            
            # Add error bars if requested
            if show_error_bars and len(spectra) > 1:
                if error_bar_mode == 'sem':
                    error = np.std(spectra_array, axis=0) / np.sqrt(len(spectra))
                    ax2.fill_between(wavelengths,
                                   mean_spectrum - error,
                                   mean_spectrum + error,
                                   color=color, alpha=0.2)
                
                elif error_bar_mode == 'std':
                    error = np.std(spectra_array, axis=0)
                    ax2.fill_between(wavelengths,
                                   mean_spectrum - error,
                                   mean_spectrum + error,
                                   color=color, alpha=0.2)
                
                elif error_bar_mode == 'minmax':
                    min_spectrum = np.min(spectra_array, axis=0)
                    max_spectrum = np.max(spectra_array, axis=0)
                    ax2.fill_between(wavelengths,
                                   min_spectrum,
                                   max_spectrum,
                                   color=color, alpha=0.2)
    
    # Customize plots
    power_str = f'{power_value:.1f} µW' if power_value is not None else f'Index {power_index}'
    title_prefix = f'{wavelength}nm'
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('PL Intensity (cts/mW/s)')
    ax1.set_title(f'{title_prefix} Individual Spectra\nPower: {power_str}')
    ax1.set_xlim(600, 700)
    ax1.legend(title='DF Bins')
    ax1.tick_params(direction='in', which='both', top=True, right=True)
    
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylabel('PL Intensity (cts/mW/s)')
    
    # Update title based on error bar setting
    if show_error_bars:
        error_descriptions = {
            'sem': ' (Mean ± SEM)',
            'std': ' (Mean ± Std Dev)',
            'minmax': ' (Mean with Min/Max)'
        }
        legend_title = f'DF Bins{error_descriptions.get(error_bar_mode, "")}'
        title_suffix = error_descriptions.get(error_bar_mode, '')
    else:
        legend_title = 'DF Bins'
        title_suffix = ''
    
    ax2.set_title(f'{title_prefix} Average Spectra Comparison{title_suffix}\nPower: {power_str}')
    ax2.set_xlim(600, 700)
    ax2.legend(title=legend_title)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    
    plt.tight_layout()
    
    # Print statistics
    print(f"\n{title_prefix} multi-bin comparison (power index {power_index}, {power_str}):")
    print(f"Error bars: {'Enabled' if show_error_bars else 'Disabled'}", end='')
    if show_error_bars:
        print(f" (mode: {error_bar_mode})")
    else:
        print()
    print("=" * 70)
    
    for bin_name, data in sorted(bins_data.items(), key=lambda x: x[1]['center']):
        spectra = data['spectra']
        if len(spectra) > 0:
            mean_spectrum = np.mean(spectra, axis=0)
            max_intensity = np.max(mean_spectrum)
            max_wavelength = data['wavelengths'][np.argmax(mean_spectrum)]
            print(f"{bin_name} (center: {data['center']:.1f}nm): {len(spectra)} spectra, "
                  f"peak {max_intensity:.2e} @ {max_wavelength:.1f}nm")
    
    return fig



def correct_baseline(spectrum, wavelengths, method='robust', percentile=5):
    """
    Correct baseline of spectrum with more robust methods
    
    Parameters:
    -----------
    spectrum : array
        Intensity values
    wavelengths : array
        Wavelength values
    method : str
        'robust' - robust baseline estimation (recommended)
        'percentile' - use lower percentile as baseline
        'endpoints' - use average of endpoints
        'polynomial' - fit polynomial to edges
        'minimum' - subtract minimum value
    percentile : float
        Percentile to use for baseline estimation
    """
    if method == 'robust':
        # More robust baseline estimation
        # 1. Find regions with minimal signal (likely baseline)
        window_size = max(5, len(spectrum) // 50)
        min_values = []
        
        for i in range(0, len(spectrum) - window_size, window_size // 2):
            window = spectrum[i:i + window_size]
            min_values.append(np.percentile(window, 10))
        
        # 2. Use median of minimum values as baseline
        if min_values:
            baseline = np.median(min_values)
        else:
            baseline = np.percentile(spectrum, percentile)
        
        corrected = spectrum - baseline
    
    elif method == 'percentile':
        # Use lower percentile of spectrum as baseline
        baseline = np.percentile(spectrum, percentile)
        corrected = spectrum - baseline
    
    elif method == 'endpoints':
        # Use average of first and last few points
        n_points = max(5, len(spectrum) // 20)
        baseline = np.mean([np.mean(spectrum[:n_points]), np.mean(spectrum[-n_points:])])
        corrected = spectrum - baseline
    
    elif method == 'polynomial':
        # Fit polynomial to edge regions
        n_edge = max(10, len(spectrum) // 10)
        edge_indices = np.concatenate([np.arange(n_edge), np.arange(len(spectrum)-n_edge, len(spectrum))])
        edge_x = wavelengths[edge_indices]
        edge_y = spectrum[edge_indices]
        
        # Fit 1st order polynomial
        coeffs = np.polyfit(edge_x, edge_y, 1)
        baseline = np.polyval(coeffs, wavelengths)
        corrected = spectrum - baseline
    
    elif method == 'minimum':
        # Simple minimum subtraction
        baseline = np.min(spectrum)
        corrected = spectrum - baseline
    
    else:
        corrected = spectrum
        baseline = 0
    
    # Ensure no negative values after correction
    corrected = np.maximum(corrected, 0)
    
    # Return both corrected spectrum and baseline for debugging
    return corrected, baseline


def analyze_power_dependence_by_bin(grouped_particles, bin_names=None, wavelength='820',
                                  figsize=(12, 8), baseline_correction='robust',
                                  integration_range=None, debug=False,
                                  show_individual=True, show_average=True,
                                  individual_alpha=0.3, average_alpha=1.0):
    """
    Analyze power dependence of PL for different bins
    
    Parameters:
    -----------
    grouped_particles : dict
        Output from bin_particles_by_peaks
    bin_names : list or None
        List of bin names to analyze. If None, uses bins with most particles
    wavelength : str
        '532' or '820' for excitation wavelength
    baseline_correction : str or None
        'robust', 'percentile', 'endpoints', 'polynomial', 'minimum', or None
    integration_range : tuple or None
        (min_wavelength, max_wavelength) to integrate over specific range
    debug : bool
        Print debug information
    show_individual : bool
        Whether to show individual particle traces
    show_average : bool
        Whether to show average traces
    individual_alpha : float
        Transparency for individual traces (0-1)
    average_alpha : float
        Transparency for average traces (0-1)
    """
    # Select bins
    if bin_names is None:
        bins = grouped_particles['by_bin']
        non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
        non_empty_bins.sort(key=lambda x: x[1], reverse=True)
        bin_names = [b[0] for b in non_empty_bins[:4]]  # Top 4 bins
    
    if not bin_names:
        print("No bins with particles found")
        return None
    
    if debug:
        print(f"Analyzing bins: {bin_names}")
    
    # Extract data
    particle_data = grouped_particles['particle_data']
    pl_key = f'pl_{wavelength}'
    wl_key = f'pl_{wavelength}_wavelengths'
    power_key = f'pl_{wavelength}_powers'
    
    # Set up plot
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    # Color map for bins
    colors = plt.cm.viridis(np.linspace(0, 1, len(bin_names)))
    
    # Track baselines for debugging
    all_baselines = []
    total_data_points = 0
    
    for bin_idx, (bin_name, color) in enumerate(zip(bin_names, colors)):
        particles = grouped_particles['by_bin'][bin_name]
        
        if debug:
            print(f"\nProcessing {bin_name} with {len(particles)} particles")
        
        # Collect power dependence data
        all_powers = []
        all_intensities = []
        all_peak_positions = []
        all_max_intensities = []
        
        particles_with_data = 0
        
        for particle_name in particles:
            if particle_name in particle_data and pl_key in particle_data[particle_name]:
                powers = particle_data[particle_name][power_key]
                spectra = particle_data[particle_name][pl_key]
                wavelengths = particle_data[particle_name][wl_key]
                
                if debug and particles_with_data < 2:  # Debug first 2 particles
                    print(f"  {particle_name}: {len(spectra)} spectra, powers: {powers[:3]}...")
                
                particle_intensities = []
                particle_positions = []
                particle_max_intensities = []
                
                for i, spectrum in enumerate(spectra):
                    if i < len(powers):
                        # Apply baseline correction if requested
                        if baseline_correction:
                            corrected_spectrum, baseline = correct_baseline(spectrum, wavelengths, 
                                                                          method=baseline_correction)
                            all_baselines.append(baseline)
                        else:
                            corrected_spectrum = spectrum
                            # Shift spectrum to ensure positive values
                            min_val = np.min(spectrum)
                            if min_val < 0:
                                corrected_spectrum = spectrum - min_val
                        
                        # Apply integration range if specified
                        if integration_range:
                            mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
                            wl_integration = wavelengths[mask]
                            spec_integration = corrected_spectrum[mask]
                        else:
                            wl_integration = wavelengths
                            spec_integration = corrected_spectrum
                        
                        # Calculate integrated intensity
                        if len(spec_integration) > 1:
                            # Check if wavelengths are in descending order
                            if wl_integration[0] > wl_integration[-1]:
                                # Reverse arrays for proper integration
                                integrated = np.trapz(spec_integration[::-1], wl_integration[::-1])
                            else:
                                integrated = np.trapz(spec_integration, wl_integration)
                            
                            # Ensure positive result (integration should always be positive for positive function)
                            integrated = abs(integrated)
                        else:
                            integrated = 0
                        
                        particle_intensities.append(integrated)
                        
                        # Find peak position and max intensity
                        if len(corrected_spectrum) > 0:
                            # Apply integration range mask to find peak within the range
                            if integration_range:
                                peak_mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
                                if np.any(peak_mask):
                                    masked_spectrum = corrected_spectrum[peak_mask]
                                    masked_wavelengths = wavelengths[peak_mask]
                                    peak_idx_in_mask = np.argmax(masked_spectrum)
                                    peak_pos = masked_wavelengths[peak_idx_in_mask]
                                    max_intensity = masked_spectrum[peak_idx_in_mask]
                                else:
                                    # Fallback to full spectrum
                                    peak_idx = np.argmax(corrected_spectrum)
                                    peak_pos = wavelengths[peak_idx]
                                    max_intensity = corrected_spectrum[peak_idx]
                            else:
                                peak_idx = np.argmax(corrected_spectrum)
                                peak_pos = wavelengths[peak_idx]
                                max_intensity = corrected_spectrum[peak_idx]
                        else:
                            peak_pos = wavelengths[0] if len(wavelengths) > 0 else 0
                            max_intensity = 0
                        
                        particle_positions.append(peak_pos)
                        particle_max_intensities.append(max_intensity)
                
                if particle_intensities:  # 移除了positive检查，允许所有数据
                    all_powers.append(powers[:len(particle_intensities)])
                    all_intensities.append(particle_intensities)
                    all_peak_positions.append(particle_positions)
                    all_max_intensities.append(particle_max_intensities)
                    particles_with_data += 1
        
        if debug:
            print(f"  Found data for {particles_with_data} particles")
            print(f"  Total power points: {sum(len(p) for p in all_powers)}")
        
        total_data_points += particles_with_data
        
        # Plot power dependence for this bin
        if all_powers:
            # 1. Integrated intensity vs power
            ax = axes[0]
            
            # Plot individual traces if requested
            if show_individual:
                for powers, intensities in zip(all_powers, all_intensities):
                    ax.plot(powers, intensities, 'o-', color=color, alpha=individual_alpha, markersize=4)
            
            # Calculate and plot average if requested
            if show_average:
                # Average by power index (not power value)
                max_len = max(len(p) for p in all_powers)
                avg_powers = []
                avg_intensities = []
                sem_intensities = []
                
                for i in range(max_len):
                    powers_at_i = [p[i] for p in all_powers if i < len(p)]
                    intensities_at_i = [ints[i] for ints in all_intensities if i < len(ints)]
                    
                    if powers_at_i and intensities_at_i:
                        avg_powers.append(np.mean(powers_at_i))
                        avg_intensities.append(np.mean(intensities_at_i))
                        sem_intensities.append(np.std(intensities_at_i) / np.sqrt(len(intensities_at_i)))
                
                # Plot average with error bars
                ax.errorbar(avg_powers, avg_intensities, yerr=sem_intensities,
                           fmt='o-', color=color, linewidth=2, markersize=8, 
                           capsize=5, label=bin_name, alpha=average_alpha)
            elif show_individual:
                # If not showing average but showing individual, add label to one trace
                ax.plot([], [], 'o-', color=color, label=bin_name)  # Empty plot for legend
            
            # 2. Peak position vs power
            ax = axes[1]
            if show_individual:
                for powers, positions in zip(all_powers, all_peak_positions):
                    ax.plot(powers, positions, 'o-', color=color, alpha=individual_alpha, markersize=4)
            
            if show_average and 'avg_powers' in locals():
                # Average peak positions
                avg_positions = []
                for i in range(max_len):
                    positions_at_i = [pos[i] for pos in all_peak_positions if i < len(pos)]
                    if positions_at_i:
                        avg_positions.append(np.mean(positions_at_i))
                
                if avg_positions:
                    ax.plot(avg_powers, avg_positions, 'o-', color=color, linewidth=2,
                           markersize=8, label=bin_name, alpha=average_alpha)
            
            # 3. Max intensity vs power (log-log)
            ax = axes[2]
            
            # Plot individual traces if requested
            if show_individual:
                for powers, max_ints in zip(all_powers, all_max_intensities):
                    # Only plot positive values in log-log
                    valid_indices = [i for i, (p, m) in enumerate(zip(powers, max_ints)) if p > 0 and m > 0]
                    if valid_indices:
                        valid_powers = [powers[i] for i in valid_indices]
                        valid_max_ints = [max_ints[i] for i in valid_indices]
                        ax.loglog(valid_powers, valid_max_ints, 'o-', color=color, alpha=individual_alpha, markersize=4)
            
            # Calculate and plot average if requested
            if show_average and 'avg_powers' in locals():
                # Average max intensity
                avg_max_intensities = []
                for i in range(max_len):
                    max_ints_at_i = [m[i] for m in all_max_intensities if i < len(m)]
                    if max_ints_at_i:
                        avg_max_intensities.append(np.mean(max_ints_at_i))
                
                # Plot average in log-log
                valid_avg_indices = [i for i, (p, m) in enumerate(zip(avg_powers, avg_max_intensities)) 
                                   if p > 0 and m > 0]
                if valid_avg_indices:
                    valid_avg_powers = [avg_powers[i] for i in valid_avg_indices]
                    valid_avg_max_ints = [avg_max_intensities[i] for i in valid_avg_indices]
                    ax.loglog(valid_avg_powers, valid_avg_max_ints, 'o-', color=color, 
                             linewidth=2, markersize=8, label=bin_name, alpha=average_alpha)
            elif show_individual and not show_average:
                # Add label for legend
                ax.loglog([], [], 'o-', color=color, label=bin_name)
    
    # Customize plots
    title_prefix = f'{wavelength}nm'
    
    axes[0].set_xlabel('Power (µW)')
    axes[0].set_ylabel('Integrated PL Intensity')
    axes[0].set_title(f'{title_prefix} Integrated Intensity vs Power')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Power (µW)')
    axes[1].set_ylabel('Peak Position (nm)')
    axes[1].set_title(f'{title_prefix} Peak Position vs Power')
    axes[1].grid(True, alpha=0.3)
    if bin_names:  # Only add legend if showing average
        axes[1].legend()
    
    axes[2].set_xlabel('Power (µW)')
    axes[2].set_ylabel('Max PL Intensity')
    axes[2].set_title(f'{title_prefix} Max Intensity Log-Log Plot')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Summary statistics
    axes[3].axis('off')
    summary_text = f"Power Dependence Analysis ({title_prefix})\n"
    if baseline_correction:
        summary_text += f"Baseline correction: {baseline_correction}\n"
    if integration_range:
        summary_text += f"Integration range: {integration_range[0]}-{integration_range[1]}nm\n"
    summary_text += "="*40 + "\n\n"
    
    for bin_name in bin_names:
        n_particles = len(grouped_particles['by_bin'][bin_name])
        summary_text += f"{bin_name}: {n_particles} particles\n"
    
    # Add baseline statistics if collected
    if all_baselines and baseline_correction:
        summary_text += f"\nBaseline stats:\n"
        summary_text += f"  Mean: {np.mean(all_baselines):.1f}\n"
        summary_text += f"  Std: {np.std(all_baselines):.1f}\n"
        summary_text += f"  Range: [{np.min(all_baselines):.1f}, {np.max(all_baselines):.1f}]"
    
    axes[3].text(0.1, 0.9, summary_text, transform=axes[3].transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    return fig
# Usage examples:

# 1. Plot PL spectra at different powers for a specific bin
fig1 = plot_pl_spectra_by_power(grouped_bins_by_1st_peak_no_1peak, 
                               bin_name='650-660nm',
                               wavelength='820',
                               show_error_bars=False)

# 2. Compare multiple bins at a specific power
fig2 = plot_multiple_bins_comparison(grouped_bins_by_1st_peak_no_1peak,
                                   bin_names=['630-640nm', '640-650nm', '650-660nm','660-670nm'],
                                   power_index=3,
                                   wavelength='532',
                                   show_error_bars=False)


fig = analyze_power_dependence_by_bin(
    grouped_bins_by_1st_peak_no_1peak,
    wavelength='820',
    baseline_correction='robust',
    integration_range=(600, 700),
    show_individual=False,  # 只显示平均值，图更清晰
    show_average=True,
    average_alpha=1.0      # 完全不透明
)


#%%PL peak shift analysis

'''

PL peak shift analysis

'''


def wavelength_to_eV(wavelength_nm):
    """
    将波长(nm)转换为能量(eV)
    E = hc/λ
    """
    h = 4.135667696e-15  # eV·s (普朗克常数)
    c = 299792458  # m/s (光速)
    wavelength_m = wavelength_nm * 1e-9
    return h * c / wavelength_m


def eV_to_wavelength(energy_eV):
    """
    将能量(eV)转换为波长(nm)
    λ = hc/E
    """
    h = 4.135667696e-15  # eV·s
    c = 299792458  # m/s
    wavelength_m = h * c / energy_eV
    return wavelength_m * 1e9  # 转换为nm


def find_peak_position(wavelengths, spectrum, peak_range=None):
    """
    找到光谱的峰值位置
    
    Parameters:
    -----------
    wavelengths : array
        波长数组
    spectrum : array
        光谱强度数组
    peak_range : tuple, optional
        搜索峰值的波长范围 (min_wl, max_wl)
    
    Returns:
    --------
    peak_wl : float
        峰值波长
    peak_intensity : float
        峰值强度
    """
    if peak_range is not None:
        mask = (wavelengths >= peak_range[0]) & (wavelengths <= peak_range[1])
        wl_subset = wavelengths[mask]
        spectrum_subset = spectrum[mask]
    else:
        wl_subset = wavelengths
        spectrum_subset = spectrum
    
    if len(spectrum_subset) == 0:
        return None, None
    
    peak_idx = np.argmax(spectrum_subset)
    return wl_subset[peak_idx], spectrum_subset[peak_idx]


def get_power_direction_info(power_values):
    """
    分析功率序列的方向信息
    
    Parameters:
    -----------
    power_values : list
        功率值列表（按测量顺序）
    
    Returns:
    --------
    directions : list
        每个点的方向 ('up', 'down', 'flat', 'start')
    markers : list
        每个点的标记符号
    """
    directions = []
    markers = []
    
    for i in range(len(power_values)):
        if i == 0:
            directions.append('start')
            markers.append('●')
        else:
            if power_values[i] > power_values[i-1]:
                directions.append('up')
                markers.append('↑')
            elif power_values[i] < power_values[i-1]:
                directions.append('down')
                markers.append('↓')
            else:
                directions.append('flat')
                markers.append('=')
    
    return directions, markers


def plot_energy_shift_vs_power_grouped(grouped_particles, bin_names=None,
                                     reference_method='532_max',  # '532_max' or '820_first'
                                     peak_range=(630, 670),
                                     apply_noise_reduction=False,
                                     figsize=(16, 7)):
    """
    Plot energy shift vs 820nm power for particles in grouped bins
    
    Parameters:
    -----------
    grouped_particles : dict
        Output from bin_particles_by_peak_intensity
    bin_names : list, str, or None
        - None: analyze ALL non-empty bins
        - 'top4': analyze top 4 bins by particle count
        - list: specific bin names to analyze
    reference_method : str
        '532_max' - use 532nm max power peak as E0 reference
        '820_first' - use first 820nm measurement as E0 reference
    peak_range : tuple
        Wavelength range to search for peaks
    apply_noise_reduction : bool
        Whether to apply noise reduction (requires reduceNoise function)
    figsize : tuple
        Figure size
    
    Returns:
    --------
    bin_power_shift_data : dict
        Analysis results for each bin
    """
    # Get particle data
    particle_data = grouped_particles['particle_data']
    
    # Select bins to analyze
    if bin_names is None:
        # Get ALL non-empty bins
        bins = grouped_particles['by_bin']
        non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
        non_empty_bins.sort(key=lambda x: x[0])  # Sort by bin name for consistent ordering
        bin_names = [b[0] for b in non_empty_bins]
    elif bin_names == 'top4':
        # Option to get top 4 bins by particle count
        bins = grouped_particles['by_bin']
        non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
        non_empty_bins.sort(key=lambda x: x[1], reverse=True)
        bin_names = [b[0] for b in non_empty_bins[:4]]
    
    if not bin_names:
        print("No bins with particles found")
        return None
    
    print(f"Analyzing {len(bin_names)} bins: {', '.join(bin_names)}")
    print(f"Reference method: {reference_method}")
    
    # Storage for results
    bin_power_shift_data = {}
    
    # Process each bin
    for bin_name in bin_names:
        particles = grouped_particles['by_bin'].get(bin_name, [])
        if not particles:
            continue
        
        print(f"\nProcessing bin {bin_name} with {len(particles)} particles...")
        
        # Extract bin center from name (e.g., '660-670nm' -> 665)
        try:
            bin_start = float(bin_name.split('-')[0])
            bin_end = float(bin_name.split('-')[1].replace('nm', ''))
            bin_center = (bin_start + bin_end) / 2
        except:
            bin_center = 0
        
        # Find reference E0 for each particle
        particle_E0 = {}
        reference_power = None
        
        if reference_method == '532_max':
            # Find max power in 532nm data
            max_532_power = -1
            max_532_index = -1
            
            for particle_name in particles[:5]:  # Sample first few particles
                if particle_name in particle_data:
                    data = particle_data[particle_name]
                    if 'pl_532_powers' in data and data['pl_532_powers'] is not None:
                        powers_532 = data['pl_532_powers']
                        if len(powers_532) > 0:
                            max_idx = np.argmax(powers_532)
                            if powers_532[max_idx] > max_532_power:
                                max_532_power = powers_532[max_idx]
                                max_532_index = max_idx
            
            if max_532_index < 0:
                print(f"Warning: No 532nm data found for bin {bin_name}")
                continue
            
            reference_power = max_532_power
            print(f"Using 532nm max power {reference_power:.1f} µW (index {max_532_index}) as reference")
            
            # Get E0 from 532nm max power for each particle
            for particle_name in particles:
                if particle_name not in particle_data:
                    continue
                
                data = particle_data[particle_name]
                
                if ('pl_532' in data and data['pl_532'] is not None and
                    'pl_532_wavelengths' in data and
                    max_532_index < len(data['pl_532'])):
                    
                    spectrum = data['pl_532'][max_532_index]
                    wavelengths = data['pl_532_wavelengths']
                    
                    if apply_noise_reduction and 'reduceNoise' in globals():
                        spectrum = reduceNoise(spectrum, factor=10)
                    
                    peak_wl, _ = find_peak_position(wavelengths, spectrum, peak_range)
                    
                    if peak_wl is not None:
                        particle_E0[particle_name] = wavelength_to_eV(peak_wl)
        
        elif reference_method == '820_first':
            # Use first 820nm measurement as reference
            first_820_index = 0
            
            # Get reference power from first particle
            for particle_name in particles[:1]:
                if particle_name in particle_data:
                    data = particle_data[particle_name]
                    if 'pl_820_powers' in data and data['pl_820_powers'] is not None:
                        if len(data['pl_820_powers']) > 0:
                            reference_power = data['pl_820_powers'][0]
                            break
            
            print(f"Using first 820nm measurement at {reference_power:.1f} µW as reference")
            
            # Get E0 from first 820nm measurement for each particle
            for particle_name in particles:
                if particle_name not in particle_data:
                    continue
                
                data = particle_data[particle_name]
                
                if ('pl_820' in data and data['pl_820'] is not None and
                    'pl_820_wavelengths' in data and
                    len(data['pl_820']) > 0):
                    
                    spectrum = data['pl_820'][0]
                    wavelengths = data['pl_820_wavelengths']
                    
                    if apply_noise_reduction and 'reduceNoise' in globals():
                        spectrum = reduceNoise(spectrum, factor=10)
                    
                    peak_wl, _ = find_peak_position(wavelengths, spectrum, peak_range)
                    
                    if peak_wl is not None:
                        particle_E0[particle_name] = wavelength_to_eV(peak_wl)
        
        if not particle_E0:
            print(f"Warning: No valid E0 references found for bin {bin_name}")
            continue
        
        # Now calculate energy shifts for 820nm measurements
        power_values_sequence = []
        mean_shifts_sequence = []
        sem_shifts_sequence = []
        all_shift_data_sequence = []
        
        # Get common 820nm power sequence
        sample_particle = particles[0]
        if sample_particle in particle_data:
            sample_data = particle_data[sample_particle]
            if 'pl_820_powers' in sample_data and sample_data['pl_820_powers'] is not None:
                if len(sample_data['pl_820_powers']) > 0:
                    n_powers = len(sample_data['pl_820_powers'])
                
                # Process each power index
                for power_idx in range(n_powers):
                    energy_shifts = []
                    power_value = None
                    
                    for particle_name in particles:
                        if particle_name not in particle_data or particle_name not in particle_E0:
                            continue
                        
                        data = particle_data[particle_name]
                        
                        # Get power value
                        if power_value is None and 'pl_820_powers' in data:
                            if power_idx < len(data['pl_820_powers']):
                                power_value = data['pl_820_powers'][power_idx]
                        
                        # Get 820nm peak position
                        if ('pl_820' in data and data['pl_820'] is not None and
                            'pl_820_wavelengths' in data and
                            power_idx < len(data['pl_820'])):
                            
                            spectrum = data['pl_820'][power_idx]
                            wavelengths = data['pl_820_wavelengths']
                            
                            if apply_noise_reduction and 'reduceNoise' in globals():
                                spectrum = reduceNoise(spectrum, factor=10)
                            
                            peak_wl, _ = find_peak_position(wavelengths, spectrum, peak_range)
                            
                            if peak_wl is not None:
                                energy = wavelength_to_eV(peak_wl)
                                E0 = particle_E0[particle_name]
                                delta_E = energy - E0  # eV
                                energy_shifts.append(delta_E)
                    
                    # Add to results if we have data
                    if energy_shifts and power_value is not None:
                        power_values_sequence.append(power_value)
                        mean_shifts_sequence.append(np.mean(energy_shifts) * 1000)  # to meV
                        sem_shifts_sequence.append(np.std(energy_shifts) * 1000 / np.sqrt(len(energy_shifts)))
                        all_shift_data_sequence.append({
                            'power': power_value,
                            'shifts': [s * 1000 for s in energy_shifts],  # to meV
                            'n': len(energy_shifts)
                        })
        
        # Store results if we have data
        if power_values_sequence:
            # Calculate average E0
            mean_E0 = np.mean(list(particle_E0.values()))
            mean_E0_wavelength = eV_to_wavelength(mean_E0)
            
            # Get direction info
            directions, markers = get_power_direction_info(power_values_sequence)
            
            bin_power_shift_data[bin_name] = {
                'center': bin_center,
                'power_values_sequence': power_values_sequence,
                'mean_shifts_sequence': mean_shifts_sequence,
                'sem_shifts_sequence': sem_shifts_sequence,
                'all_data_sequence': all_shift_data_sequence,
                'directions': directions,
                'markers': markers,
                'E0_eV': mean_E0,
                'E0_nm': mean_E0_wavelength,
                'E0_power': reference_power,
                'n_particles': len(particle_E0)
            }
    
    if not bin_power_shift_data:
        print("No valid data found for analysis")
        return None
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Colors for different bins
    base_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(bin_power_shift_data)))
    
    # Plot 1: Energy shift vs power with error bars
    for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                key=lambda x: x[1]['center'])):
        powers = data['power_values_sequence']
        shifts = data['mean_shifts_sequence']
        errors = data['sem_shifts_sequence']
        
        # Plot each point with direction-specific markers
        for j, (power, shift, err, direction) in enumerate(
            zip(powers, shifts, errors, data['directions'])):
            
            # Choose marker based on direction
            if direction == 'up':
                marker_style = '^'
                marker_size = 10
                edge_width = 1.5
            elif direction == 'down':
                marker_style = 'v'
                marker_size = 10
                edge_width = 1.5
            elif direction == 'start':
                marker_style = 's'
                marker_size = 11
                edge_width = 2
            else:
                marker_style = 'o'
                marker_size = 9
                edge_width = 1
            
            ax1.errorbar(power, shift, yerr=err,
                        marker=marker_style, markersize=marker_size, capsize=5,
                        color=base_colors[i], markeredgecolor='black',
                        markeredgewidth=edge_width, linewidth=2, zorder=2,
                        linestyle='none')
        
        # Add legend entry
        ax1.plot([], [], 'o', color=base_colors[i], markersize=8,
                label=f"{bin_name} (n={data['n_particles']})")
    
    reference_text = {
        '532_max': 'relative to E₀ from 532nm max power',
        '820_first': 'relative to first 820nm measurement'
    }
    
    ax1.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax1.set_ylabel(f'Energy Shift ΔE (meV)\n({reference_text[reference_method]})', fontsize=16)
    ax1.set_title('PL Energy Shift vs 820nm Power', fontsize=18)
    ax1.legend(loc='best', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: All individual measurements
    for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                key=lambda x: x[1]['center'])):
        # Collect all data points
        all_powers = []
        all_shifts = []
        
        for point_data in data['all_data_sequence']:
            power = point_data['power']
            shifts = point_data['shifts']
            all_powers.extend([power] * len(shifts))
            all_shifts.extend(shifts)
        
        # Add jitter to avoid overlap
        jitter = np.random.normal(0, 0.02 * np.ptp(all_powers), len(all_powers))
        
        # Plot scatter
        ax2.scatter(np.array(all_powers) + jitter, all_shifts,
                   color=base_colors[i], alpha=0.4, s=40,
                   label=f"{bin_name} (n={len(all_shifts)})")
        
        # Plot mean values
        unique_powers = sorted(list(set(data['power_values_sequence'])))
        mean_shifts_by_power = []
        for power in unique_powers:
            shifts_at_power = []
            for j, p in enumerate(data['power_values_sequence']):
                if p == power:
                    shifts_at_power.extend(data['all_data_sequence'][j]['shifts'])
            if shifts_at_power:
                mean_shifts_by_power.append(np.mean(shifts_at_power))
        
        ax2.scatter(unique_powers, mean_shifts_by_power,
                   color=base_colors[i], s=100, marker='D',
                   edgecolor='black', linewidth=1.5, zorder=3)
    
    ax2.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax2.set_ylabel('Energy Shift ΔE (meV)', fontsize=16)
    ax2.set_title('All Individual Measurements', fontsize=18)
    ax2.legend(loc='best', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print(f"\nEnergy Shift Statistics ({reference_text[reference_method]}):")
    print("=" * 100)
    
    for bin_name, data in sorted(bin_power_shift_data.items(), 
                                key=lambda x: x[1]['center']):
        print(f"\nBin {bin_name} (center: {data['center']:.1f}nm)")
        print(f"E₀ = {data['E0_eV']:.4f} eV ({data['E0_nm']:.1f} nm)")
        print(f"Number of particles: {data['n_particles']}")
        print(f"{'Seq':>4} | {'820nm Power (µW)':>16} | {'Direction':>10} | {'ΔE (meV)':>15} | {'N':>4}")
        print("-" * 65)
        
        for idx, (power, mean_shift, sem_shift, direction, marker) in enumerate(
            zip(data['power_values_sequence'], data['mean_shifts_sequence'],
                data['sem_shifts_sequence'], data['directions'], data['markers'])):
            n = data['all_data_sequence'][idx]['n']
            print(f"{idx+1:>4} | {power:>16.1f} | {direction:>8} {marker} | "
                  f"{mean_shift:>8.2f} ± {sem_shift:>5.2f} | {n:>4}")
    
    return bin_power_shift_data


from scipy import stats
def plot_energy_shift_enhanced(grouped_particles, bin_names=None,
                             reference_method='532_max',
                             peak_range=(630, 670),
                             plot_type='offset',
                             y_range=None,
                             apply_noise_reduction=False,
                             figsize=None):
    """
    Enhanced energy shift visualization with multiple plot types
    
    Parameters:
    -----------
    grouped_particles : dict
        Output from bin_particles_by_peak_intensity
    bin_names : list, str, or None
        - None: analyze ALL non-empty bins
        - 'top4': analyze top 4 bins by particle count
        - list: specific bin names to analyze
    reference_method : str
        '532_max' or '820_first'
    peak_range : tuple
        Wavelength range to search for peaks
    plot_type : str
        'offset': Add x-axis offset for each bin for clarity
        'normalized': Normalize each bin's data
        'subplot': Each bin in a separate subplot
        'slope': Show power dependence slopes
        'grid': Compact grid layout
    y_range : tuple, optional
        Y-axis range, e.g., (-10, 10)
    apply_noise_reduction : bool
        Whether to apply noise reduction
    figsize : tuple, optional
        Figure size (auto-calculated if None)
    
    Returns:
    --------
    bin_power_shift_data : dict
        Analysis results for each bin
    """
    
    # First get the data using the previous function's logic
    # (reusing the data collection part from plot_energy_shift_vs_power_grouped)
    
    # Get particle data
    particle_data = grouped_particles['particle_data']
    
    # Select bins to analyze
    if bin_names is None:
        bins = grouped_particles['by_bin']
        non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
        non_empty_bins.sort(key=lambda x: x[0])
        bin_names = [b[0] for b in non_empty_bins]
    elif bin_names == 'top4':
        bins = grouped_particles['by_bin']
        non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
        non_empty_bins.sort(key=lambda x: x[1], reverse=True)
        bin_names = [b[0] for b in non_empty_bins[:4]]
    
    if not bin_names:
        print("No bins with particles found")
        return None
    
    print(f"Analyzing {len(bin_names)} bins with plot type: {plot_type}")
    
    # Collect data for all bins (using same logic as before)
    bin_power_shift_data = {}
    
    for bin_name in bin_names:
        particles = grouped_particles['by_bin'].get(bin_name, [])
        if not particles:
            continue
        
        # Extract bin center
        try:
            bin_start = float(bin_name.split('-')[0])
            bin_end = float(bin_name.split('-')[1].replace('nm', ''))
            bin_center = (bin_start + bin_end) / 2
        except:
            bin_center = 0
        
        # Find reference E0 (using simplified logic for brevity)
        particle_E0 = {}
        reference_power = None
        
        if reference_method == '820_first':
            # Use first 820nm measurement
            first_index = 0
            
            for particle_name in particles:
                if particle_name not in particle_data:
                    continue
                
                data = particle_data[particle_name]
                
                # Get reference power from first measurement
                if reference_power is None and 'pl_820_powers' in data:
                    if data['pl_820_powers'] is not None and len(data['pl_820_powers']) > 0:
                        reference_power = data['pl_820_powers'][0]
                
                # Get E0 from first 820nm measurement
                if ('pl_820' in data and data['pl_820'] is not None and
                    'pl_820_wavelengths' in data and len(data['pl_820']) > 0):
                    
                    spectrum = data['pl_820'][0]
                    wavelengths = data['pl_820_wavelengths']
                    
                    if apply_noise_reduction and 'reduceNoise' in globals():
                        spectrum = reduceNoise(spectrum, factor=10)
                    
                    peak_wl, _ = find_peak_position(wavelengths, spectrum, peak_range)
                    
                    if peak_wl is not None:
                        particle_E0[particle_name] = wavelength_to_eV(peak_wl)
        
        else:  # 532_max method
            # Find max 532nm power
            max_532_power = -1
            max_532_index = -1
            
            for particle_name in particles[:5]:
                if particle_name in particle_data:
                    data = particle_data[particle_name]
                    if 'pl_532_powers' in data and data['pl_532_powers'] is not None:
                        if len(data['pl_532_powers']) > 0:
                            powers_532 = data['pl_532_powers']
                            max_idx = np.argmax(powers_532)
                            if powers_532[max_idx] > max_532_power:
                                max_532_power = powers_532[max_idx]
                                max_532_index = max_idx
            
            if max_532_index >= 0:
                reference_power = max_532_power
                
                # Get E0 from 532nm max power
                for particle_name in particles:
                    if particle_name not in particle_data:
                        continue
                    
                    data = particle_data[particle_name]
                    
                    if ('pl_532' in data and data['pl_532'] is not None and
                        'pl_532_wavelengths' in data and
                        max_532_index < len(data['pl_532'])):
                        
                        spectrum = data['pl_532'][max_532_index]
                        wavelengths = data['pl_532_wavelengths']
                        
                        if apply_noise_reduction and 'reduceNoise' in globals():
                            spectrum = reduceNoise(spectrum, factor=10)
                        
                        peak_wl, _ = find_peak_position(wavelengths, spectrum, peak_range)
                        
                        if peak_wl is not None:
                            particle_E0[particle_name] = wavelength_to_eV(peak_wl)
        
        if not particle_E0:
            continue
        
        # Calculate energy shifts for all 820nm measurements
        power_values_sequence = []
        mean_shifts_sequence = []
        sem_shifts_sequence = []
        all_shift_data_sequence = []
        
        # Get number of powers from first particle
        sample_particle = particles[0]
        if sample_particle in particle_data:
            sample_data = particle_data[sample_particle]
            if 'pl_820_powers' in sample_data and sample_data['pl_820_powers'] is not None:
                if len(sample_data['pl_820_powers']) > 0:
                    n_powers = len(sample_data['pl_820_powers'])
                    
                    for power_idx in range(n_powers):
                        energy_shifts = []
                        power_value = None
                        
                        for particle_name in particles:
                            if particle_name not in particle_data or particle_name not in particle_E0:
                                continue
                            
                            data = particle_data[particle_name]
                            
                            if power_value is None and 'pl_820_powers' in data:
                                if power_idx < len(data['pl_820_powers']):
                                    power_value = data['pl_820_powers'][power_idx]
                            
                            if ('pl_820' in data and data['pl_820'] is not None and
                                'pl_820_wavelengths' in data and
                                power_idx < len(data['pl_820'])):
                                
                                spectrum = data['pl_820'][power_idx]
                                wavelengths = data['pl_820_wavelengths']
                                
                                if apply_noise_reduction and 'reduceNoise' in globals():
                                    spectrum = reduceNoise(spectrum, factor=10)
                                
                                peak_wl, _ = find_peak_position(wavelengths, spectrum, peak_range)
                                
                                if peak_wl is not None:
                                    energy = wavelength_to_eV(peak_wl)
                                    E0 = particle_E0[particle_name]
                                    delta_E = energy - E0
                                    energy_shifts.append(delta_E)
                        
                        if energy_shifts and power_value is not None:
                            power_values_sequence.append(power_value)
                            mean_shifts_sequence.append(np.mean(energy_shifts) * 1000)
                            sem_shifts_sequence.append(np.std(energy_shifts) * 1000 / np.sqrt(len(energy_shifts)))
                            all_shift_data_sequence.append({
                                'power': power_value,
                                'shifts': [s * 1000 for s in energy_shifts],
                                'n': len(energy_shifts)
                            })
        
        if power_values_sequence:
            directions, markers = get_power_direction_info(power_values_sequence)
            
            bin_power_shift_data[bin_name] = {
                'center': bin_center,
                'power_values_sequence': power_values_sequence,
                'mean_shifts_sequence': mean_shifts_sequence,
                'sem_shifts_sequence': sem_shifts_sequence,
                'all_data_sequence': all_shift_data_sequence,
                'directions': directions,
                'markers': markers,
                'n_particles': len(particle_E0)
            }
    
    if not bin_power_shift_data:
        print("No valid data found for analysis")
        return None
    
    # Now create plots based on plot_type
    base_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(bin_power_shift_data)))
    
    if plot_type == 'offset':
        # Add x-axis offset for clarity
        if figsize is None:
            figsize = (12, 8)
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        n_bins = len(bin_power_shift_data)
        offset_range = 0.1
        
        # Calculate offset
        all_powers = []
        for data in bin_power_shift_data.values():
            all_powers.extend(data['power_values_sequence'])
        if len(set(all_powers)) > 1:
            avg_power_diff = np.mean(np.diff(sorted(list(set(all_powers)))))
            offset_step = offset_range * avg_power_diff / (n_bins - 1) if n_bins > 1 else 0
        else:
            offset_step = 0
        
        for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                    key=lambda x: x[1]['center'])):
            x_offset = (i - n_bins/2 + 0.5) * offset_step
            powers = np.array(data['power_values_sequence']) + x_offset
            shifts = data['mean_shifts_sequence']
            errors = data['sem_shifts_sequence']
            
            ax.plot(powers, shifts, color=base_colors[i], linewidth=2, alpha=0.6)
            
            for j, (power, shift, err, direction) in enumerate(
                zip(powers, shifts, errors, data['directions'])):
                
                if direction == 'up':
                    marker = '^'
                elif direction == 'down':
                    marker = 'v'
                elif direction == 'start':
                    marker = 's'
                else:
                    marker = 'o'
                
                ax.errorbar(power, shift, yerr=err,
                           marker=marker, markersize=10, capsize=5,
                           color=base_colors[i], markeredgecolor='black',
                           markeredgewidth=1, linewidth=2)
            
            ax.plot([], [], 'o-', color=base_colors[i], linewidth=2,
                   label=f"{bin_name} (n={data['n_particles']})")
        
        ax.set_xlabel('820nm Laser Power (µW)', fontsize=16)
        ax.set_ylabel('Energy Shift ΔE (meV)', fontsize=16)
        ax.set_title('Energy Shift with X-axis Offset for Clarity', fontsize=18)
        ax.legend(loc='best')
        if y_range:
            ax.set_ylim(y_range)
        ax.grid(True, alpha=0.3)
    
    elif plot_type == 'normalized':
        # Normalize each bin's data
        if figsize is None:
            figsize = (16, 7)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                    key=lambda x: x[1]['center'])):
            powers = data['power_values_sequence']
            shifts = np.array(data['mean_shifts_sequence'])
            errors = np.array(data['sem_shifts_sequence'])
            
            shift_range = np.ptp(shifts) if np.ptp(shifts) > 0 else 1
            normalized_shifts = (shifts - np.mean(shifts)) / shift_range
            normalized_errors = errors / shift_range
            
            # Original data
            ax1.errorbar(powers, shifts, yerr=errors,
                        marker='o', markersize=8, capsize=5,
                        color=base_colors[i], linewidth=2,
                        label=f"{bin_name}")
            
            # Normalized data
            ax2.errorbar(powers, normalized_shifts, yerr=normalized_errors,
                        marker='o', markersize=8, capsize=5,
                        color=base_colors[i], linewidth=2,
                        label=f"{bin_name}")
        
        ax1.set_xlabel('820nm Power (µW)')
        ax1.set_ylabel('Energy Shift ΔE (meV)')
        ax1.set_title('Original Data')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        if y_range:
            ax1.set_ylim(y_range)
        
        ax2.set_xlabel('820nm Power (µW)')
        ax2.set_ylabel('Normalized Energy Shift')
        ax2.set_title('Normalized Data (by range)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-1.5, 1.5)
    
    elif plot_type == 'subplot':
        # Each bin in a separate subplot
        n_bins = len(bin_power_shift_data)
        n_cols = min(3, n_bins)
        n_rows = (n_bins + n_cols - 1) // n_cols
        
        if figsize is None:
            figsize = (5*n_cols, 4*n_rows)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        axes = axes.flatten()
        
        for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                    key=lambda x: x[1]['center'])):
            ax = axes[i]
            
            powers = data['power_values_sequence']
            shifts = data['mean_shifts_sequence']
            errors = data['sem_shifts_sequence']
            
            ax.errorbar(powers, shifts, yerr=errors,
                       marker='o', markersize=8, capsize=5,
                       color=base_colors[i], linewidth=2)
            
            ax.set_xlabel('Power (µW)')
            ax.set_ylabel('ΔE (meV)')
            ax.set_title(f'{bin_name} (n={data["n_particles"]})')
            ax.grid(True, alpha=0.3)
            if y_range:
                ax.set_ylim(y_range)
        
        # Hide unused subplots
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
    
    elif plot_type == 'slope':
        # Show power dependence slopes
        if figsize is None:
            figsize = (16, 7)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        slopes = []
        bin_labels = []
        r_values = []
        
        for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                    key=lambda x: x[1]['center'])):
            powers = np.array(data['power_values_sequence'])
            shifts = np.array(data['mean_shifts_sequence'])
            errors = data['sem_shifts_sequence']
            
            # Original data
            ax1.errorbar(powers, shifts, yerr=errors,
                        marker='o', markersize=8, capsize=5,
                        color=base_colors[i], linewidth=2,
                        label=f"{bin_name}")
            
            # Linear fit
            if len(powers) > 1:
                slope, intercept, r_value, p_value, std_err = stats.linregress(powers, shifts)
                slopes.append(slope)
                bin_labels.append(bin_name)
                r_values.append(r_value**2)
                
                # Plot fit
                fit_powers = np.linspace(min(powers), max(powers), 100)
                fit_shifts = slope * fit_powers + intercept
                ax1.plot(fit_powers, fit_shifts, '--', color=base_colors[i], alpha=0.7)
        
        ax1.set_xlabel('820nm Power (µW)')
        ax1.set_ylabel('Energy Shift ΔE (meV)')
        ax1.set_title('Energy Shift with Linear Fits')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        if y_range:
            ax1.set_ylim(y_range)
        
        # Slope comparison
        if slopes:
            bars = ax2.bar(range(len(slopes)), slopes, color=base_colors[:len(slopes)])
            ax2.set_xticks(range(len(slopes)))
            ax2.set_xticklabels(bin_labels, rotation=45)
            ax2.set_ylabel('Slope (meV/µW)')
            ax2.set_title('Power Dependence Comparison')
            ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
            ax2.grid(True, alpha=0.3, axis='y')
            
            # Add R² values on bars
            for bar, r2 in zip(bars, r_values):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'R²={r2:.2f}', ha='center', va='bottom' if height > 0 else 'top',
                        fontsize=10)
    
    elif plot_type == 'grid':
        # Compact grid layout with shared axes
        n_bins = len(bin_power_shift_data)
        n_cols = int(np.ceil(np.sqrt(n_bins)))
        n_rows = int(np.ceil(n_bins / n_cols))
        
        if figsize is None:
            figsize = (4*n_cols, 3*n_rows)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, 
                                sharex=True, sharey=True, squeeze=False)
        axes = axes.flatten()
        
        for i, (bin_name, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                    key=lambda x: x[1]['center'])):
            ax = axes[i]
            
            powers = data['power_values_sequence']
            shifts = data['mean_shifts_sequence']
            errors = data['sem_shifts_sequence']
            
            ax.errorbar(powers, shifts, yerr=errors,
                       marker='o', markersize=6, capsize=3,
                       color=base_colors[i], linewidth=1.5)
            
            ax.set_title(f'{bin_name}', fontsize=12)
            ax.grid(True, alpha=0.3)
            
            # Only add labels to edge plots
            if i >= (n_rows-1)*n_cols:
                ax.set_xlabel('Power (µW)', fontsize=10)
            if i % n_cols == 0:
                ax.set_ylabel('ΔE (meV)', fontsize=10)
        
        # Hide unused subplots
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        
        fig.suptitle('Energy Shift vs 820nm Power - All Bins', fontsize=16)
    
    plt.tight_layout()
    plt.show()
    
    return bin_power_shift_data




# Example usage:
# Using 532nm max power as reference
results = plot_energy_shift_vs_power_grouped(
    grouped_bins_by_1st_peak_no_1peak,
    bin_names='top4',  # 选择粒子数最多的4个bins
    reference_method='532_max'
)


results = plot_energy_shift_vs_power_grouped(
    grouped_bins_by_1st_peak_no_1peak,
    bin_names='top4',  # None会自动选择粒子最多的4个bins
    reference_method='820_first',
    peak_range=(630, 670)
)

# 1. Subplot view - each bin gets its own subplot
results_subplot = plot_energy_shift_enhanced(
    grouped_bins_by_1st_peak_no_1peak,
    bin_names='top4',  # Analyze all bins
    reference_method='820_first',
    plot_type='subplot',
    y_range=(-10, 10)  # Optional: set y-axis limits
)


#%%
'''

PL Peak Fitting

'''

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import wofz
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union

@dataclass
class PeakConfig:
    """Configuration for a single peak"""
    peak_type: str  # 'gaussian', 'lorentzian', 'voigt', 'asymmetric'
    center: float  # Initial center position
    center_range: Tuple[float, float]  # (min, max) allowed range
    width: Union[float, Dict[str, float]]  # Width(s) - can be dict for voigt
    width_range: Union[float, Dict[str, float]]  # Width range(s)
    amplitude: float = 1.0  # Initial amplitude
    amplitude_range: Tuple[float, float] = (0.1, 2.0)
    asymmetry: float = 0.0  # For asymmetric peaks
    asymmetry_range: Tuple[float, float] = (-0.5, 0.5)
    min_height: Optional[float] = 0.3  # 最小峰高阈值（相对于归一化光谱，0-1）


class CustomPeakFitter:
    """Fully customizable peak fitting system"""
    
    def __init__(self):
        self.peak_functions = {
            'gaussian': self._gaussian,
            'lorentzian': self._lorentzian,
            'voigt': self._voigt,
            'asymmetric': self._asymmetric_lorentzian
        }
    
    @staticmethod
    def _gaussian(x, amp, cen, wid):
        return amp * np.exp(-(x - cen)**2 / (2 * wid**2))
    
    @staticmethod
    def _lorentzian(x, amp, cen, wid):
        return amp * wid**2 / ((x - cen)**2 + wid**2)
    
    @staticmethod
    def _voigt(x, amp, cen, wid_g, wid_l):
        z = ((x - cen) + 1j * wid_l) / (wid_g * np.sqrt(2))
        return amp * np.real(wofz(z)) / (wid_g * np.sqrt(2 * np.pi))
    
    @staticmethod
    def _asymmetric_lorentzian(x, amp, cen, wid, asym):
        wid_left = wid * (1 - asym)
        wid_right = wid * (1 + asym)
        
        y = np.zeros_like(x)
        mask_left = x < cen
        mask_right = x >= cen
        
        if np.any(mask_left):
            y[mask_left] = amp * wid_left**2 / ((x[mask_left] - cen)**2 + wid_left**2)
        if np.any(mask_right):
            y[mask_right] = amp * wid_right**2 / ((x[mask_right] - cen)**2 + wid_right**2)
        
        return y
    
    def create_model_function(self, peak_configs: List[PeakConfig]):
        """Create a model function based on peak configurations"""
        def model(x, *params):
            y = np.zeros_like(x)
            param_idx = 0
            
            for config in peak_configs:
                if config.peak_type == 'gaussian':
                    amp, cen, wid = params[param_idx:param_idx+3]
                    y += self._gaussian(x, amp, cen, wid)
                    param_idx += 3
                
                elif config.peak_type == 'lorentzian':
                    amp, cen, wid = params[param_idx:param_idx+3]
                    y += self._lorentzian(x, amp, cen, wid)
                    param_idx += 3
                
                elif config.peak_type == 'voigt':
                    amp, cen, wid_g, wid_l = params[param_idx:param_idx+4]
                    y += self._voigt(x, amp, cen, wid_g, wid_l)
                    param_idx += 4
                
                elif config.peak_type == 'asymmetric':
                    amp, cen, wid, asym = params[param_idx:param_idx+4]
                    y += self._asymmetric_lorentzian(x, amp, cen, wid, asym)
                    param_idx += 4
            
            return y
        
        return model
    
    def setup_parameters(self, peak_configs: List[PeakConfig]):
        """Setup initial parameters and bounds"""
        initial_params = []
        lower_bounds = []
        upper_bounds = []
        
        for config in peak_configs:
            # 确定amplitude下限：取 amplitude_range[0] 和 min_height 中较大的
            amp_lower = config.amplitude_range[0]
            if config.min_height is not None:
                amp_lower = max(amp_lower, config.min_height)
            
            if config.peak_type in ['gaussian', 'lorentzian']:
                initial_params.extend([
                    config.amplitude,
                    config.center,
                    config.width
                ])
                lower_bounds.extend([
                    amp_lower,
                    config.center_range[0],
                    config.width - config.width_range
                ])
                upper_bounds.extend([
                    config.amplitude_range[1],
                    config.center_range[1],
                    config.width + config.width_range
                ])
            
            elif config.peak_type == 'voigt':
                initial_params.extend([
                    config.amplitude,
                    config.center,
                    config.width['gaussian'],
                    config.width['lorentzian']
                ])
                lower_bounds.extend([
                    amp_lower,
                    config.center_range[0],
                    config.width['gaussian'] - config.width_range['gaussian'],
                    config.width['lorentzian'] - config.width_range['lorentzian']
                ])
                upper_bounds.extend([
                    config.amplitude_range[1],
                    config.center_range[1],
                    config.width['gaussian'] + config.width_range['gaussian'],
                    config.width['lorentzian'] + config.width_range['lorentzian']
                ])
            
            elif config.peak_type == 'asymmetric':
                initial_params.extend([
                    config.amplitude,
                    config.center,
                    config.width,
                    config.asymmetry
                ])
                lower_bounds.extend([
                    amp_lower,
                    config.center_range[0],
                    config.width - config.width_range,
                    config.asymmetry_range[0]
                ])
                upper_bounds.extend([
                    config.amplitude_range[1],
                    config.center_range[1],
                    config.width + config.width_range,
                    config.asymmetry_range[1]
                ])
        
        return initial_params, lower_bounds, upper_bounds
    
    def fit_spectrum(self, wavelengths, spectrum, peak_configs: List[PeakConfig]):
        """Fit a single spectrum with given peak configurations"""
        # Normalize spectrum
        spectrum_norm = spectrum / np.max(spectrum)
        
        # Create model function
        model_func = self.create_model_function(peak_configs)
        
        # Setup parameters
        initial_params, lower_bounds, upper_bounds = self.setup_parameters(peak_configs)
        
        # Perform fitting
        try:
            popt, pcov = curve_fit(
                model_func, wavelengths, spectrum_norm,
                p0=initial_params,
                bounds=(lower_bounds, upper_bounds),
                maxfev=5000
            )
            
            # Calculate fit quality
            fitted_curve = model_func(wavelengths, *popt)
            residuals = spectrum_norm - fitted_curve
            r_squared = 1 - np.sum(residuals**2) / np.sum((spectrum_norm - np.mean(spectrum_norm))**2)
            
            # Extract individual peak parameters
            peaks_info = self.extract_peak_info(popt, peak_configs)
            
            return {
                'success': True,
                'parameters': popt,
                'fitted_curve': fitted_curve,
                'r_squared': r_squared,
                'peaks': peaks_info,
                'residuals': residuals
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def extract_peak_info(self, popt, peak_configs: List[PeakConfig]):
        """Extract individual peak information from fitted parameters"""
        peaks_info = []
        param_idx = 0
        
        for i, config in enumerate(peak_configs):
            if config.peak_type in ['gaussian', 'lorentzian']:
                amp, cen, wid = popt[param_idx:param_idx+3]
                param_idx += 3
                
                if config.peak_type == 'gaussian':
                    area = amp * wid * np.sqrt(2*np.pi)
                else:
                    area = amp * np.pi * wid
                
                peaks_info.append({
                    'type': config.peak_type,
                    'amplitude': amp,
                    'center': cen,
                    'width': wid,
                    'area': area
                })
            
            elif config.peak_type == 'voigt':
                amp, cen, wid_g, wid_l = popt[param_idx:param_idx+4]
                param_idx += 4
                
                area = amp * np.sqrt(2*np.pi) * wid_g
                
                peaks_info.append({
                    'type': 'voigt',
                    'amplitude': amp,
                    'center': cen,
                    'width_gaussian': wid_g,
                    'width_lorentzian': wid_l,
                    'width_effective': np.sqrt(wid_g**2 + wid_l**2),
                    'area': area
                })
            
            elif config.peak_type == 'asymmetric':
                amp, cen, wid, asym = popt[param_idx:param_idx+4]
                param_idx += 4
                
                area = amp * np.pi * wid
                
                peaks_info.append({
                    'type': 'asymmetric',
                    'amplitude': amp,
                    'center': cen,
                    'width': wid,
                    'asymmetry': asym,
                    'area': area
                })
        
        return peaks_info

def analyze_dual_wavelength_custom(particles_data,
                                 peak_configs_820: List[PeakConfig],
                                 peak_configs_532: List[PeakConfig],
                                 plot_fits=True,
                                 plot_xlim=(600, 675),
                                 plot_which_powers='first',  # 'first', 'all', 'last', [0,2,4]
                                 particles_to_analyze=None,
                                 scatter_plot=False,  # 新增参数
                                 scatter_size=20,     # 新增参数：散点大小
                                 scatter_alpha=0.8,   # 新增参数：散点透明度
                                 scatter_every_n=1):  # 新增参数：降采样
    """
    Analyze both 820nm and 532nm data with fully customizable peak configurations
    
    Parameters:
    -----------
    particles_data : dict
        Particle data dictionary
    peak_configs_820 : List[PeakConfig]
        Peak configurations for 820nm
    peak_configs_532 : List[PeakConfig]
        Peak configurations for 532nm
    plot_fits : bool
        Whether to plot fitting results
    plot_xlim : tuple
        Wavelength range for plotting (min, max)
    plot_which_powers : str or list
        'first' - plot only first power point
        'last' - plot only last power point
        'all' - plot all power points
        list - plot specific power indices, e.g., [0, 2, 4]
    particles_to_analyze : list or None
        Specific particles to analyze, or None for all
    scatter_plot : bool
        If True, plot raw data as scatter points; if False, plot as line
    scatter_size : float
        Size of scatter points (default: 20)
    scatter_alpha : float
        Transparency of scatter points (default: 0.8)
    scatter_every_n : int
        Plot every n-th point when using scatter plot (default: 1 = all points)
    
    Returns:
    --------
    results_820, results_532 : dict
        Fitting results for both wavelengths
    """
    
    fitter = CustomPeakFitter()
    results_820 = {}
    results_532 = {}
    
    if particles_to_analyze is None:
        particles_to_analyze = list(particles_data.keys())
    
    total_fits = 0
    successful_fits = 0
    
    for particle_name in particles_to_analyze:
        if particle_name not in particles_data:
            continue
        
        particle = particles_data[particle_name]
        print(f"\nAnalyzing {particle_name}...")
        
        # Fit 820nm data
        if 'pl_820' in particle and particle['pl_820'] is not None:
            results_820[particle_name] = []
            n_powers = len(particle['pl_820'])
            
            print(f"  820nm: Fitting {n_powers} power points...")
            
            for power_idx, spectrum in enumerate(particle['pl_820']):
                wavelengths = particle['pl_820_wavelengths']
                power = particle['pl_820_powers'][power_idx]
                
                total_fits += 1
                result = fitter.fit_spectrum(wavelengths, spectrum, peak_configs_820)
                
                if result['success']:
                    result['power'] = power
                    result['power_index'] = power_idx
                    results_820[particle_name].append(result)
                    successful_fits += 1
                    
                    # Determine whether to plot this power point
                    should_plot = False
                    if plot_fits:
                        if plot_which_powers == 'all':
                            should_plot = True
                        elif plot_which_powers == 'first' and power_idx == 0:
                            should_plot = True
                        elif plot_which_powers == 'last' and power_idx == n_powers - 1:
                            should_plot = True
                        elif isinstance(plot_which_powers, list) and power_idx in plot_which_powers:
                            should_plot = True
                    
                    if should_plot:
                        plot_custom_fit(wavelengths, spectrum, result, 
                                      peak_configs_820, particle_name, 
                                      power, '820nm', xlim=plot_xlim,
                                      scatter_plot=scatter_plot,
                                      scatter_size=scatter_size,
                                      scatter_alpha=scatter_alpha,
                                      scatter_every_n=scatter_every_n)
                else:
                    print(f"    Failed at power index {power_idx} ({power:.1f} µW)")
        
        # Fit 532nm data
        if 'pl_532' in particle and particle['pl_532'] is not None:
            results_532[particle_name] = []
            n_powers = len(particle['pl_532'])
            
            print(f"  532nm: Fitting {n_powers} power points...")
            
            for power_idx, spectrum in enumerate(particle['pl_532']):
                wavelengths = particle['pl_532_wavelengths']
                power = particle['pl_532_powers'][power_idx]
                
                total_fits += 1
                result = fitter.fit_spectrum(wavelengths, spectrum, peak_configs_532)
                
                if result['success']:
                    result['power'] = power
                    result['power_index'] = power_idx
                    results_532[particle_name].append(result)
                    successful_fits += 1
                    
                    # Determine whether to plot this power point
                    should_plot = False
                    if plot_fits:
                        if plot_which_powers == 'all':
                            should_plot = True
                        elif plot_which_powers == 'first' and power_idx == 0:
                            should_plot = True
                        elif plot_which_powers == 'last' and power_idx == n_powers - 1:
                            should_plot = True
                        elif isinstance(plot_which_powers, list) and power_idx in plot_which_powers:
                            should_plot = True
                    
                    if should_plot:
                        plot_custom_fit(wavelengths, spectrum, result,
                                      peak_configs_532, particle_name,
                                      power, '532nm', xlim=plot_xlim,
                                      scatter_plot=scatter_plot,
                                      scatter_size=scatter_size,
                                      scatter_alpha=scatter_alpha,
                                      scatter_every_n=scatter_every_n)
                else:
                    print(f"    Failed at power index {power_idx} ({power:.1f} µW)")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Fitting Summary:")
    print(f"  Total fits attempted: {total_fits}")
    print(f"  Successful fits: {successful_fits} ({successful_fits/total_fits*100:.1f}%)")
    print(f"  820nm particles: {len(results_820)}")
    print(f"  532nm particles: {len(results_532)}")
    
    # Print power points summary
    if results_820:
        first_particle = list(results_820.keys())[0]
        if results_820[first_particle]:
            powers_820 = [r['power'] for r in results_820[first_particle]]
            print(f"  820nm power points: {len(powers_820)} ({powers_820[0]:.1f} to {powers_820[-1]:.1f} µW)")
    
    if results_532:
        first_particle = list(results_532.keys())[0]
        if results_532[first_particle]:
            powers_532 = [r['power'] for r in results_532[first_particle]]
            print(f"  532nm power points: {len(powers_532)} ({powers_532[0]:.1f} to {powers_532[-1]:.1f} µW)")
    
    print(f"{'='*60}")
    
    return results_820, results_532


def plot_custom_fit(wavelengths, spectrum, fit_result, peak_configs, 
                   particle_name, power, wavelength_label, 
                   xlim=(600, 675),
                   scatter_plot=False,
                   scatter_size=20,
                   scatter_alpha=0.8,
                   scatter_every_n=1):
    """Plot fitting results with individual peaks
    
    Parameters:
    -----------
    xlim : tuple
        Wavelength range to display (min, max)
    scatter_plot : bool
        If True, plot raw data as scatter points; if False, plot as line
    scatter_size : float
        Size of scatter points
    scatter_alpha : float
        Transparency of scatter points
    scatter_every_n : int
        Plot every n-th point when using scatter plot (default: 1 = all points)
        e.g., scatter_every_n=5 will plot every 5th point
    """
    
    plt.figure(figsize=(10, 6))
    
    # Apply wavelength range filter for plotting
    mask = (wavelengths >= xlim[0]) & (wavelengths <= xlim[1])
    wl_plot = wavelengths[mask]
    
    # Normalize for plotting
    spectrum_norm = spectrum / np.max(spectrum)
    spectrum_plot = spectrum_norm[mask]
    fit_plot = fit_result['fitted_curve'][mask]
    
    # Data - either scatter or line based on parameter
    if scatter_plot:
        # Downsample for scatter plot
        indices = np.arange(0, len(wl_plot), scatter_every_n)
        plt.scatter(wl_plot[indices], spectrum_plot[indices], 
                   s=scatter_size, 
                   alpha=scatter_alpha, 
                   color='blue',
                   label='Data', 
                   zorder=5)  # Higher zorder to plot on top
    else:
        plt.plot(wl_plot, spectrum_plot, 'b-', label='Data', linewidth=2)
    
    # Total fit
    plt.plot(wl_plot, fit_plot, 'r--', 
             label=f'Fit (R²={fit_result["r_squared"]:.3f})', linewidth=2)
    
    # Individual peaks
    fitter = CustomPeakFitter()
    for i, (peak_info, config) in enumerate(zip(fit_result['peaks'], peak_configs)):
        # Create single peak
        if config.peak_type == 'gaussian':
            single_peak = fitter._gaussian(wavelengths, 
                                          peak_info['amplitude'],
                                          peak_info['center'],
                                          peak_info['width'])
        elif config.peak_type == 'lorentzian':
            single_peak = fitter._lorentzian(wavelengths,
                                            peak_info['amplitude'],
                                            peak_info['center'],
                                            peak_info['width'])
        elif config.peak_type == 'voigt':
            single_peak = fitter._voigt(wavelengths,
                                       peak_info['amplitude'],
                                       peak_info['center'],
                                       peak_info['width_gaussian'],
                                       peak_info['width_lorentzian'])
        elif config.peak_type == 'asymmetric':
            single_peak = fitter._asymmetric_lorentzian(wavelengths,
                                                       peak_info['amplitude'],
                                                       peak_info['center'],
                                                       peak_info['width'],
                                                       peak_info['asymmetry'])
        
        # Apply same mask to individual peak
        single_peak_plot = single_peak[mask]
        
        plt.plot(wl_plot, single_peak_plot, '--', alpha=0.7,
                label=f'Peak {i+1} ({config.peak_type}): {peak_info["center"]:.1f}nm')
    
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Normalized PL Intensity')
    plt.title(f'{particle_name} - {wavelength_label} - Power: {power:.1f}µW')
    plt.xlim(xlim)  # Set x-axis limits
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# Example usage:

# Define custom peak configurations for 820nm
peak_configs_820 = [
    # Peak 1: 
    PeakConfig(
        peak_type='lorentzian',
        center=625,
        center_range=(620, 630),
        width=9,
        width_range=2
    ),
    # Peak 2: 
    PeakConfig(
        peak_type='lorentzian',
        center=635,
        center_range=(625, 640),
        width=9.0,
        width_range=2.0
    ),
    # Peak 3: 
    PeakConfig(
        peak_type='lorentzian',
        center=645,
        center_range=(635, 655),
        width=9.0,
        width_range=2,
        #asymmetry=0.1,
        #asymmetry_range=(-0.2, 0.3)
    )
]

# Define custom peak configurations for 532nm
peak_configs_532 = [
    PeakConfig(
        peak_type='lorentzian',
        center=630,
        center_range=(625, 640),
        width=9,
        width_range=1
    ),
    # Peak 2: 
    PeakConfig(
        peak_type='lorentzian',
        center=645,
        center_range=(642, 648),
        width=9.0,
        width_range=1.0
    ),
    # Peak 3: 
    PeakConfig(
        peak_type='lorentzian',
        center=650,
        center_range=(645, 680),
        width=9.0,
        width_range=1
    )
]



# Run the analysis
results_820, results_532 = analyze_dual_wavelength_custom(
    filtered_particles,
    peak_configs_820=peak_configs_820,
    peak_configs_532=peak_configs_532,
    plot_fits=True,
    particles_to_analyze=['Particle_1', 'Particle_2','Particle_3'],  # Or None for all
    plot_which_powers=[3] ,
    scatter_plot=True,      # 启用散点图
    scatter_size=30,        # 可选：调整散点大小
    scatter_alpha=0.3,
    scatter_every_n=12
)

# Run simple analysis
'''
# 3. Using mixed peak types
results_mixed = analyze_power_dependence_enhanced(
    filtered_particles,
    integration_range=(600,690),
    initial_centers=[625, 635, 640],
    initial_width=9,
    use_820=True,
    num_peaks=3,
    peak_type='mixed',
    mixed_peak_types=['lorentzian', 'lorentzian', 'asymmetric'],
    shared_width=True,
    plot_fits=True
)
'''
#%%
'''
Fixing 532 fit to 820 fit
'''
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import wofz
import matplotlib.pyplot as plt
from dataclasses import dataclass, replace
from typing import List, Dict, Tuple, Optional, Union
import copy


@dataclass
class PeakConfig:
    """Configuration for a single peak"""
    peak_type: str  # 'gaussian', 'lorentzian', 'voigt', 'asymmetric'
    center: float  # Initial center position
    center_range: Tuple[float, float]  # (min, max) allowed range
    width: Union[float, Dict[str, float]]  # Width(s) - can be dict for voigt
    width_range: Union[float, Dict[str, float]]  # Width range(s)
    amplitude: float = 1.0  # Initial amplitude
    amplitude_range: Tuple[float, float] = (0.1, 2.0)
    asymmetry: float = 0.0  # For asymmetric peaks
    asymmetry_range: Tuple[float, float] = (-0.5, 0.5)
    min_height: Optional[float] = None  # 最小峰高阈值（相对于归一化光谱，0-1）


class CustomPeakFitter:
    """Fully customizable peak fitting system"""
    
    def __init__(self):
        self.peak_functions = {
            'gaussian': self._gaussian,
            'lorentzian': self._lorentzian,
            'voigt': self._voigt,
            'asymmetric': self._asymmetric_lorentzian
        }
    
    @staticmethod
    def _gaussian(x, amp, cen, wid):
        return amp * np.exp(-(x - cen)**2 / (2 * wid**2))
    
    @staticmethod
    def _lorentzian(x, amp, cen, wid):
        return amp * wid**2 / ((x - cen)**2 + wid**2)
    
    @staticmethod
    def _voigt(x, amp, cen, wid_g, wid_l):
        z = ((x - cen) + 1j * wid_l) / (wid_g * np.sqrt(2))
        return amp * np.real(wofz(z)) / (wid_g * np.sqrt(2 * np.pi))
    
    @staticmethod
    def _asymmetric_lorentzian(x, amp, cen, wid, asym):
        wid_left = wid * (1 - asym)
        wid_right = wid * (1 + asym)
        
        y = np.zeros_like(x)
        mask_left = x < cen
        mask_right = x >= cen
        
        if np.any(mask_left):
            y[mask_left] = amp * wid_left**2 / ((x[mask_left] - cen)**2 + wid_left**2)
        if np.any(mask_right):
            y[mask_right] = amp * wid_right**2 / ((x[mask_right] - cen)**2 + wid_right**2)
        
        return y
    
    def create_model_function(self, peak_configs: List[PeakConfig]):
        """Create a model function based on peak configurations"""
        def model(x, *params):
            y = np.zeros_like(x)
            param_idx = 0
            
            for config in peak_configs:
                if config.peak_type == 'gaussian':
                    amp, cen, wid = params[param_idx:param_idx+3]
                    y += self._gaussian(x, amp, cen, wid)
                    param_idx += 3
                
                elif config.peak_type == 'lorentzian':
                    amp, cen, wid = params[param_idx:param_idx+3]
                    y += self._lorentzian(x, amp, cen, wid)
                    param_idx += 3
                
                elif config.peak_type == 'voigt':
                    amp, cen, wid_g, wid_l = params[param_idx:param_idx+4]
                    y += self._voigt(x, amp, cen, wid_g, wid_l)
                    param_idx += 4
                
                elif config.peak_type == 'asymmetric':
                    amp, cen, wid, asym = params[param_idx:param_idx+4]
                    y += self._asymmetric_lorentzian(x, amp, cen, wid, asym)
                    param_idx += 4
            
            return y
        
        return model
    
    def setup_parameters(self, peak_configs: List[PeakConfig]):
        """Setup initial parameters and bounds"""
        initial_params = []
        lower_bounds = []
        upper_bounds = []
        
        for config in peak_configs:
            amp_lower = config.amplitude_range[0]
            if config.min_height is not None:
                amp_lower = max(amp_lower, config.min_height)
            
            if config.peak_type in ['gaussian', 'lorentzian']:
                initial_params.extend([
                    config.amplitude,
                    config.center,
                    config.width
                ])
                lower_bounds.extend([
                    amp_lower,
                    config.center_range[0],
                    config.width - config.width_range
                ])
                upper_bounds.extend([
                    config.amplitude_range[1],
                    config.center_range[1],
                    config.width + config.width_range
                ])
            
            elif config.peak_type == 'voigt':
                initial_params.extend([
                    config.amplitude,
                    config.center,
                    config.width['gaussian'],
                    config.width['lorentzian']
                ])
                lower_bounds.extend([
                    amp_lower,
                    config.center_range[0],
                    config.width['gaussian'] - config.width_range['gaussian'],
                    config.width['lorentzian'] - config.width_range['lorentzian']
                ])
                upper_bounds.extend([
                    config.amplitude_range[1],
                    config.center_range[1],
                    config.width['gaussian'] + config.width_range['gaussian'],
                    config.width['lorentzian'] + config.width_range['lorentzian']
                ])
            
            elif config.peak_type == 'asymmetric':
                initial_params.extend([
                    config.amplitude,
                    config.center,
                    config.width,
                    config.asymmetry
                ])
                lower_bounds.extend([
                    amp_lower,
                    config.center_range[0],
                    config.width - config.width_range,
                    config.asymmetry_range[0]
                ])
                upper_bounds.extend([
                    config.amplitude_range[1],
                    config.center_range[1],
                    config.width + config.width_range,
                    config.asymmetry_range[1]
                ])
        
        return initial_params, lower_bounds, upper_bounds
    
    def fit_spectrum(self, wavelengths, spectrum, peak_configs: List[PeakConfig]):
        """Fit a single spectrum with given peak configurations"""
        spectrum_norm = spectrum / np.max(spectrum)
        model_func = self.create_model_function(peak_configs)
        initial_params, lower_bounds, upper_bounds = self.setup_parameters(peak_configs)
        
        try:
            popt, pcov = curve_fit(
                model_func, wavelengths, spectrum_norm,
                p0=initial_params,
                bounds=(lower_bounds, upper_bounds),
                maxfev=100000
            )
            
            fitted_curve = model_func(wavelengths, *popt)
            residuals = spectrum_norm - fitted_curve
            r_squared = 1 - np.sum(residuals**2) / np.sum((spectrum_norm - np.mean(spectrum_norm))**2)
            peaks_info = self.extract_peak_info(popt, peak_configs)
            
            return {
                'success': True,
                'parameters': popt,
                'fitted_curve': fitted_curve,
                'r_squared': r_squared,
                'peaks': peaks_info,
                'residuals': residuals
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def extract_peak_info(self, popt, peak_configs: List[PeakConfig]):
        """Extract individual peak information from fitted parameters"""
        peaks_info = []
        param_idx = 0
        
        for i, config in enumerate(peak_configs):
            if config.peak_type in ['gaussian', 'lorentzian']:
                amp, cen, wid = popt[param_idx:param_idx+3]
                param_idx += 3
                
                if config.peak_type == 'gaussian':
                    area = amp * wid * np.sqrt(2*np.pi)
                else:
                    area = amp * np.pi * wid
                
                peaks_info.append({
                    'type': config.peak_type,
                    'amplitude': amp,
                    'center': cen,
                    'width': wid,
                    'area': area
                })
            
            elif config.peak_type == 'voigt':
                amp, cen, wid_g, wid_l = popt[param_idx:param_idx+4]
                param_idx += 4
                
                area = amp * np.sqrt(2*np.pi) * wid_g
                
                peaks_info.append({
                    'type': 'voigt',
                    'amplitude': amp,
                    'center': cen,
                    'width_gaussian': wid_g,
                    'width_lorentzian': wid_l,
                    'width_effective': np.sqrt(wid_g**2 + wid_l**2),
                    'area': area
                })
            
            elif config.peak_type == 'asymmetric':
                amp, cen, wid, asym = popt[param_idx:param_idx+4]
                param_idx += 4
                
                area = amp * np.pi * wid
                
                peaks_info.append({
                    'type': 'asymmetric',
                    'amplitude': amp,
                    'center': cen,
                    'width': wid,
                    'asymmetry': asym,
                    'area': area
                })
        
        return peaks_info

def lock_centers_from_820(peak_configs_532: List[PeakConfig], 
                          result_820: dict) -> List[PeakConfig]:
    fitted_centers = [p['center'] for p in result_820['peaks']]
    
    locked_configs = []
    eps = 0.01
    for i, config in enumerate(peak_configs_532):
        new_config = copy.deepcopy(config)
        new_config.center = fitted_centers[i]
        new_config.center_range = (fitted_centers[i] - eps, fitted_centers[i] + eps)
        locked_configs.append(new_config)
    
    return locked_configs


def analyze_dual_wavelength_custom(particles_data,
                                 peak_configs_820: List[PeakConfig],
                                 peak_configs_532: List[PeakConfig],
                                 plot_fits=True,
                                 plot_xlim=(600, 675),
                                 plot_which_powers='first',
                                 particles_to_analyze=None,
                                 scatter_plot=False,
                                 scatter_size=20,
                                 scatter_alpha=0.8,
                                 scatter_every_n=1,
                                 lock_532_to_820=False):  # 新增参数
    """
    Analyze both 820nm and 532nm data with fully customizable peak configurations
    
    Parameters:
    -----------
    particles_data : dict
        Particle data dictionary
    peak_configs_820 : List[PeakConfig]
        Peak configurations for 820nm
    peak_configs_532 : List[PeakConfig]
        Peak configurations for 532nm
    plot_fits : bool
        Whether to plot fitting results
    plot_xlim : tuple
        Wavelength range for plotting (min, max)
    plot_which_powers : str or list
        'first', 'last', 'all', or list of indices
    particles_to_analyze : list or None
        Specific particles to analyze, or None for all
    scatter_plot : bool
        If True, plot raw data as scatter points
    scatter_size : float
        Size of scatter points
    scatter_alpha : float
        Transparency of scatter points
    scatter_every_n : int
        Plot every n-th point for scatter
    lock_532_to_820 : bool
        If True, 532nm peak centers are locked to the corresponding 820nm fitted centers.
        Requires peak_configs_820 and peak_configs_532 to have the same number of peaks.
        For each particle and each power index, the 820nm fit is done first,
        then the 532nm fit uses the 820nm fitted centers as fixed values.
    
    Returns:
    --------
    results_820, results_532 : dict
        Fitting results for both wavelengths
    """
    
    fitter = CustomPeakFitter()
    results_820 = {}
    results_532 = {}
    
    if particles_to_analyze is None:
        particles_to_analyze = list(particles_data.keys())
    
    if lock_532_to_820 and len(peak_configs_820) != len(peak_configs_532):
        print(f"WARNING: lock_532_to_820=True but peak counts differ "
              f"(820: {len(peak_configs_820)}, 532: {len(peak_configs_532)}). "
              f"Will lock the first {min(len(peak_configs_820), len(peak_configs_532))} peaks.")
    
    total_fits = 0
    successful_fits = 0
    
    for particle_name in particles_to_analyze:
        if particle_name not in particles_data:
            continue
        
        particle = particles_data[particle_name]
        print(f"\nAnalyzing {particle_name}...")
        
        # ==================== Fit 820nm first ====================
        if 'pl_820' in particle and particle['pl_820'] is not None:
            results_820[particle_name] = []
            n_powers_820 = len(particle['pl_820'])
            
            print(f"  820nm: Fitting {n_powers_820} power points...")
            
            for power_idx, spectrum in enumerate(particle['pl_820']):
                wavelengths = particle['pl_820_wavelengths']
                power = particle['pl_820_powers'][power_idx]
                
                total_fits += 1
                result = fitter.fit_spectrum(wavelengths, spectrum, peak_configs_820)
                
                if result['success']:
                    result['power'] = power
                    result['power_index'] = power_idx
                    results_820[particle_name].append(result)
                    successful_fits += 1
                    
                    should_plot = False
                    if plot_fits:
                        if plot_which_powers == 'all':
                            should_plot = True
                        elif plot_which_powers == 'first' and power_idx == 0:
                            should_plot = True
                        elif plot_which_powers == 'last' and power_idx == n_powers_820 - 1:
                            should_plot = True
                        elif isinstance(plot_which_powers, list) and power_idx in plot_which_powers:
                            should_plot = True
                    
                    if should_plot:
                        plot_custom_fit(wavelengths, spectrum, result,
                                      peak_configs_820, particle_name,
                                      power, '820nm', xlim=plot_xlim,
                                      scatter_plot=scatter_plot,
                                      scatter_size=scatter_size,
                                      scatter_alpha=scatter_alpha,
                                      scatter_every_n=scatter_every_n)
                else:
                    print(f"    Failed at power index {power_idx} ({power:.1f} µW): {result.get('error', '')}")
        
        # ==================== Fit 532nm ====================
        if 'pl_532' in particle and particle['pl_532'] is not None:
            results_532[particle_name] = []
            n_powers_532 = len(particle['pl_532'])
            
            print(f"  532nm: Fitting {n_powers_532} power points...")
            
            for power_idx, spectrum in enumerate(particle['pl_532']):
                wavelengths = particle['pl_532_wavelengths']
                power = particle['pl_532_powers'][power_idx]
                
                # 决定这次532 fit用的peak configs
                configs_for_this_fit = peak_configs_532
                
                if lock_532_to_820 and particle_name in results_820:
                    # 找到对应的820nm结果来锁center
                    # 优先用同一个power_idx，如果没有就用最近的
                    matched_820 = None
                    for r820 in results_820[particle_name]:
                        if r820['power_index'] == power_idx:
                            matched_820 = r820
                            break
                    
                    # 如果没有完全对应的power_idx，用最后一个成功的820结果
                    if matched_820 is None and results_820[particle_name]:
                        matched_820 = results_820[particle_name][-1]
                        print(f"    Note: No matching 820nm power_idx={power_idx}, "
                              f"using 820nm power_idx={matched_820['power_index']} centers")
                    
                    if matched_820 is not None:
                        configs_for_this_fit = lock_centers_from_820(
                            peak_configs_532, matched_820
                        )
                        centers_str = ', '.join([f"{p['center']:.1f}" for p in matched_820['peaks']])
                        if power_idx == 0:
                            print(f"    Locking 532nm centers to 820nm: [{centers_str}] nm")
                
                total_fits += 1
                result = fitter.fit_spectrum(wavelengths, spectrum, configs_for_this_fit)
                
                if result['success']:
                    result['power'] = power
                    result['power_index'] = power_idx
                    result['centers_locked_to_820'] = (configs_for_this_fit is not peak_configs_532)
                    results_532[particle_name].append(result)
                    successful_fits += 1
                    
                    should_plot = False
                    if plot_fits:
                        if plot_which_powers == 'all':
                            should_plot = True
                        elif plot_which_powers == 'first' and power_idx == 0:
                            should_plot = True
                        elif plot_which_powers == 'last' and power_idx == n_powers_532 - 1:
                            should_plot = True
                        elif isinstance(plot_which_powers, list) and power_idx in plot_which_powers:
                            should_plot = True
                    
                    if should_plot:
                        plot_custom_fit(wavelengths, spectrum, result,
                                      configs_for_this_fit, particle_name,
                                      power, '532nm (locked)' if result.get('centers_locked_to_820') else '532nm',
                                      xlim=plot_xlim,
                                      scatter_plot=scatter_plot,
                                      scatter_size=scatter_size,
                                      scatter_alpha=scatter_alpha,
                                      scatter_every_n=scatter_every_n)
                else:
                    print(f"    Failed at power index {power_idx} ({power:.1f} µW): {result.get('error', '')}")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Fitting Summary:")
    print(f"  Total fits attempted: {total_fits}")
    print(f"  Successful fits: {successful_fits} ({successful_fits/total_fits*100:.1f}%)" if total_fits > 0 else "  No fits attempted")
    print(f"  820nm particles: {len(results_820)}")
    print(f"  532nm particles: {len(results_532)}")
    if lock_532_to_820:
        print(f"  Mode: 532nm centers LOCKED to 820nm fitted positions")
    
    if results_820:
        first_particle = list(results_820.keys())[0]
        if results_820[first_particle]:
            powers_820 = [r['power'] for r in results_820[first_particle]]
            print(f"  820nm power points: {len(powers_820)} ({powers_820[0]:.1f} to {powers_820[-1]:.1f} µW)")
    
    if results_532:
        first_particle = list(results_532.keys())[0]
        if results_532[first_particle]:
            powers_532 = [r['power'] for r in results_532[first_particle]]
            print(f"  532nm power points: {len(powers_532)} ({powers_532[0]:.1f} to {powers_532[-1]:.1f} µW)")
    
    print(f"{'='*60}")
    
    return results_820, results_532


def plot_custom_fit(wavelengths, spectrum, fit_result, peak_configs, 
                   particle_name, power, wavelength_label, 
                   xlim=(600, 675),
                   scatter_plot=False,
                   scatter_size=20,
                   scatter_alpha=0.8,
                   scatter_every_n=1):
    """Plot fitting results with individual peaks"""
    
    plt.figure(figsize=(10, 6))
    
    mask = (wavelengths >= xlim[0]) & (wavelengths <= xlim[1])
    wl_plot = wavelengths[mask]
    
    spectrum_norm = spectrum / np.max(spectrum)
    spectrum_plot = spectrum_norm[mask]
    fit_plot = fit_result['fitted_curve'][mask]
    
    if scatter_plot:
        indices = np.arange(0, len(wl_plot), scatter_every_n)
        plt.scatter(wl_plot[indices], spectrum_plot[indices], 
                   s=scatter_size, 
                   alpha=scatter_alpha, 
                   color='blue',
                   label='Data', 
                   zorder=5)
    else:
        plt.plot(wl_plot, spectrum_plot, 'b-', label='Data', linewidth=2)
    
    plt.plot(wl_plot, fit_plot, 'r--', 
             label=f'Fit (R²={fit_result["r_squared"]:.3f})', linewidth=2)
    
    fitter = CustomPeakFitter()
    for i, (peak_info, config) in enumerate(zip(fit_result['peaks'], peak_configs)):
        if config.peak_type == 'gaussian':
            single_peak = fitter._gaussian(wavelengths, 
                                          peak_info['amplitude'],
                                          peak_info['center'],
                                          peak_info['width'])
        elif config.peak_type == 'lorentzian':
            single_peak = fitter._lorentzian(wavelengths,
                                            peak_info['amplitude'],
                                            peak_info['center'],
                                            peak_info['width'])
        elif config.peak_type == 'voigt':
            single_peak = fitter._voigt(wavelengths,
                                       peak_info['amplitude'],
                                       peak_info['center'],
                                       peak_info['width_gaussian'],
                                       peak_info['width_lorentzian'])
        elif config.peak_type == 'asymmetric':
            single_peak = fitter._asymmetric_lorentzian(wavelengths,
                                                       peak_info['amplitude'],
                                                       peak_info['center'],
                                                       peak_info['width'],
                                                       peak_info['asymmetry'])
        
        single_peak_plot = single_peak[mask]
        
        plt.plot(wl_plot, single_peak_plot, '--', alpha=0.7,
                label=f'Peak {i+1} ({config.peak_type}): {peak_info["center"]:.1f}nm')
    
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Normalized PL Intensity')
    plt.title(f'{particle_name} - {wavelength_label} - Power: {power:.1f}µW')
    plt.xlim(xlim)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()



# Define custom peak configurations for 820nm
peak_configs_820 = [
    # Peak 1: 
    PeakConfig(
        peak_type='gaussian',
        center=625,
        center_range=(620, 640),
        width=1,
        width_range=8
    ),
    # Peak 2: 
    PeakConfig(
        peak_type='gaussian',
        center=635,
        center_range=(625, 650),
        width=1,
        width_range=5
    ),
    # Peak 3: 
    PeakConfig(
        peak_type='gaussian',
        center=665,
        center_range=(655, 675),
        width=1,
        width_range=8,
        #asymmetry=0.1,
        #asymmetry_range=(-0.2, 0.3)
    )
]

# Define custom peak configurations for 532nm
peak_configs_532 = [
    PeakConfig(
        peak_type='gaussian',
        center=630,
        center_range=(610, 630),
        width=1,
        width_range=8
    ),
    # Peak 2: 
    PeakConfig(
        peak_type='gaussian',
        center=645,
        center_range=(632, 648),
        width=1,
        width_range=8
    ),
    # Peak 3: 
    PeakConfig(
        peak_type='gaussian',
        center=650,
        center_range=(645, 665),
        width=1,
        width_range=8
    )
]


    
results_820, results_532 = analyze_dual_wavelength_custom(
    filtered_particles,
    peak_configs_820=peak_configs_820,
    peak_configs_532=peak_configs_532,
    plot_fits=True,
    particles_to_analyze=['Particle_45'],  # Or None for all
    plot_which_powers=[3] ,
    scatter_plot=True,
    lock_532_to_820=True,       # 启用散点图
    scatter_size=30,        # 可选：调整散点大小
    scatter_alpha=0.3,
    scatter_every_n=12
)

#%%Manual peak fitting
import numpy as np
from scipy.special import wofz
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union
import pandas as pd
import copy
import os
from datetime import datetime


@dataclass
class ManualPeak:
    """定义一个peak的参数"""
    peak_type: str = 'lorentzian'
    amplitude: float = 0.5
    center: float = 630.0
    width: float = 9.0
    width_lorentzian: float = 0.0  # Only for voigt
    asymmetry: float = 0.0         # Only for asymmetric
    label: str = ''
    fixed: bool = False            # 自适应时完全固定
    fixed_center: bool = False     # 自适应时只固定center


# ==================== Peak functions ====================

def gaussian(x, amp, cen, wid):
    return amp * np.exp(-(x - cen)**2 / (2 * wid**2))

def lorentzian(x, amp, cen, wid):
    return amp * wid**2 / ((x - cen)**2 + wid**2)

def voigt(x, amp, cen, wid_g, wid_l):
    z = ((x - cen) + 1j * wid_l) / (wid_g * np.sqrt(2))
    return amp * np.real(wofz(z)) / (wid_g * np.sqrt(2 * np.pi))

def asymmetric_lorentzian(x, amp, cen, wid, asym):
    wid_left = wid * (1 - asym)
    wid_right = wid * (1 + asym)
    y = np.zeros_like(x)
    mask_left = x < cen
    mask_right = x >= cen
    if np.any(mask_left):
        y[mask_left] = amp * wid_left**2 / ((x[mask_left] - cen)**2 + wid_left**2)
    if np.any(mask_right):
        y[mask_right] = amp * wid_right**2 / ((x[mask_right] - cen)**2 + wid_right**2)
    return y

def eval_peak(x, peak: ManualPeak):
    if peak.peak_type == 'gaussian':
        return gaussian(x, peak.amplitude, peak.center, peak.width)
    elif peak.peak_type == 'lorentzian':
        return lorentzian(x, peak.amplitude, peak.center, peak.width)
    elif peak.peak_type == 'voigt':
        return voigt(x, peak.amplitude, peak.center, peak.width, peak.width_lorentzian)
    elif peak.peak_type == 'asymmetric':
        return asymmetric_lorentzian(x, peak.amplitude, peak.center, peak.width, peak.asymmetry)
    else:
        raise ValueError(f"Unknown peak type: {peak.peak_type}")

def eval_all(x, peaks: List[ManualPeak]):
    individual = [eval_peak(x, p) for p in peaks]
    total = np.sum(individual, axis=0)
    return individual, total


# ==================== Save / Load ====================

def save_result(result, filename, append=True):
    """
    保存fitting结果到txt文件
    
    Parameters:
    -----------
    result : dict
        manual_fit返回的结果
    filename : str
        文件名，例如 'fit_results.txt'
    append : bool
        True=追加到文件末尾（推荐，这样每次fit都存进同一个文件）
        False=覆盖文件
    """
    mode = 'a' if append else 'w'
    
    with open(filename, mode, encoding='utf-8') as f:
        f.write(f"\n{'#'*80}\n")
        f.write(f"# {result.get('title', 'Untitled')}  |  {result.get('mode', 'manual')}\n")
        f.write(f"# Saved at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# R² = {result['r_squared']:.6f}\n")
        f.write(f"{'#'*80}\n\n")
        
        # Peak parameters (easy to copy back)
        f.write("## Peak Parameters\n")
        f.write(f"{'Label':<14s} {'Type':<14s} {'Center(nm)':>10s} {'Amplitude':>10s} "
                f"{'Width':>8s} {'FWHM':>8s} {'Area':>10s} {'Fraction':>10s}")
        
        # Check if any voigt or asymmetric
        has_voigt = any(p['type'] == 'voigt' for p in result['peak_summary'])
        has_asym = any(p['type'] == 'asymmetric' for p in result['peak_summary'])
        if has_voigt:
            f.write(f" {'Width_L':>8s}")
        if has_asym:
            f.write(f" {'Asymmetry':>10s}")
        f.write(f" {'Status':>14s}\n")
        
        f.write("-" * 120 + "\n")
        
        for p in result['peak_summary']:
            fwhm_str = f"{p['fwhm']:.2f}" if p['fwhm'] is not None else "N/A"
            status = 'FIXED' if p.get('fixed') else ('cen_fixed' if p.get('fixed_center') else 'free')
            
            f.write(f"{p['label']:<14s} {p['type']:<14s} {p['center']:10.2f} {p['amplitude']:10.4f} "
                    f"{p['width']:8.2f} {fwhm_str:>8s} {p['area']:10.4f} {p['fraction']:10.2%}")
            if has_voigt:
                f.write(f" {p.get('width_lorentzian', 0):8.2f}")
            if has_asym:
                f.write(f" {p.get('asymmetry', 0):10.4f}")
            f.write(f" {status:>14s}\n")
        
        f.write("\n")
        
        # Reproducible code snippet
        f.write("## Reproduce this fit (copy-paste into notebook)\n")
        f.write("# peaks = [\n")
        for p in result['peak_summary']:
            peak = None
            for pk in result['peaks']:
                lbl = pk.label if pk.label else ''
                if lbl == p['label'] or (not lbl and not p['label']):
                    peak = pk
                    break
            if peak is None:
                continue
            
            extras = ""
            if peak.peak_type == 'voigt':
                extras += f", width_lorentzian={peak.width_lorentzian:.4f}"
            if peak.peak_type == 'asymmetric':
                extras += f", asymmetry={peak.asymmetry:.4f}"
            if peak.fixed:
                extras += ", fixed=True"
            if peak.fixed_center:
                extras += ", fixed_center=True"
            
            f.write(f"#     ManualPeak('{peak.peak_type}', {peak.amplitude:.4f}, "
                    f"{peak.center:.2f}, {peak.width:.2f}{extras}, "
                    f"label='{peak.label}'),\n")
        f.write("# ]\n\n")
        
        f.write("\n")
    
    print(f"  ✓ Results saved to: {os.path.abspath(filename)}")


def save_result_csv(result, filename):
    """
    保存完整的wavelength + peak数据到csv
    """
    if 'df' in result:
        result['df'].to_csv(filename, index=False)
        print(f"  ✓ Data saved to: {os.path.abspath(filename)}")
    else:
        print("  No DataFrame in result. Run manual_fit with return_df=True.")


def load_peaks_from_txt(filename, section_index=-1):
    """
    从保存的txt文件里读取peak参数，返回List[ManualPeak]
    
    Parameters:
    -----------
    filename : str
    section_index : int
        第几组结果（-1=最后一组，0=第一组）
    
    Returns:
    --------
    List[ManualPeak]
    """
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by section markers
    sections = content.split('#' * 80)
    # Filter out empty sections
    sections = [s for s in sections if 'ManualPeak' in s]
    
    if not sections:
        print("No peak data found in file.")
        return []
    
    section = sections[section_index]
    
    peaks = []
    for line in section.split('\n'):
        line = line.strip()
        if line.startswith('#     ManualPeak('):
            # Parse the ManualPeak constructor call
            code = line.lstrip('#').strip().rstrip(',')
            try:
                peak = eval(code)
                peaks.append(peak)
            except Exception as e:
                print(f"  Warning: Could not parse line: {line} ({e})")
    
    if peaks:
        print(f"  Loaded {len(peaks)} peaks from {filename}")
        for p in peaks:
            print(f"    {p.label}: {p.peak_type} at {p.center:.1f}nm, A={p.amplitude:.4f}, w={p.width:.1f}")
    
    return peaks


# ==================== Auto-detect peaks ====================

def auto_detect_peaks(wavelengths, spectrum, xlim=(600, 675),
                      n_peaks=3, min_prominence=0.05,
                      smooth_window=15, peak_type='lorentzian',
                      default_width=9.0):
    """自动检测peaks作为初始猜测"""
    n_peaks = min(max(n_peaks, 1), 5)
    spec = spectrum / np.max(spectrum)
    
    mask = (wavelengths >= xlim[0]) & (wavelengths <= xlim[1])
    wl = wavelengths[mask]
    sp = spec[mask]
    
    if smooth_window > 0 and len(sp) > smooth_window:
        if smooth_window % 2 == 0:
            smooth_window += 1
        sp_smooth = savgol_filter(sp, smooth_window, 3)
    else:
        sp_smooth = sp
    
    peak_indices, properties = find_peaks(sp_smooth, prominence=min_prominence, distance=5)
    
    if len(peak_indices) == 0:
        print("  Auto-detect: No peaks found. Using evenly spaced defaults.")
        centers = np.linspace(xlim[0] + 10, xlim[1] - 10, n_peaks)
        return [
            ManualPeak(peak_type=peak_type, amplitude=0.5, center=c,
                      width=default_width, label=f'Peak {i+1}')
            for i, c in enumerate(centers)
        ]
    
    prominences = properties['prominences']
    sorted_idx = np.argsort(prominences)[::-1][:n_peaks]
    sorted_idx = sorted_idx[np.argsort(peak_indices[sorted_idx])]
    
    peaks = []
    for i, idx in enumerate(sorted_idx):
        cen = wl[peak_indices[idx]]
        amp = sp_smooth[peak_indices[idx]]
        peaks.append(ManualPeak(
            peak_type=peak_type, amplitude=float(amp),
            center=float(cen), width=default_width, label=f'Peak {i+1}'
        ))
    
    print(f"  Auto-detected {len(peaks)} peaks at: "
          f"{', '.join([f'{p.center:.1f}nm (A={p.amplitude:.2f})' for p in peaks])}")
    return peaks


# ==================== Adaptive fit ====================

def adaptive_fit(wavelengths, spectrum, peaks: List[ManualPeak],
                 xlim=(600, 675),
                 center_tolerance=5.0,
                 width_range=(3.0, 25.0),
                 amp_range=(0.01, 2.0),
                 maxfev=10000):
    """基于初始值做自适应优化"""
    spec = spectrum / np.max(spectrum)
    
    p0, lb, ub = [], [], []
    free_peak_indices = []
    
    for i, peak in enumerate(peaks):
        if peak.fixed:
            continue
        free_peak_indices.append(i)
        
        p0.append(peak.amplitude)
        lb.append(amp_range[0])
        ub.append(amp_range[1])
        
        p0.append(peak.center)
        if peak.fixed_center:
            lb.append(peak.center - 0.01)
            ub.append(peak.center + 0.01)
        else:
            lb.append(peak.center - center_tolerance)
            ub.append(peak.center + center_tolerance)
        
        p0.append(peak.width)
        lb.append(width_range[0])
        ub.append(width_range[1])
        
        if peak.peak_type == 'voigt':
            p0.append(peak.width_lorentzian)
            lb.append(width_range[0])
            ub.append(width_range[1])
        elif peak.peak_type == 'asymmetric':
            p0.append(peak.asymmetry)
            lb.append(-0.5)
            ub.append(0.5)
    
    if len(p0) == 0:
        print("  All peaks are fixed, nothing to optimize.")
        return peaks
    
    fixed_contribution = np.zeros_like(wavelengths, dtype=float)
    for i, peak in enumerate(peaks):
        if peak.fixed:
            fixed_contribution += eval_peak(wavelengths, peak)
    target = spec - fixed_contribution
    
    free_peaks_template = [peaks[i] for i in free_peak_indices]
    
    def model(x, *params):
        y = np.zeros_like(x)
        pidx = 0
        for pt in free_peaks_template:
            amp = params[pidx]; cen = params[pidx+1]; wid = params[pidx+2]
            pidx += 3
            if pt.peak_type == 'gaussian':
                y += gaussian(x, amp, cen, wid)
            elif pt.peak_type == 'lorentzian':
                y += lorentzian(x, amp, cen, wid)
            elif pt.peak_type == 'voigt':
                wid_l = params[pidx]; pidx += 1
                y += voigt(x, amp, cen, wid, wid_l)
            elif pt.peak_type == 'asymmetric':
                asym = params[pidx]; pidx += 1
                y += asymmetric_lorentzian(x, amp, cen, wid, asym)
        return y
    
    try:
        popt, pcov = curve_fit(model, wavelengths, target,
                               p0=p0, bounds=(lb, ub), maxfev=maxfev)
        
        updated_peaks = copy.deepcopy(peaks)
        pidx = 0
        for fi in free_peak_indices:
            updated_peaks[fi].amplitude = popt[pidx]
            updated_peaks[fi].center = popt[pidx+1]
            updated_peaks[fi].width = popt[pidx+2]
            pidx += 3
            if updated_peaks[fi].peak_type == 'voigt':
                updated_peaks[fi].width_lorentzian = popt[pidx]; pidx += 1
            elif updated_peaks[fi].peak_type == 'asymmetric':
                updated_peaks[fi].asymmetry = popt[pidx]; pidx += 1
        
        print(f"\n  Adaptive fit results:")
        for i, (old, new) in enumerate(zip(peaks, updated_peaks)):
            lbl = old.label or f'Peak {i+1}'
            if old.fixed:
                print(f"    {lbl}: FIXED")
            else:
                print(f"    {lbl}: center {old.center:.1f}→{new.center:.1f} "
                      f"(Δ{new.center-old.center:+.1f}), "
                      f"amp {old.amplitude:.3f}→{new.amplitude:.3f}, "
                      f"width {old.width:.1f}→{new.width:.1f}")
        
        return updated_peaks
        
    except Exception as e:
        print(f"  Adaptive fit failed: {e}")
        return peaks


# ==================== Main manual_fit ====================

def manual_fit(wavelengths, spectrum, peaks: List[ManualPeak],
               xlim=(600, 675),
               normalize=True,
               scatter_plot=True,
               scatter_size=20,
               scatter_alpha=0.3,
               scatter_every_n=12,
               title='Manual Fit',
               return_df=True,
               adapt=False,
               adapt_center_tolerance=5.0,
               adapt_width_range=(3.0, 25.0),
               adapt_amp_range=(0.01, 2.0),
               save_to=None,
               save_csv=None,
               save_append=True):
    """
    手动/半自适应fitting
    
    Parameters:
    -----------
    wavelengths, spectrum : arrays
    peaks : List[ManualPeak]
        1-5个peak
    xlim : tuple
        显示和计算范围
    normalize : bool
    scatter_plot, scatter_size, scatter_alpha, scatter_every_n :
        散点图参数
    title : str
    return_df : bool
    adapt : bool
        启用自适应微调
    adapt_center_tolerance, adapt_width_range, adapt_amp_range :
        自适应参数范围
    save_to : str or None
        保存结果到txt文件。例如 'fit_results.txt'
        每次fit自动追加到同一个文件
    save_csv : str or None
        保存完整数据到csv。例如 'fit_data.csv'
    save_append : bool
        txt文件是追加还是覆盖
    
    Usage:
    ------
    # 纯手动
    result = manual_fit(wl, spec, [
        ManualPeak('lorentzian', 0.5, 625, 9, label='P1'),
        ManualPeak('lorentzian', 0.8, 635, 9, label='P2'),
    ], save_to='my_fits.txt')
    
    # 半自适应 + 保存
    result = manual_fit(wl, spec, [...], adapt=True,
                        save_to='my_fits.txt', save_csv='fit_data.csv')
    
    # 锁center
    result = manual_fit(wl, spec, [
        ManualPeak('lorentzian', 0.5, 630.0, 9, label='P1', fixed_center=True),
        ManualPeak('lorentzian', 0.8, 638.1, 9, label='P2', fixed_center=True),
    ], adapt=True, save_to='my_fits.txt')
    
    # 读回之前的结果继续调
    old_peaks = load_peaks_from_txt('my_fits.txt')
    old_peaks[0].amplitude = 0.6  # 改一改
    result = manual_fit(wl, spec, old_peaks, save_to='my_fits.txt')
    """
    
    if len(peaks) > 5:
        print(f"WARNING: {len(peaks)} peaks, using first 5.")
        peaks = peaks[:5]
    if len(peaks) == 0:
        raise ValueError("Need at least 1 peak!")
    
    if normalize:
        spec = spectrum / np.max(spectrum)
    else:
        spec = spectrum.copy()
    
    mode_str = 'manual'
    if adapt:
        mode_str = 'adaptive'
        print(f"  Running adaptive fit (center_tol=±{adapt_center_tolerance}nm)...")
        peaks = adaptive_fit(wavelengths, spectrum, peaks,
                            xlim=xlim,
                            center_tolerance=adapt_center_tolerance,
                            width_range=adapt_width_range,
                            amp_range=adapt_amp_range)
    
    individual, total = eval_all(wavelengths, peaks)
    
    mask_fit = (wavelengths >= xlim[0]) & (wavelengths <= xlim[1])
    ss_res = np.sum((spec[mask_fit] - total[mask_fit])**2)
    ss_tot = np.sum((spec[mask_fit] - np.mean(spec[mask_fit]))**2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    residuals = spec - total
    
    # ==================== Plot ====================
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), height_ratios=[3, 1], sharex=True)
    mask = (wavelengths >= xlim[0]) & (wavelengths <= xlim[1])
    wl = wavelengths[mask]
    
    ax = axes[0]
    if scatter_plot:
        indices = np.arange(0, len(wl), scatter_every_n)
        ax.scatter(wl[indices], spec[mask][indices],
                  s=scatter_size, alpha=scatter_alpha, color='blue',
                  label='Data', zorder=5)
    else:
        ax.plot(wl, spec[mask], 'b-', label='Data', linewidth=2)
    
    ax.plot(wl, total[mask], 'r-',
            label=f'Total fit (R²={r_squared:.4f})', linewidth=2)
    
    colors = plt.cm.Set1(np.linspace(0, 1, max(len(peaks), 1)))
    for i, (peak, peak_y) in enumerate(zip(peaks, individual)):
        lbl = peak.label if peak.label else f'Peak {i+1}'
        status = ' [FIXED]' if peak.fixed else (' [cen fixed]' if peak.fixed_center else '')
        ax.plot(wl, peak_y[mask], '--', color=colors[i], alpha=0.8, linewidth=1.5,
                label=f'{lbl}{status}: {peak.center:.1f}nm, A={peak.amplitude:.3f}, w={peak.width:.1f}')
        ax.axvline(peak.center, color=colors[i], alpha=0.2, linestyle=':')
    
    ax.set_ylabel('Normalized PL Intensity' if normalize else 'PL Intensity')
    ax.set_title(f'{title} ({mode_str})  |  R² = {r_squared:.4f}')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(wl, residuals[mask], 'k-', linewidth=1)
    ax2.axhline(0, color='r', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylabel('Residual')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(xlim)
    plt.tight_layout()
    plt.show()
    
    # ==================== Peak Summary ====================
    peak_summary = []
    total_area_in_range = np.sum(total[mask])
    
    for i, (peak, peak_y) in enumerate(zip(peaks, individual)):
        lbl = peak.label if peak.label else f'Peak {i+1}'
        
        if peak.peak_type == 'gaussian':
            area = peak.amplitude * peak.width * np.sqrt(2 * np.pi)
            fwhm = 2.355 * peak.width
        elif peak.peak_type == 'lorentzian':
            area = peak.amplitude * np.pi * peak.width
            fwhm = 2 * peak.width
        elif peak.peak_type == 'voigt':
            area = peak.amplitude * np.sqrt(2 * np.pi) * peak.width
            fwhm = None
        elif peak.peak_type == 'asymmetric':
            area = peak.amplitude * np.pi * peak.width
            fwhm = 2 * peak.width
        
        info = {
            'label': lbl,
            'type': peak.peak_type,
            'amplitude': peak.amplitude,
            'center': peak.center,
            'width': peak.width,
            'fwhm': fwhm,
            'area': area,
            'max_value': np.max(peak_y[mask]),
            'fraction': np.sum(peak_y[mask]) / total_area_in_range if total_area_in_range > 0 else 0,
            'fixed': peak.fixed,
            'fixed_center': peak.fixed_center
        }
        if peak.peak_type == 'voigt':
            info['width_lorentzian'] = peak.width_lorentzian
        if peak.peak_type == 'asymmetric':
            info['asymmetry'] = peak.asymmetry
        peak_summary.append(info)
    
    # Print
    print(f"\n{'='*80}")
    print(f"  {title} ({mode_str})  |  R² = {r_squared:.4f}  |  {len(peaks)} peaks")
    print(f"{'='*80}")
    for p in peak_summary:
        fix_str = ' [FIXED]' if p['fixed'] else (' [cen fixed]' if p['fixed_center'] else '')
        fwhm_str = f'FWHM={p["fwhm"]:.1f}nm' if p['fwhm'] is not None else f'wid_L={p.get("width_lorentzian", 0):.1f}'
        print(f"  {p['label']:12s}{fix_str:14s} | {p['type']:12s} | "
              f"center={p['center']:7.1f}nm | amp={p['amplitude']:.4f} | "
              f"w={p['width']:.1f} | {fwhm_str} | "
              f"area={p['area']:.4f} | frac={p['fraction']:.1%}")
    print(f"{'='*80}")
    
    # Build result
    result = {
        'peaks': peaks,
        'individual_peaks': individual,
        'total_fit': total,
        'r_squared': r_squared,
        'residuals': residuals,
        'peak_summary': peak_summary,
        'wavelengths': wavelengths,
        'spectrum_normalized': spec,
        'title': title,
        'mode': mode_str
    }
    
    if return_df:
        df_data = {
            'wavelength': wavelengths,
            'spectrum': spec,
            'total_fit': total,
            'residual': residuals
        }
        for i, (peak, peak_y) in enumerate(zip(peaks, individual)):
            col = peak.label if peak.label else f'peak_{i+1}'
            df_data[col] = peak_y
        result['df'] = pd.DataFrame(df_data)
        print(f"  DataFrame columns: {list(result['df'].columns)}")
    
    # ==================== Auto save ====================
    if save_to:
        save_result(result, save_to, append=save_append)
    
    if save_csv:
        save_result_csv(result, save_csv)
    
    return result


# ==================== Batch fit ====================

def batch_manual_fit(particles_data, peaks_dict,
                     wavelength_key='pl_820_wavelengths',
                     spectrum_key='pl_820',
                     power_key='pl_820_powers',
                     power_indices=None,
                     xlim=(600, 675),
                     adapt=False,
                     adapt_center_tolerance=5.0,
                     scatter_plot=True,
                     scatter_size=20,
                     scatter_alpha=0.3,
                     scatter_every_n=12,
                     save_to=None,
                     save_csv_prefix=None):
    """
    批量fit多个particles
    
    Parameters:
    -----------
    peaks_dict : dict or List[ManualPeak]
        List = 所有particle用同样的peaks
        dict = {particle_name: List[ManualPeak]}
    save_to : str or None
        所有结果追加到同一个txt
    save_csv_prefix : str or None
        每个particle/power存一个csv，例如 'data_' → 'data_Particle_1_3.csv'
    """
    all_results = {}
    
    for pname, pdata in particles_data.items():
        if spectrum_key not in pdata or pdata[spectrum_key] is None:
            continue
        
        wavelengths = pdata[wavelength_key]
        spectra = pdata[spectrum_key]
        powers = pdata[power_key]
        
        if isinstance(peaks_dict, list):
            peaks_template = peaks_dict
        elif isinstance(peaks_dict, dict):
            if pname not in peaks_dict:
                continue
            peaks_template = peaks_dict[pname]
        else:
            raise ValueError("peaks_dict must be List[ManualPeak] or dict")
        
        indices = power_indices if power_indices is not None else list(range(len(spectra)))
        
        all_results[pname] = []
        for pidx in indices:
            if pidx >= len(spectra):
                continue
            
            peaks_copy = copy.deepcopy(peaks_template)
            csv_name = f"{save_csv_prefix}{pname}_p{pidx}.csv" if save_csv_prefix else None
            
            result = manual_fit(
                wavelengths, spectra[pidx], peaks_copy,
                xlim=xlim,
                title=f'{pname} - {powers[pidx]:.1f}µW',
                adapt=adapt,
                adapt_center_tolerance=adapt_center_tolerance,
                scatter_plot=scatter_plot,
                scatter_size=scatter_size,
                scatter_alpha=scatter_alpha,
                scatter_every_n=scatter_every_n,
                save_to=save_to,
                save_csv=csv_name
            )
            result['power'] = powers[pidx]
            result['power_index'] = pidx
            all_results[pname].append(result)
    
    return all_results


peaks_820 = [
    ManualPeak('gaussian', amplitude=0.8, center=635, width=7, label='P1'),
    ManualPeak('gaussian', amplitude=0.72, center=648, width=7, label='P2'),
    ManualPeak('gaussian', amplitude=0.25, center=662.5, width=7, label='P3'),
    #ManualPeak('gaussian', amplitude=0.1, center=677, width=7, label='P4'),
    #ManualPeak('gaussian', amplitude=0.1, center=615, width=8, label='P5'),
]

peaks_532 = [
    ManualPeak('gaussian', amplitude=0.8, center=635, width=7, label='P1'),
    ManualPeak('gaussian', amplitude=0.72, center=648, width=7, label='P2'),
    ManualPeak('gaussian', amplitude=0.25, center=662.5, width=7, label='P3'),
    #ManualPeak('gaussian', amplitude=0.1, center=677, width=8, label='P4'),
]






# 取某个particle的某个power point
particle = filtered_particles['Particle_128']

# 820nm
wavelengths_820 = particle['pl_820_wavelengths']
spectrum_820 = particle['pl_820'][3]  # index 3 = 第4个power point
power_820 = particle['pl_820_powers'][3]

# 532nm
wavelengths_532 = particle['pl_532_wavelengths']
spectrum_532 = particle['pl_532'][1]
power_532 = particle['pl_532_powers'][1]




result = manual_fit(
    wavelengths_820, spectrum_820, peaks_820,
    xlim=(600, 690),
    scatter_plot=True,
    scatter_size=30,
    scatter_alpha=0.3,
    scatter_every_n=12,
    title='Particle_128 - 820nm - P3',
    save_csv='Particle_128-820-P3.csv'
)

#%%hand fitted plot simple position
'''
hand fitted loading data and plot 
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import re


def load_fit_csvs(folder='.', pattern=None, xlim=(600, 675)):
    """
    从文件夹读取所有 Particle_X-820-PY.csv / Particle_X-532-PY.csv
    并计算每个peak的integrated area
    
    Parameters:
    -----------
    folder : str
        CSV文件所在的文件夹路径
    pattern : str or None
        自定义glob pattern，None则自动搜索 Particle_*.csv
    xlim : tuple
        积分范围 (nm)
    
    Returns:
    --------
    dict: {
        '820': {
            particle_number: {
                'power_index': int,
                'peaks': {'P1': area, 'P2': area, ...},
                'total_area': float,
                'df': DataFrame
            },
            ...
        },
        '532': { ... }
    }
    """
    if pattern is None:
        pattern = os.path.join(folder, 'Particle_*-*-P*.csv')
    
    files = glob.glob(pattern)
    
    if not files:
        print(f"No CSV files found with pattern: {pattern}")
        print(f"Looking in: {os.path.abspath(folder)}")
        return None
    
    print(f"Found {len(files)} CSV files")
    
    data = {'820': {}, '532': {}}
    
    for fpath in sorted(files):
        fname = os.path.basename(fpath)
        
        # 解析文件名: Particle_30-820-P3.csv
        match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
        if not match:
            print(f"  Skipping (unrecognized name): {fname}")
            continue
        
        particle_num = int(match.group(1))
        wavelength = match.group(2)  # '820' or '532'
        power_idx = int(match.group(3))
        
        if wavelength not in data:
            print(f"  Skipping (unknown wavelength {wavelength}): {fname}")
            continue
        
        try:
            df = pd.read_csv(fpath)
        except Exception as e:
            print(f"  Error reading {fname}: {e}")
            continue
        
        # 找peak列: 不是 wavelength, spectrum, total_fit, residual 的就是peak
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols = [c for c in df.columns if c not in non_peak_cols]
        
        if 'wavelength' not in df.columns:
            print(f"  Skipping (no wavelength column): {fname}")
            continue
        
        # 在xlim范围内积分
        mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
        df_range = df[mask]
        
        if len(df_range) < 2:
            print(f"  Skipping (no data in xlim range): {fname}")
            continue
        
        wl = df_range['wavelength'].values
        dx = np.mean(np.diff(wl))  # 平均波长间隔
        
        peaks_areas = {}
        for col in peak_cols:
            # 数值积分 (trapezoid)
            area = np.trapz(df_range[col].values, wl)
            peaks_areas[col] = area
        
        total_area = sum(peaks_areas.values())
        
        # 找每个peak的center（最大值位置）
        peaks_centers = {}
        for col in peak_cols:
            idx_max = df_range[col].values.argmax()
            peaks_centers[col] = wl[idx_max]
        
        data[wavelength][particle_num] = {
            'power_index': power_idx,
            'peaks': peaks_areas,
            'peaks_centers': peaks_centers,
            'total_area': total_area,
            'n_peaks': len(peak_cols),
            'peak_labels': peak_cols,
            'df': df,
            'filename': fname
        }
    
    # Summary
    for wl_key in ['820', '532']:
        n = len(data[wl_key])
        if n > 0:
            particles = sorted(data[wl_key].keys())
            peak_counts = [data[wl_key][p]['n_peaks'] for p in particles]
            print(f"\n  {wl_key}nm: {n} particles loaded (Particle_{particles[0]} to Particle_{particles[-1]})")
            print(f"    Peak counts: {dict(zip(particles, peak_counts))}")
    
    return data


def plot_areas_across_particles(data, 
                                 figsize=(14, 8),
                                 show_total=True,
                                 normalize=False,
                                 bar_plot=False,
                                 save_fig=None):
    """
    画每个particle的每个peak的area
    
    Parameters:
    -----------
    data : dict
        load_fit_csvs 返回的数据
    normalize : bool
        True = 每个particle的areas归一化到总和=1（看比例）
    bar_plot : bool
        True = 堆叠柱状图，False = 散点+连线
    save_fig : str
        保存路径
    """
    if data is None:
        print("No data to plot.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=normalize)
    
    colors_820 = ['#e41a1c', '#ff7f00', '#984ea3', '#a65628', '#f781bf']
    colors_532 = ['#377eb8', '#4daf4a', '#00ced1', '#2f4f4f', '#6495ed']
    
    for ax, wl_key, colors, title_wl in [
        (axes[0], '820', colors_820, '820nm'),
        (axes[1], '532', colors_532, '532nm')
    ]:
        if not data[wl_key]:
            ax.set_title(f'{title_wl} - No data')
            continue
        
        particles = sorted(data[wl_key].keys())
        
        # 收集所有可能的peak labels
        all_labels = []
        for p in particles:
            for lbl in data[wl_key][p]['peak_labels']:
                if lbl not in all_labels:
                    all_labels.append(lbl)
        
        if bar_plot:
            # 堆叠柱状图
            x = np.arange(len(particles))
            bottom = np.zeros(len(particles))
            
            for i, lbl in enumerate(all_labels):
                areas = []
                for p in particles:
                    d = data[wl_key][p]
                    a = d['peaks'].get(lbl, 0)
                    if normalize:
                        a = a / d['total_area'] if d['total_area'] > 0 else 0
                    areas.append(a)
                
                ax.bar(x, areas, bottom=bottom, 
                      color=colors[i % len(colors)], alpha=0.8,
                      label=f'{lbl}', edgecolor='white', linewidth=0.5)
                bottom += np.array(areas)
            
            ax.set_xticks(x)
            ax.set_xticklabels([f'P{p}' for p in particles], rotation=45, fontsize=8)
        
        else:
            # 散点 + 连线
            for i, lbl in enumerate(all_labels):
                x_vals = []
                y_vals = []
                for p in particles:
                    d = data[wl_key][p]
                    a = d['peaks'].get(lbl, None)
                    if a is not None:
                        if normalize:
                            a = a / d['total_area'] if d['total_area'] > 0 else 0
                        x_vals.append(p)
                        y_vals.append(a)
                
                if x_vals:
                    # 找一个有这个peak的particle来获取center
                    center_str = ''
                    for p in particles:
                        if lbl in data[wl_key][p].get('peaks_centers', {}):
                            center_str = f" ({data[wl_key][p]['peaks_centers'][lbl]:.0f}nm)"
                            break
                    
                    ax.scatter(x_vals, y_vals,
                              c=colors[i % len(colors)],
                              s=60, edgecolors='black', linewidths=0.5,
                              label=f'{lbl}{center_str}', zorder=5)
                    ax.plot(x_vals, y_vals,
                           color=colors[i % len(colors)],
                           alpha=0.4, linewidth=1.5)
            
            if show_total and not normalize:
                x_total = particles
                y_total = [data[wl_key][p]['total_area'] for p in particles]
                ax.scatter(x_total, y_total,
                          c='gray', marker='*', s=100,
                          edgecolors='black', linewidths=0.5,
                          label='Total', zorder=5)
                ax.plot(x_total, y_total,
                       color='gray', alpha=0.3, linewidth=2)
        
        ax.set_xlabel('Particle Number', fontsize=11)
        ax.set_ylabel('Fraction' if normalize else 'Integrated Area', fontsize=11)
        ax.set_title(f'{title_wl}', fontsize=13)
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Peak Areas Across Particles', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    
    plt.show()
    
    # Print table
    print_areas_table(data, normalize)


def plot_area_fractions(data, save_fig=None, figsize=(14, 6)):
    """
    画每个particle的peak area占比（堆叠柱状图）
    """
    plot_areas_across_particles(data, figsize=figsize, normalize=True, 
                                 bar_plot=True, save_fig=save_fig)


def print_areas_table(data, normalize=False):
    """打印areas汇总表"""
    for wl_key in ['820', '532']:
        if not data[wl_key]:
            continue
        
        particles = sorted(data[wl_key].keys())
        
        # 收集所有labels
        all_labels = []
        for p in particles:
            for lbl in data[wl_key][p]['peak_labels']:
                if lbl not in all_labels:
                    all_labels.append(lbl)
        
        print(f"\n{'='*90}")
        print(f"  {wl_key}nm Peak Areas {'(normalized)' if normalize else ''}")
        print(f"{'='*90}")
        
        header = f"  {'Particle':>10s}"
        for lbl in all_labels:
            header += f"  {lbl:>12s}"
        header += f"  {'Total':>12s}  {'N_peaks':>7s}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        
        for p in particles:
            d = data[wl_key][p]
            total = d['total_area']
            
            row = f"  {'P_'+str(p):>10s}"
            for lbl in all_labels:
                a = d['peaks'].get(lbl, 0)
                if normalize and total > 0:
                    row += f"  {a/total:12.1%}"
                else:
                    row += f"  {a:12.4f}"
            
            row += f"  {total:12.4f}  {d['n_peaks']:>7d}"
            print(row)
        
        print(f"{'='*90}")


def compare_820_532(data, save_fig=None, figsize=(12, 7)):
    """
    对比820和532的peak areas（只画两边都有的particles）
    """
    if not data['820'] or not data['532']:
        print("Need both 820nm and 532nm data.")
        return
    
    common_particles = sorted(set(data['820'].keys()) & set(data['532'].keys()))
    
    if not common_particles:
        print("No common particles between 820nm and 532nm.")
        return
    
    print(f"  Common particles: {common_particles}")
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Left: total area comparison
    ax = axes[0]
    total_820 = [data['820'][p]['total_area'] for p in common_particles]
    total_532 = [data['532'][p]['total_area'] for p in common_particles]
    
    x = np.arange(len(common_particles))
    width = 0.35
    ax.bar(x - width/2, total_820, width, label='820nm', color='#e41a1c', alpha=0.8)
    ax.bar(x + width/2, total_532, width, label='532nm', color='#377eb8', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{p}' for p in common_particles], rotation=45, fontsize=8)
    ax.set_ylabel('Total Integrated Area')
    ax.set_title('Total Area: 820nm vs 532nm')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Right: 820/532 ratio
    ax = axes[1]
    ratios = [t8/t5 if t5 > 0 else 0 for t8, t5 in zip(total_820, total_532)]
    ax.bar(x, ratios, color='#984ea3', alpha=0.8)
    ax.axhline(1, color='red', linestyle='--', alpha=0.5, label='Ratio = 1')
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{p}' for p in common_particles], rotation=45, fontsize=8)
    ax.set_ylabel('Area Ratio (820nm / 532nm)')
    ax.set_title('820nm / 532nm Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    
    plt.show()


# ==================== Quick use ====================
from plot_csv_areas import load_fit_csvs, plot_areas_clean, plot_areas_per_particle, plot_areas_combined, compare_820_532

hand_fit_data = load_fit_csvs('C:/np_python/lab1/', xlim=(600, 690))
# 画法1: 820和532分开两个subplot
#plot_areas_vs_wavelength(hand_fit_data, save_fig='areas_vs_wl.png')

# 画法2: 全部画在一张图上（820=圆点, 532=方点）
plot_areas_combined(hand_fit_data, save_fig='areas_combined.png')

# 画法3: 单个particle的820 vs 532柱状图
plot_areas_per_particle(hand_fit_data, particle_num=1, save_fig='P1_areas.png')

# 画法4: 820/532总area对比
compare_820_532(hand_fit_data, save_fig='820_vs_532.png')
        
plot_areas_clean(hand_fit_data, save_fig='areas_clean.png')

#%%hand fit power dependence

exec(open(r'C:\np_python\lab1\power_dependence.py', encoding='utf-8').read())

# 主function: 自动读所有CSV并画图
result = power_dependence_from_csv(
    r'C:\np_python\lab1',                    # CSV文件夹
    particle_num=20,                          # particle编号
    filtered_particles=filtered_particles,    # 原始数据(取power值用)
    use_real_intensity=True,                  # 用真实intensity
    xlim=(600, 690),
    figsize=(14, 10),
    save_fig='P20_power_dep.png'
)

# 可选: log-log power law fit 拿 exponent n (Area ∝ Power^n)
power_law_fit(result, wl_label='820', save_fig='P15_820_loglog.png')
power_law_fit(result, wl_label='532', save_fig='P15_532_loglog.png')







#%% hand fitted PL peak ratio

exec(open(r'C:\np_python\lab1\dominance_analysis.py', encoding='utf-8').read())

# 1. 算P1/P2 ratio
ratio_data = calc_peak_ratio(
    r'C:\np_python\lab1',
    numerator='P1',          # 分子
    denominator='P2',        # 分母
    filtered_particles=filtered_particles,
    use_real_intensity=True,
    xlim=(600, 690),
    method='area'            # or 'intensity'
)


plot_peak_ratio_vs_df_peak_count(ratio_data, filtered_particles,
    df_peak_type='before',
    combined=True,
    show_individual=False,
    show_fit_line=True,
    figsize=(4, 4),          
    font_size=16,             # 小字号
    font_family='Arial',
    show_fit_annotation=False, 
    peak_count_range=(1, 3),#df peak count range
    save_fig='fig3_P1dP2_3-df-peak'
)
'''
plot_peak_ratio_vs_df(ratio_data, filtered_particles,
    df_peak_type='before',
    combined=True,
    show_individual=False,
    df_binning='highest_intensity',
    #df_binning='first_peak',
    #df_binning='all_peaks',
    bin_size=15,                  # bin宽度
    wavelength_range=(600, 900),  # bin范围
    figsize=(6, 5),
    font_size=16,
    save_fig='fig3_ratio_p1dp2_vs_df_highest_intensity'
)

plot_peak_ratio_vs_df(ratio_data, filtered_particles,
    df_peak_type='before',
    combined=True,
    show_individual=False,
    #df_binning='highest_intensity',
    #df_binning='first_peak',
    df_binning='all_peaks',
    bin_size=15,                  # bin宽度
    wavelength_range=(600, 900),  # bin范围
    figsize=(6, 5),
    font_size=16,
    save_fig='fig3_ratio_p1dp2_vs_df_all_peaks'
)
'''

plot_peak_ratio_vs_df(ratio_data, filtered_particles,
    df_peak_type='before',
    combined=True,
    show_individual=False,
    show_fit_line=True,
    show_fit_annotation=False, 
    #df_binning='highest_intensity',
    df_binning='first_peak',
    #df_binning='all_peaks',
    bin_size=15,                  # bin宽度
    wavelength_range=(600, 700),  # bin范围
    figsize=(4,4),
    plot_xlim=(600, 720),
    font_size=16,
    save_fig='fig3_ratio_p1dp2_vs_df_first_peak'
)

def plot_pl_for_df_bin(filtered_particles, peak_results,
                       bin_center,                    # ★ 要看的 bin 中心波长 (nm)
                       bin_size=10,                   # 与 plot_peak_ratio_vs_df 一致
                       df_peak_type='before',         # 'before' or 'after'
                       df_binning='first_peak',       # 'first_peak', 'highest_intensity', 'all_peaks'
                       wavelength_range=(600, 730),
                       indices_532=None,
                       indices_820=None,
                       normalize_820=True,
                       figsize=(10, 5),
                       save_path=None,
                       dpi=300):
    """
    Plot all PL spectra (532 + 820) for particles falling in a specific DF bin.

    Parameters:
    -----------
    filtered_particles : dict
        Particle data
    peak_results : dict
        Peak detection results from plot_data_improved_peaks()
    bin_center : float
        Centre wavelength of the bin to inspect (nm).
        e.g. bin_size=10 and bin_center=650 → particles with DF peak in [645, 655)
    bin_size : float
        Bin width in nm, must match what was used in plot_peak_ratio_vs_df
    df_peak_type : str
        'before' or 'after'
    df_binning : str
        'first_peak'        → use lowest-wavelength main peak
        'highest_intensity' → use main peak at highest DF intensity
        'all_peaks'         → particle included if ANY main peak falls in bin
    wavelength_range : tuple
        (min, max) nm — only peaks within this range are considered
    indices_532 : None, int, or list
        Which 532nm power indices to plot (None = all)
    indices_820 : None, int, or list
        Which 820nm power indices to plot (None = all)
    normalize_820 : bool
        Apply sqrt to 820nm PL
    figsize : tuple
        Figure size
    save_path : str or None
        If given, saves PNG + PDF to save_path/png/ and save_path/pdf/
    dpi : int
    """
    import os

    COLOR_532 = '#1fb45c'
    COLOR_820 = '#db732b'
    SCALE_532 = 1e5

    plt.rcParams.update({
        'font.family':           'Arial',
        'font.size':             16,
        'axes.labelsize':        16,
        'axes.titlesize':        18,
        'xtick.labelsize':       14,
        'ytick.labelsize':       14,
        'legend.fontsize':       11,
        'legend.frameon':        False,
        'xtick.direction':       'in',
        'ytick.direction':       'in',
        'xtick.major.size':      6,
        'ytick.major.size':      6,
        'xtick.minor.visible':   False,
        'ytick.minor.visible':   False,
    })

    # ── helper: get the representative DF wavelength for a particle ──────
    def get_df_wavelength(particle_name):
        if particle_name not in peak_results:
            return None
        pr   = peak_results[particle_name]
        pdat = pr.get(df_peak_type, {})
        mwls = pdat.get('main_wavelengths', [])

        # filter to wavelength_range
        wl_min, wl_max = wavelength_range
        mwls = [w for w in mwls if wl_min <= w <= wl_max]

        if not mwls:
            return None

        if df_binning == 'first_peak':
            return min(mwls)
        elif df_binning == 'highest_intensity':
            x_df = filtered_particles[particle_name]['df_wavelengths']
            spec = filtered_particles[particle_name][f'df_{df_peak_type}']
            intensities = [spec[np.argmin(np.abs(x_df - w))] for w in mwls]
            return mwls[np.argmax(intensities)]
        elif df_binning == 'all_peaks':
            # return list — handled separately below
            return mwls
        return None

    # ── helper: process power indices ────────────────────────────────────
    def process_indices(requested, max_len):
        if requested is None:
            return list(range(max_len))
        if isinstance(requested, int):
            requested = [requested]
        return [i for i in requested if 0 <= i < max_len]

    # ── find particles in this bin ────────────────────────────────────────
    bin_lo = bin_center - bin_size / 2
    bin_hi = bin_center + bin_size / 2

    particles_in_bin = []
    for name in filtered_particles:
        wl = get_df_wavelength(name)
        if wl is None:
            continue
        if df_binning == 'all_peaks':
            # include if any peak falls in bin
            if any(bin_lo <= w < bin_hi for w in wl):
                particles_in_bin.append(name)
        else:
            if bin_lo <= wl < bin_hi:
                particles_in_bin.append(name)

    print(f"\nBin [{bin_lo:.0f}, {bin_hi:.0f}) nm  →  {len(particles_in_bin)} particle(s) found")
    for n in particles_in_bin:
        print(f"  {n}")

    if not particles_in_bin:
        print("Nothing to plot.")
        return

    # ── build figure ─────────────────────────────────────────────────────
    fig, ax1 = plt.subplots(figsize=figsize, constrained_layout=True)
    ax2 = ax1.twinx()

    n = len(particles_in_bin)

    for i, pname in enumerate(particles_in_bin):
        data = filtered_particles[pname]

        # alpha: spread particles so overlaps are visible
        alpha = max(0.25, 0.85 - 0.4 * (n - 1) / max(1, n - 1) * (1 - i / max(1, n - 1)))

        # ── 532 nm ───────────────────────────────────────────────────────
        if data.get('pl_532') is not None and len(data['pl_532']) > 0:
            x532    = data['pl_532_wavelengths']
            pow532  = data['pl_532_powers']
            vidx532 = process_indices(indices_532, len(pow532))

            for j, idx in enumerate(vidx532):
                label = pname if (j == 0 and i == 0) else (pname if j == 0 else None)
                ax1.plot(x532, data['pl_532'][idx] / SCALE_532,
                         color=COLOR_532,
                         linewidth=1.8,
                         linestyle='-',
                         alpha=alpha,
                         label=label)

        # ── 820 nm ───────────────────────────────────────────────────────
        if data.get('pl_820') is not None and len(data['pl_820']) > 0:
            x820    = data['pl_820_wavelengths']
            pow820  = data['pl_820_powers']
            vidx820 = process_indices(indices_820, len(pow820))

            for j, idx in enumerate(vidx820):
                pl_data = data['pl_820'][idx] ** 0.5 if normalize_820 else data['pl_820'][idx]
                ax2.plot(x820, pl_data,
                         color=COLOR_820,
                         linewidth=1.8,
                         linestyle='--',
                         alpha=alpha)

    # ── labels & spines ───────────────────────────────────────────────────
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel(r'532 nm PL ($\times10^{5}$ cts mW$^{-1}$ s$^{-1}$)',
                   color=COLOR_532)
    ax1.tick_params(axis='y', labelcolor=COLOR_532)
    ax1.spines['left'].set_color(COLOR_532)
    ax1.spines['left'].set_linewidth(2)

    yl820 = (r'820 nm PL (cts mW$^{-1}$ s$^{-1}$)'
             if normalize_820 else
             r'820 nm PL (cts mW$^{-1}$ s$^{-1}$)')
    ax2.set_ylabel(yl820, color=COLOR_820)
    ax2.tick_params(axis='y', labelcolor=COLOR_820)
    ax2.spines['right'].set_color(COLOR_820)
    ax2.spines['right'].set_linewidth(2)

    ax1.set_xlim(600, 690)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax1.tick_params(which='major', top=True)
    ax2.tick_params(which='major')

    # ── legend: dummy lines for 532/820 + particle count ─────────────────
    from matplotlib.lines import Line2D
    legend_els = [
        Line2D([0], [0], color=COLOR_532, lw=2, linestyle='-',
               label=f'532 nm excitation'),
        Line2D([0], [0], color=COLOR_820, lw=2, linestyle='--',
               label=f'820 nm excitation'),
    ]
    ax1.legend(handles=legend_els, loc='upper left')

    ax1.set_title(
        f'DF bin [{bin_lo:.0f}–{bin_hi:.0f}) nm  '
        f'({df_binning}, {df_peak_type})  '
        f'n = {n}',
        pad=10, fontsize=14)

    # ── save ──────────────────────────────────────────────────────────────
    if save_path:
        png_dir = os.path.join(save_path, 'png')
        pdf_dir = os.path.join(save_path, 'pdf')
        os.makedirs(png_dir, exist_ok=True)
        os.makedirs(pdf_dir, exist_ok=True)
        tag = f'bin_{bin_lo:.0f}_{bin_hi:.0f}nm'
        fig.savefig(os.path.join(png_dir, f'{tag}_PL.png'), dpi=dpi, bbox_inches='tight')
        fig.savefig(os.path.join(pdf_dir, f'{tag}_PL.pdf'), bbox_inches='tight')
        print(f"Saved → {tag}_PL.png / .pdf")

    plt.show()
    return fig, particles_in_bin
'''
fig, names = plot_pl_for_df_bin(
    filtered_particles,
    peak_results,
    bin_center=650,           # ★ 想看哪个 bin 就改这里
    bin_size=15,
    df_peak_type='before',
    df_binning='first_peak',
    wavelength_range=(600, 730),
    indices_532=1,
    indices_820=3,
    normalize_820=True,
    figsize=(10, 5),
    save_path='./bin_pl_plots'
)
'''
#%% PL plot with hand fitted PL peaks


exec(open(r'C:\np_python\lab1\plot_pl_fit.py', encoding='utf-8').read())

fig, ax = plot_pl_with_fit(
    r'C:\np_python\lab1\Particle_15-820-P3.csv',
    filtered_particles=filtered_particles,
    use_real_intensity=True,
    xlim=(600, 690),
    figsize=(3.5, 2.8),              # ← 调figure大小
    scatter_every_n=12,           # 数据点密度
   # show_residual=False,          # 下面加个residual panel
    show_individual_peaks=True,  # 每个peak单独画
    fill_peaks=True,             # 填充peak区域
    font_family='Arial',
   # normalize_by_power_time=True,   # ← 自动从pl_532_int_times拿
    auto_532_scale=True,
    font_size=10,
    title='QD-NPoM single particle',
    save_fig='P15_820_fit'        # 会同时生成 .pdf 和 .png
)

fig, axes = plot_pl_dual(
    r'C:\np_python\lab1',
    particle_num=15,
    power_idx_532=1,    # ← 532用P2
    power_idx_820=3,
    filtered_particles=filtered_particles,
    use_real_intensity=True,
    #normalize_by_power_time=True,
    auto_532_scale=True,
    xlim=(600, 690),
    figsize=(3.5, 5),
    scatter_every_n=12,
    font_size=10,
    title='Particle 15',
    save_fig='P15_dual'
)

fig, axes = plot_multiple_pl_fits(
    [
        r'C:\np_python\lab1\Particle_15-820-P3.csv',
        r'C:\np_python\lab1\Particle_15-532-P1.csv',
    ],
    filtered_particles=filtered_particles,
    use_real_intensity=True,
    ncols=2,                     # 2x2 grid
    figsize=(9, 6),
    save_fig='paper_figure_2_test'
)
#%% DF area adaptive vs hand fitted peak ratio
exec(open(r'C:\np_python\lab1\df_area_analysis.py', encoding='utf-8').read())

# 1. 先看示例图确认积分范围合理不合理
df_areas = calc_df_area_adaptive(
    filtered_particles,
    df_peak_type='before',
    wl_start=600,            # 积分起点
    extend_fraction=0.5,     # 超过first peak多0.5倍L
    plot_example=15           # 画Particle_15的示例图
)

# 2. 画 DF area vs PL peak ratio
plot_df_area_vs_peak_ratio(
    filtered_particles,
    r'C:\np_python\lab1',
    numerator='P2', denominator='P3',
    df_peak_type='before',
    wl_start=600,
    normalize_df_area='remainder', # None for just area,
    #ratio=  adaptive_area / total_area(after 600), 
    #inverse for total_area / adaptive_area
    #remainder = total_area - adaptive_area
    extend_fraction=0.5,      # ← 调这个控制积分范围
    use_real_intensity=True,
    xlim_pl=(600, 690),
    combined=True,             # 820和532同一张图
    show_individual=True,      # False = 分bin画mean±SEM
    save_fig='df_area_vs_P1dP2'
)
#%% Nima idea of plot_df_excitation scattering intensity _vs_peak_ratio
exec(open(r'C:\np_python\lab1\df_area_analysis.py', encoding='utf-8').read())

plot_df_excitation_vs_peak_ratio(
    filtered_particles,
    r'C:\np_python\lab1',
    numerator='P1', denominator='P2',
    df_peak_type='before',
    window=5.0,              # DF在 excitation±5nm 范围内取平均
    combined=False,           # 820和532同一张图
    show_individual=True,    # False = 分bin画mean±SEM
    save_fig='df_exc_vs_ratio'
)

#%% df example plot
exec(open(r'C:\np_python\lab1\plot_df_examples.py', encoding='utf-8').read())

fig, axes, selected = plot_df_examples(
    filtered_particles,
    peak_counts=[1, 2, 3],    # 要展示的categories
    n_examples=3,                 # 每类随机选3个
    df_peak_type='before',
    xlim=(550, 850),
    show_peaks=True,              # 标注peak位置
    normalize=True,               # 归一化到0-1
    random_seed=42,               # 换个数字换一批particle
    figsize=(3.5, 2.8),
    font_size=10,
    save_fig='df_examples_grid'
)

fig, axes, selected = plot_df_examples_stacked(
    filtered_particles,
    peak_counts=[1, 2, 3],
    n_examples=3,
    normalize=True,
    vertical_spacing=1.2,        # 纵向间距
    save_fig='df_examples_stacked'
)

fig, ax, selected = plot_df_examples_single(
    filtered_particles,
    peak_counts=[1, 2, 3],
    normalize=True,
    vertical_spacing=1,
    figsize=(3.5, 4),
    random_seed=7,
    specific_particles={1: 'Particle_45',2: 'Particle_13'},
    save_fig='df_overview'
)

#%%DF peak PL fitting correlation

'''
DF peak PL fitting correlation

'''
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import TwoSlopeNorm


def check_data_structure_for_scatter(grouped_particles, results_820, results_532):
    """
    Debug function to check data structure compatibility
    """
    print("Checking data structures...")
    print("=" * 60)
    
    # Check grouped_particles structure
    print("1. Checking grouped_particles structure:")
    if 'particle_classifications' in grouped_particles:
        print("   ✓ Has 'particle_classifications'")
        sample_particle = list(grouped_particles['particle_classifications'].keys())[0]
        sample_class = grouped_particles['particle_classifications'][sample_particle]
        print(f"   Sample particle: {sample_particle}")
        print(f"   Available keys: {list(sample_class.keys())}")
    else:
        print("   ✗ Missing 'particle_classifications'")
    
    if 'by_bin' in grouped_particles:
        print("   ✓ Has 'by_bin'")
        print(f"   Number of bins: {len(grouped_particles['by_bin'])}")
        for bin_name, particles in list(grouped_particles['by_bin'].items())[:2]:
            print(f"   {bin_name}: {len(particles)} particles")
    
    # Check results structure
    print("\n2. Checking results_820 structure:")
    if results_820:
        sample_particle = list(results_820.keys())[0]
        print(f"   Sample particle: {sample_particle}")
        print(f"   Number of power points: {len(results_820[sample_particle])}")
        if results_820[sample_particle]:
            sample_result = results_820[sample_particle][0]
            print(f"   Keys in result: {list(sample_result.keys())}")
            if 'peaks' in sample_result:
                print(f"   Number of peaks: {len(sample_result['peaks'])}")
                if sample_result['peaks']:
                    print(f"   Peak keys: {list(sample_result['peaks'][0].keys())}")
    
    print("=" * 60)


def plot_df_peak_power_ratio_scatter_fixed(grouped_particles, 
                                          results_820, 
                                          results_532,
                                          wavelength='820',
                                          ratio_type='amplitude',
                                          ratio_pair=(1, 2),  # P2/P3
                                          use_first_df_peak=True,  # Use first DF peak instead
                                          bin_names=None,
                                          power_index=None,
                                          figsize=(12, 5),
                                          cmap='RdBu_r',  # Changed to diverging colormap
                                          show_bin_boundaries=True,
                                          marker_size=100,
                                          debug=False,
                                          center_value=1.0,  # New parameter for centering
                                          vmin=None,  # Optional manual color scale limits
                                          vmax=None):
    """
    Fixed version of scatter plot that works with your data structure
    Now with diverging colors centered at 1.0 and swapped axes
    """
    
    if debug:
        check_data_structure_for_scatter(grouped_particles, results_820, results_532)
    
    # Select PL results
    pl_results = results_820 if wavelength == '820' else results_532
    
    # Get particle data
    particle_data = grouped_particles.get('particle_data', {})
    
    # Get bins to analyze
    if bin_names is None:
        bins = grouped_particles['by_bin']
        bin_names = [k for k, v in bins.items() if v and len(v) > 0]
        bin_names.sort()
    
    print(f"\nCreating scatter plot for {wavelength}nm data")
    print(f"Peak ratio: P{ratio_pair[0]+1}/P{ratio_pair[1]+1} ({ratio_type})")
    print(f"Analyzing {len(bin_names)} bins")
    
    # Collect data
    scatter_data = {
        'df_peaks': [],
        'powers': [],
        'ratios': [],
        'particles': [],
        'bins': []
    }
    
    particles_processed = 0
    particles_with_df = 0
    particles_with_pl = 0
    valid_ratios = 0
    
    # Process each bin
    for bin_name in bin_names:
        particles = grouped_particles['by_bin'][bin_name]
        
        for particle_name in particles:
            particles_processed += 1
            
            # Get DF peak position from particle data
            df_peak_position = None
            
            # Method 1: From particle_classifications if available
            if 'particle_classifications' in grouped_particles:
                if particle_name in grouped_particles['particle_classifications']:
                    particle_class = grouped_particles['particle_classifications'][particle_name]
                    
                    if use_first_df_peak:
                        sorted_peaks = particle_class.get('sorted_peaks', [])
                        df_peak_position = sorted_peaks[0] if sorted_peaks else None
                    else:
                        df_peak_position = particle_class.get('highest_intensity_peak')
            
            # Method 2: From particle_data DF peaks
            if df_peak_position is None and particle_name in particle_data:
                data = particle_data[particle_name]
                if 'df_peaks' in data and 'before' in data['df_peaks']:
                    peaks_before = data['df_peaks']['before'].get('all_wavelengths', [])
                    if peaks_before:
                        if use_first_df_peak:
                            df_peak_position = min(peaks_before)
                        else:
                            # Find highest intensity peak
                            df_spectrum = data.get('df_before', [])
                            df_wavelengths = data.get('df_wavelengths', [])
                            if len(df_spectrum) > 0 and len(df_wavelengths) > 0:
                                max_intensities = []
                                for peak_wl in peaks_before:
                                    idx = np.argmin(np.abs(df_wavelengths - peak_wl))
                                    max_intensities.append(df_spectrum[idx])
                                if max_intensities:
                                    max_idx = np.argmax(max_intensities)
                                    df_peak_position = peaks_before[max_idx]
            
            if df_peak_position is None:
                continue
            
            particles_with_df += 1
            
            # Get PL fitting results
            if particle_name not in pl_results:
                continue
            
            particle_pl_results = pl_results[particle_name]
            if not particle_pl_results:
                continue
            
            particles_with_pl += 1
            
            # Process each power point
            for idx, pl_result in enumerate(particle_pl_results):
                # Check if we want this power index
                if power_index is not None and idx != power_index:
                    continue
                
                power = pl_result['power']
                peaks = pl_result['peaks']
                
                # Calculate ratio
                if len(peaks) > max(ratio_pair[0], ratio_pair[1]):
                    value1 = peaks[ratio_pair[0]][ratio_type]
                    value2 = peaks[ratio_pair[1]][ratio_type]
                    ratio = value1 / value2 if value2 != 0 else np.nan
                    
                    if not np.isnan(ratio):
                        scatter_data['df_peaks'].append(df_peak_position)
                        scatter_data['powers'].append(power)
                        scatter_data['ratios'].append(ratio)
                        scatter_data['particles'].append(particle_name)
                        scatter_data['bins'].append(bin_name)
                        valid_ratios += 1
    
    print(f"\nProcessing summary:")
    print(f"Total particles processed: {particles_processed}")
    print(f"Particles with DF peaks: {particles_with_df}")
    print(f"Particles with PL results: {particles_with_pl}")
    print(f"Valid ratio calculations: {valid_ratios}")
    
    # Convert to numpy arrays
    df_peaks = np.array(scatter_data['df_peaks'])
    powers = np.array(scatter_data['powers'])
    ratios = np.array(scatter_data['ratios'])
    
    if len(df_peaks) == 0:
        print("\nNo valid data points found!")
        print("Possible reasons:")
        print("- Peak fitting might have failed for these particles")
        print("- Not enough peaks for the requested ratio")
        print(f"- Requested ratio P{ratio_pair[0]+1}/P{ratio_pair[1]+1} requires at least {max(ratio_pair)+1} peaks")
        return scatter_data
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Determine color scale limits
    if vmin is None or vmax is None:
        # Calculate automatic limits based on data
        ratio_min, ratio_max = ratios.min(), ratios.max()
        
        # Make the scale symmetric around center_value
        max_deviation = max(abs(ratio_max - center_value), abs(ratio_min - center_value))
        
        if vmin is None:
            vmin = max(center_value - max_deviation, 0.1)  # Avoid going below 0.1
        if vmax is None:
            vmax = center_value + max_deviation
    
    # Create diverging normalization centered at 1.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=center_value, vmax=vmax)
    
    # Create scatter plot with swapped axes
    scatter = ax.scatter(powers, df_peaks, c=ratios, s=marker_size,
                        cmap=cmap, norm=norm, alpha=0.8, 
                        edgecolors='black', linewidth=0.5)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(f'{ratio_type.capitalize()} Ratio P{ratio_pair[0]+1}/P{ratio_pair[1]+1}', 
                   fontsize=16)
    
    # Add reference line at ratio = 1
    cbar.ax.axhline(y=center_value, color='black', linestyle='--', linewidth=2, alpha=0.5)
    
    # Add bin boundaries if requested (now horizontal lines)
    if show_bin_boundaries and 'statistics' in grouped_particles:
        if 'bin_edges' in grouped_particles['statistics']:
            bin_edges = grouped_particles['statistics']['bin_edges']
            for edge in bin_edges[1:-1]:  # Skip first and last
                ax.axhline(edge, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    
    # Labels and title (swapped)
    ax.set_xlabel(f'{wavelength}nm Laser Power (µW)', fontsize=16)
    ax.set_ylabel('DF Peak Position (nm)', fontsize=16)
    ax.set_title(f'Peak Ratio vs Power and DF Peak Position\n'
                 f'{len(df_peaks)} data points from {len(set(scatter_data["particles"]))} particles',
                 fontsize=16)
    ax.set_ylim(620, 680)  # Now for y-axis
    #ax.set_ylim(650, 750)
    # Add grid
    #ax.grid(True, alpha=0.3, which='both')
    
    # Print statistics
    print(f"\nPlot statistics:")
    print(f"Total data points: {len(df_peaks)}")
    print(f"Unique particles: {len(set(scatter_data['particles']))}")
    print(f"DF peak range: {df_peaks.min():.1f} - {df_peaks.max():.1f} nm")
    print(f"Power range: {powers.min():.1f} - {powers.max():.1f} µW")
    print(f"Ratio range: {ratios.min():.3f} - {ratios.max():.3f}")
    print(f"Color scale: {vmin:.3f} - {vmax:.3f} (centered at {center_value})")
    
    plt.tight_layout()
    plt.show()
    
    return scatter_data


# Simple wrapper for checking peak availability
def check_peak_availability(results_820, results_532):
    """
    Check how many peaks are available in the fitting results
    """
    print("Checking peak availability...")
    print("=" * 60)
    
    for name, results in [("820nm", results_820), ("532nm", results_532)]:
        if results:
            peak_counts = []
            for particle, particle_results in results.items():
                for result in particle_results:
                    if 'peaks' in result:
                        peak_counts.append(len(result['peaks']))
            
            if peak_counts:
                print(f"\n{name} results:")
                print(f"  Particles with results: {len(results)}")
                print(f"  Peak count range: {min(peak_counts)} - {max(peak_counts)}")
                print(f"  Most common peak count: {max(set(peak_counts), key=peak_counts.count)}")
                
                # Count how many have enough peaks for different ratios
                for n in range(1, 5):
                    count = sum(1 for c in peak_counts if c >= n)
                    print(f"  Results with >={n} peaks: {count} ({count/len(peak_counts)*100:.1f}%)")


# Example usage:

# 1. First check what peaks are available
#check_peak_availability(results_820, results_532)

# 2. Plot with enhanced visualization
scatter_data = plot_df_peak_power_ratio_scatter_fixed(
    grouped_bins_by_1st_peak_no_1peak,
    results_820,
    results_532,
    wavelength='820',
    ratio_type='area',
    ratio_pair=(1, 2),  # P2/P3(1,2)
    use_first_df_peak=True,
    debug=False,
    cmap='seismic',  # Red-Blue diverging colormap
    center_value=1.24,  # Center the color scale at 1
    vmin=None,  # Let it auto-calculate
    vmax=None,  # Let it auto-calculate
    marker_size=20  # Slightly larger markers
)

# Alternative colormaps you might want to try:
# cmap='coolwarm'  # Another nice diverging colormap
# cmap='seismic'   # More dramatic red-blue
# cmap='bwr'       # Basic blue-white-red
# cmap='PRGn'      # Purple-Green diverging

def get_ratio_mean(results, ratio_pair=(1,2), ratio_type='amplitude', wavelength='820'):
    """Quick function to get mean ratio"""
    ratios = []
    for particle, particle_results in results.items():
        for result in particle_results:
            peaks = result.get('peaks', [])
            if len(peaks) > max(ratio_pair):
                v1 = peaks[ratio_pair[0]][ratio_type]
                v2 = peaks[ratio_pair[1]][ratio_type]
                if v2 != 0:
                    ratios.append(v1/v2)
    
    if ratios:
        mean = np.mean(ratios)
        print(f"{wavelength}nm P{ratio_pair[0]+1}/P{ratio_pair[1]+1} mean: {mean:.3f}")
        return mean
    else:
        print("No valid data")
        return None

# 使用：
get_ratio_mean(results_820, (1,2))  # P2/P3 for 820nm

#%%Heatmap

'''
DF peak PL fitting correlation - Heatmap version

'''
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import TwoSlopeNorm
from scipy.interpolate import griddata


def plot_df_peak_power_ratio_heatmap(grouped_particles, 
                                    results_820, 
                                    results_532,
                                    wavelength='820',
                                    ratio_type='amplitude',
                                    ratio_pair=(1, 2),  # P2/P3
                                    use_first_df_peak=True,
                                    bin_names=None,
                                    power_index=None,
                                    figsize=(12, 8),
                                    cmap='RdBu_r',
                                    center_value=1.0,
                                    vmin=None,
                                    vmax=None,
                                    df_bins=20,  # Number of bins for DF peak axis
                                    power_bins=15,  # Number of bins for power axis
                                    interpolation='nearest',  # 'nearest', 'bilinear', 'cubic'
                                    show_grid=True,
                                    show_counts=False,  # Show count of particles in each bin
                                    min_count=1,  # Minimum particles per bin to show
                                    debug=False):
    """
    Create a heatmap of peak ratios vs DF peak position and power
    """
    
    if debug:
        check_data_structure_for_scatter(grouped_particles, results_820, results_532)
    
    # Select PL results
    pl_results = results_820 if wavelength == '820' else results_532
    
    # Get particle data
    particle_data = grouped_particles.get('particle_data', {})
    
    # Get bins to analyze
    if bin_names is None:
        bins = grouped_particles['by_bin']
        bin_names = [k for k, v in bins.items() if v and len(v) > 0]
        bin_names.sort()
    
    print(f"\nCreating heatmap for {wavelength}nm data")
    print(f"Peak ratio: P{ratio_pair[0]+1}/P{ratio_pair[1]+1} ({ratio_type})")
    print(f"Analyzing {len(bin_names)} bins")
    
    # Collect data
    df_peaks_list = []
    powers_list = []
    ratios_list = []
    
    particles_processed = 0
    particles_with_df = 0
    particles_with_pl = 0
    valid_ratios = 0
    
    # Process each bin
    for bin_name in bin_names:
        particles = grouped_particles['by_bin'][bin_name]
        
        for particle_name in particles:
            particles_processed += 1
            
            # Get DF peak position
            df_peak_position = None
            
            # Method 1: From particle_classifications
            if 'particle_classifications' in grouped_particles:
                if particle_name in grouped_particles['particle_classifications']:
                    particle_class = grouped_particles['particle_classifications'][particle_name]
                    
                    if use_first_df_peak:
                        sorted_peaks = particle_class.get('sorted_peaks', [])
                        df_peak_position = sorted_peaks[0] if sorted_peaks else None
                    else:
                        df_peak_position = particle_class.get('highest_intensity_peak')
            
            # Method 2: From particle_data DF peaks
            if df_peak_position is None and particle_name in particle_data:
                data = particle_data[particle_name]
                if 'df_peaks' in data and 'before' in data['df_peaks']:
                    peaks_before = data['df_peaks']['before'].get('all_wavelengths', [])
                    if peaks_before:
                        if use_first_df_peak:
                            df_peak_position = min(peaks_before)
                        else:
                            df_spectrum = data.get('df_before', [])
                            df_wavelengths = data.get('df_wavelengths', [])
                            if len(df_spectrum) > 0 and len(df_wavelengths) > 0:
                                max_intensities = []
                                for peak_wl in peaks_before:
                                    idx = np.argmin(np.abs(df_wavelengths - peak_wl))
                                    max_intensities.append(df_spectrum[idx])
                                if max_intensities:
                                    max_idx = np.argmax(max_intensities)
                                    df_peak_position = peaks_before[max_idx]
            
            if df_peak_position is None:
                continue
            
            particles_with_df += 1
            
            # Get PL fitting results
            if particle_name not in pl_results:
                continue
            
            particle_pl_results = pl_results[particle_name]
            if not particle_pl_results:
                continue
            
            particles_with_pl += 1
            
            # Process each power point
            for idx, pl_result in enumerate(particle_pl_results):
                if power_index is not None and idx != power_index:
                    continue
                
                power = pl_result['power']
                peaks = pl_result['peaks']
                
                # Calculate ratio
                if len(peaks) > max(ratio_pair[0], ratio_pair[1]):
                    value1 = peaks[ratio_pair[0]][ratio_type]
                    value2 = peaks[ratio_pair[1]][ratio_type]
                    ratio = value1 / value2 if value2 != 0 else np.nan
                    
                    if not np.isnan(ratio):
                        df_peaks_list.append(df_peak_position)
                        powers_list.append(power)
                        ratios_list.append(ratio)
                        valid_ratios += 1
    
    print(f"\nProcessing summary:")
    print(f"Total particles processed: {particles_processed}")
    print(f"Particles with DF peaks: {particles_with_df}")
    print(f"Particles with PL results: {particles_with_pl}")
    print(f"Valid ratio calculations: {valid_ratios}")
    
    # Convert to numpy arrays
    df_peaks = np.array(df_peaks_list)
    powers = np.array(powers_list)
    ratios = np.array(ratios_list)
    
    if len(df_peaks) == 0:
        print("\nNo valid data points found!")
        return None
    
    # Create 2D histogram bins
    df_peak_edges = np.linspace(df_peaks.min(), df_peaks.max(), df_bins + 1)
    power_edges = np.linspace(powers.min(), powers.max(), power_bins + 1)
    
    # Calculate bin centers for plotting
    df_peak_centers = (df_peak_edges[:-1] + df_peak_edges[1:]) / 2
    power_centers = (power_edges[:-1] + power_edges[1:]) / 2
    
    # Create 2D grid
    power_grid, df_grid = np.meshgrid(power_centers, df_peak_centers)
    
    # Bin the data and calculate mean ratios
    ratio_grid = np.full((df_bins, power_bins), np.nan)
    count_grid = np.zeros((df_bins, power_bins))
    
    for i in range(len(df_peaks)):
        df_bin = np.digitize(df_peaks[i], df_peak_edges) - 1
        power_bin = np.digitize(powers[i], power_edges) - 1
        
        # Handle edge cases
        df_bin = np.clip(df_bin, 0, df_bins - 1)
        power_bin = np.clip(power_bin, 0, power_bins - 1)
        
        if np.isnan(ratio_grid[df_bin, power_bin]):
            ratio_grid[df_bin, power_bin] = ratios[i]
            count_grid[df_bin, power_bin] = 1
        else:
            # Update running average
            n = count_grid[df_bin, power_bin]
            ratio_grid[df_bin, power_bin] = (ratio_grid[df_bin, power_bin] * n + ratios[i]) / (n + 1)
            count_grid[df_bin, power_bin] += 1
    
    # Apply minimum count threshold
    ratio_grid[count_grid < min_count] = np.nan
    
    # Optional: Interpolate missing values
    if interpolation != 'none':
        # Create mask for valid data
        valid_mask = ~np.isnan(ratio_grid)
        if np.sum(valid_mask) > 3:  # Need at least 3 points for interpolation
            # Get coordinates of valid points
            valid_points = np.column_stack(np.where(valid_mask))
            valid_values = ratio_grid[valid_mask]
            
            # Create grid of all points
            all_points = np.column_stack([df_grid.ravel(), power_grid.ravel()])
            
            # Interpolate
            try:
                interpolated = griddata(
                    np.column_stack([df_peak_centers[valid_points[:, 0]], 
                                   power_centers[valid_points[:, 1]]]),
                    valid_values,
                    all_points,
                    method=interpolation
                )
                ratio_grid_interp = interpolated.reshape(ratio_grid.shape)
                # Keep original data where available
                ratio_grid_interp[valid_mask] = ratio_grid[valid_mask]
                ratio_grid = ratio_grid_interp
            except:
                print("Interpolation failed, using original data")
    
    # Determine color scale limits
    if vmin is None or vmax is None:
        valid_ratios = ratios[~np.isnan(ratios)]
        ratio_min, ratio_max = valid_ratios.min(), valid_ratios.max()
        max_deviation = max(abs(ratio_max - center_value), abs(ratio_min - center_value))
        
        if vmin is None:
            vmin = max(center_value - max_deviation, 0.1)
        if vmax is None:
            vmax = center_value + max_deviation
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create diverging normalization
    norm = TwoSlopeNorm(vmin=vmin, vcenter=center_value, vmax=vmax)
    
    # Plot heatmap
    im = ax.pcolormesh(power_edges, df_peak_edges, ratio_grid, 
                       cmap=cmap, norm=norm, shading='auto')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(f'{ratio_type.capitalize()} Ratio P{ratio_pair[0]+1}/P{ratio_pair[1]+1}', 
                   fontsize=16)
    
    # Add reference line at ratio = 1
    cbar.ax.axhline(y=center_value, color='black', linestyle='--', linewidth=2, alpha=0.5)
    
    # Optional: Show particle counts
    if show_counts:
        for i in range(df_bins):
            for j in range(power_bins):
                if count_grid[i, j] >= min_count:
                    ax.text(power_centers[j], df_peak_centers[i], 
                           f'{int(count_grid[i, j])}',
                           ha='center', va='center', fontsize=8,
                           color='white' if ratio_grid[i, j] < center_value else 'black')
    
    # Labels and title
    ax.set_xlabel(f'{wavelength}nm Laser Power (µW)', fontsize=16)
    ax.set_ylabel('DF Peak Position (nm)', fontsize=16)
    ax.set_title(f'Peak Ratio Heatmap\n'
                 f'{len(df_peaks)} data points from {len(set(zip(df_peaks_list, powers_list)))} unique conditions',
                 fontsize=16)
    #ax.set_ylim(628, 678)
    ax.set_ylim(660, 730)
    # Add grid
    if show_grid:
        ax.grid(True, alpha=0.3, which='both', color='gray', linewidth=0.5)
    
    # Print statistics
    print(f"\nHeatmap statistics:")
    print(f"Total data points: {len(df_peaks)}")
    print(f"Grid size: {df_bins} x {power_bins}")
    print(f"Bins with data: {np.sum(~np.isnan(ratio_grid))}")
    print(f"DF peak range: {df_peaks.min():.1f} - {df_peaks.max():.1f} nm")
    print(f"Power range: {powers.min():.1f} - {powers.max():.1f} µW")
    print(f"Ratio range: {ratios.min():.3f} - {ratios.max():.3f}")
    print(f"Color scale: {vmin:.3f} - {vmax:.3f} (centered at {center_value})")
    
    plt.tight_layout()
    plt.show()
    
    return {
        'ratio_grid': ratio_grid,
        'count_grid': count_grid,
        'df_peak_edges': df_peak_edges,
        'power_edges': power_edges,
        'raw_data': {
            'df_peaks': df_peaks,
            'powers': powers,
            'ratios': ratios
        }
    }


# Alternative: Contour plot version
def plot_df_peak_power_ratio_contour(grouped_particles, 
                                    results_820, 
                                    results_532,
                                    wavelength='820',
                                    ratio_type='amplitude',
                                    ratio_pair=(1, 2),
                                    use_first_df_peak=True,
                                    figsize=(12, 8),
                                    cmap='RdBu_r',
                                    center_value=1.0,
                                    n_levels=20,
                                    show_scatter=True,
                                    scatter_alpha=0.3):
    """
    Create a contour plot with optional scatter overlay
    """
    
    # First get the heatmap data
    heatmap_data = plot_df_peak_power_ratio_heatmap(
        grouped_particles, results_820, results_532,
        wavelength=wavelength,
        ratio_type=ratio_type,
        ratio_pair=ratio_pair,
        use_first_df_peak=use_first_df_peak,
        df_bins=50,  # Higher resolution for smooth contours
        power_bins=40,
        interpolation='cubic',  # Smooth interpolation
        figsize=figsize,
        cmap=cmap,
        center_value=center_value,
        show_counts=False
    )
    
    if heatmap_data is None:
        return None
    
    # Create new figure for contour plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get data
    ratio_grid = heatmap_data['ratio_grid']
    df_peak_centers = (heatmap_data['df_peak_edges'][:-1] + heatmap_data['df_peak_edges'][1:]) / 2
    power_centers = (heatmap_data['power_edges'][:-1] + heatmap_data['power_edges'][1:]) / 2
    
    # Create meshgrid
    power_grid, df_grid = np.meshgrid(power_centers, df_peak_centers)
    
    # Determine contour levels
    valid_ratios = ratio_grid[~np.isnan(ratio_grid)]
    if len(valid_ratios) > 0:
        vmin = valid_ratios.min()
        vmax = valid_ratios.max()
        
        # Create levels including the center value
        levels = np.linspace(vmin, vmax, n_levels)
        if center_value > vmin and center_value < vmax:
            # Ensure center_value is included in levels
            levels = np.sort(np.append(levels, center_value))
        
        # Create normalization
        norm = TwoSlopeNorm(vmin=vmin, vcenter=center_value, vmax=vmax)
        
        # Plot filled contours
        contourf = ax.contourf(power_grid, df_grid, ratio_grid, 
                              levels=levels, cmap=cmap, norm=norm, extend='both')
        
        # Add contour lines
        contour = ax.contour(power_grid, df_grid, ratio_grid, 
                            levels=levels, colors='black', alpha=0.3, linewidths=0.5)
        
        # Add special contour at center value
        ax.contour(power_grid, df_grid, ratio_grid, 
                  levels=[center_value], colors='black', linewidths=2, linestyles='--')
        
        # Add colorbar
        cbar = plt.colorbar(contourf, ax=ax)
        cbar.set_label(f'{ratio_type.capitalize()} Ratio P{ratio_pair[0]+1}/P{ratio_pair[1]+1}', 
                       fontsize=16)
        
        # Optional: Add scatter points
        if show_scatter:
            raw_data = heatmap_data['raw_data']
            ax.scatter(raw_data['powers'], raw_data['df_peaks'], 
                      c=raw_data['ratios'], s=20, alpha=scatter_alpha,
                      cmap=cmap, norm=norm, edgecolors='none')
        
        # Labels and title
        ax.set_xlabel(f'{wavelength}nm Laser Power (µW)', fontsize=16)
        ax.set_ylabel('DF Peak Position (nm)', fontsize=16)
        ax.set_title(f'Peak Ratio Contour Plot\n'
                     f'Based on {len(raw_data["df_peaks"])} measurements',
                     fontsize=16)
        ax.set_ylim(620, 680)
        
        plt.tight_layout()
        plt.show()
    
    return heatmap_data


# Example usage:

# 1. Basic heatmap
heatmap_data = plot_df_peak_power_ratio_heatmap(
    grouped_bins_by_1st_peak__1peak,
    results_820,
    results_532,
    wavelength='820',
    ratio_type='amplitude',
    ratio_pair=(1, 2),  # P2/P3
    use_first_df_peak=True,
    cmap='seismic',
    center_value=1.24,
    df_bins=30,  # Adjust grid resolution
    power_bins=15,
    interpolation='cubic',  # or 'cubic' for smoother
    show_counts=False,  # Set to True to see particle counts
    min_count=1  # Minimum particles per bin
)
#grouped_bins_by_1st_peak__1peak
#grouped_bins_by_1st_peak_no_1peak
# 2. Smooth contour plot with scatter overlay
contour_data = plot_df_peak_power_ratio_contour(
    grouped_bins_by_1st_peak_no_1peak,
    results_820,
    results_532,
    wavelength='820',
    ratio_type='area',
    ratio_pair=(1, 2),
    use_first_df_peak=True,
    cmap='seismic',
    center_value=1.24,
    n_levels=4,
    show_scatter=False,
    scatter_alpha=0.3
)


#%% average pl by bin


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.cm as cm


def get_power_direction_info(power_values):
    """
    Analyze power sequence to determine direction (up/down) for each measurement
    
    Parameters:
    -----------
    power_values : list
        Power values in measurement sequence order
    
    Returns:
    --------
    directions : list
        Direction for each point ('up', 'down', 'flat', 'start')
    markers : list
        Marker symbols for each point
    """
    directions = []
    markers = []
    
    for i in range(len(power_values)):
        if i == 0:
            directions.append('start')
            markers.append('●')
        else:
            if power_values[i] > power_values[i-1]:
                directions.append('up')
                markers.append('↑')
            elif power_values[i] < power_values[i-1]:
                directions.append('down')
                markers.append('↓')
            else:
                directions.append('flat')
                markers.append('=')
    
    return directions, markers


def plot_820nm_peak_intensities_by_bin(grouped_particles, results_820, 
                                      bin_names=None, 
                                      peak_indices='all',  # 'all', [0,1,2], or specific indices
                                      plot_type='separate',  # 'separate', 'combined', 'grid'
                                      normalize_by='max',  # 'max', 'first', None
                                      show_individual=True,
                                      show_average=True,
                                      show_average_by_direction=False,  # New: separate averages for up/down
                                      error_bars=True,
                                      figsize=None,
                                      ylim=None,
                                      log_scale=False,
                                      integration_window=2,  # nm around peak center
                                      connect_sequence=True,  # Connect points in measurement sequence
                                      mark_directions=True,  # Mark up/down directions
                                      intensity_type='peak'):  # 'peak', 'area', or 'both'
    """
    Plot 820nm peak intensities vs power for different DF bins using raw PL data
    
    Parameters:
    -----------
    grouped_particles : dict
        Output from bin_particles_by_peaks containing raw PL data
    results_820 : dict
        Fitting results from analyze_dual_wavelength_custom (used for peak positions)
    bin_names : list or None
        List of bin names to plot. If None, uses bins with most particles
    peak_indices : str or list
        'all' - plot all peaks
        [0, 1, 2] - plot specific peak indices (0-based)
    plot_type : str
        'separate' - separate subplot for each peak
        'combined' - all peaks on same plot
        'grid' - grid layout with bins as rows, peaks as columns
    normalize_by : str or None
        'max' - normalize each trace by its maximum
        'first' - normalize by first power point
        None - no normalization (raw intensities)
    show_individual : bool
        Whether to show individual particle traces
    show_average : bool
        Whether to show bin averages
    error_bars : bool
        Whether to show error bars on averages
    figsize : tuple or None
        Figure size (auto-calculated if None)
    ylim : tuple or None
        Y-axis limits
    log_scale : bool
        Whether to use log scale for y-axis
    integration_window : float
        Window (in nm) around peak center to integrate intensity
    
    Returns:
    --------
    bin_peak_data : dict
        Organized peak intensity data for each bin
    """
    
    # Get particle data
    particle_data = grouped_particles['particle_data']
    
    # Select bins to analyze
    if bin_names is None:
        bins = grouped_particles['by_bin']
        non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
        non_empty_bins.sort(key=lambda x: x[1], reverse=True)
        bin_names = [b[0] for b in non_empty_bins[:4]]  # Top 4 bins
    
    if not bin_names:
        print("No bins with particles found")
        return None
    
    # Determine which peaks to plot
    if peak_indices == 'all':
        # Find max number of peaks from first particle
        for particle_results in results_820.values():
            if particle_results:
                n_peaks = len(particle_results[0]['peaks'])
                peak_indices = list(range(n_peaks))
                break
    
    print(f"Plotting peaks {peak_indices} for bins: {', '.join(bin_names)}")
    print(f"Using raw PL intensities at fitted peak positions (±{integration_window}nm window)")
    print(f"Intensity type: {intensity_type}")
    
    # Colors for different bins
    bin_colors = cm.plasma(np.linspace(0.2, 0.9, len(bin_names)))
    
    # Collect data for each bin
    bin_peak_data = {}
    
    for bin_idx, bin_name in enumerate(bin_names):
        particles = grouped_particles['by_bin'][bin_name]
        bin_color = bin_colors[bin_idx]
        
        # Initialize storage for this bin
        bin_peak_data[bin_name] = {
            'particles': [],
            'color': bin_color,
            'peaks': {peak_idx: {'powers': [], 'intensities': [], 'areas': [], 'all_data': []} 
                     for peak_idx in peak_indices}
        }
        
        # Collect data from each particle in this bin
        for particle_name in particles:
            # Check if particle has both raw data and fitting results
            if (particle_name not in particle_data or 
                particle_name not in results_820):
                continue
            
            raw_data = particle_data[particle_name]
            fit_results = results_820[particle_name]
            
            # Check if 820nm data exists
            if ('pl_820' not in raw_data or raw_data['pl_820'] is None or
                'pl_820_wavelengths' not in raw_data or 
                'pl_820_powers' not in raw_data or
                not fit_results):
                continue
            
            bin_peak_data[bin_name]['particles'].append(particle_name)
            
            # Get wavelengths array
            wavelengths = raw_data['pl_820_wavelengths']
            
            # Organize by power point - MAINTAIN SEQUENCE ORDER
            powers = []
            peak_intensities = {peak_idx: [] for peak_idx in peak_indices}
            peak_areas = {peak_idx: [] for peak_idx in peak_indices}  # Add areas
            power_sequence = []  # Store actual measurement sequence
            
            # Process each power point IN SEQUENCE ORDER
            for power_idx, fit_result in enumerate(fit_results):
                if power_idx >= len(raw_data['pl_820']):
                    continue
                
                power = fit_result['power']
                powers.append(power)
                power_sequence.append(power_idx)  # Store sequence index
                
                # Get raw spectrum at this power
                raw_spectrum = raw_data['pl_820'][power_idx]
                
                # Extract intensity at each fitted peak position
                for peak_idx in peak_indices:
                    if peak_idx < len(fit_result['peaks']):
                        # Get fitted peak center
                        peak_center = fit_result['peaks'][peak_idx]['center']
                        
                        # Find intensity at peak position in raw data
                        mask = (wavelengths >= peak_center - integration_window) & \
                               (wavelengths <= peak_center + integration_window)
                        
                        if np.any(mask):
                            # Peak intensity (maximum in window)
                            intensity = np.max(raw_spectrum[mask])
                            
                            # Peak area (integrate over window)
                            wl_window = wavelengths[mask]
                            spec_window = raw_spectrum[mask]
                            
                            # Ensure correct order for integration
                            if len(wl_window) > 1:
                                if wl_window[0] > wl_window[-1]:
                                    area = np.trapz(spec_window[::-1], wl_window[::-1])
                                else:
                                    area = np.trapz(spec_window, wl_window)
                            else:
                                area = intensity * 2 * integration_window  # Approximate
                            
                            peak_intensities[peak_idx].append(intensity)
                            peak_areas[peak_idx].append(area)
                        else:
                            # Fallback to nearest point
                            idx = np.argmin(np.abs(wavelengths - peak_center))
                            intensity = raw_spectrum[idx]
                            area = intensity * 2 * integration_window  # Approximate
                            
                            peak_intensities[peak_idx].append(intensity)
                            peak_areas[peak_idx].append(area)
                    else:
                        peak_intensities[peak_idx].append(np.nan)
                        peak_areas[peak_idx].append(np.nan)
            
            # Get direction information for power sequence
            directions, markers = get_power_direction_info(powers)
            
            # Apply normalization if requested
            for peak_idx in peak_indices:
                intensities = np.array(peak_intensities[peak_idx])
                areas = np.array(peak_areas[peak_idx])
                
                # Debug print for first particle
                if bin_peak_data[bin_name]['particles'] and len(bin_peak_data[bin_name]['particles']) == 1:
                    print(f"Debug - First particle in {bin_name}, Peak {peak_idx}:")
                    print(f"  Raw areas length: {len(areas)}")
                    print(f"  First 3 area values: {areas[:3] if len(areas) > 0 else 'No data'}")
                
                if normalize_by == 'max':
                    max_val = np.nanmax(intensities)
                    if max_val > 0:
                        intensities = intensities / max_val
                    max_area = np.nanmax(areas)
                    if max_area > 0:
                        areas = areas / max_area
                elif normalize_by == 'first':
                    if len(intensities) > 0 and not np.isnan(intensities[0]) and intensities[0] > 0:
                        intensities = intensities / intensities[0]
                    if len(areas) > 0 and not np.isnan(areas[0]) and areas[0] > 0:
                        areas = areas / areas[0]
                
                # Store individual particle data with sequence info
                bin_peak_data[bin_name]['peaks'][peak_idx]['all_data'].append({
                    'particle': particle_name,
                    'powers': powers,
                    'intensities': intensities,
                    'areas': areas,
                    'sequence': power_sequence,
                    'directions': directions,
                    'markers': markers
                })
    
    # Calculate averages for each bin and peak
    for bin_name in bin_names:
        for peak_idx in peak_indices:
            all_data = bin_peak_data[bin_name]['peaks'][peak_idx]['all_data']
            
            if all_data:
                # Get the power sequence from the first particle (should be same for all)
                reference_sequence = all_data[0]['sequence'] if all_data else []
                reference_powers = all_data[0]['powers'] if all_data else []
                
                # Calculate mean and SEM at each sequence position
                mean_intensities_seq = []
                sem_intensities_seq = []
                powers_seq = []
                
                for seq_idx in range(len(reference_sequence)):
                    intensities_at_seq = []
                    
                    for data in all_data:
                        if seq_idx < len(data['intensities']):
                            if not np.isnan(data['intensities'][seq_idx]):
                                intensities_at_seq.append(data['intensities'][seq_idx])
                    
                    if intensities_at_seq:
                        mean_intensities_seq.append(np.mean(intensities_at_seq))
                        sem_intensities_seq.append(np.std(intensities_at_seq) / np.sqrt(len(intensities_at_seq)))
                        if seq_idx < len(reference_powers):
                            powers_seq.append(reference_powers[seq_idx])
                    
                # Store sequence-ordered data
                bin_peak_data[bin_name]['peaks'][peak_idx]['powers_sequence'] = powers_seq
                bin_peak_data[bin_name]['peaks'][peak_idx]['intensities_sequence'] = mean_intensities_seq
                bin_peak_data[bin_name]['peaks'][peak_idx]['errors_sequence'] = sem_intensities_seq
                
                # Also keep the original power-sorted data for compatibility
                all_powers = []
                for data in all_data:
                    all_powers.extend(data['powers'])
                unique_powers = sorted(list(set(all_powers)))
                
                # Calculate mean and SEM at each power
                mean_intensities = []
                sem_intensities = []
                
                for power in unique_powers:
                    intensities_at_power = []
                    for data in all_data:
                        if power in data['powers']:
                            idx = data['powers'].index(power)
                            if not np.isnan(data['intensities'][idx]):
                                intensities_at_power.append(data['intensities'][idx])
                    
                    if intensities_at_power:
                        mean_intensities.append(np.mean(intensities_at_power))
                        sem_intensities.append(np.std(intensities_at_power) / np.sqrt(len(intensities_at_power)))
                    else:
                        mean_intensities.append(np.nan)
                        sem_intensities.append(np.nan)
                
                bin_peak_data[bin_name]['peaks'][peak_idx]['powers'] = unique_powers
                bin_peak_data[bin_name]['peaks'][peak_idx]['intensities'] = mean_intensities
                bin_peak_data[bin_name]['peaks'][peak_idx]['errors'] = sem_intensities
    
    # Create plots based on plot_type
    if plot_type == 'separate':
        # Separate subplot for each peak
        n_peaks = len(peak_indices)
        
        # Adjust layout if showing both intensity and area
        if intensity_type == 'both':
            n_cols = min(3, n_peaks)
            n_rows = 2  # One row for intensity, one for area
            if figsize is None:
                figsize = (6*n_cols, 5*n_rows)
        else:
            n_cols = min(3, n_peaks)
            n_rows = (n_peaks + n_cols - 1) // n_cols
            if figsize is None:
                figsize = (6*n_cols, 5*n_rows)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        
        # Determine what to plot
        if intensity_type == 'both':
            data_types = ['intensity', 'area']
        elif intensity_type == 'area':
            data_types = ['area']
        else:
            data_types = ['intensity']
        
        for data_type_idx, data_type in enumerate(data_types):
            for i, peak_idx in enumerate(peak_indices):
                if intensity_type == 'both':
                    ax = axes[data_type_idx, i]
                else:
                    ax = axes.flatten()[i]
                
                for bin_name in bin_names:
                    bin_data = bin_peak_data[bin_name]
                    peak_data = bin_data['peaks'][peak_idx]
                    color = bin_data['color']
                    
                    # Select which data to plot
                    if data_type == 'area':
                        data_key = 'areas'
                        seq_data_key = 'areas_sequence'
                        seq_error_key = 'areas_errors_sequence'
                        sorted_data_key = 'areas'
                        sorted_error_key = 'areas_errors'
                        ylabel = 'Peak Area' if normalize_by else 'Peak Area (arb. units)'
                    else:
                        data_key = 'intensities'
                        seq_data_key = 'intensities_sequence'
                        seq_error_key = 'errors_sequence'
                        sorted_data_key = 'intensities'
                        sorted_error_key = 'errors'
                        ylabel = 'PL Intensity' if normalize_by else 'PL Intensity (cts/mW/s)'
                    
                    # Plot individual traces
                    if show_individual:
                        for particle_data in peak_data['all_data']:
                            if data_key in particle_data:
                                if connect_sequence:
                                    # Connect points in measurement sequence order
                                    ax.plot(particle_data['powers'], particle_data[data_key],
                                           '-', color=color, alpha=0.15, linewidth=1)
                                    
                                    # Add markers with direction indicators if requested
                                    if mark_directions:
                                        for j, (p, v, d, m) in enumerate(zip(
                                            particle_data['powers'], 
                                            particle_data[data_key],
                                            particle_data['directions'],
                                            particle_data['markers'])):
                                            
                                            if d == 'up':
                                                marker = '^'
                                                ms = 4
                                            elif d == 'down':
                                                marker = 'v'
                                                ms = 4
                                            elif d == 'start':
                                                marker = 's'
                                                ms = 5
                                            else:
                                                marker = 'o'
                                                ms = 3
                                            
                                            ax.plot(p, v, marker, color=color, 
                                                   markersize=ms, alpha=0.3)
                                    else:
                                        ax.plot(particle_data['powers'], particle_data[data_key],
                                               'o', color=color, alpha=0.3, markersize=4)
                                else:
                                    # Don't connect, just show points
                                    ax.plot(particle_data['powers'], particle_data[data_key],
                                           'o', color=color, alpha=0.3, markersize=4)
                    
                    # Plot average
                    if show_average and peak_data.get('powers_sequence'):
                        if show_average_by_direction:
                            # Separate averages for up and down directions
                            # This mode currently only supports intensity data
                            if data_type == 'intensity':
                                # First collect all data points with direction info
                                up_powers = []
                                up_values = []
                                down_powers = []
                                down_values = []
                                
                                for particle_data in peak_data['all_data']:
                                    for p, v, d in zip(particle_data['powers'], 
                                                     particle_data.get(data_key, []),
                                                     particle_data['directions']):
                                        if not np.isnan(v):
                                            if d in ['up', 'start']:
                                                up_powers.append(p)
                                                up_values.append(v)
                                            elif d == 'down':
                                                down_powers.append(p)
                                                down_values.append(v)
                                
                                # Plot up direction average
                                if up_powers:
                                    unique_up_powers = sorted(list(set(up_powers)))
                                    mean_up = []
                                    sem_up = []
                                    for p in unique_up_powers:
                                        vals = [v for pow, v in zip(up_powers, up_values) if pow == p]
                                        mean_up.append(np.mean(vals))
                                        sem_up.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
                                    
                                    if error_bars:
                                        ax.errorbar(unique_up_powers, mean_up, yerr=sem_up,
                                                   fmt='^-', color=color, linewidth=2, markersize=10,
                                                   capsize=5, label=f"{bin_name} ↑")
                                    else:
                                        ax.plot(unique_up_powers, mean_up, '^-', color=color,
                                               linewidth=2, markersize=10, label=f"{bin_name} ↑")
                                
                                # Plot down direction average
                                if down_powers:
                                    unique_down_powers = sorted(list(set(down_powers)))
                                    mean_down = []
                                    sem_down = []
                                    for p in unique_down_powers:
                                        vals = [v for pow, v in zip(down_powers, down_values) if pow == p]
                                        mean_down.append(np.mean(vals))
                                        sem_down.append(np.std(vals) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
                                    
                                    if error_bars:
                                        ax.errorbar(unique_down_powers, mean_down, yerr=sem_down,
                                                   fmt='v--', color=color, linewidth=2, markersize=10,
                                                   capsize=5, label=f"{bin_name} ↓")
                                    else:
                                        ax.plot(unique_down_powers, mean_down, 'v--', color=color,
                                               linewidth=2, markersize=10, label=f"{bin_name} ↓")
                        else:
                            # Plot sequence-ordered average
                            if connect_sequence:
                                # Use sequence order
                                powers_to_plot = peak_data.get('powers_sequence', [])
                                values_to_plot = peak_data.get(seq_data_key, [])
                                errors_to_plot = peak_data.get(seq_error_key, [])
                            else:
                                # Use power-sorted order
                                powers_to_plot = peak_data.get('powers', [])
                                values_to_plot = peak_data.get(sorted_data_key, [])
                                errors_to_plot = peak_data.get(sorted_error_key, [])
                            
                            # Debug print
                            if not values_to_plot:
                                print(f"Warning: No {data_type} data for {bin_name}, Peak {peak_idx + 1}")
                                print(f"  Looking for key: {seq_data_key if connect_sequence else sorted_data_key}")
                                print(f"  Available keys: {list(peak_data.keys())}")
                            
                            if values_to_plot and powers_to_plot:
                                if error_bars and errors_to_plot:
                                    # Plot with both lines and markers
                                    ax.errorbar(powers_to_plot, values_to_plot,
                                               yerr=errors_to_plot, fmt='o-', color=color,
                                               linewidth=2, markersize=8, capsize=5,
                                               label=f"{bin_name} (n={len(bin_data['particles'])})")
                                else:
                                    ax.plot(powers_to_plot, values_to_plot,
                                           'o-', color=color, linewidth=2, markersize=8,
                                           label=f"{bin_name} (n={len(bin_data['particles'])})")
                
                ax.set_xlabel('820nm Power (µW)')
                if normalize_by:
                    ax.set_ylabel(f'Normalized {ylabel} ({normalize_by})')
                else:
                    ax.set_ylabel(ylabel)
                ax.set_title(f'Peak {peak_idx + 1} - {data_type.capitalize()}')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                if log_scale:
                    ax.set_yscale('log')
                if ylim:
                    ax.set_ylim(ylim)
        
        # Hide unused subplots
        if intensity_type != 'both':
            for j in range(len(peak_indices), len(axes.flatten())):
                axes.flatten()[j].set_visible(False)
        
        plt.suptitle('820nm Raw PL Analysis vs Power', fontsize=16)
        
    elif plot_type == 'combined':
        # All peaks on same plot
        if figsize is None:
            figsize = (10, 8)
        
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        
        # Use different line styles for different peaks
        line_styles = ['-', '--', '-.', ':']
        markers = ['o', 's', '^', 'v', 'D', 'p', 'h']
        
        for bin_idx, bin_name in enumerate(bin_names):
            bin_data = bin_peak_data[bin_name]
            color = bin_data['color']
            
            for peak_idx in peak_indices:
                peak_data = bin_data['peaks'][peak_idx]
                line_style = line_styles[peak_idx % len(line_styles)]
                marker = markers[bin_idx % len(markers)]
                
                # Plot individual traces
                if show_individual:
                    for particle_data in peak_data['all_data']:
                        ax.plot(particle_data['powers'], particle_data['intensities'],
                               color=color, alpha=0.2, linewidth=1, linestyle=line_style)
                
                # Plot average
                if show_average and peak_data['powers']:
                    label = f"{bin_name} - Peak {peak_idx + 1}"
                    if error_bars:
                        ax.errorbar(peak_data['powers'], peak_data['intensities'],
                                   yerr=peak_data['errors'], fmt=f'{marker}{line_style}',
                                   color=color, linewidth=2, markersize=8, capsize=5,
                                   label=label)
                    else:
                        ax.plot(peak_data['powers'], peak_data['intensities'],
                               f'{marker}{line_style}', color=color, linewidth=2,
                               markersize=8, label=label)
        
        ax.set_xlabel('820nm Power (µW)', fontsize=14)
        if normalize_by:
            ax.set_ylabel(f'Normalized PL Intensity ({normalize_by})', fontsize=14)
        else:
            ax.set_ylabel('PL Intensity (cts/mW/s)', fontsize=14)
        ax.set_title('820nm Raw PL Intensity at Fitted Peaks vs Power - All Peaks', fontsize=16)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        if log_scale:
            ax.set_yscale('log')
        if ylim:
            ax.set_ylim(ylim)
    
    elif plot_type == 'grid':
        # Grid layout: bins as rows, peaks as columns
        n_bins = len(bin_names)
        n_peaks = len(peak_indices)
        
        if figsize is None:
            figsize = (5*n_peaks, 4*n_bins)
        
        fig, axes = plt.subplots(n_bins, n_peaks, figsize=figsize,
                                sharex=True, sharey=True)
        
        if n_bins == 1:
            axes = axes.reshape(1, -1)
        if n_peaks == 1:
            axes = axes.reshape(-1, 1)
        
        # Determine what data to use
        if intensity_type == 'area':
            data_key = 'areas'
            seq_data_key = 'areas_sequence'
            seq_error_key = 'areas_errors_sequence'
            sorted_data_key = 'areas'
            sorted_error_key = 'areas_errors'
            ylabel_suffix = '\nArea'
        else:
            data_key = 'intensities'
            seq_data_key = 'intensities_sequence'
            seq_error_key = 'errors_sequence'
            sorted_data_key = 'intensities'
            sorted_error_key = 'errors'
            ylabel_suffix = '\nIntensity'
        
        for bin_idx, bin_name in enumerate(bin_names):
            bin_data = bin_peak_data[bin_name]
            color = bin_data['color']
            
            for peak_idx_pos, peak_idx in enumerate(peak_indices):
                ax = axes[bin_idx, peak_idx_pos]
                peak_data = bin_data['peaks'][peak_idx]
                
                # Plot individual traces
                if show_individual:
                    for particle_data in peak_data['all_data']:
                        if data_key in particle_data:
                            ax.plot(particle_data['powers'], particle_data[data_key],
                                   'o-', color=color, alpha=0.3, markersize=3)
                
                # Plot average
                if show_average and peak_data.get('powers_sequence'):
                    if connect_sequence:
                        # Use sequence order
                        powers_to_plot = peak_data['powers_sequence']
                        values_to_plot = peak_data.get(seq_data_key, [])
                        errors_to_plot = peak_data.get(seq_error_key, [])
                    else:
                        # Use power-sorted order
                        powers_to_plot = peak_data['powers']
                        values_to_plot = peak_data.get(sorted_data_key, [])
                        errors_to_plot = peak_data.get(sorted_error_key, [])
                    
                    if values_to_plot:
                        if error_bars and errors_to_plot:
                            ax.errorbar(powers_to_plot, values_to_plot,
                                       yerr=errors_to_plot, fmt='o-', color=color,
                                       linewidth=2, markersize=6, capsize=3)
                        else:
                            ax.plot(powers_to_plot, values_to_plot,
                                   'o-', color=color, linewidth=2, markersize=6)
                
                # Labels
                if bin_idx == 0:
                    ax.set_title(f'Peak {peak_idx + 1}', fontsize=12)
                if peak_idx_pos == 0:
                    ax.set_ylabel(f'{bin_name}{ylabel_suffix}', fontsize=10)
                if bin_idx == n_bins - 1:
                    ax.set_xlabel('Power (µW)', fontsize=10)
                
                ax.grid(True, alpha=0.3)
                ax.tick_params(labelsize=9)
                
                if log_scale:
                    ax.set_yscale('log')
                if ylim:
                    ax.set_ylim(ylim)
        
        title_suffix = ' - Areas' if intensity_type == 'area' else ' - Intensities'
        plt.suptitle(f'820nm Raw PL{title_suffix}: Bins × Peaks', fontsize=16)
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print(f"\n{'='*80}")
    print(f"Raw PL {intensity_type.capitalize()} Summary (at fitted peak positions):")
    print(f"{'='*80}")
    
    for bin_name in bin_names:
        bin_data = bin_peak_data[bin_name]
        print(f"\n{bin_name} ({len(bin_data['particles'])} particles):")
        
        for peak_idx in peak_indices:
            peak_data = bin_data['peaks'][peak_idx]
            
            # Check which data is available
            if intensity_type == 'area' or intensity_type == 'both':
                if peak_data.get('areas'):
                    mean_vals = np.array(peak_data['areas'])
                    valid_vals = mean_vals[~np.isnan(mean_vals)]
                    if len(valid_vals) > 0:
                        print(f"  Peak {peak_idx + 1} Area: "
                              f"mean={np.mean(valid_vals):.2e}, "
                              f"range=[{np.min(valid_vals):.2e}, {np.max(valid_vals):.2e}]")
                    else:
                        print(f"  Peak {peak_idx + 1} Area: No valid data")
                else:
                    print(f"  Peak {peak_idx + 1} Area: No area data found")
            
            if intensity_type == 'peak' or intensity_type == 'both':
                if peak_data.get('intensities'):
                    mean_ints = np.array(peak_data['intensities'])
                    valid_ints = mean_ints[~np.isnan(mean_ints)]
                    if len(valid_ints) > 0:
                        print(f"  Peak {peak_idx + 1} Intensity: "
                              f"mean={np.mean(valid_ints):.2e}, "
                              f"range=[{np.min(valid_ints):.2e}, {np.max(valid_ints):.2e}]")
                    else:
                        print(f"  Peak {peak_idx + 1} Intensity: No valid data")
                else:
                    print(f"  Peak {peak_idx + 1} Intensity: No intensity data found")
    
    return bin_peak_data


def plot_peak_ratios_vs_power(bin_peak_data, 
                             ratio_pairs=[(1, 0), (2, 0), (2, 1)],  # [(numerator, denominator), ...]
                             bins_to_plot=None,
                             show_individual=True,
                             show_average=True,
                             figsize=(12, 8)):
    """
    Plot ratios of peak intensities vs power
    
    Parameters:
    -----------
    bin_peak_data : dict
        Output from plot_820nm_peak_intensities_by_bin
    ratio_pairs : list of tuples
        List of (numerator_peak_idx, denominator_peak_idx) for ratios to calculate
    bins_to_plot : list or None
        Specific bins to plot, or None for all
    show_individual : bool
        Whether to show individual particle traces
    show_average : bool
        Whether to show bin averages
    figsize : tuple
        Figure size
    """
    
    if bins_to_plot is None:
        bins_to_plot = list(bin_peak_data.keys())
    
    n_ratios = len(ratio_pairs)
    fig, axes = plt.subplots(1, n_ratios, figsize=figsize, squeeze=False)
    axes = axes.flatten()
    
    for ratio_idx, (num_idx, den_idx) in enumerate(ratio_pairs):
        ax = axes[ratio_idx]
        
        for bin_name in bins_to_plot:
            bin_data = bin_peak_data[bin_name]
            color = bin_data['color']
            
            # Calculate ratios for each particle
            all_powers = []
            all_ratios = []
            
            # Get data for both peaks
            num_data = bin_data['peaks'][num_idx]['all_data']
            den_data = bin_data['peaks'][den_idx]['all_data']
            
            # Match particles
            for num_particle_data in num_data:
                particle_name = num_particle_data['particle']
                
                # Find corresponding denominator data
                den_particle_data = None
                for d in den_data:
                    if d['particle'] == particle_name:
                        den_particle_data = d
                        break
                
                if den_particle_data is not None:
                    # Calculate ratios
                    powers = num_particle_data['powers']
                    num_intensities = num_particle_data['intensities']
                    den_intensities = den_particle_data['intensities']
                    
                    ratios = []
                    valid_powers = []
                    
                    for i, (n, d) in enumerate(zip(num_intensities, den_intensities)):
                        if not np.isnan(n) and not np.isnan(d) and d > 0:
                            ratios.append(n / d)
                            valid_powers.append(powers[i])
                    
                    if ratios:
                        all_powers.extend(valid_powers)
                        all_ratios.extend(ratios)
                        
                        if show_individual:
                            ax.plot(valid_powers, ratios, 'o-', color=color,
                                   alpha=0.3, markersize=4)
            
            # Calculate and plot average
            if show_average and all_powers:
                unique_powers = sorted(list(set(all_powers)))
                mean_ratios = []
                sem_ratios = []
                
                for power in unique_powers:
                    ratios_at_power = [r for p, r in zip(all_powers, all_ratios) if p == power]
                    if ratios_at_power:
                        mean_ratios.append(np.mean(ratios_at_power))
                        sem_ratios.append(np.std(ratios_at_power) / np.sqrt(len(ratios_at_power)))
                
                ax.errorbar(unique_powers, mean_ratios, yerr=sem_ratios,
                           fmt='o-', color=color, linewidth=2, markersize=8,
                           capsize=5, label=bin_name)
        
        ax.set_xlabel('820nm Power (µW)')
        ax.set_ylabel(f'Peak {num_idx+1} / Peak {den_idx+1} Ratio')
        ax.set_title(f'Raw PL Intensity Ratio: Peak {num_idx+1}/Peak {den_idx+1}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_peak_positions_vs_intensity(bin_peak_data, results_820,
                                    peak_idx=0,
                                    bins_to_plot=None,
                                    figsize=(10, 8)):
    """
    Plot correlation between fitted peak positions and raw PL intensities
    
    Parameters:
    -----------
    bin_peak_data : dict
        Output from plot_820nm_peak_intensities_by_bin
    results_820 : dict
        Fitting results containing peak positions
    peak_idx : int
        Which peak to analyze
    bins_to_plot : list or None
        Specific bins to plot
    figsize : tuple
        Figure size
    """
    
    if bins_to_plot is None:
        bins_to_plot = list(bin_peak_data.keys())
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    for bin_name in bins_to_plot:
        if bin_name not in bin_peak_data:
            continue
            
        bin_data = bin_peak_data[bin_name]
        color = bin_data['color']
        
        # Collect peak positions and intensities
        positions = []
        intensities = []
        
        for particle_data in bin_data['peaks'][peak_idx]['all_data']:
            particle_name = particle_data['particle']
            
            if particle_name in results_820:
                fit_results = results_820[particle_name]
                
                for i, (power, intensity) in enumerate(zip(particle_data['powers'], 
                                                          particle_data['intensities'])):
                    if i < len(fit_results) and not np.isnan(intensity):
                        if peak_idx < len(fit_results[i]['peaks']):
                            peak_position = fit_results[i]['peaks'][peak_idx]['center']
                            positions.append(peak_position)
                            intensities.append(intensity)
        
        if positions:
            ax.scatter(positions, intensities, color=color, alpha=0.6, 
                      label=bin_name, s=50)
    
    ax.set_xlabel(f'Peak {peak_idx+1} Position (nm)', fontsize=12)
    ax.set_ylabel('Raw PL Intensity at Peak', fontsize=12)
    ax.set_title('Peak Position vs Raw PL Intensity Correlation', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()




def debug_area_calculation(grouped_particles, results_820, particle_name=None):
    """Debug function to check area calculation"""
    
    # Get a test particle
    if particle_name is None:
        # Find first particle with data
        for bin_name, particles in grouped_particles['by_bin'].items():
            if particles:
                particle_name = particles[0]
                print(f"Using particle: {particle_name} from bin {bin_name}")
                break
    
    if particle_name not in grouped_particles['particle_data']:
        print(f"Particle {particle_name} not found in data")
        return
    
    if particle_name not in results_820:
        print(f"Particle {particle_name} not found in fitting results")
        return
    
    # Get data
    raw_data = grouped_particles['particle_data'][particle_name]
    fit_results = results_820[particle_name]
    
    # Check one spectrum
    if 'pl_820' in raw_data and raw_data['pl_820'] and len(fit_results) > 0:
        power_idx = 0  # First power
        spectrum = raw_data['pl_820'][power_idx]
        wavelengths = raw_data['pl_820_wavelengths']
        fit_result = fit_results[power_idx]
        
        print(f"\nChecking power index {power_idx}:")
        print(f"  Spectrum shape: {spectrum.shape}")
        print(f"  Wavelengths shape: {wavelengths.shape}")
        print(f"  Number of fitted peaks: {len(fit_result['peaks'])}")
        
        # Calculate area for first peak
        if len(fit_result['peaks']) > 0:
            peak_center = fit_result['peaks'][0]['center']
            integration_window = 5  # nm
            
            print(f"\n  Peak 1 center: {peak_center:.1f} nm")
            
            # Find window
            mask = (wavelengths >= peak_center - integration_window) & \
                   (wavelengths <= peak_center + integration_window)
            
            print(f"  Integration window: {peak_center - integration_window:.1f} to {peak_center + integration_window:.1f} nm")
            print(f"  Points in window: {np.sum(mask)}")
            
            if np.any(mask):
                wl_window = wavelengths[mask]
                spec_window = spectrum[mask]
                
                print(f"  Window wavelengths: {wl_window[0]:.1f} to {wl_window[-1]:.1f} nm")
                print(f"  Max intensity in window: {np.max(spec_window):.2e}")
                
                # Calculate area
                if len(wl_window) > 1:
                    if wl_window[0] > wl_window[-1]:
                        area = np.trapz(spec_window[::-1], wl_window[::-1])
                    else:
                        area = np.trapz(spec_window, wl_window)
                    print(f"  Calculated area: {area:.2e}")
                else:
                    print("  Not enough points for integration")
            else:
                print("  No points in integration window!")
    else:
        print("No 820nm data found")


def test_peak_area_plotting(grouped_particles, results_820):
    """Test function to debug area plotting"""
    print("Testing peak area plotting...")
    
    # First check if we have data
    bins = grouped_particles['by_bin']
    non_empty_bins = [(k, len(v)) for k, v in bins.items() if v]
    print(f"Found {len(non_empty_bins)} non-empty bins")
    
    # Use just one bin for testing
    test_bin = non_empty_bins[0][0] if non_empty_bins else None
    if not test_bin:
        print("No bins with particles found!")
        return None
    
    print(f"\nTesting with bin: {test_bin}")
    
    # First debug the raw calculation
    test_particle = grouped_particles['by_bin'][test_bin][0]
    debug_area_calculation(grouped_particles, results_820, test_particle)
    
    # Run with debug info
    bin_peak_data = plot_820nm_peak_intensities_by_bin(
        grouped_particles,
        results_820,
        bin_names=[test_bin],
        peak_indices=[0],  # Just first peak
        plot_type='separate',
        intensity_type='area',
        show_individual=True,
        show_average=True,
        connect_sequence=True,
        integration_window=5,
        normalize_by=None
    )
    
    # Check what data we got
    if bin_peak_data and test_bin in bin_peak_data:
        peak_data = bin_peak_data[test_bin]['peaks'][0]
        print(f"\nData check for {test_bin}, Peak 1:")
        print(f"  Number of particles: {len(peak_data['all_data'])}")
        if peak_data['all_data']:
            first_particle = peak_data['all_data'][0]
            print(f"  First particle has keys: {list(first_particle.keys())}")
            if 'areas' in first_particle:
                areas = first_particle['areas']
                print(f"  First particle areas shape: {areas.shape if hasattr(areas, 'shape') else len(areas)}")
                print(f"  First 3 area values: {areas[:3] if len(areas) > 0 else 'Empty'}...")
                print(f"  Non-nan areas: {np.sum(~np.isnan(areas))}")
            else:
                print("  WARNING: No 'areas' key found in particle data!")
        
        print(f"\n  Average data keys: {list(peak_data.keys())}")
        if 'areas' in peak_data:
            print(f"  Average areas: {peak_data['areas'][:5] if peak_data['areas'] else 'Empty'}...")
        if 'areas_sequence' in peak_data:
            print(f"  Sequence areas: {peak_data['areas_sequence'][:5] if peak_data['areas_sequence'] else 'Empty'}...")
    
    return bin_peak_data



bin_peak_data = plot_820nm_peak_intensities_by_bin(
    grouped_bins_by_1st_peak_no_1peak,
    results_820,
    bin_names=['640-650nm'],  # 先用一个bin测试
    peak_indices=[1],         # 先用一个峰测试
    plot_type='separate',
    intensity_type='area',
    show_individual=True,
    show_average=True,
    connect_sequence=True,
    integration_window=5,
    normalize_by=None
)

#%%SI stuff.... 820npom-qd vs 820 qd on au
exec(open(r'C:\np_python\lab1\plot_pl_comparison.py', encoding='utf-8').read())

# nm（跟之前一样）
fig, ax = plot_pl_comparison(
    particles_data,
    particle_no_npom='Particle_6',
    particle_npom='Particle_15',
    filtered_particles=filtered_particles,
    wl_key='820',
    power_idx_no_npom=7,
    power_idx_npom=3,
    normalize=True,
    x_unit='nm',
    xlim=(600, 690),
    figsize=(4, 3),
    save_fig='npom_vs_no_npom_820'
)

# eV
fig, ax = plot_pl_comparison(
    particles_data,
    particle_no_npom='Particle_6',
    particle_npom='Particle_15',
    filtered_particles=filtered_particles,
    wl_key='820',
    power_idx_no_npom=7,
    power_idx_npom=3,
    normalize=False,
    x_unit='eV',              # ← 换成eV
    xlim=(600, 690),           # 还是用nm指定范围
    save_fig='npom_vs_no_npom_820_eV'
)

#%% 820,532 average new for fig2
exec(open(r'C:\np_python\lab1\plot_avg_pl.py', encoding='utf-8').read())

fig, axes = plot_average_pl(
    filtered_particles,
    xlim=(600, 690),
    figsize=(8, 4),
    
    normalize_by_power_time=True,    # cts/µW/s
    auto_532_scale=True,             # 532 用 ×10⁵
    show_std=False,                   # 显示±std shading
    save_fig='avg_pl',
    label_every_n=2   
)
#%%820,532 individual new for fig2
exec(open(r'C:\np_python\lab1\plot_avg_pl.py', encoding='utf-8').read())

fig, axes = plot_individual_pl(
    filtered_particles,
    particle_list=['Particle_7', 'Particle_15', 'Particle_20'],
    save_fig='individual_pl',  
    label_every_n=2,
    figsize=(7, 8)
)
#%%histogram
exec(open(r'C:\np_python\lab1\plot_peak_histograms.py', encoding='utf-8').read())

fig, ax = plot_df_peak_histogram(filtered_particles,
    df_peak_type='before',
    show_mean=False,  
    xlim=(600, 850), bin_size=10,
    save_fig='df_peak_hist'
)
'''
# 820和532叠在一起
fig, ax = plot_pl_peak_histogram(r'C:\np_python\lab1',
    xlim=(600, 700), bin_size=5,
    save_fig='pl_peak_hist',
    color_by='peak'
)
'''
# 820和532分开两个subplot
fig, axes = plot_pl_peak_histogram(r'C:\np_python\lab1',
    separate=True,
    color_by='peak', 
    show_mean=False,  
    xlim=(625, 670),
    peak_labels=['P1', 'P2', 'P3'], 
    bin_size=1,
    save_fig='pl_peak_hist_sep'
)
'''
fig, axes = plot_df_pl_peak_histograms(
    filtered_particles,
    r'C:\np_python\lab1',
    df_xlim=(550, 850), df_bin_size=10,
    pl_xlim=(600, 700), pl_bin_size=5,
    figsize=(12, 4),
    save_fig='peak_histograms'
)
'''



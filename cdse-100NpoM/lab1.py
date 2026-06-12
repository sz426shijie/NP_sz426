# -*- coding: utf-8 -*-
"""
Created on Wed Mar 13 17:32:28 2024
Simple plot for single partile in lab1 simpoer power seris
@author: cj
"""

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
            filtered_wavelengths, processed = wl_mask_splitting(wavelengths, processed, 600, 750)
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
        'font.size': 11,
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

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline

def simple_peak_detection(wavelengths, spectrum, smoothing=True, prominence_factor=0.1):
    """
    Simple but robust peak detection
    """
    # Ensure proper order
    if wavelengths[0] > wavelengths[-1]:
        wavelengths = wavelengths[::-1]
        spectrum = spectrum[::-1]
    
    # Smooth if requested
    if smoothing and len(spectrum) > 21:
        spectrum_smooth = savgol_filter(spectrum, window_length=21, polyorder=3)
    else:
        spectrum_smooth = spectrum.copy()
    
    # Remove baseline using spline
    baseline_points = []
    percentiles = [5, 25, 75, 95]
    for p in percentiles:
        idx = int(len(spectrum_smooth) * p / 100)
        baseline_points.append((wavelengths[idx], spectrum_smooth[idx]))
    
    # Fit spline through baseline points
    baseline_x = [p[0] for p in baseline_points]
    baseline_y = [p[1] for p in baseline_points]
    spline = UnivariateSpline(baseline_x, baseline_y, s=0, k=1)
    baseline = spline(wavelengths)
    
    # Subtract baseline
    spectrum_corrected = spectrum_smooth - baseline
    spectrum_corrected = np.maximum(spectrum_corrected, 0)
    
    # Find peaks
    prominence = np.std(spectrum_corrected) * prominence_factor
    peaks, properties = find_peaks(spectrum_corrected, 
                                 prominence=prominence,
                                 distance=len(spectrum)//20,
                                 height=spectrum_corrected.max() * 0.1)
    
    return peaks, spectrum_corrected, baseline


def plot_data_simple_with_peaks(particles, particle_selection=None, 
                               show_peaks=True, smoothing=True,
                               prominence_factor=0.1):
    """
    Simplified version with basic peak detection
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
    
    print(f"Plotting {len(selected_particles)} particle(s) with simple peak detection...")
    
    # Store all peak results
    all_peak_results = {}
    
    for particle_name, data in selected_particles:
        fig = plt.figure(figsize=(12, 14))
        
        # Create subplots - add extra row for peak detection visualization
        if show_peaks:
            ax_peaks = plt.subplot2grid((6, 2), (0, 0), colspan=2, fig=fig)
            ax1 = plt.subplot2grid((6, 2), (1, 0), colspan=2, fig=fig)
            ax2 = plt.subplot2grid((6, 2), (3, 0), rowspan=2, fig=fig)
            ax3 = plt.subplot2grid((6, 2), (3, 1), rowspan=2, sharex=ax2, fig=fig)
        else:
            ax1 = plt.subplot2grid((5, 2), (0, 0), colspan=2, fig=fig)
            ax2 = plt.subplot2grid((5, 2), (2, 0), rowspan=2, fig=fig)
            ax3 = plt.subplot2grid((5, 2), (2, 1), rowspan=2, sharex=ax2, fig=fig)
        
        # Plot DF data
        x_df = data['df_wavelengths']
        ax1.plot(x_df, data['df_before'], label='Before Laser Pump', linewidth=2, color='blue')
        ax1.plot(x_df, data['df_after'], label='After Laser Pump', linewidth=2, color='red')
        
        # Peak detection if requested
        if show_peaks:
            peak_results = {'before': {}, 'after': {}}
            
            # Show peak detection process
            ax_peaks.set_title('Peak Detection Visualization', fontsize=14)
            
            for spectrum_type, spectrum_data, color, marker_color, offset in [
                ('before', data['df_before'], 'blue', 'darkblue', 0),
                ('after', data['df_after'], 'red', 'darkred', 0.5)
            ]:
                try:
                    # Detect peaks
                    peaks, spectrum_corrected, baseline = simple_peak_detection(
                        x_df, spectrum_data, smoothing, prominence_factor
                    )
                    
                    # Plot corrected spectrum in visualization panel
                    ax_peaks.plot(x_df, spectrum_corrected + offset, 
                                alpha=0.7, linewidth=2, color=color,
                                label=f'{spectrum_type} (baseline corrected)')
                    
                    if len(peaks) > 0:
                        # Get peak properties
                        peak_wavelengths = x_df[peaks]
                        peak_intensities = spectrum_data[peaks]
                        
                        # Plot peaks on main spectrum
                        ax1.plot(peak_wavelengths, peak_intensities, '*', 
                                color=marker_color, markersize=15,
                                markeredgecolor='white', markeredgewidth=1,
                                label=f'Peaks {spectrum_type} ({len(peaks)})')
                        
                        # Plot peaks on corrected spectrum
                        ax_peaks.plot(x_df[peaks], spectrum_corrected[peaks] + offset, 
                                    'o', color=marker_color, markersize=8)
                        
                        # Add annotations
                        for i, (wl, intensity) in enumerate(zip(peak_wavelengths, peak_intensities)):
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
                        
                        # Store results
                        peak_results[spectrum_type] = {
                            'wavelengths': peak_wavelengths.tolist(),
                            'intensities': peak_intensities.tolist(),
                            'n_peaks': len(peaks)
                        }
                        
                        print(f"\n{particle_name} - {spectrum_type}:")
                        print(f"  Found {len(peaks)} peaks at: {[f'{wl:.1f}' for wl in peak_wavelengths]} nm")
                    else:
                        print(f"\n{particle_name} - {spectrum_type}: No peaks detected")
                        peak_results[spectrum_type] = {
                            'wavelengths': [],
                            'intensities': [],
                            'n_peaks': 0
                        }
                        
                except Exception as e:
                    print(f"\n{particle_name} - {spectrum_type}: Error in peak detection: {str(e)}")
                    peak_results[spectrum_type] = {
                        'wavelengths': [],
                        'intensities': [],
                        'n_peaks': 0
                    }
            
            all_peak_results[particle_name] = peak_results
            
            # Format peak detection visualization
            ax_peaks.set_xlabel('Wavelength (nm)')
            ax_peaks.set_ylabel('Baseline-corrected intensity')
            ax_peaks.legend(frameon=False, loc='best')
            ax_peaks.tick_params(direction='in', which='both', top=True, right=True)
            ax_peaks.grid(True, alpha=0.3)
        
        # Format main DF plot
        ax1.set_ylabel('Scattering intensity(%)')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.legend(frameon=False, loc='best')
        ax1.tick_params(direction='in', which='both', top=True, right=True)
        if not show_peaks:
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
        
        # Set title
        if show_peaks:
            fig.suptitle(f'Particle: {particle_name}', fontsize=16)
        
        # Set DF x-axis range
        x_min = min(x_df.min(), min(data['pl_532_wavelengths'].min() if data['pl_532'] else float('inf'),
                                  data['pl_820_wavelengths'].min() if data['pl_820'] else float('inf')))
        x_max = max(x_df.max(), max(data['pl_532_wavelengths'].max() if data['pl_532'] else float('-inf'),
                                  data['pl_820_wavelengths'].max() if data['pl_820'] else float('-inf')))
        ax1.set_xlim(x_min, x_max)
        if show_peaks:
            ax_peaks.set_xlim(x_min, x_max)
        
        plt.tight_layout()
        plt.show()
    
    return all_peak_results if show_peaks else None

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
                                     particle_range=(0, 150))
'''
# Generate plots
peak_results = plot_data_simple_with_peaks(
    particles_data,
    (0, 150),
    show_peaks=True,
    smoothing=True,
    prominence_factor=0.05  # 更灵敏的检测
)
'''
# Analyze power dependence
analyze_power_dependence(particles_data, wavelength=532)
analyze_power_dependence(particles_data, wavelength=820, integration_range=(600, 680), noise_threshold=1)
#analyze_power_dependence_norm1(particles_data, wavelength=532)
#analyze_power_dependence_norm1(particles_data, wavelength=820, integration_range=(600, 680), noise_threshold=0.45)


#%%
'''

Fig 3 power dependence quadratic thing

'''
def analyze_combined_power_dependence_dual_axis(particles, integration_range_820=(600, 680), noise_threshold_820=0.25):
    """
    Analyze and plot power dependence with dual y-axes:
    Left axis for 532nm (blue theme), Right axis for 820nm (purple theme)
    Handles different power sequences for 532nm and 820nm
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    integration_range_820 : tuple
        (min_wavelength, max_wavelength) for 820nm integration range
    noise_threshold_820 : float
        Threshold for filtering out noisy data for 820nm (in cts mW^-1 s^-1)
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

    def check_intensity_in_range(spectrum, wavelengths, range_limits):
        """Helper function to check max intensity within specified range"""
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            return np.max(spectrum[mask])
        return np.max(spectrum)
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        
        # 选择颜色方案
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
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
                    direction_symbol = "↑"
                elif power < prev_power:
                    is_ascending = False
                    direction_symbol = "↓"
                else:
                    direction_symbol = "="
            elif i == 0:
                direction_symbol = "●"  # 起始点
            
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

    # 设置全局参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 16,
    })

    fig, ax1 = plt.subplots(figsize=(12, 4))
    
    # 创建右侧y轴
    ax2 = ax1.twinx()
    
    # 设置y轴颜色主题
    ax1_color = '#1f77b4'  # 蓝色主题 for 532nm
    ax2_color = '#9467bd'  # 紫色主题 for 820nm
    
    # 存储数据用于后续处理
    data_532 = None
    data_820 = None
    
    # Process both wavelengths - 分别处理每个波长的功率序列
    for wavelength in [532, 820]:
        all_intensities = []
        powers_current = None  # 每个波长使用自己的功率序列
        valid_particles = 0
        total_particles = 0
        
        # Set integration range and threshold based on wavelength
        integration_range = None if wavelength == 532 else integration_range_820
        noise_threshold = 0 if wavelength == 532 else noise_threshold_820
        
        # 选择当前的轴
        current_ax = ax1 if wavelength == 532 else ax2
        
        print(f"\n处理 {wavelength}nm 数据...")
        
        for particle_name, data in particles.items():
            total_particles += 1
            pl_data = data[f'pl_{wavelength}']
            wavelengths = data[f'pl_{wavelength}_wavelengths']
            current_powers = data[f'pl_{wavelength}_powers']
            
            # 使用当前波长的功率序列
            if powers_current is None:
                powers_current = current_powers
                print(f"{wavelength}nm 功率序列: {powers_current}")
            
            if pl_data and wavelengths is not None:
                # Check intensity at highest power
                max_power_index = np.argmax(current_powers)
                max_pl_intensity = check_intensity_in_range(pl_data[max_power_index], wavelengths, integration_range)
                if wavelength == 820 and max_pl_intensity <= noise_threshold:
                    print(f"Skipping {particle_name} for {wavelength}nm: Max PL intensity in range ({max_pl_intensity:.3f}) below threshold")
                    continue
                
                integrated_intensities = [calculate_area(spectrum, wavelengths, integration_range) 
                                        for spectrum in pl_data]
                
                valid_particles += 1
                
                # 绘制单个粒子的数据（透明度更高，简化显示）
                current_ax.plot(powers_current, integrated_intensities, 'o-', alpha=0.15, 
                              color='gray', linewidth=1, markersize=3)
                
                all_intensities.append(integrated_intensities)
        
        if all_intensities:
            all_intensities = np.array(all_intensities)
            mean_intensities = np.mean(all_intensities, axis=0)
            std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))
            
            # 获取平均线的方向颜色
            colors, direction_symbols = get_direction_colors(powers_current, use_820=(wavelength==820))
            
            integration_range_text = f" ({integration_range[0]}-{integration_range[1]}nm)" if integration_range else ""
            
            # 绘制平均值的点和误差棒
            for i, (power, mean_int, std_err, color) in enumerate(zip(powers_current, mean_intensities, std_error, colors)):
                # 误差棒
                current_ax.errorbar(power, mean_int, yerr=std_err,
                                  fmt='none', color='black', linewidth=1.5, 
                                  capsize=3, alpha=0.7)
                # 数据点
                current_ax.scatter(power, mean_int, color=color, s=120, 
                                 edgecolors='black', linewidths=1.5, zorder=5)
            
            # 连接平均值的线
            for i in range(len(powers_current)-1):
                current_ax.plot([powers_current[i], powers_current[i+1]], 
                              [mean_intensities[i], mean_intensities[i+1]], 
                              color=colors[i], linewidth=3, alpha=0.8, zorder=4)
            
            # 存储数据供后续使用
            if wavelength == 532:
                data_532 = {
                    'powers': powers_current,
                    'mean_intensities': mean_intensities,
                    'std_error': std_error,
                    'colors': colors,
                    'direction_symbols': direction_symbols,
                    'valid_particles': valid_particles,
                    'total_particles': total_particles,
                    'integration_range_text': integration_range_text
                }
            else:
                data_820 = {
                    'powers': powers_current,
                    'mean_intensities': mean_intensities,
                    'std_error': std_error,
                    'colors': colors,
                    'direction_symbols': direction_symbols,
                    'valid_particles': valid_particles,
                    'total_particles': total_particles,
                    'integration_range_text': integration_range_text
                }
            
            print(f"\n{wavelength}nm Power Dependence Statistics{integration_range_text}:")
            print(f"Analyzed {valid_particles} out of {total_particles} particles")
            print("Power (µW) | Mean Intensity | Std Error | Direction")
            print("-" * 55)
            for p, m, s, sym in zip(powers_current, mean_intensities, std_error, direction_symbols):
                print(f"{p:9.1f} | {m:.2e} | {s:.2e} | {sym}")
    
    # 设置轴属性
    ax1.set_xlabel('Laser Power (µW)')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    #ax1.grid(False, alpha=0.3)
    ax1.tick_params(direction='in')
    
    # 设置左y轴 (532nm)
    ax1.set_ylabel('532nm Integrated PL Intensity\n(cts mW$^{-1}$s$^{-1}$)', color=ax1_color)
    ax1.tick_params(axis='y', labelcolor=ax1_color, colors=ax1_color)
    ax1.spines['left'].set_color(ax1_color)
    ax1.spines['left'].set_linewidth(2)
    
    # 设置右y轴 (820nm)
    ax2.set_yscale('log')
    ax2.set_ylabel('820nm Integrated PL Intensity\n(cts mW$^{-1}$s$^{-1}$)', color=ax2_color)
    ax2.tick_params(axis='y', labelcolor=ax2_color, colors=ax2_color, direction='in', which='both')
    ax2.spines['right'].set_color(ax2_color)
    ax2.spines['right'].set_linewidth(2)
    
    # 设置x轴范围为两个数据集的合并范围
    all_powers = []
    if data_532:
        all_powers.extend(data_532['powers'])
    if data_820:
        all_powers.extend(data_820['powers'])
    
    if all_powers:
        ax1.set_xlim(min(all_powers) * 0.8, max(all_powers) * 1.2)
    
    # 设置标题
    #plt.title('Dual-Axis Power Dependence Analysis\n(Colors indicate power change direction)', pad=20)
    
    # 创建自定义图例
    legend_elements = []
    
    if data_532:
        color_scheme_532 = "(Blue↑ Green↓)"
        label_532 = f'532nm' #{color_scheme_532}\n({data_532["valid_particles"]}/{data_532["total_particles"]} particles)'
        #legend_elements.append(plt.Line2D([0], [0], color=ax1_color, lw=3, label=label_532))
    
    if data_820:
        color_scheme_820 = "(Purple↑ Orange↓)"
        label_820 = f'820nm' # {color_scheme_820}\n({data_820["valid_particles"]}/{data_820["total_particles"]} particles)'
        #legend_elements.append(plt.Line2D([0], [0], color=ax2_color, lw=3, label=label_820))
    
    ax1.legend(handles=legend_elements, frameon=False, loc='best')
    
    plt.tight_layout()
    
    return fig
    """
    Analyze and plot power dependence for both 532nm and 820nm excitation in the same figure
    with direction-based colors
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing processed particle data
    integration_range_820 : tuple
        (min_wavelength, max_wavelength) for 820nm integration range
    noise_threshold_820 : float
        Threshold for filtering out noisy data for 820nm (in cts mW^-1 s^-1)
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

    def check_intensity_in_range(spectrum, wavelengths, range_limits):
        """Helper function to check max intensity within specified range"""
        if range_limits:
            min_wl, max_wl = range_limits
            mask = (wavelengths >= min_wl) & (wavelengths <= max_wl)
            return np.max(spectrum[mask])
        return np.max(spectrum)
    
    def get_direction_colors(powers, use_820=True):
        """Get colors based on power change direction"""
        import matplotlib.cm as cm
        
        # 选择颜色方案
        if use_820:
            up_cmap = cm.Purples
            down_cmap = cm.Oranges
        else:
            up_cmap = cm.Blues
            down_cmap = cm.Greens
        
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
                    direction_symbol = "↑"
                elif power < prev_power:
                    is_ascending = False
                    direction_symbol = "↓"
                else:
                    direction_symbol = "="
            elif i == 0:
                direction_symbol = "●"  # 起始点
            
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

    # 设置全局参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
    })

    plt.figure(figsize=(12, 4))
    
    # Process both wavelengths
    for wavelength in [532, 820]:
        all_intensities = []
        powers = None
        valid_particles = 0
        total_particles = 0
        
        # Set integration range and threshold based on wavelength
        integration_range = None if wavelength == 532 else integration_range_820
        noise_threshold = 0 if wavelength == 532 else noise_threshold_820
        
        for particle_name, data in particles.items():
            total_particles += 1
            pl_data = data[f'pl_{wavelength}']
            wavelengths = data[f'pl_{wavelength}_wavelengths']
            current_powers = data[f'pl_{wavelength}_powers']
            
            if powers is None:
                powers = current_powers
            
            if pl_data and wavelengths is not None:
                # Check intensity at highest power
                max_power_index = np.argmax(current_powers)
                max_pl_intensity = check_intensity_in_range(pl_data[max_power_index], wavelengths, integration_range)
                if wavelength == 820 and max_pl_intensity <= noise_threshold:
                    print(f"Skipping {particle_name} for {wavelength}nm: Max PL intensity in range ({max_pl_intensity:.3f}) below threshold")
                    continue
                
                integrated_intensities = [calculate_area(spectrum, wavelengths, integration_range) 
                                        for spectrum in pl_data]
                
                valid_particles += 1
                
                # 获取方向颜色
                colors, direction_symbols = get_direction_colors(powers, use_820=(wavelength==820))
                
                # 绘制单个粒子的数据（带方向颜色）
                for i, (power, intensity, color) in enumerate(zip(powers, integrated_intensities, colors)):
                    plt.scatter(power, intensity, color=color, alpha=0.3, s=30)
                
                # 连接线（使用渐变效果）
                for i in range(len(powers)-1):
                    plt.plot([powers[i], powers[i+1]], 
                            [integrated_intensities[i], integrated_intensities[i+1]], 
                            color=colors[i], alpha=0.2, linewidth=1)
                
                all_intensities.append(integrated_intensities)
        
        if all_intensities:
            all_intensities = np.array(all_intensities)
            mean_intensities = np.mean(all_intensities, axis=0)
            std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))
            
            # 获取平均线的方向颜色
            colors, direction_symbols = get_direction_colors(powers, use_820=(wavelength==820))
            
            integration_range_text = f" ({integration_range[0]}-{integration_range[1]}nm)" if integration_range else ""
            
            # 绘制平均值的点（带方向颜色和更大的尺寸）
            for i, (power, mean_int, std_err, color, symbol) in enumerate(zip(powers, mean_intensities, std_error, colors, direction_symbols)):
                # 误差棒
                plt.errorbar(power, mean_int, yerr=std_err,
                           fmt='none', color='black', linewidth=1.5, 
                           capsize=3, alpha=0.7)
                # 数据点
                plt.scatter(power, mean_int, color=color, s=120, 
                           edgecolors='black', linewidths=1.5, zorder=5)
                
                # 在点旁边添加方向符号（可选）
                if i < len(powers) - 1:  # 不在最后一个点添加符号
                    plt.annotate(symbol, (power, mean_int), 
                               xytext=(5, 5), textcoords='offset points',
                               fontsize=8, alpha=0.7)
            
            # 连接平均值的线
            for i in range(len(powers)-1):
                plt.plot([powers[i], powers[i+1]], 
                        [mean_intensities[i], mean_intensities[i+1]], 
                        color=colors[i], linewidth=3, alpha=0.8, zorder=4)
            
            # 创建图例标签
            if wavelength == 820:
                color_scheme = "(Purple↑ Orange↓)"
            else:
                color_scheme = "(Blue↑ Green↓)"
            
            label = f'{wavelength}nm{integration_range_text}\n({valid_particles}/{total_particles} particles) {color_scheme}'
            
            # 为图例创建一个代表性的点（使用中性颜色）
            plt.scatter([], [], color='gray', s=120, edgecolors='black', linewidths=1.5, 
                       label=label)
            
            print(f"\n{wavelength}nm Power Dependence Statistics{integration_range_text}:")
            print(f"Analyzed {valid_particles} out of {total_particles} particles")
            print("Power (µW) | Mean Intensity | Std Error | Direction")
            print("-" * 55)
            for p, m, s, sym in zip(powers, mean_intensities, std_error, direction_symbols):
                print(f"{p:9.1f} | {m:.2e} | {s:.2e} | {sym}")
    
    plt.xlabel('Laser Power (µW)')
    plt.ylabel('Integrated PL intensity\n(cts mW$^{-1}$s$^{-1}$)')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Combined Power Dependence Analysis\n(Colors indicate power change direction)')
    plt.grid(False, alpha=0.3)
    plt.legend(frameon=False, loc='best')
    
    # 设置tick方向
    ax = plt.gca()
    ax.tick_params(direction='in', which='both', top=True, right=True)
    
    plt.tight_layout()
    
    return plt.gcf()  # Return the figure object


analyze_combined_power_dependence_dual_axis(particles_data, 
                                          integration_range_820=(600, 680), 
                                          noise_threshold_820=1.3)




#%%
'''
Peak fitting
'''
def analyze_both_wavelengths_power_flexible(particles, 
                                          peaks_820=3, 
                                          peaks_532=3, 
                                          peak_type_820='gaussian',
                                          peak_type_532='gaussian',
                                          width_820=6.0,
                                          width_532=6.0,
                                          shared_width_820=True,
                                          shared_width_532=True,
                                          centers_820=None,
                                          centers_532=None,
                                          center_ranges_820=None,
                                          center_ranges_532=None,
                                          plot_fits=True,
                                          compare_ratios=True,
                                          noise_threshold=0.4,
                                          intensity_threshold=None,
                                          auto_threshold_percentile=50):
    """
    Analyze both 820nm and 532nm power dependence data with flexible peak fitting options
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing all particle data from load_and_process_data
    peaks_820 : int
        Number of peaks for 820nm data
    peaks_532 : int
        Number of peaks for 532nm data
    peak_type_820 : str
        Peak type for 820nm ('gaussian' or 'lorentzian')
    peak_type_532 : str
        Peak type for 532nm ('gaussian' or 'lorentzian')
    width_820 : float or list
        Initial width(s) for 820nm peaks
    width_532 : float or list
        Initial width(s) for 532nm peaks
    shared_width_820 : bool
        Whether 820nm peaks share width
    shared_width_532 : bool
        Whether 532nm peaks share width
    centers_820 : list
        Initial center positions for 820nm peaks
    centers_532 : list
        Initial center positions for 532nm peaks
    center_ranges_820 : list
        Center ranges for 820nm peaks
    center_ranges_532 : list
        Center ranges for 532nm peaks
    plot_fits : bool
        Whether to display fitting plots
    compare_ratios : bool
        Whether to compare peak area ratios
    noise_threshold : float
        Noise threshold
    intensity_threshold : float, optional
        PL intensity threshold
    auto_threshold_percentile : float
        Auto threshold percentile
    """
    # First analyze 820nm data (includes power_index tracking)
    print("=" * 50)
    print(f"Analyzing 820nm power dependence with {peaks_820} {peak_type_820} peaks")
    print("=" * 50)
    
    results_820 = analyze_power_dependence_flexible(
        particles,
        use_820=True,
        num_peaks=peaks_820,
        peak_type=peak_type_820,
        shared_width=shared_width_820,
        initial_width=width_820,
        initial_centers=centers_820,
        center_ranges=center_ranges_820,
        plot_fits=plot_fits,
        noise_threshold=noise_threshold,
        intensity_threshold=intensity_threshold,
        auto_threshold_percentile=auto_threshold_percentile
    )
    
    # Get filtered particle list based on 820nm results
    filtered_particles = list(results_820.keys())
    
    # Then analyze 532nm data with the same filtered particle list
    print("\n" + "=" * 50)
    print(f"Analyzing 532nm power dependence with {peaks_532} {peak_type_532} peaks")
    print("=" * 50)
    
    results_532 = analyze_power_dependence_flexible(
        particles,
        use_820=False,
        num_peaks=peaks_532,
        peak_type=peak_type_532,
        shared_width=shared_width_532,
        initial_width=width_532,
        initial_centers=centers_532,
        center_ranges=center_ranges_532,
        plot_fits=plot_fits,
        noise_threshold=noise_threshold,
        filtered_particles=filtered_particles
    )
    
    # Plot combined results (now with proper power ordering)
    plot_combined_power_peaks(results_820, results_532, 
                            peaks_820, peaks_532,
                            peak_type_820, peak_type_532)
    
    # Compare peak area ratios if requested
    if compare_ratios:
        compare_peak_area_ratios_power(results_820, results_532)
    
    return results_820, results_532

def plot_combined_power_peaks(results_820, results_532, 
                            peaks_820, peaks_532,
                            peak_type_820='gaussian', 
                            peak_type_532='gaussian'):
    """
    Plot combined peak positions from 820nm and 532nm power dependence data
    
    Parameters:
    -----------
    results_820 : dict
        820nm power dependence fitting results
    results_532 : dict
        532nm power dependence fitting results
    peaks_820 : int
        Number of peaks in 820nm data
    peaks_532 : int
        Number of peaks in 532nm data
    peak_type_820 : str
        Peak type used for 820nm
    peak_type_532 : str
        Peak type used for 532nm
    """
    # Get common particles
    common_particles = sorted(set(results_820.keys()) & set(results_532.keys()),
                           key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
    
    if not common_particles:
        print("No common particles found between 820nm and 532nm datasets")
        return
    
    # Create subplots for each particle
    n_particles = len(common_particles)
    fig, axes = plt.subplots(n_particles, 1, figsize=(12, 4*n_particles))
    if n_particles == 1:
        axes = [axes]
    
    # Generate colors
    colors_820 = plt.cm.Blues(np.linspace(0.5, 0.9, peaks_820))
    colors_532 = plt.cm.Oranges(np.linspace(0.5, 0.9, peaks_532))
    
    for i, particle_name in enumerate(common_particles):
        ax = axes[i]
        
        # Plot 820nm peaks
        powers_820 = [result['power'] for result in results_820[particle_name]]
        for peak_idx in range(peaks_820):
            peak_positions = []
            for result in results_820[particle_name]:
                if len(result['peaks']) > peak_idx:
                    peak_positions.append(result['peaks'][peak_idx]['center'])
                else:
                    peak_positions.append(np.nan)
            
            valid_mask = ~np.isnan(peak_positions)
            if np.any(valid_mask):
                ax.plot(np.array(powers_820)[valid_mask], np.array(peak_positions)[valid_mask],
                       'o-', color=colors_820[peak_idx], markersize=6,
                       label=f'820nm Peak {peak_idx+1}')
        
        # Plot 532nm peaks
        powers_532 = [result['power'] for result in results_532[particle_name]]
        for peak_idx in range(peaks_532):
            peak_positions = []
            for result in results_532[particle_name]:
                if len(result['peaks']) > peak_idx:
                    peak_positions.append(result['peaks'][peak_idx]['center'])
                else:
                    peak_positions.append(np.nan)
            
            valid_mask = ~np.isnan(peak_positions)
            if np.any(valid_mask):
                ax.plot(np.array(powers_532)[valid_mask], np.array(peak_positions)[valid_mask],
                       's-', color=colors_532[peak_idx], markersize=6,
                       label=f'532nm Peak {peak_idx+1}')
        
        ax.set_xlabel('Laser Power (µW)')
        ax.set_ylabel('Peak Position (nm)')
        ax.set_title(f'{particle_name} - Peak Positions vs Power')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(False, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def compare_peak_area_ratios_power(results_820, results_532):
    """
    Compare peak area ratios between 820nm and 532nm power dependence measurements
    
    Parameters:
    -----------
    results_820 : dict
        820nm power dependence results
    results_532 : dict
        532nm power dependence results
    """
    # Get common particles
    common_particles = sorted(set(results_820.keys()) & set(results_532.keys()),
                           key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
    
    if not common_particles:
        print("No common particles found for ratio comparison")
        return
    
    plt.figure(figsize=(15, 10))
    
    # Create subplots
    gs = plt.GridSpec(2, 2, figure=plt.gcf())
    ax1 = plt.subplot(gs[0, :])  # Top: ratio vs power for all particles
    ax2 = plt.subplot(gs[1, 0])  # Bottom left: 820nm ratios
    ax3 = plt.subplot(gs[1, 1])  # Bottom right: 532nm ratios
    
    # Plot 1: Peak area ratios vs power for all particles
    for particle_name in common_particles:
        # 820nm ratios
        powers_820 = [result['power'] for result in results_820[particle_name]]
        ratios_820 = []
        for result in results_820[particle_name]:
            if len(result['peaks']) >= 2:
                ratio = result['peaks'][0]['area'] / result['peaks'][1]['area']
                ratios_820.append(ratio)
            else:
                ratios_820.append(np.nan)
        
        valid_mask = ~np.isnan(ratios_820)
        if np.any(valid_mask):
            ax1.plot(np.array(powers_820)[valid_mask], np.array(ratios_820)[valid_mask],
                    'o-', alpha=0.7, label=f'{particle_name} (820nm)')
        
        # 532nm ratios
        powers_532 = [result['power'] for result in results_532[particle_name]]
        ratios_532 = []
        for result in results_532[particle_name]:
            if len(result['peaks']) >= 2:
                ratio = result['peaks'][0]['area'] / result['peaks'][1]['area']
                ratios_532.append(ratio)
            else:
                ratios_532.append(np.nan)
        
        valid_mask = ~np.isnan(ratios_532)
        if np.any(valid_mask):
            ax1.plot(np.array(powers_532)[valid_mask], np.array(ratios_532)[valid_mask],
                    's--', alpha=0.7, label=f'{particle_name} (532nm)')
    
    ax1.set_xlabel('Laser Power (µW)')
    ax1.set_ylabel('Peak Area Ratio (P1/P2)')
    ax1.set_title('Peak Area Ratios vs Power (All Particles)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Average 820nm ratios with error bars
    all_powers_820 = []
    all_ratios_820 = []
    
    # Collect all data points
    for particle_name in common_particles:
        powers = [result['power'] for result in results_820[particle_name]]
        for i, result in enumerate(results_820[particle_name]):
            if len(result['peaks']) >= 2:
                ratio = result['peaks'][0]['area'] / result['peaks'][1]['area']
                all_powers_820.append(powers[i])
                all_ratios_820.append(ratio)
    
    # Group by power and calculate statistics
    if all_powers_820:
        unique_powers = sorted(set(all_powers_820))
        mean_ratios = []
        std_ratios = []
        
        for power in unique_powers:
            ratios_at_power = [ratio for p, ratio in zip(all_powers_820, all_ratios_820) if abs(p - power) < 0.01]
            mean_ratios.append(np.mean(ratios_at_power))
            std_ratios.append(np.std(ratios_at_power) / np.sqrt(len(ratios_at_power)))
        
        ax2.errorbar(unique_powers, mean_ratios, yerr=std_ratios,
                    fmt='o-', capsize=5, label='820nm Average')
        ax2.set_xlabel('Laser Power (µW)')
        ax2.set_ylabel('Peak Area Ratio (P1/P2)')
        ax2.set_title('820nm Average Peak Ratios')
        ax2.grid(True, alpha=0.3)
    
    # Plot 3: Average 532nm ratios with error bars
    all_powers_532 = []
    all_ratios_532 = []
    
    # Collect all data points
    for particle_name in common_particles:
        powers = [result['power'] for result in results_532[particle_name]]
        for i, result in enumerate(results_532[particle_name]):
            if len(result['peaks']) >= 2:
                ratio = result['peaks'][0]['area'] / result['peaks'][1]['area']
                all_powers_532.append(powers[i])
                all_ratios_532.append(ratio)
    
    # Group by power and calculate statistics
    if all_powers_532:
        unique_powers = sorted(set(all_powers_532))
        mean_ratios = []
        std_ratios = []
        
        for power in unique_powers:
            ratios_at_power = [ratio for p, ratio in zip(all_powers_532, all_ratios_532) if abs(p - power) < 0.01]
            mean_ratios.append(np.mean(ratios_at_power))
            std_ratios.append(np.std(ratios_at_power) / np.sqrt(len(ratios_at_power)))
        
        ax3.errorbar(unique_powers, mean_ratios, yerr=std_ratios,
                    fmt='s-', color='orange', capsize=5, label='532nm Average')
        ax3.set_xlabel('Laser Power (µW)')
        ax3.set_ylabel('Peak Area Ratio (P1/P2)')
        ax3.set_title('532nm Average Peak Ratios')
        ax3.grid(False, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    print("\nPeak Area Ratio Statistics:")
    print("-" * 50)
    print(f"Number of particles analyzed: {len(common_particles)}")
    
    if all_powers_820:
        print(f"\n820nm Statistics:")
        for power, mean_ratio, std_ratio in zip(unique_powers, mean_ratios, std_ratios):
            print(f"  Power {power:.1f}µW: {mean_ratio:.3f} ± {std_ratio:.3f}")
    
    if all_powers_532:
        print(f"\n532nm Statistics:")
        for power, mean_ratio, std_ratio in zip(unique_powers, mean_ratios, std_ratios):
            print(f"  Power {power:.1f}µW: {mean_ratio:.3f} ± {std_ratio:.3f}")

def plot_simple_power_peak_ratios(results_820, results_532, ratio_type='area', power_index=0, save_path=None):
    """
    创建一个简化的散点图，用于比较所有粒子在特定功率下的820nm和532nm峰比例
    
    Parameters:
    -----------
    results_820 : dict
        820nm功率依赖拟合结果
    results_532 : dict
        532nm功率依赖拟合结果
    ratio_type : str
        要比较的比例类型: 'area'、'amplitude' 或 'width'
    power_index : int
        要使用的功率点索引，默认使用第一个功率点(0)
    save_path : str, optional
        如果提供，则保存图片到指定路径
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 设置图表样式
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12, 
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })
    
    # 获取所有粒子
    all_particles_820 = sorted(results_820.keys(), key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
    all_particles_532 = sorted(results_532.keys(), key=lambda x: int(x.split('_')[1]) if '_' in x else 0)
    
    # 定义比例类型的标签
    ratio_labels = {
        'area': 'Area',
        'amplitude': 'Amplitude',
        'width': 'Width'
    }
    
    # 收集所有可能的比例组合
    ratios_820 = {}  # 格式：{ratio_name: [ratio_values_for_particles]}
    ratios_532 = {}
    
    # 处理820nm数据
    for particle_name in all_particles_820:
        # 检查功率点是否在范围内
        if power_index >= len(results_820[particle_name]):
            continue
            
        # 获取峰数据
        peaks = results_820[particle_name][power_index]['peaks']
        num_peaks = len(peaks)
        
        if num_peaks < 2:
            continue  # 需要至少2个峰来计算比例
        
        # 计算相邻峰之间的比例
        for i in range(num_peaks-1):
            ratio_name = f"P{i+1}/P{i+2}"
            if ratio_name not in ratios_820:
                ratios_820[ratio_name] = []
                
            value_i = peaks[i][ratio_type]
            value_j = peaks[i+1][ratio_type]
            ratio = value_i / value_j
            ratios_820[ratio_name].append(ratio)
        
        # 计算首尾峰的比例(如果有3个或更多峰)
        if num_peaks >= 3:
            ratio_name = f"P1/P{num_peaks}"
            if ratio_name not in ratios_820:
                ratios_820[ratio_name] = []
                
            value_i = peaks[0][ratio_type]
            value_j = peaks[num_peaks-1][ratio_type]
            ratio = value_i / value_j
            ratios_820[ratio_name].append(ratio)
    
    # 处理532nm数据
    for particle_name in all_particles_532:
        # 检查功率点是否在范围内
        if power_index >= len(results_532[particle_name]):
            continue
            
        # 获取峰数据
        peaks = results_532[particle_name][power_index]['peaks']
        num_peaks = len(peaks)
        
        if num_peaks < 2:
            continue  # 需要至少2个峰来计算比例
        
        # 计算相邻峰之间的比例
        for i in range(num_peaks-1):
            ratio_name = f"P{i+1}/P{i+2}"
            if ratio_name not in ratios_532:
                ratios_532[ratio_name] = []
                
            value_i = peaks[i][ratio_type]
            value_j = peaks[i+1][ratio_type]
            ratio = value_i / value_j
            ratios_532[ratio_name].append(ratio)
        
        # 计算首尾峰的比例(如果有3个或更多峰)
        if num_peaks >= 3:
            ratio_name = f"P1/P{num_peaks}"
            if ratio_name not in ratios_532:
                ratios_532[ratio_name] = []
                
            value_i = peaks[0][ratio_type]
            value_j = peaks[num_peaks-1][ratio_type]
            ratio = value_i / value_j
            ratios_532[ratio_name].append(ratio)
    
    # 获取所有比例类型的并集
    all_ratio_names = sorted(set(list(ratios_820.keys()) + list(ratios_532.keys())))
    
    # 创建图表
    n_ratios = len(all_ratio_names)
    if n_ratios == 0:
        print("没有找到有效的峰比例数据")
        return
    
    # 根据比例数量确定子图布局
    if n_ratios <= 3:
        fig, axes = plt.subplots(1, n_ratios, figsize=(5*n_ratios, 5))
        if n_ratios == 1:
            axes = [axes]  # 确保axes总是列表
    else:
        cols = min(3, n_ratios)
        rows = (n_ratios + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
        axes = axes.flatten()
    
    # 定义颜色
    color_820 = 'blue'
    color_532 = 'red'
    
    # 图表标题
    power_info_820 = f"Power: {results_820[list(results_820.keys())[0]][power_index]['power']:.1f}µW" if results_820 else ""
    power_info_532 = f"Power: {results_532[list(results_532.keys())[0]][power_index]['power']:.1f}µW" if results_532 else ""
    
    plt.suptitle(f'{ratio_labels.get(ratio_type, ratio_type.capitalize())} Ratio Comparison: 820nm vs 532nm\n'
                f'{power_info_820} vs {power_info_532}', fontsize=14)
    
    # 绘制每个比例类型的散点图
    for i, ratio_name in enumerate(all_ratio_names):
        ax = axes[i]
        
        # 收集数据
        data_820 = ratios_820.get(ratio_name, [])
        data_532 = ratios_532.get(ratio_name, [])
        
        if not data_820 and not data_532:
            continue
        
        # 创建抖动的x位置
        x_jitter = 0.1  # 抖动量
        
        # 为820nm数据添加抖动
        if data_820:
            x_820 = np.random.normal(1, x_jitter, size=len(data_820))
            ax.scatter(x_820, data_820, color=color_820, alpha=0.7, s=80, 
                     label=f'820nm (n={len(data_820)})')
            
            # 添加均值线
            mean_820 = np.mean(data_820)
            ax.axhline(mean_820, color=color_820, linestyle='--', alpha=0.7)
        
        # 为532nm数据添加抖动
        if data_532:
            x_532 = np.random.normal(2, x_jitter, size=len(data_532))
            ax.scatter(x_532, data_532, color=color_532, alpha=0.7, s=80,
                     label=f'532nm (n={len(data_532)})')
            
            # 添加均值线
            mean_532 = np.mean(data_532)
            ax.axhline(mean_532, color=color_532, linestyle='--', alpha=0.7)
        
        # 设置轴标签和标题
        ax.set_xlabel('Excitation Wavelength')
        ax.set_ylabel(f'{ratio_labels.get(ratio_type, ratio_type.capitalize())} Ratio')
        ax.set_title(f'{ratio_name}')
        
        # 设置x轴刻度
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['820nm', '532nm'])
        
        # 添加图例
        ax.legend()
        
        # 计算统计量
        if data_820 and data_532:
            # 计算t检验
            from scipy import stats
            t_stat, p_value = stats.ttest_ind(data_820, data_532, equal_var=False)
            
            # 在图表上添加p值
            significance = ""
            if p_value < 0.001:
                significance = "***"
            elif p_value < 0.01:
                significance = "**"
            elif p_value < 0.05:
                significance = "*"
            
            # 添加显著性标记
            if significance:
                y_max = max(max(data_820 if data_820 else [0]), max(data_532 if data_532 else [0]))
                y_pos = y_max * 1.1
                ax.plot([1, 2], [y_pos, y_pos], 'k-')
                ax.text(1.5, y_pos*1.05, significance, ha='center', va='bottom', fontsize=14)
            
            # 添加p值文本
            stats_text = f"p = {p_value:.3f}"
            ax.text(0.5, 0.02, stats_text, transform=ax.transAxes,
                  ha='center', va='bottom',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    # 移除多余的子图
    for i in range(n_ratios, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)  # 为总标题腾出空间
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计数据
    print(f"\n{ratio_labels.get(ratio_type, ratio_type.capitalize())}比例统计数据 (功率索引 {power_index}):")
    print("-" * 60)
    
    for ratio_name in all_ratio_names:
        data_820 = ratios_820.get(ratio_name, [])
        data_532 = ratios_532.get(ratio_name, [])
        
        print(f"\n{ratio_name}:")
        if data_820:
            print(f"  820nm: 均值 = {np.mean(data_820):.3f}, 标准差 = {np.std(data_820):.3f}, n = {len(data_820)}")
        if data_532:
            print(f"  532nm: 均值 = {np.mean(data_532):.3f}, 标准差 = {np.std(data_532):.3f}, n = {len(data_532)}")
        
        if data_820 and data_532:
            from scipy import stats
            t_stat, p_value = stats.ttest_ind(data_820, data_532, equal_var=False)
            significance = "不显著"
            if p_value < 0.05:
                significance = "显著"
            print(f"  差异: t = {t_stat:.3f}, p = {p_value:.4f} ({significance})")

def analyze_power_dependence_flexible(particles, 
                                      use_820=True, 
                                      integration_range=None,
                                      num_peaks=3, 
                                      peak_type='gaussian',
                                      shared_width=True,
                                      initial_width=6.0, 
                                      width_range=2.0,
                                      initial_centers=None,
                                      center_ranges=None,
                                      noise_threshold=0.4, 
                                      plot_fits=True,
                                      intensity_threshold=None, 
                                      auto_threshold_percentile=50,
                                      filtered_particles=None):
    """
    Flexible peak fitting analysis for PL power dependence
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing all particle data from load_and_process_data
    use_820 : bool
        True for analyzing 820nm data, False for 532nm data
    integration_range : tuple
        Integration range, default None will automatically select based on wavelength
    num_peaks : int
        Number of peaks to fit (2, 3, 4, etc.)
    peak_type : str
        'gaussian' or 'lorentzian'
    shared_width : bool
        If True, all peaks share the same width parameter
    initial_width : float or list
        Initial peak width(s) (nm). If shared_width is True, should be a single float,
        otherwise should be a list of floats with length equal to num_peaks
    width_range : float or list
        Allowed width variation range(s)
    initial_centers : list
        Initial center positions for each peak. If None, will be auto-estimated
    center_ranges : list of tuples
        Allowed range for each peak center position, as (min, max) tuples.
        If None, will be auto-estimated
    noise_threshold : float
        Noise threshold
    plot_fits : bool
        Whether to display fitting plots
    intensity_threshold : float, optional
        PL intensity threshold, particles below this value will be ignored
    auto_threshold_percentile : float
        If intensity_threshold is None, use this percentile of all particle
        initial intensities as threshold
    filtered_particles : list, optional
        Pre-filtered particle list, if provided will only analyze these particles
    """
    # Import necessary functions from kinetic code
    from scipy.optimize import curve_fit
    
    # Set default integration range
    if integration_range is None:
        integration_range = (600, 675) if use_820 else (600, 675)
    
    # Set data keys based on the power dependence structure
    data_key = f'pl_{820 if use_820 else 532}'
    wavelength_key = f'pl_{820 if use_820 else 532}_wavelengths'
    power_key = f'pl_{820 if use_820 else 532}_powers'
    
    # Import peak functions from kinetic code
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

    def integrate_spectrum(spectrum, wavelengths, wl_min=600, wl_max=675):
        """Integrate spectrum within specified wavelength range"""
        mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
        return np.abs(np.trapz(spectrum[mask], wavelengths[mask]))
    
    # Validate input parameters
    if not shared_width and not isinstance(initial_width, (list, tuple)):
        raise ValueError("When shared_width is False, initial_width must be a list")
    
    if not shared_width and len(initial_width) != num_peaks:
        raise ValueError(f"When shared_width is False, initial_width must have {num_peaks} elements")
    
    if initial_centers is not None and len(initial_centers) != num_peaks:
        raise ValueError(f"initial_centers must have {num_peaks} elements")
    
    if center_ranges is not None and len(center_ranges) != num_peaks:
        raise ValueError(f"center_ranges must have {num_peaks} elements")
    
    # Function to fit all power points
    def fit_all_powers(wavelengths, spectra, widths, centers, center_ranges):
        """Fit all power points of the spectrum"""
        total_residual = 0
        all_fits = []
        
        for spectrum in spectra:
            # Normalize spectrum
            spectrum_norm = spectrum / np.max(spectrum)
            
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
                    if centers is not None:
                        center = centers[i]
                    else:
                        # Auto-estimate centers if not provided
                        offset = (i - num_peaks // 2) * 8  # Space peaks by 8nm
                        center = max_center_wavelength + offset
                    
                    # Get center range
                    if center_ranges is not None:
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
                    
                    # Calculate fit result and residual
                    fit_result = fitting_function(wavelengths, *popt)
                    residual = np.sum((spectrum_norm - fit_result)**2)
                    total_residual += residual
                    
                    all_fits.append((popt, fit_result))
                    
                except RuntimeError:
                    return float('inf'), None
            else:
                # For individual widths: [amp1, cen1, wid1, amp2, cen2, wid2, ...]
                initial_params = []
                lower_bounds = []
                upper_bounds = []
                
                # Add parameters for each peak
                for i in range(num_peaks):
                    # Get center value
                    if centers is not None:
                        center = centers[i]
                    else:
                        # Auto-estimate centers if not provided
                        offset = (i - num_peaks // 2) * 8  # Space peaks by 8nm
                        center = max_center_wavelength + offset
                    
                    # Get center range
                    if center_ranges is not None:
                        min_center, max_center = center_ranges[i]
                    else:
                        # Auto-estimate center ranges if not provided
                        range_width = 10
                        min_center = center - range_width
                        max_center = center + range_width
                    
                    # Get width value and range
                    width = widths[i] if isinstance(widths, (list, tuple)) else widths
                    w_range = width_range[i] if isinstance(width_range, (list, tuple)) else width_range
                    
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
                    
                    # Calculate fit result and residual
                    fit_result = fitting_function(wavelengths, *popt)
                    residual = np.sum((spectrum_norm - fit_result)**2)
                    total_residual += residual
                    
                    all_fits.append((popt, fit_result))
                    
                except RuntimeError:
                    return float('inf'), None
        
        return total_residual, all_fits
    
    # Filter particles if necessary
    if filtered_particles is None and intensity_threshold is None:
        # Calculate auto threshold only if needed
        initial_intensities = []
        for particle_name, data in particles.items():
            if data_key not in data or data[data_key] is None:
                continue
            pl_data = data[data_key]
            wavelengths = data[wavelength_key]
            if len(pl_data) > 0:
                initial_intensity = integrate_spectrum(pl_data[0], wavelengths,
                                                   integration_range[0], integration_range[1])
                initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")

        filtered_particles = []
        filtered_out_particles = []
        
        for particle_name, data in particles.items():
            if data_key not in data or data[data_key] is None:
                continue
                
            pl_data = data[data_key]
            if len(pl_data) == 0:
                continue
                
            wavelengths = data[wavelength_key]
            initial_intensity = integrate_spectrum(pl_data[0], wavelengths,
                                               integration_range[0], integration_range[1])
                
            if intensity_threshold is not None and initial_intensity < intensity_threshold:
                filtered_out_particles.append((particle_name, initial_intensity))
                continue
                
            filtered_particles.append(particle_name)
        
        if filtered_out_particles:
            print("\nFiltered out particles due to low intensity:")
            for name, intensity in filtered_out_particles:
                print(f"{name}: {intensity:.2e}")

    all_results = {}
    valid_particle_count = 0
    total_particle_count = 0
    
    for particle_name, data in particles.items():
        if filtered_particles is not None and particle_name not in filtered_particles:
            continue
            
        total_particle_count += 1
        print(f"\nProcessing {particle_name}")
        
        if data_key not in data or data[data_key] is None:
            print(f"No {data_key} data found")
            continue
        
        pl_data = data[data_key]
        if len(pl_data) == 0:
            print(f"Empty {data_key} data")
            continue
            
        wavelengths = data[wavelength_key]
        powers = data[power_key]
        
        # Apply wavelength range filter
        mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
        wl_filtered = wavelengths[mask]
        
        # Check if maximum intensity exceeds noise threshold
        spectra_for_fitting = [spec[mask] for spec in pl_data]
        max_pl_intensity = max([np.max(spec) for spec in spectra_for_fitting])
        if max_pl_intensity <= noise_threshold:
            print(f"Skipping: Max PL intensity ({max_pl_intensity:.3f}) below threshold")
            continue
            
        valid_particle_count += 1
        
        # Width optimization (only for shared width)
        if shared_width:
            # Find optimal width
            width_values = np.linspace(initial_width - width_range, 
                                     initial_width + width_range, 
                                     41)
            
            best_width = initial_width
            best_residual = float('inf')
            best_fits = None
            
            for width in width_values:
                residual, fits = fit_all_powers(wl_filtered, spectra_for_fitting, 
                                             width, initial_centers, center_ranges)
                if residual < best_residual:
                    best_residual = residual
                    best_width = width
                    best_fits = fits
            
            print(f"Optimal width: {best_width:.1f} nm")
            
            # Use the best width for parameter extraction
            widths_for_peaks = best_width
        else:
            # Use the provided individual widths directly
            widths_for_peaks = initial_width
            # Perform fitting with individual widths
            best_residual, best_fits = fit_all_powers(wl_filtered, spectra_for_fitting, 
                                                   widths_for_peaks, initial_centers, center_ranges)
            
            if best_fits is None:
                print(f"Fitting failed for {particle_name}")
                continue
            
            # Print the optimal width for each peak
            if isinstance(widths_for_peaks, (list, tuple)):
                width_str = ", ".join([f"{w:.1f}" for w in widths_for_peaks])
                print(f"Using individual peak widths: {width_str} nm")
            else:
                print(f"Using shared width: {widths_for_peaks:.1f} nm")
        
        # Process fitting results - 保持原始测量顺序
        particle_results = []
        
        for power_idx, ((popt, fit_result), power) in enumerate(zip(best_fits, powers)):
            # Normalize intensity for plotting
            intensity_norm = spectra_for_fitting[power_idx] / np.max(spectra_for_fitting[power_idx])
            
            # Calculate R-squared
            residuals = intensity_norm - fit_result
            r_squared = 1 - np.sum(residuals**2) / np.sum((intensity_norm - np.mean(intensity_norm))**2)
            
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
                'power': power,
                'power_index': power_idx,  # 添加功率索引以保持原始顺序
                'peaks': peaks_info,
                'shared_width': shared_width,
                'peak_type': peak_type,
                'r_squared': r_squared,
                'fitted_curve': fit_result
            }
            
            particle_results.append(results)
            
            if plot_fits:
                plt.figure(figsize=(10, 6))
                plt.plot(wl_filtered, intensity_norm, 'b-', label='Data')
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
                plt.title(f'{particle_name} - Power: {power:.1f}µW\n'
                        f'{peak_type.capitalize()} fit, R² = {r_squared:.3f}')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()
                
                # Print results
                print(f"\nPower: {power:.1f}µW")
                print("-" * 30)
                for i, peak in enumerate(peaks_info):
                    print(f"Peak {i+1}:")
                    print(f"  Center: {peak['center']:.1f} nm")
                    print(f"  Width: {peak['width']:.1f} nm")
                    print(f"  Relative Area: {peak['area']:.3f}")
                print(f"R-squared: {r_squared:.3f}")
        
        all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")

    # Collect peak position statistics for each particle (similar analysis as in kinetic version)
    if all_results:
        # Create power-dependent peak position plot
        plot_power_dependent_peaks(all_results, num_peaks, peak_type, use_820)
    
    return all_results

def plot_power_dependent_peaks(results, num_peaks, peak_type, use_820=True):
    """
    Plot peak positions as a function of laser power
    """
    plt.figure(figsize=(12, 8))
    
    # Generate colors for different peaks
    colors = plt.cm.tab10(np.linspace(0, 1, num_peaks))
    
    for particle_name, particle_results in results.items():
        powers = [result['power'] for result in particle_results]
        
        # Plot each peak's position vs power
        for peak_idx in range(num_peaks):
            peak_positions = []
            for result in particle_results:
                if len(result['peaks']) > peak_idx:
                    peak_positions.append(result['peaks'][peak_idx]['center'])
                else:
                    peak_positions.append(np.nan)
            
            # Only plot if we have valid data
            valid_mask = ~np.isnan(peak_positions)
            if np.any(valid_mask):
                plt.plot(np.array(powers)[valid_mask], np.array(peak_positions)[valid_mask], 
                        'o-', color=colors[peak_idx], alpha=0.7,
                        label=f'Peak {peak_idx+1}' if particle_name == list(results.keys())[0] else "")
    
    plt.xlabel('Laser Power (µW)')
    plt.ylabel('Peak Position (nm)')
    plt.title(f'{"820" if use_820 else "532"}nm Peak Positions vs Power ({peak_type.capitalize()} fit)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Create peak area ratio plot
    plot_power_dependent_ratios(results, use_820)

def plot_power_dependent_ratios(results, use_820=True):
    """
    Plot peak area ratios as a function of laser power
    """
    plt.figure(figsize=(12, 6))
    
    for particle_name, particle_results in results.items():
        powers = [result['power'] for result in particle_results]
        
        # Calculate P1/P2 ratio
        ratios = []
        for result in particle_results:
            if len(result['peaks']) >= 2:
                ratio = result['peaks'][0]['area'] / result['peaks'][1]['area']
                ratios.append(ratio)
            else:
                ratios.append(np.nan)
        
        # Only plot if we have valid data
        valid_mask = ~np.isnan(ratios)
        if np.any(valid_mask):
            plt.plot(np.array(powers)[valid_mask], np.array(ratios)[valid_mask], 
                    'o-', alpha=0.7, label=particle_name)
    
    plt.xlabel('Laser Power (µW)')
    plt.ylabel('Peak Area Ratio (P1/P2)')
    plt.title(f'{"820" if use_820 else "532"}nm Peak Area Ratios vs Power')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()



#%%
results_820, results_532 = analyze_both_wavelengths_power_flexible(   
    particles_data, 
    peaks_820=3, 
    peaks_532=3,
    peak_type_820='lorentzian', 
    peak_type_532='lorentzian',
    centers_820=[625, 635, 645], 
    centers_532=None,
    shared_width_820=False,
    width_820=[6.0, 6.0, 6.0],  # Individual widths for 3 peaks
    shared_width_532=False,
    width_532=[6, 6, 6],        # Individual widths for 3 peaks
    plot_fits=False,
    compare_ratios=False        
)


#%%
def analyze_results_by_df_bins_power(particles_data, results_820, results_532, 
                                    bin_width=20, bin_threshold=3, plot_results=True, 
                                    bin_threshold_820=3, min_power_820=None, 
                                    min_power_532=None):
    """
    根据暗场光谱特性对功率依赖的PL分析结果进行分组和比较
    修改版本：保留power_index的顺序，并可设置最小功率阈值
    
    Parameters:
    -----------
    particles_data : dict
        从load_and_process_data函数加载的粒子数据
    results_820 : dict
        820nm PL功率依赖分析结果
    results_532 : dict
        532nm PL功率依赖分析结果
    bin_width : float
        暗场光谱bin的宽度（nm）
    bin_threshold : int
        每个bin中最少粒子数
    plot_results : bool
        是否绘制结果图
    bin_threshold_820 : int
        每个bin中最少820nm结果数
    min_power_820 : float, optional
        820nm最小功率阈值（µW），低于此功率的数据点将被排除
    min_power_532 : float, optional
        532nm最小功率阈值（µW），低于此功率的数据点将被排除
    
    Returns:
    --------
    dict
        按暗场光谱区间分组的PL分析结果
    """
    print("\n根据暗场光谱特性对功率依赖PL分析结果进行分组...")
    
    # 打印功率阈值信息
    if min_power_820 is not None:
        print(f"820nm最小功率阈值: {min_power_820} µW")
    if min_power_532 is not None:
        print(f"532nm最小功率阈值: {min_power_532} µW")
    
    # 1. 从粒子数据中提取暗场峰位置
    df_peaks = {}
    for particle_name, data in particles_data.items():
        # 检查暗场数据的键名（适配不同的数据结构）
        df_key = None
        df_wl_key = None
        
        # 尝试不同的键名
        possible_df_keys = ['df_before', 'df_before_spec']
        possible_wl_keys = ['df_wavelengths', 'df_wl']
        
        for key in possible_df_keys:
            if key in data and data[key] is not None:
                df_key = key
                break
                
        for key in possible_wl_keys:
            if key in data and data[key] is not None:
                df_wl_key = key
                break
        
        if df_key is not None and df_wl_key is not None:
            # 寻找暗场光谱的峰
            df_spec = data[df_key]
            df_wl = data[df_wl_key]
            
            # 使用find_peaks查找峰
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(df_spec, prominence=0.1, width=10)
            
            if len(peaks) > 0:
                # 获取最强峰
                strongest_peak = peaks[np.argmax(df_spec[peaks])]
                peak_wavelength = df_wl[strongest_peak]
                
                # 存储峰位置
                df_peaks[particle_name] = peak_wavelength
                print(f"{particle_name}: 暗场峰位置 {peak_wavelength:.1f} nm")
    
    if not df_peaks:
        print("未找到有效的暗场峰进行分析。")
        return {}
    
    # 2. 确定bin范围
    min_peak = min(df_peaks.values())
    max_peak = max(df_peaks.values())
    bin_edges = np.arange(min_peak, max_peak + bin_width, bin_width)
    print(f"创建了 {len(bin_edges)-1} 个bins，范围从 {min_peak:.1f} 到 {max_peak:.1f} nm")
    
    # 3. 将粒子分配到bins
    bins = {}
    for i in range(len(bin_edges)-1):
        bin_center = (bin_edges[i] + bin_edges[i+1]) / 2
        bin_key = f"Bin_{i}_{bin_center:.0f}nm"
        bins[bin_key] = {
            'center': bin_center,
            'particles': [],
            'df_spectra': [],
            'df_wl': None,
            'results_820': {},
            'results_532': {}
        }
        
        # 将粒子分配到这个bin
        for name, peak in df_peaks.items():
            if bin_edges[i] <= peak < bin_edges[i+1]:
                bins[bin_key]['particles'].append(name)
                
                # 收集暗场光谱
                # 检查暗场数据的键名
                df_key = None
                df_wl_key = None
                
                for key in ['df_before', 'df_before_spec']:
                    if key in particles_data[name] and particles_data[name][key] is not None:
                        df_key = key
                        break
                        
                for key in ['df_wavelengths', 'df_wl']:
                    if key in particles_data[name] and particles_data[name][key] is not None:
                        df_wl_key = key
                        break
                
                if df_key is not None:
                    df_spec = particles_data[name][df_key]
                    bins[bin_key]['df_spectra'].append(df_spec)
                    if bins[bin_key]['df_wl'] is None and df_wl_key is not None:
                        bins[bin_key]['df_wl'] = particles_data[name][df_wl_key]
                
                # 收集现有PL分析结果并应用功率阈值（保留power_index）
                if name in results_820:
                    # 过滤820nm的功率点，但保留原始顺序
                    filtered_results_820 = []
                    excluded_count_820 = 0
                    for result in results_820[name]:
                        power = result['power']
                        # 检查是否低于最小功率阈值
                        if min_power_820 is not None and power < min_power_820:
                            excluded_count_820 += 1
                            continue
                        
                        filtered_results_820.append(result)
                    
                    bins[bin_key]['results_820'][name] = filtered_results_820
                    if excluded_count_820 > 0:
                        print(f"{name}: 排除了 {excluded_count_820} 个820nm功率点（< {min_power_820} µW）")
                
                if name in results_532:
                    # 过滤532nm的功率点，但保留原始顺序
                    filtered_results_532 = []
                    excluded_count_532 = 0
                    for result in results_532[name]:
                        power = result['power']
                        # 检查是否低于最小功率阈值
                        if min_power_532 is not None and power < min_power_532:
                            excluded_count_532 += 1
                            continue
                        
                        filtered_results_532.append(result)
                    
                    bins[bin_key]['results_532'][name] = filtered_results_532
                    if excluded_count_532 > 0:
                        print(f"{name}: 排除了 {excluded_count_532} 个532nm功率点（< {min_power_532} µW）")
    
    # 4. 去除粒子数过少的bins
    valid_bins = {}
    for bin_key, bin_data in bins.items():
        if len(bin_data['particles']) >= bin_threshold:
            if len(bin_data['results_820']) >= bin_threshold_820:
                # 计算平均暗场光谱
                if bin_data['df_spectra']:
                    bin_data['avg_df_spectrum'] = np.mean(bin_data['df_spectra'], axis=0)
                else:
                    bin_data['avg_df_spectrum'] = None
                    
                valid_bins[bin_key] = bin_data
                print(f"{bin_key}: {len(bin_data['particles'])} 个粒子，"
                      f"{len(bin_data['results_820'])} 个820nm结果，"
                      f"{len(bin_data['results_532'])} 个532nm结果")
    
    if not valid_bins:
        print("没有满足粒子数要求的bins。")
        return {}
    
    # 5. 收集每个bin的功率依赖数据（按power_index排序）
    for bin_key, bin_data in valid_bins.items():
        # 收集所有可能的power_index
        all_power_indices_820 = set()
        all_power_indices_532 = set()
        
        # 收集所有power_index
        for name, power_points in bin_data['results_820'].items():
            for power_point in power_points:
                all_power_indices_820.add(power_point['power_index'])
        
        for name, power_points in bin_data['results_532'].items():
            for power_point in power_points:
                all_power_indices_532.add(power_point['power_index'])
        
        # 按power_index排序
        sorted_power_indices_820 = sorted(list(all_power_indices_820))
        sorted_power_indices_532 = sorted(list(all_power_indices_532))
        
        # 创建power_index到数据的映射
        power_index_data_820 = {}
        power_index_data_532 = {}
        
        # 处理820nm结果
        max_peaks_820 = 0
        for name, power_points in bin_data['results_820'].items():
            if power_points:
                max_peaks_820 = max(max_peaks_820, len(power_points[0]['peaks']))
        
        # 为每个power_index和每个峰初始化数据结构
        for power_idx in sorted_power_indices_820:
            power_index_data_820[power_idx] = {}
            for peak_idx in range(max_peaks_820):
                power_index_data_820[power_idx][peak_idx] = {
                    'positions': [],
                    'areas': [],
                    'amplitudes': [],
                    'widths': [],
                    'power': None  # 存储对应的功率值
                }
        
        # 收集820nm数据
        for name, power_points in bin_data['results_820'].items():
            for power_point in power_points:
                power_idx = power_point['power_index']
                power = power_point['power']
                
                if power_idx in power_index_data_820:
                    # 存储功率值（用于后续显示）
                    if power_index_data_820[power_idx][0]['power'] is None:
                        for peak_idx in range(max_peaks_820):
                            power_index_data_820[power_idx][peak_idx]['power'] = power
                    
                    # 收集峰参数
                    for peak_idx, peak in enumerate(power_point['peaks']):
                        if peak_idx < max_peaks_820:
                            power_index_data_820[power_idx][peak_idx]['positions'].append(peak['center'])
                            power_index_data_820[power_idx][peak_idx]['areas'].append(peak['area'])
                            power_index_data_820[power_idx][peak_idx]['amplitudes'].append(peak['amplitude'])
                            power_index_data_820[power_idx][peak_idx]['widths'].append(peak['width'])
        
        # 处理532nm结果
        max_peaks_532 = 0
        for name, power_points in bin_data['results_532'].items():
            if power_points:
                max_peaks_532 = max(max_peaks_532, len(power_points[0]['peaks']))
        
        # 为每个power_index和每个峰初始化数据结构
        for power_idx in sorted_power_indices_532:
            power_index_data_532[power_idx] = {}
            for peak_idx in range(max_peaks_532):
                power_index_data_532[power_idx][peak_idx] = {
                    'positions': [],
                    'areas': [],
                    'amplitudes': [],
                    'widths': [],
                    'power': None  # 存储对应的功率值
                }
        
        # 收集532nm数据
        for name, power_points in bin_data['results_532'].items():
            for power_point in power_points:
                power_idx = power_point['power_index']
                power = power_point['power']
                
                if power_idx in power_index_data_532:
                    # 存储功率值（用于后续显示）
                    if power_index_data_532[power_idx][0]['power'] is None:
                        for peak_idx in range(max_peaks_532):
                            power_index_data_532[power_idx][peak_idx]['power'] = power
                    
                    # 收集峰参数
                    for peak_idx, peak in enumerate(power_point['peaks']):
                        if peak_idx < max_peaks_532:
                            power_index_data_532[power_idx][peak_idx]['positions'].append(peak['center'])
                            power_index_data_532[power_idx][peak_idx]['areas'].append(peak['area'])
                            power_index_data_532[power_idx][peak_idx]['amplitudes'].append(peak['amplitude'])
                            power_index_data_532[power_idx][peak_idx]['widths'].append(peak['width'])
        
        # 计算统计量（按power_index排序）
        bin_data['power_indices_820'] = sorted_power_indices_820
        bin_data['power_indices_532'] = sorted_power_indices_532
        bin_data['power_index_data_820'] = power_index_data_820
        bin_data['power_index_data_532'] = power_index_data_532
        
        # 计算每个power_index的统计量
        bin_data['peak_stats_820'] = {}
        for peak_idx in range(max_peaks_820):
            bin_data['peak_stats_820'][peak_idx] = {}
            
            for power_idx in sorted_power_indices_820:
                data_point = power_index_data_820[power_idx][peak_idx]
                power = data_point['power']
                
                bin_data['peak_stats_820'][peak_idx][power_idx] = {}
                
                for param in ['positions', 'areas', 'amplitudes', 'widths']:
                    values = data_point[param]
                    if values:
                        bin_data['peak_stats_820'][peak_idx][power_idx][param] = {
                            'mean': np.mean(values),
                            'std': np.std(values),
                            'sem': np.std(values) / np.sqrt(len(values)),
                            'n': len(values),
                            'power': power  # 添加功率信息以便绘图
                        }
        
        bin_data['peak_stats_532'] = {}
        for peak_idx in range(max_peaks_532):
            bin_data['peak_stats_532'][peak_idx] = {}
            
            for power_idx in sorted_power_indices_532:
                data_point = power_index_data_532[power_idx][peak_idx]
                power = data_point['power']
                
                bin_data['peak_stats_532'][peak_idx][power_idx] = {}
                
                for param in ['positions', 'areas', 'amplitudes', 'widths']:
                    values = data_point[param]
                    if values:
                        bin_data['peak_stats_532'][peak_idx][power_idx][param] = {
                            'mean': np.mean(values),
                            'std': np.std(values),
                            'sem': np.std(values) / np.sqrt(len(values)),
                            'n': len(values),
                            'power': power  # 添加功率信息以便绘图
                        }
    
    # 6. 绘制结果 (如果请求)
    if plot_results:
        # 创建一致的颜色映射并传递给绘图函数
        sorted_bins = sorted(valid_bins.items(), key=lambda x: x[1]['center'])
        cmap = plt.cm.viridis
        norm = plt.Normalize(vmin=min(data['center'] for _, data in sorted_bins),
                           vmax=max(data['center'] for _, data in sorted_bins))
        
        # 为每个bin创建颜色字典
        bin_colors = {}
        for bin_key, data in sorted_bins:
            bin_colors[bin_key] = cmap(norm(data['center']))
        
        plot_results_by_df_bins_power(valid_bins, min_power_820, min_power_532, bin_colors)
    
    return valid_bins

def plot_results_by_df_bins_power(bins_data, min_power_820=None, min_power_532=None, bin_colors=None):
    """绘制按暗场光谱分组的功率依赖PL分析结果（保留power_index顺序）"""
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    bin_labels = [bin_key.split('_')[2] for bin_key, _ in sorted_bins]
    n_bins = len(sorted_bins)
    
    # 如果没有传入颜色字典，则创建一个
    if bin_colors is None:
        print('no bin_colors')
        cmap = plt.cm.viridis
        norm = plt.Normalize(vmin=min(data['center'] for _, data in sorted_bins),
                           vmax=max(data['center'] for _, data in sorted_bins))
        
        # 为每个bin创建颜色字典
        bin_colors = {}
        for bin_key, data in sorted_bins:
            bin_colors[bin_key] = cmap(norm(data['center']))
    
    
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 16,
    })
    
    
    # 1. 绘制平均暗场光谱
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    
    ax1 = axes[0]
    for bin_key, data in sorted_bins:
        if data['avg_df_spectrum'] is not None and data['df_wl'] is not None:
            color = bin_colors[bin_key]
            ax1.plot(data['df_wl'], data['avg_df_spectrum'], 
                   color=color, linewidth=2, label=f"{bin_key.split('_')[2]}nm")
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('Scattering intensity (%)')
    ax1.set_title('Average DF Spectra of Each Bin')
    ax1.legend(title='DF Peak Position Bin')
    #ax1.grid(True, alpha=0.3)
    
    '''
    import random
    random.seed(46) # if need the same random each time
    # 1. 绘制随机选择的暗场光谱
    fig, axes = plt.subplots(3, 1, figsize=(12, 12))
    
    ax1 = axes[0]
    for bin_key, data in sorted_bins:
        # 检查bin中是否有数据
        if 'df_spectra' in data and len(data['df_spectra']) > 0 and data['df_wl'] is not None:
            # 随机选择一个光谱
            random_index = random.randint(0, len(data['df_spectra']) - 1)
            random_spectrum = data['df_spectra'][random_index]
            
            color = bin_colors[bin_key]
            ax1.plot(data['df_wl'], random_spectrum, 
                   color=color, linewidth=2, label=f"{bin_key.split('_')[2]}nm")
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('Scattering intensity (%)')
    ax1.set_title('Random DF Spectra from Each Bin')
    ax1.legend(fontsize=10, title='DF Peak Position')
    #ax1.grid(True, alpha=0.3)
    '''
    
    
    # 2. 绘制功率依赖的PL (占位符，将被后续图替代)
    ax2 = axes[1]
    ax2.text(0.5, 0.5, 'Power-dependent peak analysis shown below', 
            ha='center', va='center', transform=ax2.transAxes, fontsize=14)
    ax2.set_visible(False)
    
    ax3 = axes[2]
    ax3.text(0.5, 0.5, 'Individual peak analysis in separate plots', 
            ha='center', va='center', transform=ax3.transAxes, fontsize=14)
    ax3.set_visible(False)
    
    plt.tight_layout()
    plt.show()
    
    # 3. 为每个峰绘制功率依赖图（按power_index顺序）
    # 确定最大峰数
    max_peaks_820 = 0
    max_peaks_532 = 0
    
    for _, data in sorted_bins:
        if 'peak_stats_820' in data:
            max_peaks_820 = max(max_peaks_820, len(data['peak_stats_820']))
        if 'peak_stats_532' in data:
            max_peaks_532 = max(max_peaks_532, len(data['peak_stats_532']))
    
    max_peaks = max(max_peaks_820, max_peaks_532)
    
    # 为每个峰创建单独的图
    for peak_idx in range(max_peaks):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        # 颜色为每个bin设置
        colors = [bin_colors[bin_key] for bin_key, _ in sorted_bins]

        
        # 820nm 面积 vs 功率（按power_index顺序）
        ax = axes[0]
        for i, (bin_key, data) in enumerate(sorted_bins):
            if (peak_idx in data.get('peak_stats_820', {}) and
                'power_indices_820' in data):
                
                powers = []
                areas = []
                errors = []
                
                # 按power_index顺序处理
                for power_idx in data['power_indices_820']:
                    if (power_idx in data['peak_stats_820'][peak_idx] and
                        'areas' in data['peak_stats_820'][peak_idx][power_idx]):
                        stats = data['peak_stats_820'][peak_idx][power_idx]['areas']
                        powers.append(stats['power'])
                        areas.append(stats['mean'])
                        errors.append(stats['sem'])
                
                if powers:
                    ax.errorbar(powers, areas, yerr=errors, 
                              fmt='o-', color=colors[i], capsize=3,
                              label=f"{bin_key.split('_')[2]}nm")
        
        ax.set_xlabel('Laser Power (µW)')
        ax.set_ylabel('Peak Area')
        ax.set_title(f'820nm Peak {peak_idx+1} Area vs Power')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(title='DF Peak Position')
        ax.grid(True, alpha=0.3)
        
        # 添加最小功率阈值线
        #if min_power_820 is not None:
            #ax.axvline(min_power_820, color='red', linestyle='--', alpha=0.5, 
                      #label=f'Min Power: {min_power_820} µW')
        
        # 532nm 面积 vs 功率（按power_index顺序）
        #ax = axes[1]
        for i, (bin_key, data) in enumerate(sorted_bins):
            if (peak_idx in data.get('peak_stats_532', {}) and
                'power_indices_532' in data):
                
                powers = []
                areas = []
                errors = []
                
                # 按power_index顺序处理
                for power_idx in data['power_indices_532']:
                    if (power_idx in data['peak_stats_532'][peak_idx] and
                        'areas' in data['peak_stats_532'][peak_idx][power_idx]):
                        stats = data['peak_stats_532'][peak_idx][power_idx]['areas']
                        powers.append(stats['power'])
                        areas.append(stats['mean'])
                        errors.append(stats['sem'])
                
                if powers:
                    ax.errorbar(powers, areas, yerr=errors, 
                              fmt='s-', color=colors[i], capsize=3,
                              label=f"{bin_key.split('_')[2]}nm")
        
        ax.set_xlabel('Laser Power (µW)')
        ax.set_ylabel('Peak Area')
        ax.set_title(f'532nm Peak {peak_idx+1} Area vs Power')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(title='DF Peak Position')
        ax.grid(True, alpha=0.3)
        
        # 添加最小功率阈值线
        if min_power_532 is not None:
            ax.axvline(min_power_532, color='red', linestyle='--', alpha=0.5,
                      label=f'Min Power: {min_power_532} µW')
        
        # 820nm 峰位置 vs 功率（按power_index顺序）
        ax = axes[2]
        for i, (bin_key, data) in enumerate(sorted_bins):
            if (peak_idx in data.get('peak_stats_820', {}) and
                'power_indices_820' in data):
                
                powers = []
                positions = []
                errors = []
                
                # 按power_index顺序处理
                for power_idx in data['power_indices_820']:
                    if (power_idx in data['peak_stats_820'][peak_idx] and
                        'positions' in data['peak_stats_820'][peak_idx][power_idx]):
                        stats = data['peak_stats_820'][peak_idx][power_idx]['positions']
                        powers.append(stats['power'])
                        positions.append(stats['mean'])
                        errors.append(stats['sem'])
                
                if powers:
                    ax.errorbar(powers, positions, yerr=errors, 
                              fmt='o-', color=colors[i], capsize=3,
                              label=f"{bin_key.split('_')[2]}nm")
        
        ax.set_xlabel('Laser Power (µW)')
        ax.set_ylabel('Peak Position (nm)')
        ax.set_title(f'820nm Peak {peak_idx+1} Position vs Power')
        ax.legend(title='DF Peak Position')
        ax.grid(True, alpha=0.3)
        
        # 添加最小功率阈值线
        if min_power_820 is not None:
            ax.axvline(min_power_820, color='red', linestyle='--', alpha=0.5)
        
        # 532nm 峰位置 vs 功率（按power_index顺序）
        ax = axes[3]
        for i, (bin_key, data) in enumerate(sorted_bins):
            if (peak_idx in data.get('peak_stats_532', {}) and
                'power_indices_532' in data):
                
                powers = []
                positions = []
                errors = []
                
                # 按power_index顺序处理
                for power_idx in data['power_indices_532']:
                    if (power_idx in data['peak_stats_532'][peak_idx] and
                        'positions' in data['peak_stats_532'][peak_idx][power_idx]):
                        stats = data['peak_stats_532'][peak_idx][power_idx]['positions']
                        powers.append(stats['power'])
                        positions.append(stats['mean'])
                        errors.append(stats['sem'])
                
                if powers:
                    ax.errorbar(powers, positions, yerr=errors, 
                              fmt='s-', color=colors[i], capsize=3,
                              label=f"{bin_key.split('_')[2]}nm")
        
        ax.set_xlabel('Laser Power (µW)')
        ax.set_ylabel('Peak Position (nm)')
        ax.set_title(f'532nm Peak {peak_idx+1} Position vs Power')
        ax.legend(title='DF Peak Position')
        ax.grid(True, alpha=0.3)
        
        # 添加最小功率阈值线
        if min_power_532 is not None:
            ax.axvline(min_power_532, color='red', linestyle='--', alpha=0.5)
        
        # 添加功率阈值的信息
        threshold_info = ""
        if min_power_820 is not None:
            threshold_info += f"820nm min power: {min_power_820} µW  "
        if min_power_532 is not None:
            threshold_info += f"532nm min power: {min_power_532} µW"
        
        if threshold_info:
            fig.suptitle(f'Peak {peak_idx+1} Analysis\n{threshold_info}', fontsize=14)
        else:
            fig.suptitle(f'Peak {peak_idx+1} Analysis', fontsize=14)
        
        plt.tight_layout()
        plt.show()
    
    # 4. 绘制峰面积比 vs 功率（按power_index顺序）
    plot_peak_ratios_vs_power(bins_data, min_power_820, min_power_532, bin_colors)

def plot_peak_ratios_vs_power(bins_data, min_power_820=None, min_power_532=None, bin_colors=None):
    """绘制峰面积比随功率的变化（按power_index顺序）"""
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    n_bins = len(sorted_bins)
    
    # 如果没有传入颜色字典，则创建一个
    if bin_colors is None:
        cmap = plt.cm.viridis
        norm = plt.Normalize(vmin=min(data['center'] for _, data in sorted_bins),
                           vmax=max(data['center'] for _, data in sorted_bins))
        
        # 为每个bin创建颜色字典
        bin_colors = {}
        for bin_key, data in sorted_bins:
            bin_colors[bin_key] = cmap(norm(data['center']))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 820nm 峰面积比（按power_index顺序）
    for i, (bin_key, data) in enumerate(sorted_bins):
        if (0 in data.get('peak_stats_820', {}) and 1 in data.get('peak_stats_820', {}) and
            'power_indices_820' in data):
            
            powers = []
            ratios = []
            errors = []
            
            # 按power_index顺序处理
            for power_idx in data['power_indices_820']:
                # 检查两个峰都有数据
                if (power_idx in data['peak_stats_820'][0] and 
                    power_idx in data['peak_stats_820'][1] and
                    'areas' in data['peak_stats_820'][0][power_idx] and
                    'areas' in data['peak_stats_820'][1][power_idx]):
                    
                    area1_stats = data['peak_stats_820'][0][power_idx]['areas']
                    area2_stats = data['peak_stats_820'][1][power_idx]['areas']
                    
                    # 计算比值的统计
                    ratio_mean = area1_stats['mean'] / area2_stats['mean']
                    ratio_error = ratio_mean * np.sqrt(
                        (area1_stats['sem'] / area1_stats['mean'])**2 + 
                        (area2_stats['sem'] / area2_stats['mean'])**2
                    )
                    
                    powers.append(area1_stats['power'])
                    ratios.append(ratio_mean)
                    errors.append(ratio_error)
            
            if powers:
                color = bin_colors[bin_key]
                ax1.errorbar(powers, ratios, yerr=errors, 
                           fmt='o-', color=color, capsize=3,
                           label=f"{bin_key.split('_')[2]}nm")
    
    ax1.set_xlabel('Laser Power (µW)')
    ax1.set_ylabel('Peak Area Ratio (P1/P2)')
    ax1.set_title('820nm Peak Area Ratio vs Power')
    ax1.set_xscale('log')
    ax1.legend(title='DF Peak Position')
    ax1.grid(True, alpha=0.3)
    
    # 添加最小功率阈值线
    if min_power_820 is not None:
        ax1.axvline(min_power_820, color='red', linestyle='--', alpha=0.5,
                   label=f'Min Power: {min_power_820} µW')
    
    # 532nm 峰面积比（按power_index顺序）
    for i, (bin_key, data) in enumerate(sorted_bins):
        if (0 in data.get('peak_stats_532', {}) and 1 in data.get('peak_stats_532', {}) and
            'power_indices_532' in data):
            
            powers = []
            ratios = []
            errors = []
            
            # 按power_index顺序处理
            for power_idx in data['power_indices_532']:
                # 检查两个峰都有数据
                if (power_idx in data['peak_stats_532'][0] and 
                    power_idx in data['peak_stats_532'][1] and
                    'areas' in data['peak_stats_532'][0][power_idx] and
                    'areas' in data['peak_stats_532'][1][power_idx]):
                    
                    area1_stats = data['peak_stats_532'][0][power_idx]['areas']
                    area2_stats = data['peak_stats_532'][1][power_idx]['areas']
                    
                    # 计算比值的统计
                    ratio_mean = area1_stats['mean'] / area2_stats['mean']
                    ratio_error = ratio_mean * np.sqrt(
                        (area1_stats['sem'] / area1_stats['mean'])**2 + 
                        (area2_stats['sem'] / area2_stats['mean'])**2
                    )
                    
                    powers.append(area1_stats['power'])
                    ratios.append(ratio_mean)
                    errors.append(ratio_error)
            
            if powers:
                color = bin_colors[bin_key]
                ax2.errorbar(powers, ratios, yerr=errors, 
                           fmt='s-', color=color, capsize=3,
                           label=f"{bin_key.split('_')[2]}nm")
    
    ax2.set_xlabel('Laser Power (µW)')
    ax2.set_ylabel('Peak Area Ratio (P1/P2)')
    ax2.set_title('532nm Peak Area Ratio vs Power')
    ax2.set_xscale('log')
    ax2.legend(title='DF Peak Position')
    ax2.grid(True, alpha=0.3)
    
    # 添加最小功率阈值线
    if min_power_532 is not None:
        ax2.axvline(min_power_532, color='red', linestyle='--', alpha=0.5,
                   label=f'Min Power: {min_power_532} µW')
    
    plt.tight_layout()
    plt.show()

valid_bins = analyze_results_by_df_bins_power(
    particles_data, 
    results_820, 
    results_532, 
    bin_width=300, 
    bin_threshold=10, 
    plot_results=True,
    bin_threshold_820=0,
    min_power_820=7, 
    min_power_532=None
)

#%%

'''
Fig 4 new code

'''

def plot_pl_spectra_by_power(particles_data, bins_data, bin_index, use_820=True, 
                           apply_noise_reduction=True, save_path=None):
    """
    选择特定bin，显示该bin内各个功率下的PL光谱
    """
    # 设置数据键（修正为实际的键名）
    if use_820:
        data_key = 'pl_820'
        wavelength_key = 'pl_820_wavelengths'
        power_key = 'pl_820_powers'
        results_key = 'results_820'
        power_indices_key = 'power_indices_820'
        title_prefix = '820nm'
        # 820nm: 上升用紫色系，下降用橙色系
        up_color_map = plt.cm.Purples
        down_color_map = plt.cm.Oranges
    else:
        data_key = 'pl_532'
        wavelength_key = 'pl_532_wavelengths'
        power_key = 'pl_532_powers'
        results_key = 'results_532'
        power_indices_key = 'power_indices_532'
        title_prefix = '532nm'
        # 532nm: 上升用蓝色系，下降用绿色系
        up_color_map = plt.cm.Blues
        down_color_map = plt.cm.Greens
    
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    # 检查bin索引是否有效
    if bin_index >= len(sorted_bins):
        print(f"Bin索引 {bin_index} 超出范围。可用索引: 0-{len(sorted_bins)-1}")
        print("可用的bins:")
        for i, (bin_key, bin_data) in enumerate(sorted_bins):
            bin_label = bin_key.split('_')[2]
            print(f"  索引 {i}: {bin_label}nm (中心: {bin_data['center']:.1f}nm)")
        return
    
    # 获取选择的bin
    selected_bin_key, selected_bin_data = sorted_bins[bin_index]
    bin_label = selected_bin_key.split('_')[2]
    
    print(f"选择的bin: {bin_label}nm (中心: {selected_bin_data['center']:.1f}nm)")
    
    # 检查这个bin是否有数据
    if (results_key not in selected_bin_data or 
        power_indices_key not in selected_bin_data):
        print(f"选择的bin没有{title_prefix}数据")
        return
    
    # 获取功率索引列表
    power_indices = selected_bin_data[power_indices_key]
    if not power_indices:
        print(f"选择的bin没有可用的功率数据")
        return
    
    # 创建图形 - 设置全局参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 16,
    })
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 首先收集所有功率值来创建正确的颜色映射
    power_values = []
    power_index_to_value = {}
    
    # 收集功率值
    for power_index in power_indices:
        for particle_name in selected_bin_data['particles']:
            if particle_name in selected_bin_data.get(results_key, {}):
                for result in selected_bin_data[results_key][particle_name]:
                    if result.get('power_index') == power_index:
                        power_val = result.get('power')
                        if power_val is not None:
                            power_values.append(power_val)
                            power_index_to_value[power_index] = power_val
                        break
                if power_index in power_index_to_value:
                    break
    
    # 创建基于功率变化方向的颜色映射
    if power_values:
        min_power = min(power_values)
        max_power = max(power_values)
        print(f"功率范围: {min_power:.1f} - {max_power:.1f} µW")
        
        # 构建功率序列来检测变化方向
        power_sequence = []
        for power_index in power_indices:
            power_val = power_index_to_value.get(power_index, 0)
            power_sequence.append(power_val)
        
        print(f"功率序列: {[f'{p:.1f}' for p in power_sequence]} µW")
        
        # 为每个功率索引计算颜色（基于变化方向）
        def get_power_color(power_index):
            power_val = power_index_to_value.get(power_index)
            if power_val is None:
                return up_color_map(0.5)  # 默认颜色
            
            # 找到当前功率在序列中的位置
            current_pos = None
            for i, idx in enumerate(power_indices):
                if idx == power_index:
                    current_pos = i
                    break
            
            if current_pos is None:
                return up_color_map(0.5)
            
            # 判断变化方向
            is_ascending = True  # 默认为上升
            
            if current_pos > 0:
                prev_power = power_sequence[current_pos - 1]
                curr_power = power_sequence[current_pos]
                
                if curr_power < prev_power:
                    is_ascending = False
                elif curr_power == prev_power:
                    # 如果功率相同，检查下一个点的方向
                    if current_pos < len(power_sequence) - 1:
                        next_power = power_sequence[current_pos + 1]
                        if next_power < curr_power:
                            is_ascending = False
            
            # 选择colormap
            colormap = up_color_map if is_ascending else down_color_map
            
            # 根据功率值计算颜色深度
            if max_power > min_power:
                normalized_power = (power_val - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            # 映射到colormap的0.4-0.9范围
            color_intensity = 0.4 + 0.5 * normalized_power
            return colormap(color_intensity)
    else:
        # 如果没有功率值，回退到默认颜色映射
        def get_power_color(power_index):
            return up_color_map(0.4 + 0.5 * power_index / max(len(power_indices)-1, 1))
    
    # 存储每个功率的数据
    power_spectra_data = {}
    
    # 第一个子图：显示所有功率下的单个光谱
    for power_index in power_indices:
        color = get_power_color(power_index)
        
        # 收集此功率下的所有光谱
        power_spectra = []
        wavelengths = None
        power_value = power_index_to_value.get(power_index)
        
        for particle_name in selected_bin_data['particles']:
            if (particle_name in particles_data and 
                data_key in particles_data[particle_name] and
                particles_data[particle_name][data_key] is not None):
                
                # 获取粒子的功率系列数据
                power_series = particles_data[particle_name][data_key]
                wl = particles_data[particle_name][wavelength_key]
                
                # 检查power_index是否在范围内
                if power_index < len(power_series):
                    spectrum = power_series[power_index]
                    
                    # 应用噪声减少（如果请求）
                    if apply_noise_reduction:
                        spectrum = reduceNoise(spectrum, factor=10, cutoff=500)
                    
                    power_spectra.append(spectrum)
                    if wavelengths is None:
                        wavelengths = wl
        
        # 存储数据用于平均计算
        if power_spectra and wavelengths is not None:
            # 判断当前点的变化方向（用于label）
            current_pos = None
            for i, idx in enumerate(power_indices):
                if idx == power_index:
                    current_pos = i
                    break
            
            direction_symbol = ""
            if current_pos is not None and len(power_sequence) > 1:
                if current_pos > 0:
                    prev_power = power_sequence[current_pos - 1]
                    curr_power = power_sequence[current_pos]
                    
                    if curr_power > prev_power:
                        direction_symbol = " ↑"
                    elif curr_power < prev_power:
                        direction_symbol = " ↓"
                    else:
                        direction_symbol = " ="
                elif current_pos == 0:
                    direction_symbol = " ●"  # 起始点
            
            power_spectra_data[power_index] = {
                'spectra': power_spectra,
                'wavelengths': wavelengths,
                'color': color,
                'power_value': power_value,
                'label': f'{power_value:.1f} µW' if power_value else f'P{power_index}',
                'direction_symbol': direction_symbol
            }
            
            # 绘制单个光谱（半透明）
            for spectrum in power_spectra:
                ax1.plot(wavelengths, spectrum, color=color, alpha=0.3, linewidth=1.2)
            
            # 绘制一条代表性的光谱（用于图例）
            label = f'{power_value:.1f} µW)' if power_value else f'P{power_index}'
            ax1.plot(wavelengths, power_spectra[0], color=color, alpha=0.8, linewidth=2.5, 
                    label=label)
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('PL Intensity (cts/mW/s)')
    #ax1.set_title(f'{title_prefix} Individual Spectra in {bin_label}nm Bin')
    
    # 为图例标题添加颜色方案说明
    if use_820:
        legend_title = 'Laser Power'
    else:
        legend_title = 'Laser Power'
    
    #ax1.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left')
    #ax1.grid(False, alpha=0.3)
    ax1.tick_params(direction='in', which='both', top=True, right=True)
    ax1.set_xlim(600, 700)
    
    # 第二个子图：显示每个功率的平均光谱（保持原始测量顺序）
    for power_index in power_indices:  # 不排序，保持loopback顺序
        if power_index in power_spectra_data:
            data = power_spectra_data[power_index]
            spectra = data['spectra']
            wavelengths = data['wavelengths']
            color = data['color']
            label = data['label']
            
            if len(spectra) > 0:
                # 计算平均光谱和标准误差
                mean_spectrum = np.mean(spectra, axis=0)
                sem_spectrum = np.std(spectra, axis=0) / np.sqrt(len(spectra))
                
                # 绘制平均光谱和误差带
                ax2.plot(wavelengths, mean_spectrum, color=color, linewidth=3, 
                        label=f'{label} (n={len(spectra)})')
                ax2.fill_between(wavelengths, 
                               mean_spectrum - sem_spectrum, 
                               mean_spectrum + sem_spectrum,
                               color=color, alpha=0.2)
    
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylabel('PL Intensity (cts/mW/s)')
    ax2.set_title(f'{title_prefix} Average Spectra at Different Powers\n{bin_label}nm Bin')
    ax2.legend(title=legend_title)
    #ax2.grid(False, alpha=0.3)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    ax2.set_xlim(600, 690)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息（保持loopback顺序）
    print(f"\n{title_prefix} {bin_label}nm bin 的功率依赖统计信息:")
    print("-" * 50)
    for power_index in power_indices:  # 不排序，保持loopback顺序
        if power_index in power_spectra_data:
            data = power_spectra_data[power_index]
            n_spectra = len(data['spectra'])
            power_val = data['power_value']
            direction_sym = data.get('direction_symbol', '')
            power_str = f"{power_val:.1f} µW{direction_sym}" if power_val else f"Index {power_index}"
            print(f"功率 {power_str}: {n_spectra} 个光谱")

def plot_pl_spectra_by_power_new(particles_data, bins_data, bin_index, use_820=True, 
                           apply_noise_reduction=True, save_path=None,
                           power_indices_to_plot=None, max_powers=None,
                           show_error_bands=True, show_individual_spectra=True):
    """
    选择特定bin，显示该bin内各个功率下的PL光谱
    
    参数:
    - particles_data: 粒子数据字典
    - bins_data: bin数据字典
    - bin_index: 要绘制的bin索引
    - use_820: 是否使用820nm数据（False为532nm）
    - apply_noise_reduction: 是否应用噪声减少
    - save_path: 保存路径（可选）
    - power_indices_to_plot: 要绘制的功率索引列表（可选，None表示全部）
    - max_powers: 最多显示的功率数量（可选，None表示全部）
    - show_error_bands: 是否显示误差带（默认True）
    - show_individual_spectra: 是否显示单个光谱（默认True）
    """
    # 设置数据键（修正为实际的键名）
    if use_820:
        data_key = 'pl_820'
        wavelength_key = 'pl_820_wavelengths'
        power_key = 'pl_820_powers'
        results_key = 'results_820'
        power_indices_key = 'power_indices_820'
        title_prefix = '820nm'
        # 820nm: 上升用紫色系，下降用橙色系
        up_color_map = plt.cm.Purples
        down_color_map = plt.cm.Oranges
    else:
        data_key = 'pl_532'
        wavelength_key = 'pl_532_wavelengths'
        power_key = 'pl_532_powers'
        results_key = 'results_532'
        power_indices_key = 'power_indices_532'
        title_prefix = '532nm'
        # 532nm: 上升用蓝色系，下降用绿色系
        up_color_map = plt.cm.Blues
        down_color_map = plt.cm.Greens
    
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    # 检查bin索引是否有效
    if bin_index >= len(sorted_bins):
        print(f"Bin索引 {bin_index} 超出范围。可用索引: 0-{len(sorted_bins)-1}")
        print("可用的bins:")
        for i, (bin_key, bin_data) in enumerate(sorted_bins):
            bin_label = bin_key.split('_')[2]
            print(f"  索引 {i}: {bin_label}nm (中心: {bin_data['center']:.1f}nm)")
        return
    
    # 获取选择的bin
    selected_bin_key, selected_bin_data = sorted_bins[bin_index]
    bin_label = selected_bin_key.split('_')[2]
    
    print(f"选择的bin: {bin_label}nm (中心: {selected_bin_data['center']:.1f}nm)")
    
    # 检查这个bin是否有数据
    if (results_key not in selected_bin_data or 
        power_indices_key not in selected_bin_data):
        print(f"选择的bin没有{title_prefix}数据")
        return
    
    # 获取功率索引列表
    all_power_indices = selected_bin_data[power_indices_key]
    if not all_power_indices:
        print(f"选择的bin没有可用的功率数据")
        return
    
    # 处理功率索引选择
    if power_indices_to_plot is not None:
        # 只使用指定的功率索引
        power_indices = [idx for idx in power_indices_to_plot if idx in all_power_indices]
        if not power_indices:
            print(f"指定的功率索引都不在可用范围内")
            return
    else:
        power_indices = all_power_indices.copy()
    
    # 如果设置了最大功率数量，进行采样
    if max_powers is not None and len(power_indices) > max_powers:
        # 均匀采样功率点
        step = len(power_indices) / max_powers
        sampled_indices = []
        for i in range(max_powers):
            idx = int(i * step)
            if idx < len(power_indices):
                sampled_indices.append(power_indices[idx])
        power_indices = sampled_indices
        print(f"从 {len(all_power_indices)} 个功率中采样 {len(power_indices)} 个")
    
    # 创建图形 - 设置全局参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 16,
    })
    
    # 根据是否显示单个光谱决定子图数量
    if show_individual_spectra:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    else:
        fig, ax2 = plt.subplots(1, 1, figsize=(8, 6))
        ax1 = None
    
    # 首先收集所有功率值来创建正确的颜色映射
    power_values = []
    power_index_to_value = {}
    
    # 收集功率值
    for power_index in power_indices:
        for particle_name in selected_bin_data['particles']:
            if particle_name in selected_bin_data.get(results_key, {}):
                for result in selected_bin_data[results_key][particle_name]:
                    if result.get('power_index') == power_index:
                        power_val = result.get('power')
                        if power_val is not None:
                            power_values.append(power_val)
                            power_index_to_value[power_index] = power_val
                        break
                if power_index in power_index_to_value:
                    break
    
    # 创建基于功率变化方向的颜色映射
    if power_values:
        min_power = min(power_values)
        max_power = max(power_values)
        print(f"功率范围: {min_power:.1f} - {max_power:.1f} µW")
        
        # 构建功率序列来检测变化方向
        power_sequence = []
        for power_index in power_indices:
            power_val = power_index_to_value.get(power_index, 0)
            power_sequence.append(power_val)
        
        print(f"功率序列: {[f'{p:.1f}' for p in power_sequence]} µW")
        
        # 为每个功率索引计算颜色（基于变化方向）
        def get_power_color(power_index):
            power_val = power_index_to_value.get(power_index)
            if power_val is None:
                return up_color_map(0.5)  # 默认颜色
            
            # 找到当前功率在序列中的位置
            current_pos = None
            for i, idx in enumerate(power_indices):
                if idx == power_index:
                    current_pos = i
                    break
            
            if current_pos is None:
                return up_color_map(0.5)
            
            # 判断变化方向
            is_ascending = True  # 默认为上升
            
            if current_pos > 0:
                prev_power = power_sequence[current_pos - 1]
                curr_power = power_sequence[current_pos]
                
                if curr_power < prev_power:
                    is_ascending = False
                elif curr_power == prev_power:
                    # 如果功率相同，检查下一个点的方向
                    if current_pos < len(power_sequence) - 1:
                        next_power = power_sequence[current_pos + 1]
                        if next_power < curr_power:
                            is_ascending = False
            
            # 选择colormap
            colormap = up_color_map if is_ascending else down_color_map
            
            # 根据功率值计算颜色深度
            if max_power > min_power:
                normalized_power = (power_val - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            # 映射到colormap的0.4-0.9范围
            color_intensity = 0.4 + 0.5 * normalized_power
            return colormap(color_intensity)
    else:
        # 如果没有功率值，回退到默认颜色映射
        def get_power_color(power_index):
            return up_color_map(0.4 + 0.5 * power_index / max(len(power_indices)-1, 1))
    
    # 存储每个功率的数据
    power_spectra_data = {}
    
    # 收集数据
    for power_index in power_indices:
        color = get_power_color(power_index)
        
        # 收集此功率下的所有光谱
        power_spectra = []
        wavelengths = None
        power_value = power_index_to_value.get(power_index)
        
        for particle_name in selected_bin_data['particles']:
            if (particle_name in particles_data and 
                data_key in particles_data[particle_name] and
                particles_data[particle_name][data_key] is not None):
                
                # 获取粒子的功率系列数据
                power_series = particles_data[particle_name][data_key]
                wl = particles_data[particle_name][wavelength_key]
                
                # 检查power_index是否在范围内
                if power_index < len(power_series):
                    spectrum = power_series[power_index]
                    
                    # 应用噪声减少（如果请求）
                    if apply_noise_reduction:
                        spectrum = reduceNoise(spectrum, factor=10, cutoff=500)
                    
                    power_spectra.append(spectrum)
                    if wavelengths is None:
                        wavelengths = wl
        
        # 存储数据用于平均计算
        if power_spectra and wavelengths is not None:
            # 判断当前点的变化方向（用于label）
            current_pos = None
            for i, idx in enumerate(power_indices):
                if idx == power_index:
                    current_pos = i
                    break
            
            direction_symbol = ""
            if current_pos is not None and len(power_sequence) > 1:
                if current_pos > 0:
                    prev_power = power_sequence[current_pos - 1]
                    curr_power = power_sequence[current_pos]
                    
                    if curr_power > prev_power:
                        direction_symbol = " ↑"
                    elif curr_power < prev_power:
                        direction_symbol = " ↓"
                    else:
                        direction_symbol = " ="
                elif current_pos == 0:
                    direction_symbol = " ●"  # 起始点
            
            power_spectra_data[power_index] = {
                'spectra': power_spectra,
                'wavelengths': wavelengths,
                'color': color,
                'power_value': power_value,
                'label': f'{power_value:.1f} µW' if power_value else f'P{power_index}',
                'direction_symbol': direction_symbol
            }
            
            # 第一个子图：显示单个光谱（如果启用）
            if show_individual_spectra and ax1 is not None:
                for spectrum in power_spectra:
                    ax1.plot(wavelengths, spectrum, color=color, alpha=0.3, linewidth=1.2)
                
                # 绘制一条代表性的光谱（用于图例）
                label = f'{power_value:.1f} µW{direction_symbol})' if power_value else f'P{power_index} (n={len(power_spectra)})'
                ax1.plot(wavelengths, power_spectra[0], color=color, alpha=0.8, linewidth=2.5, 
                        label=label)
    
    # 配置第一个子图（如果存在）
    if show_individual_spectra and ax1 is not None:
        ax1.set_xlabel('Wavelength (nm)')
        ax1.set_ylabel('PL Intensity (cts/mW/s)')
        ax1.set_title(f'{title_prefix} Individual Spectra in {bin_label}nm Bin')
        ax1.tick_params(direction='in', which='both', top=True, right=True)
        ax1.set_xlim(600, 700)
    
    # 为图例标题添加颜色方案说明
    if use_820:
        legend_title = 'Laser Power'
    else:
        legend_title = 'Laser Power'
    
    # 第二个子图（或唯一子图）：显示每个功率的平均光谱
    for power_index in power_indices:  # 保持loopback顺序
        if power_index in power_spectra_data:
            data = power_spectra_data[power_index]
            spectra = data['spectra']
            wavelengths = data['wavelengths']
            color = data['color']
            label = data['label']
            
            if len(spectra) > 0:
                # 计算平均光谱
                mean_spectrum = np.mean(spectra, axis=0)
                
                # 绘制平均光谱
                ax2.plot(wavelengths, mean_spectrum, color=color, linewidth=3, 
                        label=f'{label}')
                
                # 绘制误差带（如果启用）
                if show_error_bands:
                    sem_spectrum = np.std(spectra, axis=0) / np.sqrt(len(spectra))
                    ax2.fill_between(wavelengths, 
                                   mean_spectrum - sem_spectrum, 
                                   mean_spectrum + sem_spectrum,
                                   color=color, alpha=0.2)
    
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylabel('PL Intensity (cts/mW/s)')
    #ax2.set_title(f'{title_prefix} Average Spectra at Different Powers\n{bin_label}nm Bin')
    ax2.legend(title=legend_title)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    ax2.set_xlim(600, 750)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息（保持loopback顺序）
    print(f"\n{title_prefix} {bin_label}nm bin 的功率依赖统计信息:")
    print("-" * 50)
    total_spectra = 0
    for power_index in power_indices:  # 不排序，保持loopback顺序
        if power_index in power_spectra_data:
            data = power_spectra_data[power_index]
            n_spectra = len(data['spectra'])
            total_spectra += n_spectra
            power_val = data['power_value']
            direction_sym = data.get('direction_symbol', '')
            power_str = f"{power_val:.1f} µW{direction_sym}" if power_val else f"Index {power_index}"
            print(f"功率 {power_str}: {n_spectra} 个光谱")
    
    print(f"\n总计: {len(power_indices)} 个功率点，{total_spectra} 个光谱")
    
    # 返回数据供进一步分析
    return power_spectra_data

def plot_multiple_bins_comparison(particles_data, bins_data, power_index, bin_indices, 
                                use_820=True, apply_noise_reduction=True, save_path=None):
    """
    选择特定功率和多个bin（2个或更多），在同一图上对比显示PL光谱
    """
    # 设置数据键
    if use_820:
        data_key = 'pl_820'
        wavelength_key = 'pl_820_wavelengths'
        power_key = 'pl_820_powers'
        results_key = 'results_820'
        power_indices_key = 'power_indices_820'
        title_prefix = '820nm'
    else:
        data_key = 'pl_532'
        wavelength_key = 'pl_532_wavelengths'
        power_key = 'pl_532_powers'
        results_key = 'results_532'
        power_indices_key = 'power_indices_532'
        title_prefix = '532nm'
    
    # 验证输入参数
    if len(bin_indices) < 2:
        print("错误: 至少需要2个bin进行对比")
        return
    
    # 排序bins并验证bin索引
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    for bin_idx in bin_indices:
        if bin_idx >= len(sorted_bins):
            print(f"错误: Bin索引 {bin_idx} 超出范围。可用索引: 0-{len(sorted_bins)-1}")
            return
    
    # 获取选择的bins
    selected_bins = []
    bin_labels = []
    bin_centers = []
    
    for bin_idx in bin_indices:
        bin_key, bin_data = sorted_bins[bin_idx]
        bin_label = bin_key.split('_')[2]
        
        # 检查功率索引是否可用
        if (power_indices_key not in bin_data or 
            power_index not in bin_data[power_indices_key]):
            print(f"警告: 功率索引 {power_index} 在bin {bin_label} 中不可用，将跳过此bin")
            continue
        
        selected_bins.append((bin_key, bin_data))
        bin_labels.append(bin_label)
        bin_centers.append(bin_data['center'])
    
    if len(selected_bins) < 2:
        print("错误: 有效的bin数量少于2个")
        return
    
    print(f"对比bins: {', '.join(bin_labels)} 在功率索引 {power_index}")
    
    # 根据bin中心波长创建颜色映射（而不是简单的索引）
    min_center = min(bin_centers)
    max_center = max(bin_centers)
    
    # 使用plasma colormap，根据实际的bin中心位置分配颜色
    def get_bin_color(center):
        if max_center > min_center:
            normalized_center = (center - min_center) / (max_center - min_center)
        else:
            normalized_center = 0.5
        # 使用plasma colormap的0.2-0.9范围
        return plt.cm.plasma(0.2 + 0.7 * normalized_center)
    
    # 设置全局参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
    })
    
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 存储每个bin的数据
    bins_spectra_data = {}
    power_value = None
    
    # 处理所有bins的数据
    for (bin_key, bin_data), bin_label, bin_center in zip(selected_bins, bin_labels, bin_centers):
        
        color = get_bin_color(bin_center)
        
        # 收集此bin在指定功率下的所有光谱
        bin_spectra = []
        wavelengths = None
        
        for particle_name in bin_data['particles']:
            if (particle_name in particles_data and 
                data_key in particles_data[particle_name] and
                particles_data[particle_name][data_key] is not None):
                
                # 获取粒子的功率系列数据
                power_series = particles_data[particle_name][data_key]
                wl = particles_data[particle_name][wavelength_key]
                
                # 检查power_index是否在范围内
                if power_index < len(power_series):
                    spectrum = power_series[power_index]
                    
                    # 应用噪声减少（如果请求）
                    if apply_noise_reduction:
                        spectrum = reduceNoise(spectrum, factor=10, cutoff=500)
                    
                    bin_spectra.append(spectrum)
                    if wavelengths is None:
                        wavelengths = wl
                    
                    # 获取功率值
                    if power_value is None:
                        for result in bin_data[results_key].get(particle_name, []):
                            if result.get('power_index') == power_index:
                                power_value = result.get('power')
                                break
        
        # 存储数据并绘图
        if bin_spectra and wavelengths is not None:
            bins_spectra_data[bin_label] = {
                'spectra': bin_spectra,
                'wavelengths': wavelengths,
                'color': color,
                'bin_key': bin_key,
                'center': bin_center
            }
            
            # 第一个子图：绘制单个光谱（半透明）
            for spectrum in bin_spectra:
                ax1.plot(wavelengths, spectrum, color=color, alpha=0.15, linewidth=1.2)
            
            # 绘制一条代表性的光谱（用于图例）
            ax1.plot(wavelengths, bin_spectra[0], color=color, alpha=0.8, linewidth=2.5, 
                    label=f'{bin_label}nm (n={len(bin_spectra)})')
            
            # 第二个子图：平均光谱
            mean_spectrum = np.mean(bin_spectra, axis=0)
            sem_spectrum = np.std(bin_spectra, axis=0) / np.sqrt(len(bin_spectra))
            
            ax2.plot(wavelengths, mean_spectrum, color=color, linewidth=3, 
                    label=f'{bin_label}nm (n={len(bin_spectra)})')
            ax2.fill_between(wavelengths, 
                           mean_spectrum - sem_spectrum, 
                           mean_spectrum + sem_spectrum,
                           color=color, alpha=0.2)
    
    # 设置图表
    power_str = f'{power_value:.1f} µW' if power_value is not None else f'Index {power_index}'
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('PL Intensity (cts/mW/s)')
    ax1.set_title(f'{title_prefix} Individual Spectra\nPower: {power_str}')
    ax1.set_xlim(600, 700)
    ax1.legend(title='DF Bins')
    ax1.grid(False, alpha=0.3)
    ax1.tick_params(direction='in', which='both', top=True, right=True)
    
    ax2.set_xlabel('Wavelength (nm)')
    ax2.set_ylabel('PL Intensity (cts/mW/s)')
    ax2.set_title(f'{title_prefix} Average Spectra Comparison\nPower: {power_str}')
    ax2.legend(title='DF Bins (Mean ± SEM)')
    ax2.set_xlim(600, 700) 
    ax2.grid(False, alpha=0.3)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息
    print(f"\n{title_prefix} 多bin对比统计 (功率索引 {power_index}, {power_str}):")
    print("=" * 70)
    # 按bin中心波长排序输出
    for bin_label, data in sorted(bins_spectra_data.items(), key=lambda x: x[1]['center']):
        spectra = data['spectra']
        if len(spectra) > 0:
            mean_spectrum = np.mean(spectra, axis=0)
            max_intensity = np.max(mean_spectrum)
            max_wavelength = data['wavelengths'][np.argmax(mean_spectrum)]
            print(f"{bin_label}nm bin (center: {data['center']:.1f}nm): {len(spectra)} 光谱, "
                  f"峰值 {max_intensity:.2e} @ {max_wavelength:.1f}nm")


def get_power_based_colors(power_values, power_sequence, use_820=True):
    """
    通用函数：根据功率变化方向生成颜色映射
    
    Parameters:
    -----------
    power_values : list
        功率值列表
    power_sequence : list
        按测量顺序的功率序列
    use_820 : bool
        True为820nm (紫色上升，橙色下降)，False为532nm (蓝色上升，绿色下降)
    
    Returns:
    --------
    colors : list
        对应的颜色列表
    direction_symbols : list
        方向符号列表
    """
    import matplotlib.cm as cm
    import numpy as np
    
    if not power_values:
        return [], []
    
    # 选择颜色方案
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
        # 判断变化方向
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


#plot_pl_spectra_by_df_bins(particles_data, valid_bins, power_index=15, use_820=True)

plot_pl_spectra_by_power_new(
    particles_data, valid_bins, bin_index=0,
    power_indices_to_plot=[1, 3, 5, 6, 8 , 10,11,13,15], 
    show_error_bands=False,
    use_820=True
)


plot_pl_spectra_by_power(particles_data, valid_bins, bin_index=0, use_820=False)

#plot_multiple_bins_comparison(particles_data, valid_bins, power_index=2, bin_indices=[0, 4], use_820=False)

#%%
import numpy as np
'''
from scipy.stats import pearsonr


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


def get_power_direction_info(power_values, power_indices):
    """
    分析功率序列的方向信息
    
    Parameters:
    -----------
    power_values : list
        功率值列表（按power_indices顺序）
    power_indices : list
        功率索引列表（保持测量顺序）
    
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


def plot_energy_shift_vs_power_fixed_reference(particles_data, bins_data, bin_indices=None,
                                              apply_noise_reduction=True, peak_range=(630, 670),
                                              save_path=None):
    """
    绘制不同bin的能量偏移（ΔE）随820nm功率的变化
    使用532nm最高功率的PL峰位作为固定参考E₀
    
    Parameters:
    -----------
    particles_data : dict
        粒子数据
    bins_data : dict
        bin数据
    bin_indices : list, optional
        要分析的bin索引列表，None表示分析所有bin
    apply_noise_reduction : bool
        是否应用噪声减少
    peak_range : tuple
        搜索峰值的波长范围
    save_path : str, optional
        保存图片的路径
    """
    # 设置绘图参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 14,
    })
    
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    # 选择要分析的bins
    if bin_indices is None:
        selected_bins = sorted_bins
    else:
        selected_bins = []
        for idx in bin_indices:
            if 0 <= idx < len(sorted_bins):
                selected_bins.append(sorted_bins[idx])
            else:
                print(f"警告: bin索引 {idx} 超出范围")
    
    if not selected_bins:
        print("没有有效的bin可供分析")
        return
    
    # 存储每个bin的功率-能量偏移数据
    bin_power_shift_data = {}
    
    for bin_key, bin_data in selected_bins:
        bin_label = bin_key.split('_')[2]
        bin_center = bin_data['center']
        
        # 检查这个bin是否有532和820数据
        if ('results_532' not in bin_data or 'results_820' not in bin_data or
            'power_indices_532' not in bin_data or 'power_indices_820' not in bin_data):
            continue
        
        # 首先找到532nm的最高功率索引和对应的E₀
        max_532_power = -1
        max_532_power_index = None
        
        # 遍历所有532nm的功率索引找到最高功率
        for power_index in bin_data['power_indices_532']:
            for particle_name in bin_data['particles']:
                if particle_name in bin_data.get('results_532', {}):
                    for result in bin_data['results_532'][particle_name]:
                        if result.get('power_index') == power_index:
                            power = result.get('power', 0)
                            if power > max_532_power:
                                max_532_power = power
                                max_532_power_index = power_index
                            break
                    break
        
        if max_532_power_index is None:
            print(f"警告: 无法找到bin {bin_label} 的532nm最高功率")
            continue
        
        print(f"Bin {bin_label}: 使用532nm功率 {max_532_power:.1f} µW (索引 {max_532_power_index}) 作为参考")
        
        # 计算每个粒子的E₀（532nm最高功率下的峰位能量）
        particle_E0 = {}  # 存储每个粒子的参考能量
        
        for particle_name in bin_data['particles']:
            if particle_name not in particles_data:
                continue
            
            particle = particles_data[particle_name]
            
            # 获取532nm在最高功率下的峰位
            if ('pl_532' in particle and particle['pl_532'] is not None and
                'pl_532_wavelengths' in particle and
                max_532_power_index < len(particle['pl_532'])):
                
                spectrum_532 = particle['pl_532'][max_532_power_index]
                wavelengths_532 = particle['pl_532_wavelengths']
                
                if apply_noise_reduction:
                    spectrum_532 = reduceNoise(spectrum_532, factor=10, cutoff=500)
                
                peak_wl_532, _ = find_peak_position(wavelengths_532, spectrum_532, peak_range)
                
                if peak_wl_532 is not None:
                    particle_E0[particle_name] = wavelength_to_eV(peak_wl_532)
        
        if not particle_E0:
            print(f"警告: bin {bin_label} 没有有效的E₀参考")
            continue
        
        # 现在计算820nm在各个功率下相对于E₀的偏移
        # 保持原始测量顺序（包括loopback）
        power_indices_820 = bin_data['power_indices_820']  # 保持原始顺序
        
        power_values_sequence = []  # 按测量顺序的功率值
        mean_shifts_sequence = []  # 按测量顺序的平均偏移
        sem_shifts_sequence = []  # 按测量顺序的误差
        all_shift_data_sequence = []  # 按测量顺序的所有数据
        
        for power_index in power_indices_820:
            energy_shifts = []
            power_value = None
            
            for particle_name in bin_data['particles']:
                if particle_name not in particles_data or particle_name not in particle_E0:
                    continue
                
                particle = particles_data[particle_name]
                
                # 获取820nm的功率值
                if power_value is None:
                    for result in bin_data.get('results_820', {}).get(particle_name, []):
                        if result.get('power_index') == power_index:
                            power_value = result.get('power')
                            break
                
                # 获取820nm峰位
                peak_wl_820 = None
                if ('pl_820' in particle and particle['pl_820'] is not None and
                    'pl_820_wavelengths' in particle and
                    power_index < len(particle['pl_820'])):
                    
                    spectrum_820 = particle['pl_820'][power_index]
                    wavelengths_820 = particle['pl_820_wavelengths']
                    
                    if apply_noise_reduction:
                        spectrum_820 = reduceNoise(spectrum_820, factor=10, cutoff=500)
                    
                    peak_wl_820, _ = find_peak_position(wavelengths_820, spectrum_820, peak_range)
                
                # 计算相对于E₀的能量偏移
                if peak_wl_820 is not None:
                    energy_820 = wavelength_to_eV(peak_wl_820)
                    E0 = particle_E0[particle_name]
                    delta_E = energy_820 - E0  # eV
                    energy_shifts.append(delta_E)
            
            # 如果有数据，添加到结果
            if energy_shifts and power_value is not None:
                power_values_sequence.append(power_value)
                mean_shifts_sequence.append(np.mean(energy_shifts) * 1000)  # 转换为meV
                sem_shifts_sequence.append(np.std(energy_shifts) * 1000 / np.sqrt(len(energy_shifts)))  # SEM in meV
                all_shift_data_sequence.append({
                    'power': power_value,
                    'shifts': [s * 1000 for s in energy_shifts],  # 转换为meV
                    'n': len(energy_shifts)
                })
        
        # 存储bin数据
        if power_values_sequence:
            # 计算平均E₀用于显示
            mean_E0 = np.mean(list(particle_E0.values()))
            mean_E0_wavelength = eV_to_wavelength(mean_E0)
            
            # 获取方向信息
            directions, markers = get_power_direction_info(power_values_sequence, power_indices_820)
            
            bin_power_shift_data[bin_label] = {
                'center': bin_center,
                'power_values_sequence': power_values_sequence,  # 按测量顺序
                'mean_shifts_sequence': mean_shifts_sequence,  # 按测量顺序
                'sem_shifts_sequence': sem_shifts_sequence,  # 按测量顺序
                'all_data_sequence': all_shift_data_sequence,  # 按测量顺序
                'directions': directions,
                'markers': markers,
                'E0_eV': mean_E0,
                'E0_nm': mean_E0_wavelength,
                'E0_power': max_532_power
            }
    
    if not bin_power_shift_data:
        print("没有找到有效的数据进行分析")
        return
    
    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 为不同的bin使用不同的基础颜色
    base_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(bin_power_shift_data)))
    
    # 图1：能量偏移 vs 820nm功率（保持测量顺序连接）
    for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                 key=lambda x: x[1]['center'])):
        # 按测量顺序绘制
        powers = data['power_values_sequence']
        shifts = data['mean_shifts_sequence']
        errors = data['sem_shifts_sequence']
        
        # 绘制连线（按测量顺序）
        ax1.plot(powers, shifts, 
                color=base_colors[i], linewidth=2.5, alpha=0.6, zorder=1)
        
        # 绘制数据点和误差棒
        for j, (power, shift, err, direction) in enumerate(
            zip(powers, shifts, errors, data['directions'])):
            
            # 根据方向选择标记样式和颜色
            if direction == 'up':
                marker_style = '^'  # 上三角
                marker_size = 10
                edge_width = 1.5
            elif direction == 'down':
                marker_style = 'v'  # 下三角
                marker_size = 10
                edge_width = 1.5
            elif direction == 'start':
                marker_style = 's'  # 正方形
                marker_size = 11
                edge_width = 2
            else:
                marker_style = 'o'  # 圆形
                marker_size = 9
                edge_width = 1
            
            ax1.errorbar(power, shift, yerr=err,
                        marker=marker_style, markersize=marker_size, capsize=5,
                        color=base_colors[i], markeredgecolor='black',
                        markeredgewidth=edge_width, linewidth=2, zorder=2)
        
        # 添加图例
        ax1.plot([], [], 'o-', color=base_colors[i], linewidth=2.5,
                label=f"{bin_label}nm bin")
    
    ax1.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax1.set_ylabel('Energy Shift ΔE (meV)\n(relative to $E_0$ peak from 532nm max power)', fontsize=16)
    ax1.set_title('PL Energy Shift vs 820nm Power with Loopback', fontsize=18)
    #ax1.grid(False, alpha=0.3)
    
    # 主图例
    ax1.legend(loc='best', fontsize=12)
    
    # 添加方向标记说明（作为文本框）
    #textstr = 'Markers:\n▲ Power up\n▼ Power down\n■ Start point\n● No change'
    #props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    #ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=10,
    #        verticalalignment='top', bbox=props)
    
    # 图2：散点图显示所有数据点
    for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                 key=lambda x: x[1]['center'])):
        # 收集所有数据点
        all_powers = []
        all_shifts = []
        
        for point_data in data['all_data_sequence']:
            power = point_data['power']
            shifts = point_data['shifts']
            all_powers.extend([power] * len(shifts))
            all_shifts.extend(shifts)
        
        # 添加水平抖动避免重叠
        jitter = np.random.normal(0, 0.02 * np.mean(all_powers), len(all_powers))
        
        # 绘制散点
        ax2.scatter(np.array(all_powers) + jitter, all_shifts,
                   color=base_colors[i], alpha=0.4, s=40, 
                   label=f"{bin_label}nm bin (n={len(all_shifts)})")
        
        # 叠加平均值线（不连接，只显示点）
        unique_powers = sorted(list(set(data['power_values_sequence'])))
        mean_shifts_by_power = []
        for power in unique_powers:
            shifts_at_power = []
            for j, p in enumerate(data['power_values_sequence']):
                if p == power:
                    shifts_at_power.extend(data['all_data_sequence'][j]['shifts'])
            if shifts_at_power:
                mean_shifts_by_power.append(np.mean(shifts_at_power))
        
        # 绘制平均值点
        ax2.scatter(unique_powers, mean_shifts_by_power,
                   color=base_colors[i], s=100, marker='D', 
                   edgecolor='black', linewidth=1.5, zorder=3)
    
    ax2.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax2.set_ylabel('Energy Shift ΔE (meV)', fontsize=16)
    ax2.set_title('All Individual Measurements', fontsize=18)
    #ax2.grid(False, alpha=0.3)
    ax2.legend(loc='best', fontsize=12)
    
    # 添加说明文本
    #textstr2 = '◆ Mean values\n○ Individual particles'
    #props2 = dict(boxstyle='round', facecolor='lightblue', alpha=0.5)
    #ax2.text(0.02, 0.98, textstr2, transform=ax2.transAxes, fontsize=10,
    #        verticalalignment='top', bbox=props2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息
    print("\n能量偏移统计信息 (相对于532nm最高功率的E₀):")
    print("=" * 100)
    
    for bin_label, data in sorted(bin_power_shift_data.items(), 
                                  key=lambda x: x[1]['center']):
        print(f"\nBin {bin_label}nm (center: {data['center']:.1f}nm)")
        print(f"E₀ = {data['E0_eV']:.4f} eV ({data['E0_nm']:.1f} nm) @ 532nm {data['E0_power']:.1f} µW")
        print(f"{'Seq':>4} | {'820nm Power (µW)':>16} | {'Direction':>10} | {'ΔE (meV)':>15} | {'N':>4}")
        print("-" * 65)
        
        for idx, (power, mean_shift, sem_shift, direction, marker) in enumerate(
            zip(data['power_values_sequence'], data['mean_shifts_sequence'], 
                data['sem_shifts_sequence'], data['directions'], data['markers'])):
            n = data['all_data_sequence'][idx]['n']
            print(f"{idx+1:>4} | {power:>16.1f} | {direction:>8} {marker} | "
                  f"{mean_shift:>8.2f} ± {sem_shift:>5.2f} | {n:>4}")
        
        # 计算整体趋势
        unique_powers = sorted(list(set(data['power_values_sequence'])))
        if len(unique_powers) > 2:
            # 使用唯一功率值计算相关性
            mean_shifts_by_power = []
            for power in unique_powers:
                shifts_at_power = []
                for j, p in enumerate(data['power_values_sequence']):
                    if p == power:
                        shifts_at_power.append(data['mean_shifts_sequence'][j])
                mean_shifts_by_power.append(np.mean(shifts_at_power))
            
            r, p = pearsonr(unique_powers, mean_shifts_by_power)
            print(f"\n功率-偏移相关性: r = {r:.3f}, p = {p:.3f}")
            
plot_energy_shift_vs_power_fixed_reference(particles_data, valid_bins, bin_indices=[0,4],
                                              apply_noise_reduction=True, peak_range=(590, 670),
                                              save_path=None)
'''

#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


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


def get_power_direction_info(power_values, power_indices):
    """
    分析功率序列的方向信息
    
    Parameters:
    -----------
    power_values : list
        功率值列表（按power_indices顺序）
    power_indices : list
        功率索引列表（保持测量顺序）
    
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


def plot_energy_shift_vs_power_fixed_reference(particles_data, bins_data, bin_indices=None,
                                              apply_noise_reduction=True, peak_range=(630, 670),
                                              save_path=None):
    """
    绘制不同bin的能量偏移（ΔE）随820nm功率的变化
    使用532nm最高功率的PL峰位作为固定参考E₀
    
    Parameters:
    -----------
    particles_data : dict
        粒子数据
    bins_data : dict
        bin数据
    bin_indices : list, optional
        要分析的bin索引列表，None表示分析所有bin
    apply_noise_reduction : bool
        是否应用噪声减少
    peak_range : tuple
        搜索峰值的波长范围
    save_path : str, optional
        保存图片的路径
    """
    # 设置绘图参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 14,
    })
    
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    # 选择要分析的bins
    if bin_indices is None:
        selected_bins = sorted_bins
    else:
        selected_bins = []
        for idx in bin_indices:
            if 0 <= idx < len(sorted_bins):
                selected_bins.append(sorted_bins[idx])
            else:
                print(f"警告: bin索引 {idx} 超出范围")
    
    if not selected_bins:
        print("没有有效的bin可供分析")
        return
    
    # 存储每个bin的功率-能量偏移数据
    bin_power_shift_data = {}
    
    for bin_key, bin_data in selected_bins:
        bin_label = bin_key.split('_')[2]
        bin_center = bin_data['center']
        
        # 检查这个bin是否有532和820数据
        if ('results_532' not in bin_data or 'results_820' not in bin_data or
            'power_indices_532' not in bin_data or 'power_indices_820' not in bin_data):
            continue
        
        # 首先找到532nm的最高功率索引和对应的E₀
        max_532_power = -1
        max_532_power_index = None
        
        # 遍历所有532nm的功率索引找到最高功率
        for power_index in bin_data['power_indices_532']:
            for particle_name in bin_data['particles']:
                if particle_name in bin_data.get('results_532', {}):
                    for result in bin_data['results_532'][particle_name]:
                        if result.get('power_index') == power_index:
                            power = result.get('power', 0)
                            if power > max_532_power:
                                max_532_power = power
                                max_532_power_index = power_index
                            break
                    break
        
        if max_532_power_index is None:
            print(f"警告: 无法找到bin {bin_label} 的532nm最高功率")
            continue
        
        print(f"Bin {bin_label}: 使用532nm功率 {max_532_power:.1f} µW (索引 {max_532_power_index}) 作为参考")
        
        # 计算每个粒子的E₀（532nm最高功率下的峰位能量）
        particle_E0 = {}  # 存储每个粒子的参考能量
        
        for particle_name in bin_data['particles']:
            if particle_name not in particles_data:
                continue
            
            particle = particles_data[particle_name]
            
            # 获取532nm在最高功率下的峰位
            if ('pl_532' in particle and particle['pl_532'] is not None and
                'pl_532_wavelengths' in particle and
                max_532_power_index < len(particle['pl_532'])):
                
                spectrum_532 = particle['pl_532'][max_532_power_index]
                wavelengths_532 = particle['pl_532_wavelengths']
                
                if apply_noise_reduction:
                    spectrum_532 = reduceNoise(spectrum_532, factor=10, cutoff=500)
                
                peak_wl_532, _ = find_peak_position(wavelengths_532, spectrum_532, peak_range)
                
                if peak_wl_532 is not None:
                    particle_E0[particle_name] = wavelength_to_eV(peak_wl_532)
        
        if not particle_E0:
            print(f"警告: bin {bin_label} 没有有效的E₀参考")
            continue
        
        # 现在计算820nm在各个功率下相对于E₀的偏移
        # 保持原始测量顺序（包括loopback）
        power_indices_820 = bin_data['power_indices_820']  # 保持原始顺序
        
        power_values_sequence = []  # 按测量顺序的功率值
        mean_shifts_sequence = []  # 按测量顺序的平均偏移
        sem_shifts_sequence = []  # 按测量顺序的误差
        all_shift_data_sequence = []  # 按测量顺序的所有数据
        
        for power_index in power_indices_820:
            energy_shifts = []
            power_value = None
            
            for particle_name in bin_data['particles']:
                if particle_name not in particles_data or particle_name not in particle_E0:
                    continue
                
                particle = particles_data[particle_name]
                
                # 获取820nm的功率值
                if power_value is None:
                    for result in bin_data.get('results_820', {}).get(particle_name, []):
                        if result.get('power_index') == power_index:
                            power_value = result.get('power')
                            break
                
                # 获取820nm峰位
                peak_wl_820 = None
                if ('pl_820' in particle and particle['pl_820'] is not None and
                    'pl_820_wavelengths' in particle and
                    power_index < len(particle['pl_820'])):
                    
                    spectrum_820 = particle['pl_820'][power_index]
                    wavelengths_820 = particle['pl_820_wavelengths']
                    
                    if apply_noise_reduction:
                        spectrum_820 = reduceNoise(spectrum_820, factor=10, cutoff=500)
                    
                    peak_wl_820, _ = find_peak_position(wavelengths_820, spectrum_820, peak_range)
                
                # 计算相对于E₀的能量偏移
                if peak_wl_820 is not None:
                    energy_820 = wavelength_to_eV(peak_wl_820)
                    E0 = particle_E0[particle_name]
                    delta_E = energy_820 - E0  # eV
                    energy_shifts.append(delta_E)
            
            # 如果有数据，添加到结果
            if energy_shifts and power_value is not None:
                power_values_sequence.append(power_value)
                mean_shifts_sequence.append(np.mean(energy_shifts) * 1000)  # 转换为meV
                sem_shifts_sequence.append(np.std(energy_shifts) * 1000 / np.sqrt(len(energy_shifts)))  # SEM in meV
                all_shift_data_sequence.append({
                    'power': power_value,
                    'shifts': [s * 1000 for s in energy_shifts],  # 转换为meV
                    'n': len(energy_shifts)
                })
        
        # 存储bin数据
        if power_values_sequence:
            # 计算平均E₀用于显示
            mean_E0 = np.mean(list(particle_E0.values()))
            mean_E0_wavelength = eV_to_wavelength(mean_E0)
            
            # 获取方向信息
            directions, markers = get_power_direction_info(power_values_sequence, power_indices_820)
            
            bin_power_shift_data[bin_label] = {
                'center': bin_center,
                'power_values_sequence': power_values_sequence,  # 按测量顺序
                'mean_shifts_sequence': mean_shifts_sequence,  # 按测量顺序
                'sem_shifts_sequence': sem_shifts_sequence,  # 按测量顺序
                'all_data_sequence': all_shift_data_sequence,  # 按测量顺序
                'directions': directions,
                'markers': markers,
                'E0_eV': mean_E0,
                'E0_nm': mean_E0_wavelength,
                'E0_power': max_532_power
            }
    
    if not bin_power_shift_data:
        print("没有找到有效的数据进行分析")
        return
    
    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 为不同的bin使用不同的基础颜色
    base_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(bin_power_shift_data)))
    
    # 图1：能量偏移 vs 820nm功率（只显示点，不连线）
    for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                 key=lambda x: x[1]['center'])):
        # 按测量顺序绘制
        powers = data['power_values_sequence']
        shifts = data['mean_shifts_sequence']
        errors = data['sem_shifts_sequence']
        
        # 移除连线，只绘制数据点和误差棒
        # ax1.plot(powers, shifts, 
        #         color=base_colors[i], linewidth=2.5, alpha=0.6, zorder=1)
        
        # 绘制数据点和误差棒
        for j, (power, shift, err, direction) in enumerate(
            zip(powers, shifts, errors, data['directions'])):
            
            # 根据方向选择标记样式和颜色
            if direction == 'up':
                marker_style = '^'  # 上三角
                marker_size = 10
                edge_width = 1.5
            elif direction == 'down':
                marker_style = 'v'  # 下三角
                marker_size = 10
                edge_width = 1.5
            elif direction == 'start':
                marker_style = 's'  # 正方形
                marker_size = 11
                edge_width = 2
            else:
                marker_style = 'o'  # 圆形
                marker_size = 9
                edge_width = 1
            
            ax1.errorbar(power, shift, yerr=err,
                        marker=marker_style, markersize=marker_size, capsize=5,
                        color=base_colors[i], markeredgecolor='black',
                        markeredgewidth=edge_width, linewidth=2, zorder=2,
                        linestyle='none')  # 添加linestyle='none'确保没有连线
        
        # 添加图例（改为只显示点，不显示线）
        ax1.plot([], [], 'o', color=base_colors[i], markersize=8,
                label=f"{bin_label}nm bin")
    
    ax1.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax1.set_ylabel('Energy Shift ΔE (meV)\n(relative to $E_0$ peak from 532nm max power)', fontsize=16)
    ax1.set_title('PL Energy Shift vs 820nm Power with Loopback', fontsize=18)
    #ax1.grid(False, alpha=0.3)
    
    # 主图例
    ax1.legend(loc='best', fontsize=12)
    
    # 添加方向标记说明（作为文本框）
    #textstr = 'Markers:\n▲ Power up\n▼ Power down\n■ Start point\n● No change'
    #props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    #ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=10,
    #        verticalalignment='top', bbox=props)
    
    # 图2：散点图显示所有数据点
    for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                 key=lambda x: x[1]['center'])):
        # 收集所有数据点
        all_powers = []
        all_shifts = []
        
        for point_data in data['all_data_sequence']:
            power = point_data['power']
            shifts = point_data['shifts']
            all_powers.extend([power] * len(shifts))
            all_shifts.extend(shifts)
        
        # 添加水平抖动避免重叠
        jitter = np.random.normal(0, 0.02 * np.mean(all_powers), len(all_powers))
        
        # 绘制散点
        ax2.scatter(np.array(all_powers) + jitter, all_shifts,
                   color=base_colors[i], alpha=0.4, s=40, 
                   label=f"{bin_label}nm bin (n={len(all_shifts)})")
        
        # 叠加平均值线（不连接，只显示点）
        unique_powers = sorted(list(set(data['power_values_sequence'])))
        mean_shifts_by_power = []
        for power in unique_powers:
            shifts_at_power = []
            for j, p in enumerate(data['power_values_sequence']):
                if p == power:
                    shifts_at_power.extend(data['all_data_sequence'][j]['shifts'])
            if shifts_at_power:
                mean_shifts_by_power.append(np.mean(shifts_at_power))
        
        # 绘制平均值点
        ax2.scatter(unique_powers, mean_shifts_by_power,
                   color=base_colors[i], s=100, marker='D', 
                   edgecolor='black', linewidth=1.5, zorder=3)
    
    ax2.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax2.set_ylabel('Energy Shift ΔE (meV)', fontsize=16)
    ax2.set_title('All Individual Measurements', fontsize=18)
    #ax2.grid(False, alpha=0.3)
    ax2.legend(loc='best', fontsize=12)
    
    # 添加说明文本
    #textstr2 = '◆ Mean values\n○ Individual particles'
    #props2 = dict(boxstyle='round', facecolor='lightblue', alpha=0.5)
    #ax2.text(0.02, 0.98, textstr2, transform=ax2.transAxes, fontsize=10,
    #        verticalalignment='top', bbox=props2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息
    print("\n能量偏移统计信息 (相对于532nm最高功率的E₀):")
    print("=" * 100)
    
    for bin_label, data in sorted(bin_power_shift_data.items(), 
                                  key=lambda x: x[1]['center']):
        print(f"\nBin {bin_label}nm (center: {data['center']:.1f}nm)")
        print(f"E₀ = {data['E0_eV']:.4f} eV ({data['E0_nm']:.1f} nm) @ 532nm {data['E0_power']:.1f} µW")
        print(f"{'Seq':>4} | {'820nm Power (µW)':>16} | {'Direction':>10} | {'ΔE (meV)':>15} | {'N':>4}")
        print("-" * 65)
        
        for idx, (power, mean_shift, sem_shift, direction, marker) in enumerate(
            zip(data['power_values_sequence'], data['mean_shifts_sequence'], 
                data['sem_shifts_sequence'], data['directions'], data['markers'])):
            n = data['all_data_sequence'][idx]['n']
            print(f"{idx+1:>4} | {power:>16.1f} | {direction:>8} {marker} | "
                  f"{mean_shift:>8.2f} ± {sem_shift:>5.2f} | {n:>4}")
        
        # 计算整体趋势
        unique_powers = sorted(list(set(data['power_values_sequence'])))
        if len(unique_powers) > 2:
            # 使用唯一功率值计算相关性
            mean_shifts_by_power = []
            for power in unique_powers:
                shifts_at_power = []
                for j, p in enumerate(data['power_values_sequence']):
                    if p == power:
                        shifts_at_power.append(data['mean_shifts_sequence'][j])
                mean_shifts_by_power.append(np.mean(shifts_at_power))
            
            r, p = pearsonr(unique_powers, mean_shifts_by_power)
            print(f"\n功率-偏移相关性: r = {r:.3f}, p = {p:.3f}")


def plot_energy_shift_vs_power_self_reference(particles_data, bins_data, bin_indices=None,
                                             apply_noise_reduction=True, peak_range=(630, 670),
                                             save_path=None):
    """
    绘制不同bin的能量偏移（ΔE）随820nm功率的变化
    使用每个bin在820nm激发下的第一个测量点作为参考E₀
    
    Parameters:
    -----------
    particles_data : dict
        粒子数据
    bins_data : dict
        bin数据
    bin_indices : list, optional
        要分析的bin索引列表，None表示分析所有bin
    apply_noise_reduction : bool
        是否应用噪声减少
    peak_range : tuple
        搜索峰值的波长范围
    save_path : str, optional
        保存图片的路径
    """
    # 设置绘图参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 14,
    })
    
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    # 选择要分析的bins
    if bin_indices is None:
        selected_bins = sorted_bins
    else:
        selected_bins = []
        for idx in bin_indices:
            if 0 <= idx < len(sorted_bins):
                selected_bins.append(sorted_bins[idx])
            else:
                print(f"警告: bin索引 {idx} 超出范围")
    
    if not selected_bins:
        print("没有有效的bin可供分析")
        return
    
    # 存储每个bin的功率-能量偏移数据
    bin_power_shift_data = {}
    
    for bin_key, bin_data in selected_bins:
        bin_label = bin_key.split('_')[2]
        bin_center = bin_data['center']
        
        # 检查这个bin是否有820数据
        if ('results_820' not in bin_data or 'power_indices_820' not in bin_data):
            continue
        
        # 获取820nm的第一个功率索引
        power_indices_820 = bin_data['power_indices_820']
        if not power_indices_820:
            continue
        
        first_power_index = power_indices_820[0]
        
        print(f"Bin {bin_label}: 使用820nm第一个测量点 (索引 {first_power_index}) 作为参考")
        
        # 计算每个粒子的E₀（820nm第一个测量点的峰位能量）
        particle_E0 = {}  # 存储每个粒子的参考能量
        first_power_value = None
        
        for particle_name in bin_data['particles']:
            if particle_name not in particles_data:
                continue
            
            particle = particles_data[particle_name]
            
            # 获取第一个测量点的功率值
            if first_power_value is None:
                for result in bin_data.get('results_820', {}).get(particle_name, []):
                    if result.get('power_index') == first_power_index:
                        first_power_value = result.get('power')
                        break
            
            # 获取820nm在第一个测量点的峰位
            if ('pl_820' in particle and particle['pl_820'] is not None and
                'pl_820_wavelengths' in particle and
                first_power_index < len(particle['pl_820'])):
                
                spectrum_820 = particle['pl_820'][first_power_index]
                wavelengths_820 = particle['pl_820_wavelengths']
                
                if apply_noise_reduction:
                    spectrum_820 = reduceNoise(spectrum_820, factor=10, cutoff=500)
                
                peak_wl_820, _ = find_peak_position(wavelengths_820, spectrum_820, peak_range)
                
                if peak_wl_820 is not None:
                    particle_E0[particle_name] = wavelength_to_eV(peak_wl_820)
        
        if not particle_E0:
            print(f"警告: bin {bin_label} 没有有效的E₀参考")
            continue
        
        # 现在计算820nm在各个功率下相对于自身第一个点的偏移
        power_values_sequence = []
        mean_shifts_sequence = []
        sem_shifts_sequence = []
        all_shift_data_sequence = []
        
        for power_index in power_indices_820:
            energy_shifts = []
            power_value = None
            
            for particle_name in bin_data['particles']:
                if particle_name not in particles_data or particle_name not in particle_E0:
                    continue
                
                particle = particles_data[particle_name]
                
                # 获取820nm的功率值
                if power_value is None:
                    for result in bin_data.get('results_820', {}).get(particle_name, []):
                        if result.get('power_index') == power_index:
                            power_value = result.get('power')
                            break
                
                # 获取820nm峰位
                peak_wl_820 = None
                if ('pl_820' in particle and particle['pl_820'] is not None and
                    'pl_820_wavelengths' in particle and
                    power_index < len(particle['pl_820'])):
                    
                    spectrum_820 = particle['pl_820'][power_index]
                    wavelengths_820 = particle['pl_820_wavelengths']
                    
                    if apply_noise_reduction:
                        spectrum_820 = reduceNoise(spectrum_820, factor=10, cutoff=500)
                    
                    peak_wl_820, _ = find_peak_position(wavelengths_820, spectrum_820, peak_range)
                
                # 计算相对于第一个点的能量偏移
                if peak_wl_820 is not None:
                    energy_820 = wavelength_to_eV(peak_wl_820)
                    E0 = particle_E0[particle_name]
                    delta_E = energy_820 - E0  # eV
                    energy_shifts.append(delta_E)
            
            # 如果有数据，添加到结果
            if energy_shifts and power_value is not None:
                power_values_sequence.append(power_value)
                mean_shifts_sequence.append(np.mean(energy_shifts) * 1000)  # 转换为meV
                sem_shifts_sequence.append(np.std(energy_shifts) * 1000 / np.sqrt(len(energy_shifts)))
                all_shift_data_sequence.append({
                    'power': power_value,
                    'shifts': [s * 1000 for s in energy_shifts],  # 转换为meV
                    'n': len(energy_shifts)
                })
        
        # 存储bin数据
        if power_values_sequence:
            # 计算平均E₀用于显示
            mean_E0 = np.mean(list(particle_E0.values()))
            mean_E0_wavelength = eV_to_wavelength(mean_E0)
            
            # 获取方向信息
            directions, markers = get_power_direction_info(power_values_sequence, power_indices_820)
            
            bin_power_shift_data[bin_label] = {
                'center': bin_center,
                'power_values_sequence': power_values_sequence,
                'mean_shifts_sequence': mean_shifts_sequence,
                'sem_shifts_sequence': sem_shifts_sequence,
                'all_data_sequence': all_shift_data_sequence,
                'directions': directions,
                'markers': markers,
                'E0_eV': mean_E0,
                'E0_nm': mean_E0_wavelength,
                'E0_power': first_power_value
            }
    
    if not bin_power_shift_data:
        print("没有找到有效的数据进行分析")
        return
    
    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 为不同的bin使用不同的基础颜色
    base_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(bin_power_shift_data)))
    
    # 图1：能量偏移 vs 820nm功率（只显示点，不连线）
    for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                 key=lambda x: x[1]['center'])):
        powers = data['power_values_sequence']
        shifts = data['mean_shifts_sequence']
        errors = data['sem_shifts_sequence']
        
        # 绘制数据点和误差棒
        for j, (power, shift, err, direction) in enumerate(
            zip(powers, shifts, errors, data['directions'])):
            
            # 根据方向选择标记样式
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
        
        # 添加图例
        ax1.plot([], [], 'o', color=base_colors[i], markersize=8,
                label=f"{bin_label}nm bin")
    
    ax1.set_xlabel('820nm Laser Power (µW)', fontsize=16)
    ax1.set_ylabel('Energy Shift ΔE (meV)\n(relative to first 820nm measurement)', fontsize=16)
    ax1.set_title('PL Energy Shift vs 820nm Power (Self-Referenced)', fontsize=18)
    ax1.legend(loc='best', fontsize=12)
    
    # 图2：散点图显示所有数据点
    for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                 key=lambda x: x[1]['center'])):
        # 收集所有数据点
        all_powers = []
        all_shifts = []
        
        for point_data in data['all_data_sequence']:
            power = point_data['power']
            shifts = point_data['shifts']
            all_powers.extend([power] * len(shifts))
            all_shifts.extend(shifts)
        
        # 添加水平抖动
        jitter = np.random.normal(0, 0.02 * np.mean(all_powers), len(all_powers))
        
        # 绘制散点
        ax2.scatter(np.array(all_powers) + jitter, all_shifts,
                   color=base_colors[i], alpha=0.4, s=40, 
                   label=f"{bin_label}nm bin (n={len(all_shifts)})")
        
        # 绘制平均值点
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
    ax2.set_title('All Individual Measurements (Self-Referenced)', fontsize=18)
    ax2.legend(loc='best', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息
    print("\n能量偏移统计信息 (相对于820nm第一个测量点):")
    print("=" * 120)
    
    for bin_label, data in sorted(bin_power_shift_data.items(), 
                                  key=lambda x: x[1]['center']):
        print(f"\nBin {bin_label}nm (center: {data['center']:.1f}nm)")
        print(f"E₀ = {data['E0_eV']:.4f} eV ({data['E0_nm']:.1f} nm) @ 820nm {data['E0_power']:.1f} µW (first point)")
        print(f"{'Seq':>4} | {'820nm Power (µW)':>16} | {'Direction':>10} | {'ΔE (meV)':>15} | {'N':>4}")
        print("-" * 65)
        
        for idx, (power, mean_shift, sem_shift, direction, marker) in enumerate(
            zip(data['power_values_sequence'], data['mean_shifts_sequence'], 
                data['sem_shifts_sequence'], data['directions'], data['markers'])):
            n = data['all_data_sequence'][idx]['n']
            print(f"{idx+1:>4} | {power:>16.1f} | {direction:>8} {marker} | "
                  f"{mean_shift:>8.2f} ± {sem_shift:>5.2f} | {n:>4}")



plot_energy_shift_vs_power_fixed_reference(particles_data, valid_bins, bin_indices=None,
                                              apply_noise_reduction=True, peak_range=(590, 670),
                                              save_path=None)

plot_energy_shift_vs_power_self_reference(particles_data, valid_bins, bin_indices=[0,4],
                                            apply_noise_reduction=True, peak_range=(590, 670),
                                            save_path=None)


#%%

def plot_energy_shift_vs_power_enhanced(particles_data, bins_data, bin_indices=None,
                                       apply_noise_reduction=True, peak_range=(630, 670),
                                       plot_type='offset', y_range=None, save_path=None):
    """
    增强版的能量偏移图，提供多种可视化选项
    
    Parameters:
    -----------
    plot_type : str
        'offset': 为每个bin添加x轴偏移
        'normalized': 归一化每个bin的数据
        'subplot': 每个bin一个子图
        'slope': 显示功率依赖性斜率
    y_range : tuple, optional
        Y轴范围，例如 (-10, 10)
    """
    # 设置绘图参数
    plt.rcParams.update({
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.size': 6,
        'ytick.major.size': 6,
        'font.family': 'Arial',
        'font.size': 14,
    })
    
    # 首先获取数据（使用self_reference的逻辑）
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    
    if bin_indices is None:
        selected_bins = sorted_bins
    else:
        selected_bins = []
        for idx in bin_indices:
            if 0 <= idx < len(sorted_bins):
                selected_bins.append(sorted_bins[idx])
    
    if not selected_bins:
        print("没有有效的bin可供分析")
        return
    
    # 收集数据
    bin_power_shift_data = {}
    
    for bin_key, bin_data in selected_bins:
        bin_label = bin_key.split('_')[2]
        bin_center = bin_data['center']
        
        if ('results_820' not in bin_data or 'power_indices_820' not in bin_data):
            continue
        
        power_indices_820 = bin_data['power_indices_820']
        if not power_indices_820:
            continue
        
        first_power_index = power_indices_820[0]
        
        # 计算E0和能量偏移（与self_reference相同的逻辑）
        particle_E0 = {}
        first_power_value = None
        
        for particle_name in bin_data['particles']:
            if particle_name not in particles_data:
                continue
            
            particle = particles_data[particle_name]
            
            if first_power_value is None:
                for result in bin_data.get('results_820', {}).get(particle_name, []):
                    if result.get('power_index') == first_power_index:
                        first_power_value = result.get('power')
                        break
            
            if ('pl_820' in particle and particle['pl_820'] is not None and
                'pl_820_wavelengths' in particle and
                first_power_index < len(particle['pl_820'])):
                
                spectrum_820 = particle['pl_820'][first_power_index]
                wavelengths_820 = particle['pl_820_wavelengths']
                
                if apply_noise_reduction:
                    spectrum_820 = reduceNoise(spectrum_820, factor=10, cutoff=500)
                
                peak_wl_820, _ = find_peak_position(wavelengths_820, spectrum_820, peak_range)
                
                if peak_wl_820 is not None:
                    particle_E0[particle_name] = wavelength_to_eV(peak_wl_820)
        
        if not particle_E0:
            continue
        
        power_values_sequence = []
        mean_shifts_sequence = []
        sem_shifts_sequence = []
        all_shift_data_sequence = []
        
        for power_index in power_indices_820:
            energy_shifts = []
            power_value = None
            
            for particle_name in bin_data['particles']:
                if particle_name not in particles_data or particle_name not in particle_E0:
                    continue
                
                particle = particles_data[particle_name]
                
                if power_value is None:
                    for result in bin_data.get('results_820', {}).get(particle_name, []):
                        if result.get('power_index') == power_index:
                            power_value = result.get('power')
                            break
                
                peak_wl_820 = None
                if ('pl_820' in particle and particle['pl_820'] is not None and
                    'pl_820_wavelengths' in particle and
                    power_index < len(particle['pl_820'])):
                    
                    spectrum_820 = particle['pl_820'][power_index]
                    wavelengths_820 = particle['pl_820_wavelengths']
                    
                    if apply_noise_reduction:
                        spectrum_820 = reduceNoise(spectrum_820, factor=10, cutoff=500)
                    
                    peak_wl_820, _ = find_peak_position(wavelengths_820, spectrum_820, peak_range)
                
                if peak_wl_820 is not None:
                    energy_820 = wavelength_to_eV(peak_wl_820)
                    E0 = particle_E0[particle_name]
                    delta_E = energy_820 - E0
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
            directions, markers = get_power_direction_info(power_values_sequence, power_indices_820)
            
            bin_power_shift_data[bin_label] = {
                'center': bin_center,
                'power_values_sequence': power_values_sequence,
                'mean_shifts_sequence': mean_shifts_sequence,
                'sem_shifts_sequence': sem_shifts_sequence,
                'all_data_sequence': all_shift_data_sequence,
                'directions': directions,
                'markers': markers
            }
    
    if not bin_power_shift_data:
        print("没有找到有效的数据进行分析")
        return
    
    # 根据plot_type选择不同的绘图方式
    base_colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(bin_power_shift_data)))
    
    if plot_type == 'offset':
        # 方法1：为每个bin添加x轴偏移
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        n_bins = len(bin_power_shift_data)
        offset_range = 0.1  # 偏移范围（相对于平均功率间隔）
        
        # 计算平均功率间隔
        all_powers = []
        for data in bin_power_shift_data.values():
            all_powers.extend(data['power_values_sequence'])
        if len(set(all_powers)) > 1:
            avg_power_diff = np.mean(np.diff(sorted(list(set(all_powers)))))
            offset_step = offset_range * avg_power_diff / (n_bins - 1) if n_bins > 1 else 0
        else:
            offset_step = 0
        
        for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                     key=lambda x: x[1]['center'])):
            # 计算x偏移
            x_offset = (i - n_bins/2 + 0.5) * offset_step
            
            powers = np.array(data['power_values_sequence']) + x_offset
            shifts = data['mean_shifts_sequence']
            errors = data['sem_shifts_sequence']
            
            # 绘制连线
            ax.plot(powers, shifts, color=base_colors[i], linewidth=2, alpha=0.6)
            
            # 绘制数据点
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
                   label=f"{bin_label}nm bin")
        
        ax.set_xlabel('820nm Laser Power (µW)', fontsize=16)
        ax.set_ylabel('Energy Shift ΔE (meV)', fontsize=16)
        ax.set_title('Energy Shift with X-axis Offset for Clarity', fontsize=18)
        ax.legend(loc='best')
        if y_range:
            ax.set_ylim(y_range)
        ax.grid(True, alpha=0.3)
    
    elif plot_type == 'normalized':
        # 方法2：归一化每个bin的数据
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                     key=lambda x: x[1]['center'])):
            powers = data['power_values_sequence']
            shifts = np.array(data['mean_shifts_sequence'])
            errors = np.array(data['sem_shifts_sequence'])
            
            # 计算归一化因子（使用范围或标准差）
            shift_range = np.ptp(shifts) if np.ptp(shifts) > 0 else 1
            normalized_shifts = (shifts - np.mean(shifts)) / shift_range
            normalized_errors = errors / shift_range
            
            # 原始数据
            ax1.errorbar(powers, shifts, yerr=errors,
                        marker='o', markersize=8, capsize=5,
                        color=base_colors[i], linewidth=2,
                        label=f"{bin_label}nm")
            
            # 归一化数据
            ax2.errorbar(powers, normalized_shifts, yerr=normalized_errors,
                        marker='o', markersize=8, capsize=5,
                        color=base_colors[i], linewidth=2,
                        label=f"{bin_label}nm")
        
        ax1.set_xlabel('820nm Power (µW)')
        ax1.set_ylabel('Energy Shift ΔE (meV)')
        ax1.set_title('Original Data')
        ax1.legend()
        if y_range:
            ax1.set_ylim(y_range)
        
        ax2.set_xlabel('820nm Power (µW)')
        ax2.set_ylabel('Normalized Energy Shift')
        ax2.set_title('Normalized Data (by range)')
        ax2.legend()
        ax2.set_ylim(-1.5, 1.5)
    
    elif plot_type == 'subplot':
        # 方法3：每个bin一个子图
        n_bins = len(bin_power_shift_data)
        n_cols = min(3, n_bins)
        n_rows = (n_bins + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_bins == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if n_rows > 1 else axes
        
        for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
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
            ax.set_title(f'{bin_label}nm bin')
            ax.grid(True, alpha=0.3)
            if y_range:
                ax.set_ylim(y_range)
        
        # 隐藏多余的子图
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
    
    elif plot_type == 'slope':
        # 方法4：显示功率依赖性斜率
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        slopes = []
        bin_labels = []
        
        for i, (bin_label, data) in enumerate(sorted(bin_power_shift_data.items(), 
                                                     key=lambda x: x[1]['center'])):
            powers = np.array(data['power_values_sequence'])
            shifts = np.array(data['mean_shifts_sequence'])
            errors = data['sem_shifts_sequence']
            
            # 原始数据
            ax1.errorbar(powers, shifts, yerr=errors,
                        marker='o', markersize=8, capsize=5,
                        color=base_colors[i], linewidth=2,
                        label=f"{bin_label}nm")
            
            # 计算线性拟合
            if len(powers) > 1:
                from scipy import stats
                slope, intercept, r_value, p_value, std_err = stats.linregress(powers, shifts)
                slopes.append(slope)
                bin_labels.append(bin_label)
                
                # 绘制拟合线
                fit_powers = np.linspace(min(powers), max(powers), 100)
                fit_shifts = slope * fit_powers + intercept
                ax1.plot(fit_powers, fit_shifts, '--', color=base_colors[i], alpha=0.7)
        
        ax1.set_xlabel('820nm Power (µW)')
        ax1.set_ylabel('Energy Shift ΔE (meV)')
        ax1.set_title('Energy Shift with Linear Fits')
        ax1.legend()
        if y_range:
            ax1.set_ylim(y_range)
        
        # 斜率比较
        if slopes:
            ax2.bar(range(len(slopes)), slopes, color=base_colors[:len(slopes)])
            ax2.set_xticks(range(len(slopes)))
            ax2.set_xticklabels([f'{label}nm' for label in bin_labels])
            ax2.set_ylabel('Slope (meV/µW)')
            ax2.set_title('Power Dependence Comparison')
            ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


plot_energy_shift_vs_power_enhanced(particles_data, valid_bins, bin_indices=None,
                                       apply_noise_reduction=True, peak_range=(590, 670),
                                       plot_type='subplot', y_range=None, save_path=None)




# -*- coding: utf-8 -*-
"""
Created on Tue Apr  8 03:51:40 2025

@author: cj
"""
#%%

import numpy as np
import matplotlib.pyplot as plt
import h5py
from scipy.signal import butter, filtfilt
from collections import defaultdict

# 常量定义
POWER_CORRECTION_532 = 0.035381750465549346
POWER_CORRECTION_820 = 0.097
LOW_LIM_DF = 490
HIGH_LIM_DF = 900

def butterLowpassFiltFilt(data, cutoff=1500, fs=60000, order=1):
    '''应用巴特沃斯低通滤波器'''
    nyq = 0.5 * fs
    normalCutoff = cutoff / nyq
    b, a = butter(order, normalCutoff, btype='low', analog=False)
    yFiltered = filtfilt(b, a, data)
    return yFiltered

def reduceNoise(y, factor=10, cutoff=1500, fs=60000):
    '''降噪处理'''
    ySmooth = butterLowpassFiltFilt(y, cutoff=cutoff, fs=fs)
    yNoise = y - ySmooth
    yNoise /= factor
    y = ySmooth + yNoise
    return y

def wl_mask_splitting(wl, data, low_lim, high_lim):
    '''波长范围筛选'''
    wl_mask = (wl >= low_lim) & (wl <= high_lim)
    filtered_wl = wl[wl_mask]
    filtered_data = data[wl_mask]
    return filtered_wl, filtered_data

def integrate_spectrum(spectrum, wavelengths, wl_min=600, wl_max=675):
    '''在指定波长范围内积分光谱'''
    mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
    return np.abs(np.trapz(spectrum[mask], wavelengths[mask]))


def load_and_process_data(file_path, bg_file_path, particle_range=(0, 500)):
    '''加载和处理数据的主函数'''
    # 设置波长范围
    PL_WL_RANGE_820 = (600, 675)  # 820nm数据的波长范围
    PL_WL_RANGE_532 = (500, 750)  # 532nm数据的波长范围
    DF_WL_RANGE = (500, 950)  # 暗场数据的波长范围
    
    # 首先加载背景数据
    try:
        with h5py.File(bg_file_path, 'r') as f_bg:
            # 读取7帧背景数据
            background_frames = f_bg['ParticleScannerScan_0']['bg7s'][()]
            bg_wavelengths = f_bg['ParticleScannerScan_0']['bg7s'].attrs['wavelengths']
            
            # 计算7帧的平均值
            background_avg = np.mean(background_frames, axis=0)
            
            print("Successfully loaded background data from separate file")
            print(f"Background original shape: {background_frames.shape}")
            print(f"Background averaged shape: {background_avg.shape}")
            
            # 应用波长范围筛选
            background_full = wl_mask_splitting(bg_wavelengths, background_avg, PL_WL_RANGE_820(0), PL_WL_RANGE_820(1))[1]
            print(f"Background range after wavelength filtering: {np.min(background_full)} to {np.max(background_full)}")
                
    except Exception as e:
        print(f"Warning: Could not load background data: {e}")
        background_full = None
        bg_wavelengths = None

    with h5py.File(file_path, 'r') as f:
        particles = {}
        
        for i in range(particle_range[0], particle_range[1] + 1):
            particle_name = f'NPoM_{i}'
            if particle_name not in f:
                print(f"{particle_name} not found in the file")
                continue
                
            print(f"\nProcessing {particle_name}")
            particle_data = f[particle_name]
            
            # 为每个粒子创建基本字典结构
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
            
            # 加载暗场数据
            try:
                # 加载before数据 (z_scan_0)
                df_before_data = particle_data['z_scan_0'][()]
                df_ref = particle_data['z_scan_0'].attrs['reference']
                df_bg = particle_data['z_scan_0'].attrs['background']
                df_wl = particle_data['z_scan_0'].attrs['wavelengths']
                
                # 加载after数据 (z_scan_1)
                df_after_data = particle_data['z_scan_1'][()]
                
                # 处理before数据
                df_before = np.max(df_before_data, axis=0)
                denominator = (df_ref - df_bg)
                denominator = np.where(denominator == 0, np.nan, denominator)
                df_before_spec = (df_before - df_bg) / denominator
                df_before_spec = np.nan_to_num(df_before_spec, nan=0.0)
                df_before_spec = df_before_spec * 100  # 转换为百分比
                df_before_spec = reduceNoise(df_before_spec)
                # 处理after数据
                df_after = np.max(df_after_data, axis=0)
                df_after_spec = (df_after - df_bg) / denominator
                df_after_spec = np.nan_to_num(df_after_spec, nan=0.0)
                df_after_spec = df_after_spec * 100  # 转换为百分比
                df_after_spec = reduceNoise(df_after_spec)
                
                # 筛选指定波长范围的暗场数据
                df_wl_mask = (df_wl >= DF_WL_RANGE[0]) & (df_wl <= DF_WL_RANGE[1])
                df_wl = df_wl[df_wl_mask]
                df_before_spec = df_before_spec[df_wl_mask]
                df_after_spec = df_after_spec[df_wl_mask]
                
                print("Successfully loaded dark field data")
                print(f"Dark field wavelength range: {df_wl[0]:.1f}-{df_wl[-1]:.1f} nm")
                
                # 更新暗场数据
                particles[particle_name].update({
                    'df_before_spec': df_before_spec,
                    'df_after_spec': df_after_spec,
                    'df_wl': df_wl,
                })
            except KeyError as e:
                print(f"Warning: Could not load dark field data: {e}")
            
            # 处理820nm动力学数据
            if 'Power_Series820' in particle_data:
                power_group = particle_data['Power_Series820']
                angle_name = 'angle_85.0'
                if angle_name in power_group:
                    # 获取原始数据
                    pl_series = power_group[angle_name][()]
                    power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_820
                    int_time = power_group[angle_name].attrs['integration_time']
                    wavelengths = power_group[angle_name].attrs['wavelengths']
                    
                    print(f"820nm PL data shape: {pl_series.shape}")
                    print(f"820nm wavelength range: {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm")
                    
                    # 波长范围筛选
                    wl_mask = (wavelengths >= PL_WL_RANGE_820[0]) & (wavelengths <= PL_WL_RANGE_820[1])
                    wavelengths = wavelengths[wl_mask]
                    pl_series = pl_series[:, wl_mask]
                    
                    # 处理数据
                    processed_data = pl_series.copy()
                    
                    # 背景处理 - 使用平均后的背景
                    if background_full is not None:
                        processed_data = processed_data - background_full
                    
                    # 每个光谱分别进行基线校正
                    for j in range(processed_data.shape[0]):
                        spectrum_min = np.min(processed_data[j])
                        processed_data[j] = processed_data[j] - spectrum_min
                    
                    # 功率和积分时间归一化
                    processed_data_not_power_norm = processed_data / (int_time)
                    processed_data = processed_data_not_power_norm / power
                    
                    # 对每个时间点进行降噪处理
                    processed_spectra = np.zeros_like(processed_data)
                    for j in range(processed_data.shape[0]):
                        processed_spectra[j] = reduceNoise(processed_data[j])
                    
                    # 更新820nm数据
                    particles[particle_name].update({
                        'kinetics_820': processed_spectra,
                        'kinetics_820_wavelengths': wavelengths,
                        'kinetics_820_power': power,
                        'kinetics_820_int_time': int_time,
                    })
            
            # 处理532nm动力学数据
            if 'Power_Series532' in particle_data:
                power_group = particle_data['Power_Series532']
                angle_name = 'angle_3.0'  # 使用相同的角度
                if angle_name in power_group:
                    # 获取原始数据
                    pl_series = power_group[angle_name][()]
                    power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_532
                    int_time = power_group[angle_name].attrs['integration_time']
                    wavelengths = power_group[angle_name].attrs['wavelengths']
                    
                    print(f"532nm PL data shape: {pl_series.shape}")
                    print(f"532nm wavelength range: {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm")
                    
                    # 波长范围筛选
                    wl_mask = (wavelengths >= PL_WL_RANGE_532[0]) & (wavelengths <= PL_WL_RANGE_532[1])
                    wavelengths = wavelengths[wl_mask]
                    pl_series = pl_series[:, wl_mask]
                    
                    # 处理数据
                    processed_data = pl_series.copy()
                    
                    # 背景处理 - 使用平均后的背景
                    if background_full is not None:
                        processed_data = processed_data - background_full
                    
                    # 每个光谱分别进行基线校正
                    for j in range(processed_data.shape[0]):
                        spectrum_min = np.min(processed_data[j])
                        processed_data[j] = processed_data[j] - spectrum_min
                    
                    # 功率和积分时间归一化
                    processed_data_not_power_norm = processed_data / (int_time)
                    processed_data = processed_data_not_power_norm / power
                    
                    # 对每个时间点进行降噪处理
                    processed_spectra = np.zeros_like(processed_data)
                    for j in range(processed_data.shape[0]):
                        processed_spectra[j] = reduceNoise(processed_data[j])
                    
                    # 更新532nm数据
                    particles[particle_name].update({
                        'kinetics_532': processed_spectra,
                        'kinetics_532_wavelengths': wavelengths,
                        'kinetics_532_power': power,
                        'kinetics_532_int_time': int_time,
                    })
    
    return particles


def plot_kinetics_heatmap(particles, intensity_threshold=None, auto_threshold_percentile=50):
    '''绘制动力学数据的热图'''
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })
    
    # 设置积分范围
    INTEGRAL_RANGE = (600, 675)  # nm
    
    # 如果没有提供阈值，计算自动阈值
    if intensity_threshold is None:
        initial_intensities = []
        for particle_name, data in particles.items():
            if 'kinetics_820' not in data:
                continue
            kinetics_data = data['kinetics_820']
            wavelengths = data['kinetics_820_wavelengths']  # 更新字段名
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                                INTEGRAL_RANGE[0], INTEGRAL_RANGE[1])
            initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")
    
    # 记录被过滤掉的粒子
    filtered_out_particles = []
    
    for particle_name, data in particles.items():
        if 'kinetics_820' not in data:
            print(f"No kinetics data found for {particle_name}")
            continue
            
        kinetics_data = data['kinetics_820']
        wavelengths = data['kinetics_820_wavelengths']  # 更新字段名
        power = data['kinetics_820_power']  # 更新字段名
        int_time = data['kinetics_820_int_time']  # 更新字段名
        df_wl = data['df_wl']
        
        # 计算初始强度并检查是否超过阈值
        initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                            INTEGRAL_RANGE[0], INTEGRAL_RANGE[1])
        if intensity_threshold is not None and initial_intensity < intensity_threshold:
            filtered_out_particles.append((particle_name, initial_intensity))
            continue
            
        print(f"\nPlotting {particle_name} (Initial intensity: {initial_intensity:.2e})")
        
        # 确保波长是升序的
        if wavelengths[0] > wavelengths[-1]:
            wavelengths = wavelengths[::-1]
            kinetics_data = kinetics_data[:, ::-1]
        
        # 创建时间点数组
        time_points = np.arange(1, len(kinetics_data) + 1)
        
        # 创建三个子图
        fig = plt.figure(figsize=(18, 5))
        gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 1])
        ax_heatmap = fig.add_subplot(gs[0])
        ax_intensity = fig.add_subplot(gs[1])
        ax_spectra = fig.add_subplot(gs[2])
        
        # 1. 热图
        im = ax_heatmap.pcolormesh(wavelengths, time_points*int_time, kinetics_data, 
                                  shading='auto', cmap='viridis')
        ax_heatmap.set_xlabel('Wavelength (nm)')
        ax_heatmap.set_ylabel('Time(s)')
        ax_heatmap.set_title(f'{particle_name}\nSpectral Evolution')
        
        # 在热图上标记积分范围
        ax_heatmap.axvline(INTEGRAL_RANGE[0], color='r', linestyle='--', alpha=0.5)
        ax_heatmap.axvline(INTEGRAL_RANGE[1], color='r', linestyle='--', alpha=0.5)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax_heatmap)
        cbar.set_label('PL Intensity (cts mW$^{-1}$ s$^{-1}$)')
        
        # 2. 积分强度图
        integrated_intensities = [integrate_spectrum(spectrum, wavelengths, 
                                                  INTEGRAL_RANGE[0], INTEGRAL_RANGE[1]) 
                                for spectrum in kinetics_data]
        ax_intensity.plot(integrated_intensities, time_points*int_time, 'o-', color='blue')
        ax_intensity.set_xlabel(f'Integrated Intensity\n({INTEGRAL_RANGE[0]}-{INTEGRAL_RANGE[1]}nm)\n(cts mW$^{-1}$ s$^{-1}$)')
        ax_intensity.set_ylabel('Time(s)')
        ax_intensity.set_title('Temporal Evolution')
        
        # 3. 光谱图
        # 首先绘制PL数据
        for i in range(len(kinetics_data)):
            color = plt.cm.viridis(i / len(kinetics_data))
            label = f'Time {i+1}' if i in [0, len(kinetics_data)-1] else None
            ax_spectra.plot(wavelengths, kinetics_data[i], color=color, alpha=0.7, label=label)
        
        # 添加暗场数据
        if df_wl is not None:
            ax_spectra_df = ax_spectra.twinx()  # 创建双Y轴
            # 绘制before数据
            if data['df_before_spec'] is not None:
                ax_spectra_df.plot(df_wl, data['df_before_spec'], '--', 
                                 color='black', alpha=0.7, label='DF Before')
            # 绘制after数据
            if data['df_after_spec'] is not None:
                ax_spectra_df.plot(df_wl, data['df_after_spec'], ':', 
                                 color='gray', alpha=0.7, label='DF After')
            ax_spectra_df.set_ylabel('Scattering (%)', color='black')
            ax_spectra_df.tick_params(axis='y', labelcolor='black')
            ax_spectra_df.legend(loc='upper right')
        
        # 在光谱图上标记积分范围
        ax_spectra.axvline(INTEGRAL_RANGE[0], color='r', linestyle='--', alpha=0.5)
        ax_spectra.axvline(INTEGRAL_RANGE[1], color='r', linestyle='--', alpha=0.5)
        ax_spectra.axvspan(INTEGRAL_RANGE[0], INTEGRAL_RANGE[1], color='r', alpha=0.1)
        
        ax_spectra.set_xlabel('Wavelength (nm)')
        ax_spectra.set_ylabel('PL Intensity\n(cts mW$^{-1}$ s$^{-1}$)')
        ax_spectra.set_title('Spectral Overlay')
        if any(label is not None for label in ax_spectra.get_legend_handles_labels()[1]):
            ax_spectra.legend(loc='upper left')
        
        # 反转热图和积分强度的y轴
        ax_heatmap.invert_yaxis()
        ax_intensity.invert_yaxis()
        
        # 添加实验参数信息
        info_text = f"Power: {power:.1f} µW\nInt. time: {int_time} s"
        ax_intensity.text(0.05, 0.05, info_text, transform=ax_intensity.transAxes, 
                        verticalalignment='bottom', bbox=dict(facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
        
        # 打印数值数据
        print(f"\nKinetics data for {particle_name}:")
        print("Time Point | Integrated Intensity (600-670nm)")
        print("-" * 45)
        for t, intensity in zip(time_points, integrated_intensities):
            print(f"{t:10d} | {intensity:.2e}")
            
    if filtered_out_particles:
        print("\nFiltered out particles due to low intensity:")
        for name, intensity in filtered_out_particles:
            print(f"{name}: {intensity:.2e}")

def plot_average_temporal_evolution(particles, normalize=True, save_path=None, 
                                 intensity_threshold=None, auto_threshold_percentile=50):
    '''
    绘制所有粒子的平均时间演化图，带有PL强度筛选
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    normalize : bool
        是否归一化到第一个时间点
    save_path : str, optional
        如果提供，则保存图片到指定路径
    intensity_threshold : float, optional
        PL强度阈值，低于此值的粒子将被忽略
    auto_threshold_percentile : float
        如果intensity_threshold为None，使用所有粒子初始强度的百分位数作为阈值
    '''
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })

    # 收集所有粒子的积分强度数据
    all_intensities = []
    raw_intensities = []
    filtered_particles = []
    filtered_out_particles = []
    reference_time = None
    INTEGRAL_RANGE = (600, 675)  # nm

    # 如果没有提供阈值，计算自动阈值
    if intensity_threshold is None:
        initial_intensities = []
        for particle_name, data in particles.items():
            if 'kinetics_820' not in data:
                continue
            kinetics_data = data['kinetics_820']
            wavelengths = data['kinetics_wavelengths']
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                                INTEGRAL_RANGE[0], INTEGRAL_RANGE[1])
            initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")

    for particle_name, data in particles.items():
        if 'kinetics_820' not in data:
            continue

        kinetics_data = data['kinetics_820']
        wavelengths = data['kinetics_wavelengths']
        int_time = data['kinetics_int_time']

        # 计算积分强度
        integrated_intensities = [integrate_spectrum(spectrum, wavelengths, 
                                                  INTEGRAL_RANGE[0], INTEGRAL_RANGE[1]) 
                                for spectrum in kinetics_data]
        
        # 检查初始强度是否高于阈值
        if intensity_threshold is not None and integrated_intensities[0] < intensity_threshold:
            filtered_out_particles.append((particle_name, integrated_intensities[0]))
            continue
            
        filtered_particles.append(particle_name)
        raw_intensities.append(integrated_intensities)
        
        # 归一化处理
        if normalize:
            first_point = integrated_intensities[0]
            normalized_intensities = [x/first_point for x in integrated_intensities]
            all_intensities.append(normalized_intensities)
        else:
            all_intensities.append(integrated_intensities)
        
        # 记录时间点
        if reference_time is None:
            time_points = np.arange(1, len(kinetics_data) + 1) * int_time

    if not all_intensities:
        print("No particles met the intensity threshold criteria!")
        return

    all_intensities = np.array(all_intensities)
    raw_intensities = np.array(raw_intensities)
    
    # 计算平均值和标准误差
    mean_intensities = np.mean(all_intensities, axis=0)
    std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))

    # 创建图表
    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制平均值和误差线
    ax.errorbar(time_points, mean_intensities, yerr=std_error, 
                fmt='o-', color='blue', capsize=5, capthick=1.5, 
                label=f'Average (n={len(all_intensities)})')

    # 绘制每个粒子的数据（半透明）
    for i, intensities in enumerate(all_intensities):
        ax.plot(time_points, intensities, 'o-', alpha=0.2, color='gray',
                label='Individual NPoMs' if i == 0 else "")

    ax.set_xlabel('Time (s)')
    if normalize:
        ax.set_ylabel('Normalized PL Intensity (a.u.)')
        title = 'Average Temporal Evolution\n(Normalized to t=0)'
    else:
        ax.set_ylabel(f'Integrated PL Intensity\n({INTEGRAL_RANGE[0]}-{INTEGRAL_RANGE[1]}nm)\n(cts mW$^{-1}$ s$^{-1}$)')
        title = 'Average Temporal Evolution'
        
    if intensity_threshold is not None:
        title += f'\nIntensity threshold: {intensity_threshold:.2e}'
    ax.set_title(title)
    
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

    # 打印统计数据
    print("\nStatistical Summary:")
    print(f"Included particles ({len(filtered_particles)}):")
    for name in filtered_particles:
        print(name)
        
    if filtered_out_particles:
        print(f"\nFiltered out particles ({len(filtered_out_particles)}):")
        for name, intensity in filtered_out_particles:
            print(f"{name}: {intensity:.2e}")
            
    print("\nTime-series statistics:")
    print("-" * 75)
    if normalize:
        print("Time(s) | Normalized Mean ± Std Error | Raw Mean | N particles")
        print("-" * 75)
        raw_mean = np.mean(raw_intensities, axis=0)
        for t, m, se, rm in zip(time_points, mean_intensities, std_error, raw_mean):
            print(f"{t:6.1f} | {m:.3f} ± {se:.3f} | {rm:.2e} | {len(all_intensities)}")
    else:
        print("Time(s) | Mean ± Std Error | N particles")
        print("-" * 50)
        for t, m, se in zip(time_points, mean_intensities, std_error):
            print(f"{t:6.1f} | {m:.2e} ± {se:.2e} | {len(all_intensities)}")
            
def plot_average_temporal_evolution(particles, normalize=True, save_path=None, 
                                    
     
                                 intensity_threshold=None, auto_threshold_percentile=50):
    '''
    绘制所有粒子的平均时间演化图，带有PL强度筛选
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    normalize : bool
        是否归一化到第一个时间点
    save_path : str, optional
        如果提供，则保存图片到指定路径
    intensity_threshold : float, optional
        PL强度阈值，低于此值的粒子将被忽略
    auto_threshold_percentile : float
        如果intensity_threshold为None，使用所有粒子初始强度的百分位数作为阈值
    '''
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10
    })

    # 收集所有粒子的积分强度数据
    all_intensities = []
    raw_intensities = []
    filtered_particles = []
    filtered_out_particles = []
    reference_time = None
    INTEGRAL_RANGE = (600, 675)  # nm

    # 如果没有提供阈值，计算自动阈值
    if intensity_threshold is None:
        initial_intensities = []
        for particle_name, data in particles.items():
            if 'kinetics_820' not in data or data['kinetics_820'] is None:
                continue
            kinetics_data = data['kinetics_820']
            wavelengths = data['kinetics_820_wavelengths']
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                                INTEGRAL_RANGE[0], INTEGRAL_RANGE[1])
            initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")

    for particle_name, data in particles.items():
        if 'kinetics_820' not in data or data['kinetics_820'] is None:
            continue

        kinetics_data = data['kinetics_820']
        wavelengths = data['kinetics_820_wavelengths']
        int_time = data['kinetics_820_int_time']

        # 计算积分强度
        integrated_intensities = [integrate_spectrum(spectrum, wavelengths, 
                                                  INTEGRAL_RANGE[0], INTEGRAL_RANGE[1]) 
                                for spectrum in kinetics_data]
        
        # 检查初始强度是否高于阈值
        if intensity_threshold is not None and integrated_intensities[0] < intensity_threshold:
            filtered_out_particles.append((particle_name, integrated_intensities[0]))
            continue
            
        filtered_particles.append(particle_name)
        raw_intensities.append(integrated_intensities)
        
        # 归一化处理
        if normalize:
            first_point = integrated_intensities[0]
            normalized_intensities = [x/first_point for x in integrated_intensities]
            all_intensities.append(normalized_intensities)
        else:
            all_intensities.append(integrated_intensities)
        
        # 记录时间点
        if reference_time is None:
            time_points = np.arange(1, len(kinetics_data) + 1) * int_time

    if not all_intensities:
        print("No particles met the intensity threshold criteria!")
        return

    all_intensities = np.array(all_intensities)
    raw_intensities = np.array(raw_intensities)
    
    # 计算平均值和标准误差
    mean_intensities = np.mean(all_intensities, axis=0)
    std_error = np.std(all_intensities, axis=0) / np.sqrt(len(all_intensities))

    # 创建图表
    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制平均值和误差线
    ax.errorbar(time_points, mean_intensities, yerr=std_error, 
                fmt='o-', color='blue', capsize=5, capthick=1.5, 
                label=f'Average (n={len(all_intensities)})')

    # 绘制每个粒子的数据（半透明）
    for i, intensities in enumerate(all_intensities):
        ax.plot(time_points, intensities, 'o-', alpha=0.2, color='gray',
                label='Individual NPoMs' if i == 0 else "")

    ax.set_xlabel('Time (s)')
    if normalize:
        ax.set_ylabel('Normalized PL Intensity (a.u.)')
        title = 'Average Temporal Evolution\n(Normalized to t=0)'
    else:
        ax.set_ylabel(f'Integrated PL Intensity\n({INTEGRAL_RANGE[0]}-{INTEGRAL_RANGE[1]}nm)\n(cts mW$^{-1}$ s$^{-1}$)')
        title = 'Average Temporal Evolution'
        
    if intensity_threshold is not None:
        title += f'\nIntensity threshold: {intensity_threshold:.2e}'
    ax.set_title(title)
    
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

    # 打印统计数据
    print("\nStatistical Summary:")
    print(f"Included particles ({len(filtered_particles)}):")
    for name in filtered_particles:
        print(name)
        
    if filtered_out_particles:
        print(f"\nFiltered out particles ({len(filtered_out_particles)}):")
        for name, intensity in filtered_out_particles:
            print(f"{name}: {intensity:.2e}")
            
    print("\nTime-series statistics:")
    print("-" * 75)
    if normalize:
        print("Time(s) | Normalized Mean ± Std Error | Raw Mean | N particles")
        print("-" * 75)
        raw_mean = np.mean(raw_intensities, axis=0)
        for t, m, se, rm in zip(time_points, mean_intensities, std_error, raw_mean):
            print(f"{t:6.1f} | {m:.3f} ± {se:.3f} | {rm:.2e} | {len(all_intensities)}")
    else:
        print("Time(s) | Mean ± Std Error | N particles")
        print("-" * 50)
        for t, m, se in zip(time_points, mean_intensities, std_error):
            print(f"{t:6.1f} | {m:.2e} ± {se:.2e} | {len(all_intensities)}")
def find_df_peaks(wavelengths, spectrum, min_prominence=5, distance=30, height=0.3):
    '''
    查找DF光谱的多个峰位置
    
    Parameters:
    -----------
    wavelengths : array
        波长数组
    spectrum : array
        光谱数据
    min_prominence : float
        最小prominence值
    distance : int
        峰之间的最小距离（以数据点为单位）
    height : float or None
        最小峰高度
    '''
    from scipy.signal import find_peaks
    # 使用更多参数来找到多个峰
    peaks, properties = find_peaks(spectrum, 
                                 prominence=min_prominence,
                                 distance=distance,
                                 height=height)
    
    if len(peaks) == 0:
        print("No peaks found with current parameters!")
        return wavelengths[peaks], spectrum[peaks], properties
    
    print(f"Found {len(peaks)} peaks at wavelengths: {wavelengths[peaks]}")
    # 返回properties以便查看更多峰的特征
    return wavelengths[peaks], spectrum[peaks], properties

def analyze_df_pl_correlation(particles, target_wl=820, peak_window=30, min_prominence=0.2, save_path=None):
    '''
    分析暗场峰位置和PL衰减之间的关系
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    target_wl : float
        目标波长，默认820nm
    peak_window : float
        寻找峰的窗口范围（±nm）
    min_prominence : float
        峰检测的最小prominence值
    save_path : str, optional
        保存图片的路径
    '''
    results = {
        'particle_name': [],
        'all_peaks': [],  # 存储所有峰的位置
        'strongest_peak': [],  # 最强峰位置
        'num_peaks': [],  # 峰的数量
        'has_peak_near_820': [],
        'pl_decay_ratio': [],
        'initial_pl': [],
        'final_pl': []
    }
    
    print(f"\nAnalyzing particles with parameters:")
    print(f"Target wavelength: {target_wl} nm")
    print(f"Peak window: ±{peak_window} nm")
    print(f"Minimum prominence: {min_prominence}")
    
    for particle_name, data in particles.items():
        print(f"\nProcessing {particle_name}:")
        
        if ('kinetics_820' not in data or data['kinetics_820'] is None or 
            'df_before_spec' not in data or data['df_before_spec'] is None):
            print("Missing required data")
            continue
            
        # 分析暗场数据
        df_wl = data['df_wl']
        df_spec = data['df_before_spec']
        
        # 数据检查
        print(f"DF wavelength range: {df_wl[0]:.1f}-{df_wl[-1]:.1f} nm")
        print(f"DF spectrum range: {np.min(df_spec):.1f}-{np.max(df_spec):.1f}")
        
        # 查找所有峰
        peak_wavelengths, peak_intensities, properties = find_df_peaks(
            df_wl, 
            df_spec,
            min_prominence=min_prominence,
            distance=20
        )
        
        if len(peak_wavelengths) == 0:
            print("No peaks found, skipping particle")
            continue
        
        # 按强度排序峰
        peak_order = np.argsort(peak_intensities)[::-1]  # 从大到小排序
        peak_wavelengths = peak_wavelengths[peak_order]
        peak_intensities = peak_intensities[peak_order]
        
        # 检查是否在820nm附近有峰
        near_820_peaks = peak_wavelengths[
            np.abs(peak_wavelengths - target_wl) <= peak_window
        ]
        has_peak_near_820 = len(near_820_peaks) > 0
        
        print(f"Peaks found (by intensity):")
        for wl, intensity in zip(peak_wavelengths, peak_intensities):
            print(f"  {wl:.1f} nm (intensity: {intensity:.2f})")
        print(f"Has peak near {target_wl}nm: {has_peak_near_820}")
        
        # 分析PL衰减
        pl_data = data['kinetics_820']
        wavelengths = data['kinetics_820_wavelengths']
        
        # 计算积分PL强度
        integrated_pl = [integrate_spectrum(spectrum, wavelengths, 600, 675) 
                        for spectrum in pl_data]
        decay_ratio = integrated_pl[-1] / integrated_pl[0]
        print(f"PL decay ratio: {decay_ratio:.3f}")
        
        # 存储结果
        results['particle_name'].append(particle_name)
        results['all_peaks'].append(peak_wavelengths)
        results['strongest_peak'].append(peak_wavelengths[0])
        results['num_peaks'].append(len(peak_wavelengths))
        results['has_peak_near_820'].append(has_peak_near_820)
        results['pl_decay_ratio'].append(decay_ratio)
        results['initial_pl'].append(integrated_pl[0])
        results['final_pl'].append(integrated_pl[-1])

    # 没有数据，直接返回
    if not results['particle_name']:
        print("No particles met the analysis criteria!")
        return None
        
    # 创建图表
    fig = plt.figure(figsize=(15, 5))
    gs = fig.add_gridspec(1, 3)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    
    # 1. 散点图：峰位置与PL衰减的关系
    has_peak_mask = np.array(results['has_peak_near_820'])
    no_peak_mask = ~has_peak_mask
    
    # 绘制有峰的点
    ax1.scatter(np.array(results['strongest_peak'])[has_peak_mask], 
               np.array(results['pl_decay_ratio'])[has_peak_mask], 
               c='blue', alpha=0.6, s=30, label='Has peak near 820nm')
    
    # 绘制无峰的点
    ax1.scatter(np.array(results['strongest_peak'])[no_peak_mask], 
               np.array(results['pl_decay_ratio'])[no_peak_mask], 
               c='red', alpha=0.6, s=30, label='No peak near 820nm')
    
    # 添加820nm的竖线
    ax1.axvline(target_wl, color='gray', linestyle='--', alpha=0.5)
    ax1.axvspan(target_wl-peak_window, target_wl+peak_window, color='gray', alpha=0.1)
    
    ax1.set_xlabel('DF Main Peak Wavelength (nm)')
    ax1.set_ylabel('PL Decay Ratio (Final/Initial)')
    ax1.set_title('DF Peak Location vs PL Decay')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. 箱型图：有无820nm峰的衰减比较
    peak_data = [
        [ratio for ratio, has_peak in zip(results['pl_decay_ratio'], results['has_peak_near_820']) 
         if has_peak],
        [ratio for ratio, has_peak in zip(results['pl_decay_ratio'], results['has_peak_near_820']) 
         if not has_peak]
    ]
    ax2.boxplot(peak_data, labels=['Peak near 820nm', 'No peak near 820nm'])
    ax2.set_ylabel('PL Decay Ratio')
    ax2.set_title('PL Decay Distribution')
    
    # 3. 直方图：峰位置分布
    ax3.hist(results['strongest_peak'], bins=15, alpha=0.6)
    ax3.axvline(target_wl, color='red', linestyle='--')
    ax3.set_xlabel('Peak Wavelength (nm)')
    ax3.set_ylabel('Number of Particles')
    ax3.set_title('Distribution of DF Peak Positions')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计信息
    print("\nDetailed Statistical Analysis:")
    print("-" * 50)
    print(f"Total particles analyzed: {len(results['particle_name'])}")
    print(f"Average number of peaks per particle: {np.mean(results['num_peaks']):.1f}")
    
    # 分析有820nm峰的粒子
    particles_with_peak = sum(results['has_peak_near_820'])
    print(f"\nParticles with peak near {target_wl}nm: {particles_with_peak}")
    decay_with_peak = np.mean([r for r, h in zip(results['pl_decay_ratio'], 
                                                results['has_peak_near_820']) if h])
    decay_without_peak = np.mean([r for r, h in zip(results['pl_decay_ratio'], 
                                                   results['has_peak_near_820']) if not h])
    print(f"Average decay ratio with peak: {decay_with_peak:.3f}")
    print(f"Average decay ratio without peak: {decay_without_peak:.3f}")
    
    print("\nParticles with peaks near 820nm:")
    for i, (name, has_peak, ratio) in enumerate(zip(results['particle_name'], 
                                                   results['has_peak_near_820'],
                                                   results['pl_decay_ratio'])):
        if has_peak:
            print(f"{name}: decay ratio = {ratio:.3f}, peaks at {results['all_peaks'][i]}")
    
    return results





#%%
'''
Peak fitting 
'''
from scipy.optimize import curve_fit


def gaussian(x, amp, cen, wid):
    """Simple Gaussian function"""
    return amp * np.exp(-(x - cen)**2 / (2 * wid**2))

def lorentzian(x, amp, cen, wid):
    """Simple Lorentzian function"""
    return amp * wid**2 / ((x - cen)**2 + wid**2)

def multi_peak_shared_width(x, *params, peak_type='gaussian'):
    """
    Multiple peaks with shared width
    First parameter is the shared width, followed by (amplitude, center) pairs
    
    Parameters:
    -----------
    x : array-like
        x values
    params : tuple
        First element is shared width, followed by (amplitude, center) pairs
    peak_type : str
        'gaussian' or 'lorentzian'
    """
    y = np.zeros_like(x)
    shared_width = params[0]
    
    # Select the peak function based on the peak_type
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
    """
    Multiple peaks with individual widths
    Parameters are groups of (amplitude, center, width) for each peak
    
    Parameters:
    -----------
    x : array-like
        x values
    params : tuple
        Groups of (amplitude, center, width) for each peak
    peak_type : str
        'gaussian' or 'lorentzian'
    """
    y = np.zeros_like(x)
    
    # Select the peak function based on the peak_type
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

def analyze_kinetics_flexible(particles, 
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
    Flexible peak fitting analysis for PL spectra
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing all particle data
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
    # Set default integration range
    if integration_range is None:
        integration_range = (600, 675) if use_820 else (600, 675)
    
    # Set data keys
    data_key = 'kinetics_820' if use_820 else 'kinetics_532'
    wavelength_key = f'{data_key}_wavelengths'
    power_key = f'{data_key}_power'
    time_key = f'{data_key}_int_time'
    
    # Validate input parameters
    if not shared_width and not isinstance(initial_width, (list, tuple)):
        raise ValueError("When shared_width is False, initial_width must be a list")
    
    if not shared_width and len(initial_width) != num_peaks:
        raise ValueError(f"When shared_width is False, initial_width must have {num_peaks} elements")
    
    if initial_centers is not None and len(initial_centers) != num_peaks:
        raise ValueError(f"initial_centers must have {num_peaks} elements")
    
    if center_ranges is not None and len(center_ranges) != num_peaks:
        raise ValueError(f"center_ranges must have {num_peaks} elements")
    
    # Function to fit all time points
    def fit_all_times(wavelengths, spectra, widths, centers, center_ranges):
        """Fit all time points of the spectrum"""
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
                        offset = (i - num_peaks // 2) * 3  # Space peaks by 8nm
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
            kinetics_data = data[data_key]
            wavelengths = data[wavelength_key]
            if len(kinetics_data) > 0:
                initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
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
                
            kinetics_data = data[data_key]
            if len(kinetics_data) == 0:
                continue
                
            wavelengths = data[wavelength_key]
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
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
        
        kinetics_data = data[data_key]
        if len(kinetics_data) == 0:
            print(f"Empty {data_key} data")
            continue
            
        wavelengths = data[wavelength_key]
        int_time = data[time_key]
        
        # Apply wavelength range filter
        mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
        wl_filtered = wavelengths[mask]
        
        # Check if maximum intensity exceeds noise threshold
        spectra_for_fitting = [spec[mask] for spec in kinetics_data]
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
                residual, fits = fit_all_times(wl_filtered, spectra_for_fitting, 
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
            best_residual, best_fits = fit_all_times(wl_filtered, spectra_for_fitting, 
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
        
        # Process fitting results
        particle_results = []
        time_points = np.arange(1, len(kinetics_data) + 1) * int_time
        
        for time_idx, ((popt, fit_result), time) in enumerate(zip(best_fits, time_points)):
            # Normalize intensity for plotting
            intensity_norm = spectra_for_fitting[time_idx] / np.max(spectra_for_fitting[time_idx])
            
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
                'time': time,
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
                plt.title(f'{particle_name} - Time: {time:.1f}s\n'
                        f'{peak_type.capitalize()} fit, R² = {r_squared:.3f}')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()
                
                # Print results
                print(f"\nTime: {time:.1f}s")
                print("-" * 30)
                for i, peak in enumerate(peaks_info):
                    print(f"Peak {i+1}:")
                    print(f"  Center: {peak['center']:.1f} nm")
                    print(f"  Width: {peak['width']:.1f} nm")
                    print(f"  Relative Area: {peak['area']:.3f}")
                print(f"R-squared: {r_squared:.3f}")
        
        all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")

    # Collect peak position statistics for each particle
    if all_results:
        particle_stats = {}
        for particle_name, results in all_results.items():
            peak_stats = {i: [] for i in range(num_peaks)}
            
            # Collect positions for each peak at all time points
            for time_point in results:
                for i, peak in enumerate(time_point['peaks']):
                    peak_stats[i].append(peak['center'])
            
            # Calculate statistics
            particle_stats[particle_name] = {
                i: {
                    'mean': np.mean(positions),
                    'min': np.min(positions),
                    'max': np.max(positions),
                    'std': np.std(positions)
                } for i, positions in peak_stats.items()
            }
        
        # Prepare plot data
        particle_names = sorted(particle_stats.keys(), 
                             key=lambda x: int(x.split('_')[1]))  # Sort by number
        x_positions = np.arange(len(particle_names))
        
        # Generate a color list for the peaks
        colors = plt.cm.tab10(np.linspace(0, 1, num_peaks))
        
        plt.figure(figsize=(15, 8))
        
        # Plot statistics for each peak
        for peak_idx in range(num_peaks):
            means = [particle_stats[name][peak_idx]['mean'] for name in particle_names]
            mins = [particle_stats[name][peak_idx]['min'] for name in particle_names]
            maxs = [particle_stats[name][peak_idx]['max'] for name in particle_names]
            
            plt.errorbar(x_positions, means,
                       yerr=[np.array(means) - np.array(mins), 
                             np.array(maxs) - np.array(means)],
                       fmt='o', color=colors[peak_idx],
                       label=f'{"820" if use_820 else "532"}nm Peak {peak_idx+1}',
                       capsize=5, markersize=8,
                       alpha=0.7)
        
        plt.xlabel('Particle')
        plt.ylabel('Peak Position (nm)')
        title_prefix = "820" if use_820 else "532"
        plt.title(f'{title_prefix}nm {peak_type.capitalize()} Peak Positions Distribution')
        plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Print detailed statistics
        print(f"\nPeak position statistics for each particle ({'820' if use_820 else '532'}nm):")
        print("-" * 60)
        for particle_name in particle_names:
            print(f"\n{particle_name}:")
            for peak_idx in range(num_peaks):
                stats = particle_stats[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} ± {stats['std']:.1f} nm "
                    f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        
        plt.show()
    
    return all_results

def compare_peak_area_ratios(results_820, results_532):
    """
    Compare the ratios of peak areas between different particles and wavelengths
    
    Parameters:
    -----------
    results_820 : dict
        Results from 820nm analysis
    results_532 : dict
        Results from 532nm analysis
    """
    # Get common particles
    common_particles = sorted(set(results_820.keys()) & set(results_532.keys()),
                           key=lambda x: int(x.split('_')[1]))
    
    if not common_particles:
        print("No common particles found between 820nm and 532nm datasets")
        return
    
    # For each particle, calculate peak area ratios at each time point
    all_ratios_820 = defaultdict(list)
    all_ratios_532 = defaultdict(list)
    
    for particle_name in common_particles:
        print(f"\n{particle_name}:")
        
        # Get peak counts
        num_peaks_820 = len(results_820[particle_name][0]['peaks'])
        num_peaks_532 = len(results_532[particle_name][0]['peaks'])
        
        print(f"  820nm: {num_peaks_820} peaks")
        print(f"  532nm: {num_peaks_532} peaks")
        
        # For 820nm data
        if num_peaks_820 > 1:
            print("  820nm peak area ratios:")
            for time_idx, time_point in enumerate(results_820[particle_name]):
                areas = [peak['area'] for peak in time_point['peaks']]
                total_area = sum(areas)
                normalized_areas = [area/total_area for area in areas]
                
                # Print first and last time point
                if time_idx == 0 or time_idx == len(results_820[particle_name]) - 1:
                    time_str = f"time {time_point['time']:.1f}s"
                    print(f"    {time_str}: " + 
                         " : ".join([f"{area:.3f}" for area in normalized_areas]))
                
                # For each possible ratio between peaks
                for i in range(num_peaks_820):
                    for j in range(i+1, num_peaks_820):
                        ratio_key = f"P{i+1}/P{j+1}"
                        ratio = normalized_areas[i] / normalized_areas[j]
                        all_ratios_820[(particle_name, ratio_key)].append(ratio)
        
        # For 532nm data
        if num_peaks_532 > 1:
            print("  532nm peak area ratios:")
            for time_idx, time_point in enumerate(results_532[particle_name]):
                areas = [peak['area'] for peak in time_point['peaks']]
                total_area = sum(areas)
                normalized_areas = [area/total_area for area in areas]
                
                # Print first and last time point
                if time_idx == 0 or time_idx == len(results_532[particle_name]) - 1:
                    time_str = f"time {time_point['time']:.1f}s"
                    print(f"    {time_str}: " + 
                         " : ".join([f"{area:.3f}" for area in normalized_areas]))
                
                # For each possible ratio between peaks
                for i in range(num_peaks_532):
                    for j in range(i+1, num_peaks_532):
                        ratio_key = f"P{i+1}/P{j+1}"
                        ratio = normalized_areas[i] / normalized_areas[j]
                        all_ratios_532[(particle_name, ratio_key)].append(ratio)
    
    # Plot ratio distributions
    if all_ratios_820:
        plot_ratio_distributions(all_ratios_820, "820nm")
    
    if all_ratios_532:
        plot_ratio_distributions(all_ratios_532, "532nm")

def plot_ratio_distributions(all_ratios, wavelength_label):
    """
    Plot distributions of peak area ratios
    
    Parameters:
    -----------
    all_ratios : dict
        Dictionary of peak area ratios
    wavelength_label : str
        Label for the wavelength (e.g., "820nm")
    """
    # Group by ratio type
    ratio_types = sorted(set(key[1] for key in all_ratios.keys()))
    
    # Create subplots
    fig, axes = plt.subplots(len(ratio_types), 1, figsize=(12, 4*len(ratio_types)))
    if len(ratio_types) == 1:
        axes = [axes]
    
    # Plot each ratio type
    for ax_idx, ratio_type in enumerate(ratio_types):
        ax = axes[ax_idx]
        
        # Get particles with this ratio type
        particles = sorted([key[0] for key in all_ratios.keys() if key[1] == ratio_type],
                         key=lambda x: int(x.split('_')[1]))
        
        # Create boxplot data
        boxplot_data = [all_ratios[(particle, ratio_type)] for particle in particles]
        
        # Create boxplot
        bp = ax.boxplot(boxplot_data, patch_artist=True)
        
        # Add colors
        for patch in bp['boxes']:
            patch.set_facecolor(plt.cm.viridis(ax_idx / len(ratio_types)))
        
        # Add labels
        ax.set_xticklabels([p.split('_')[1] for p in particles])
        ax.set_xlabel('Particle')
        ax.set_ylabel(f'Ratio {ratio_type}')
        ax.set_title(f'{wavelength_label} Peak Area Ratio: {ratio_type}')
        ax.grid(True, alpha=0.3)
        
        # Add mean values above each box
        means = [np.mean(all_ratios[(particle, ratio_type)]) for particle in particles]
        for i, mean in enumerate(means):
            ax.text(i+1, mean, f'{mean:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def analyze_both_wavelengths_flexible(particles, 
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
                                    plot_fits=True,
                                    compare_ratios=True):
    """
    Analyze both 820nm and 532nm data with flexible peak fitting options
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing all particle data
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
    plot_fits : bool
        Whether to display fitting plots
    """
    # First analyze 820nm data
    print("=" * 50)
    print(f"Analyzing 820nm data with {peaks_820} {peak_type_820} peaks")
    print("=" * 50)
    
    results_820 = analyze_kinetics_flexible(
        particles,
        use_820=True,
        num_peaks=peaks_820,
        peak_type=peak_type_820,
        shared_width=shared_width_820,
        initial_width=width_820,
        initial_centers=centers_820,
        plot_fits=plot_fits
    )
    
    # Get filtered particle list based on 820nm results
    filtered_particles = list(results_820.keys())
    
    # Then analyze 532nm data with the same filtered particle list
    print("\n" + "=" * 50)
    print(f"Analyzing 532nm data with {peaks_532} {peak_type_532} peaks")
    print("=" * 50)
    
    results_532 = analyze_kinetics_flexible(
        particles,
        use_820=False,
        num_peaks=peaks_532,
        peak_type=peak_type_532,
        shared_width=shared_width_532,
        initial_width=width_532,
        initial_centers=centers_532,
        plot_fits=plot_fits,
        filtered_particles=filtered_particles
    )
    
    # Plot combined results
    plot_combined_flexible_peaks(results_820, results_532, 
                               peaks_820, peaks_532,
                               peak_type_820, peak_type_532)
    
    # Compare peak area ratios if requested
    if compare_ratios:
        compare_peak_area_ratios(results_820, results_532)
    
    return results_820, results_532

# Example usage function to demonstrate the new capabilities

def plot_combined_flexible_peaks(results_820, results_532, 
                              peaks_820, peaks_532,
                              peak_type_820='gaussian', 
                              peak_type_532='gaussian'):
    """
    Plot combined peak positions from 820nm and 532nm data
    
    Parameters:
    -----------
    results_820 : dict
        820nm fitting results
    results_532 : dict
        532nm fitting results
    peaks_820 : int
        Number of peaks in 820nm data
    peaks_532 : int
        Number of peaks in 532nm data
    peak_type_820 : str
        Peak type used for 820nm
    peak_type_532 : str
        Peak type used for 532nm
    """
    # Collect statistics for 820nm data
    particle_stats_820 = {}
    for particle_name, results in results_820.items():
        peak_stats = {i: [] for i in range(peaks_820)}
        
        # Collect positions for each peak at all time points
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # Calculate statistics
        particle_stats_820[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions),
                'std': np.std(positions)
            } for i, positions in peak_stats.items()
        }
    
    # Collect statistics for 532nm data
    particle_stats_532 = {}
    for particle_name, results in results_532.items():
        peak_stats = {i: [] for i in range(peaks_532)}
        
        # Collect positions for each peak at all time points
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # Calculate statistics
        particle_stats_532[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions),
                'std': np.std(positions)
            } for i, positions in peak_stats.items()
        }
    
    # Get all particle names and sort them
    all_particles = sorted(set(list(particle_stats_820.keys()) + list(particle_stats_532.keys())),
                         key=lambda x: int(x.split('_')[1]))
    
    x_positions = np.arange(len(all_particles))
    
    # Create plot
    plt.figure(figsize=(16, 10))
    
    # Generate colors for 820nm peaks
    colors_820 = plt.cm.Blues(np.linspace(0.5, 0.9, peaks_820))
    
    # Plot 820nm peaks
    for peak_idx in range(peaks_820):
        means = []
        mins = []
        maxs = []
        for name in all_particles:
            if name in particle_stats_820:
                stats = particle_stats_820[name][peak_idx]
                means.append(stats['mean'])
                mins.append(stats['min'])
                maxs.append(stats['max'])
            else:
                means.append(np.nan)
                mins.append(np.nan)
                maxs.append(np.nan)
        
        means = np.array(means)
        mins = np.array(mins)
        maxs = np.array(maxs)
        valid_mask = ~np.isnan(means)
        
        plt.errorbar(x_positions[valid_mask], means[valid_mask],
                    yerr=[means[valid_mask] - mins[valid_mask], 
                          maxs[valid_mask] - means[valid_mask]],
                    fmt='o', color=colors_820[peak_idx],
                    label=f'820nm Peak {peak_idx+1} ({peak_type_820})',
                    capsize=5, markersize=8,
                    alpha=0.7)
                    
    # Generate colors for 532nm peaks
    colors_532 = plt.cm.Oranges(np.linspace(0.5, 0.9, peaks_532))
    
    # Plot 532nm peaks with different marker
    for peak_idx in range(peaks_532):
        means = []
        mins = []
        maxs = []
        for name in all_particles:
            if name in particle_stats_532:
                stats = particle_stats_532[name][peak_idx]
                means.append(stats['mean'])
                mins.append(stats['min'])
                maxs.append(stats['max'])
            else:
                means.append(np.nan)
                mins.append(np.nan)
                maxs.append(np.nan)
        
        means = np.array(means)
        mins = np.array(mins)
        maxs = np.array(maxs)
        valid_mask = ~np.isnan(means)
        
        plt.errorbar(x_positions[valid_mask], means[valid_mask],
                    yerr=[means[valid_mask] - mins[valid_mask], 
                          maxs[valid_mask] - means[valid_mask]],
                    fmt='s', color=colors_532[peak_idx],  # square marker for 532nm
                    label=f'532nm Peak {peak_idx+1} ({peak_type_532})',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Position (nm)')
    plt.title(f'Combined Peak Positions: 820nm ({peaks_820} peaks, {peak_type_820}) and 532nm ({peaks_532} peaks, {peak_type_532})')
    plt.xticks(x_positions, [name.split('_')[1] for name in all_particles])
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # Print combined statistics
    print("\nCombined peak position statistics:")
    print("-" * 70)
    for particle_name in all_particles:
        print(f"\n{particle_name}:")
        if particle_name in particle_stats_820:
            print(f"  820nm peaks ({peak_type_820}):")
            for peak_idx in range(peaks_820):
                stats = particle_stats_820[particle_name][peak_idx]
                print(f"    Peak {peak_idx+1}: {stats['mean']:.1f} ± {stats['std']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        if particle_name in particle_stats_532:
            print(f"  532nm peaks ({peak_type_532}):")
            for peak_idx in range(peaks_532):
                stats = particle_stats_532[particle_name][peak_idx]
                print(f"    Peak {peak_idx+1}: {stats['mean']:.1f} ± {stats['std']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")

#%%
'''
Machine learning assisted peak fitting
'''
import numpy as np
import matplotlib.pyplot as plt
import pymc3 as pm
import arviz as az
import theano.tensor as tt
from scipy.optimize import curve_fit
from collections import defaultdict

def gaussian(x, amp, cen, wid):
    """Simple Gaussian function"""
    return amp * np.exp(-(x - cen)**2 / (2 * wid**2))

def lorentzian(x, amp, cen, wid):
    """Simple Lorentzian function"""
    return amp * wid**2 / ((x - cen)**2 + wid**2)

def integrate_spectrum(spectrum, wavelengths, start_wl, end_wl):
    """
    Integrate a spectrum between start and end wavelengths
    
    Parameters:
    -----------
    spectrum : array-like
        Intensity values
    wavelengths : array-like
        Wavelength values
    start_wl : float
        Start wavelength for integration
    end_wl : float
        End wavelength for integration
    
    Returns:
    --------
    float
        Integrated intensity
    """
    mask = (wavelengths >= start_wl) & (wavelengths <= end_wl)
    return np.trapz(spectrum[mask], wavelengths[mask])

def bayesian_spectral_fitting(wavelengths, spectrum, n_peaks=3, 
                             peak_type='gaussian', 
                             initial_centers=None,
                             center_ranges=None,
                             initial_widths=None,
                             width_ranges=None,
                             samples=1000, tune=1000, 
                             chains=2, cores=2):
    """
    Perform Bayesian fitting of spectral data using PyMC3
    
    Parameters:
    -----------
    wavelengths : array-like
        Wavelength values
    spectrum : array-like
        Intensity values
    n_peaks : int
        Number of peaks to fit
    peak_type : str
        'gaussian' or 'lorentzian'
    initial_centers : list or None
        Initial center positions for each peak
    center_ranges : list of tuples or None
        Allowed range for each peak center position, as (min, max) tuples
    initial_widths : list or None
        Initial width values for each peak
    width_ranges : list of tuples or None
        Allowed range for each peak width, as (min, max) tuples
    samples : int
        Number of samples to draw
    tune : int
        Number of tuning steps
    chains : int
        Number of chains to run
    cores : int
        Number of cores to use
        
    Returns:
    --------
    dict
        Dictionary containing the Bayesian fitting results
    """
    # Normalize spectrum
    spectrum_norm = spectrum / np.max(spectrum)
    
    # Auto-estimate initial parameters if not provided
    if initial_centers is None:
        # Find main peak
        max_idx = np.argmax(spectrum_norm)
        max_center = wavelengths[max_idx]
        # Space peaks evenly around main peak
        peak_spacing = (wavelengths.max() - wavelengths.min()) / (n_peaks * 2)
        initial_centers = [max_center + (i - n_peaks // 2) * peak_spacing 
                           for i in range(n_peaks)]
    
    # Auto-estimate center ranges if not provided
    if center_ranges is None:
        center_ranges = []
        for center in initial_centers:
            min_center = max(wavelengths.min(), center - 15)
            max_center = min(wavelengths.max(), center + 15)
            center_ranges.append((min_center, max_center))
    
    # Auto-estimate initial widths if not provided
    if initial_widths is None:
        initial_widths = [5.0] * n_peaks  # Default width
    
    # Auto-estimate width ranges if not provided
    if width_ranges is None:
        width_ranges = [(1.0, 10.0)] * n_peaks  # Default width range
    
    # Make sure all arrays have the correct length
    assert len(initial_centers) == n_peaks, "initial_centers must have length n_peaks"
    assert len(center_ranges) == n_peaks, "center_ranges must have length n_peaks"
    assert len(initial_widths) == n_peaks, "initial_widths must have length n_peaks"
    assert len(width_ranges) == n_peaks, "width_ranges must have length n_peaks"
    
    # Define the model
    with pm.Model() as model:
        # Background (intercept)
        background = pm.Uniform('background', lower=0, upper=0.1)
        
        # Define peak parameters with appropriate priors
        amplitudes = []
        centers = []
        widths = []
        
        for i in range(n_peaks):
            # Amplitude prior
            amplitudes.append(pm.HalfNormal(f'amplitude_{i}', sigma=1.0))
            
            # Center prior - use uniform with specified range
            centers.append(pm.Uniform(f'center_{i}', 
                                     lower=center_ranges[i][0], 
                                     upper=center_ranges[i][1],
                                     testval=initial_centers[i]))
            
            # Width prior - use uniform with specified range
            widths.append(pm.Uniform(f'width_{i}', 
                                    lower=width_ranges[i][0], 
                                    upper=width_ranges[i][1],
                                    testval=initial_widths[i]))
        
        # Define the spectral model
        if peak_type == 'gaussian':
            # Gaussian peaks
            def spectral_model(x):
                # Start with background
                spectrum_model = tt.ones_like(x) * background
                
                # Add each peak
                for i in range(n_peaks):
                    spectrum_model += amplitudes[i] * tt.exp(-(x - centers[i])**2 / (2 * widths[i]**2))
                
                return spectrum_model
                
        elif peak_type == 'lorentzian':
            # Lorentzian peaks
            def spectral_model(x):
                # Start with background
                spectrum_model = tt.ones_like(x) * background
                
                # Add each peak
                for i in range(n_peaks):
                    spectrum_model += amplitudes[i] * widths[i]**2 / ((x - centers[i])**2 + widths[i]**2)
                
                return spectrum_model
        else:
            raise ValueError("peak_type must be 'gaussian' or 'lorentzian'")
        
        # Calculate expected spectrum
        expected_spectrum = spectral_model(wavelengths)
        
        # Data likelihood
        sigma = pm.HalfNormal('sigma', sigma=0.05)  # Noise level
        likelihood = pm.Normal('y', mu=expected_spectrum, sigma=sigma, observed=spectrum_norm)
        
        # Sample the posterior
        trace = pm.sample(samples, tune=tune, chains=chains, cores=cores, return_inferencedata=True)
    
    # Extract results
    results = {
        'trace': trace,
        'wavelengths': wavelengths,
        'spectrum': spectrum_norm,
        'n_peaks': n_peaks,
        'peak_type': peak_type
    }
    
    return results

def plot_bayesian_fit(results, credible_interval=0.94, show_individual_peaks=True):
    """
    Plot the results of Bayesian spectral fitting
    
    Parameters:
    -----------
    results : dict
        Results from bayesian_spectral_fitting
    credible_interval : float
        Credible interval to plot (0-1)
    show_individual_peaks : bool
        Whether to show individual peaks
    """
    trace = results['trace']
    wavelengths = results['wavelengths']
    spectrum = results['spectrum']
    n_peaks = results['n_peaks']
    peak_type = results['peak_type']
    
    # Extract samples
    background_samples = az.extract(trace, var_names=['background']).to_numpy()
    amplitude_samples = [az.extract(trace, var_names=[f'amplitude_{i}']).to_numpy() 
                        for i in range(n_peaks)]
    center_samples = [az.extract(trace, var_names=[f'center_{i}']).to_numpy() 
                     for i in range(n_peaks)]
    width_samples = [az.extract(trace, var_names=[f'width_{i}']).to_numpy() 
                    for i in range(n_peaks)]
    
    # Generate posterior predictive samples
    n_samples = background_samples.shape[0]
    posterior_samples = np.zeros((n_samples, len(wavelengths)))
    
    # Calculate posterior predictive distribution
    for i in range(n_samples):
        # Start with background
        y_pred = np.ones_like(wavelengths) * background_samples[i]
        
        # Add each peak
        for j in range(n_peaks):
            if peak_type == 'gaussian':
                peak = gaussian(wavelengths, 
                               amplitude_samples[j][i], 
                               center_samples[j][i], 
                               width_samples[j][i])
            else:  # lorentzian
                peak = lorentzian(wavelengths, 
                                 amplitude_samples[j][i], 
                                 center_samples[j][i], 
                                 width_samples[j][i])
            y_pred += peak
            
        posterior_samples[i] = y_pred
    
    # Calculate credible intervals
    lower_bound = np.percentile(posterior_samples, (1 - credible_interval) * 100 / 2, axis=0)
    upper_bound = np.percentile(posterior_samples, 100 - (1 - credible_interval) * 100 / 2, axis=0)
    median = np.percentile(posterior_samples, 50, axis=0)
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    # Plot data
    plt.plot(wavelengths, spectrum, 'ko', alpha=0.5, label='Data')
    
    # Plot fit with credible interval
    plt.plot(wavelengths, median, 'r-', linewidth=2, label='Median fit')
    plt.fill_between(wavelengths, lower_bound, upper_bound, color='red', alpha=0.2, 
                    label=f'{credible_interval*100:.1f}% Credible Interval')
    
    # Plot individual peaks if requested
    if show_individual_peaks:
        # Get median parameter values
        background_median = np.median(background_samples)
        amplitude_medians = [np.median(samples) for samples in amplitude_samples]
        center_medians = [np.median(samples) for samples in center_samples]
        width_medians = [np.median(samples) for samples in width_samples]
        
        # Plot background
        plt.axhline(y=background_median, color='gray', linestyle='--', alpha=0.5, label='Background')
        
        # Plot each peak
        for i in range(n_peaks):
            if peak_type == 'gaussian':
                peak = gaussian(wavelengths, 
                               amplitude_medians[i], 
                               center_medians[i], 
                               width_medians[i])
            else:  # lorentzian
                peak = lorentzian(wavelengths, 
                                 amplitude_medians[i], 
                                 center_medians[i], 
                                 width_medians[i])
            
            plt.plot(wavelengths, peak + background_median, '--', 
                    label=f'Peak {i+1}: {center_medians[i]:.1f}nm')
    
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Normalized Intensity')
    plt.title(f'Bayesian {peak_type.capitalize()} Fit ({n_peaks} peaks)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Also print parameter estimates with uncertainties
    print(f"\nBayesian {peak_type.capitalize()} Fit Results:")
    print("-" * 50)
    
    # Print background
    background_mean = np.mean(background_samples)
    background_std = np.std(background_samples)
    print(f"Background: {background_mean:.3f} ± {background_std:.3f}")
    
    # Print peak parameters
    for i in range(n_peaks):
        print(f"\nPeak {i+1}:")
        
        # Center
        center_mean = np.mean(center_samples[i])
        center_std = np.std(center_samples[i])
        print(f"  Center: {center_mean:.2f} ± {center_std:.2f} nm")
        
        # Width
        width_mean = np.mean(width_samples[i])
        width_std = np.std(width_samples[i])
        print(f"  Width: {width_mean:.2f} ± {width_std:.2f} nm")
        
        # Amplitude
        amp_mean = np.mean(amplitude_samples[i])
        amp_std = np.std(amplitude_samples[i])
        print(f"  Amplitude: {amp_mean:.3f} ± {amp_std:.3f}")
        
        # Area
        if peak_type == 'gaussian':
            area_samples = amplitude_samples[i] * width_samples[i] * np.sqrt(2 * np.pi)
        else:  # lorentzian
            area_samples = amplitude_samples[i] * np.pi * width_samples[i]
            
        area_mean = np.mean(area_samples)
        area_std = np.std(area_samples)
        print(f"  Area: {area_mean:.3f} ± {area_std:.3f}")
    
    # Print overall fit quality
    residuals = spectrum - median
    r_squared = 1 - np.sum(residuals**2) / np.sum((spectrum - np.mean(spectrum))**2)
    print(f"\nR-squared: {r_squared:.4f}")
    
    return {
        'background': (np.mean(background_samples), np.std(background_samples)),
        'centers': [(np.mean(center_samples[i]), np.std(center_samples[i])) for i in range(n_peaks)],
        'widths': [(np.mean(width_samples[i]), np.std(width_samples[i])) for i in range(n_peaks)],
        'amplitudes': [(np.mean(amplitude_samples[i]), np.std(amplitude_samples[i])) for i in range(n_peaks)],
        'r_squared': r_squared
    }

def analyze_peak_statistics(all_results, n_peaks, peak_type, use_820=True):
    """
    Analyze peak statistics across particles
    
    Parameters:
    -----------
    all_results : dict
        Results from kinetics analysis
    n_peaks : int
        Number of peaks
    peak_type : str
        Peak type ('gaussian' or 'lorentzian')
    use_820 : bool
        Whether analysis is for 820nm or 532nm data
    """
    # Collect statistics for each particle
    particle_stats = {}
    
    for particle_name, results in all_results.items():
        peak_stats = {i: {'centers': [], 'widths': [], 'areas': []} for i in range(n_peaks)}
        
        # Collect data for each time point
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i]['centers'].append(peak['center'])
                peak_stats[i]['widths'].append(peak['width'])
                peak_stats[i]['areas'].append(peak['area'])
        
        # Calculate statistics
        particle_stats[particle_name] = {}
        for i in range(n_peaks):
            centers = np.array(peak_stats[i]['centers'])
            widths = np.array(peak_stats[i]['widths'])
            areas = np.array(peak_stats[i]['areas'])
            
            particle_stats[particle_name][i] = {
                'center_mean': np.mean(centers),
                'center_std': np.std(centers),
                'center_min': np.min(centers),
                'center_max': np.max(centers),
                'width_mean': np.mean(widths),
                'width_std': np.std(widths),
                'area_mean': np.mean(areas),
                'area_std': np.std(areas)
            }
    
    # Plot statistics
    # Sort particles by number
    particle_names = sorted(particle_stats.keys(), 
                         key=lambda x: int(x.split('_')[1]))
    x_positions = np.arange(len(particle_names))
    
    # Use different colors for each peak
    colors = plt.cm.viridis(np.linspace(0, 1, n_peaks))
    
    # Create center position plot
    plt.figure(figsize=(12, 6))
    
    for peak_idx in range(n_peaks):
        means = [particle_stats[name][peak_idx]['center_mean'] for name in particle_names]
        stds = [particle_stats[name][peak_idx]['center_std'] for name in particle_names]
        
        plt.errorbar(x_positions, means, yerr=stds, 
                   fmt='o', color=colors[peak_idx],
                   label=f'Peak {peak_idx+1}',
                   capsize=5, markersize=8, alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Position (nm)')
    wl_label = "820" if use_820 else "532"
    plt.title(f'{wl_label}nm {peak_type.capitalize()} Peak Positions ({n_peaks} peaks)')
    plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Create width plot
    plt.figure(figsize=(12, 6))
    
    for peak_idx in range(n_peaks):
        means = [particle_stats[name][peak_idx]['width_mean'] for name in particle_names]
        stds = [particle_stats[name][peak_idx]['width_std'] for name in particle_names]
        
        plt.errorbar(x_positions, means, yerr=stds, 
                   fmt='o', color=colors[peak_idx],
                   label=f'Peak {peak_idx+1}',
                   capsize=5, markersize=8, alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Width (nm)')
    plt.title(f'{wl_label}nm {peak_type.capitalize()} Peak Widths ({n_peaks} peaks)')
    plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Create area plot
    plt.figure(figsize=(12, 6))
    
    for peak_idx in range(n_peaks):
        means = [particle_stats[name][peak_idx]['area_mean'] for name in particle_names]
        stds = [particle_stats[name][peak_idx]['area_std'] for name in particle_names]
        
        plt.errorbar(x_positions, means, yerr=stds, 
                   fmt='o', color=colors[peak_idx],
                   label=f'Peak {peak_idx+1}',
                   capsize=5, markersize=8, alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Relative Peak Area')
    plt.title(f'{wl_label}nm {peak_type.capitalize()} Peak Areas ({n_peaks} peaks)')
    plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # Print detailed statistics
    print(f"\nDetailed peak statistics for {wl_label}nm ({peak_type}):")
    print("-" * 60)
    for particle_name in particle_names:
        print(f"\n{particle_name}:")
        for peak_idx in range(n_peaks):
            stats = particle_stats[particle_name][peak_idx]
            print(f"  Peak {peak_idx+1}:")
            print(f"    Center: {stats['center_mean']:.2f} ± {stats['center_std']:.2f} nm")
            print(f"    Width: {stats['width_mean']:.2f} ± {stats['width_std']:.2f} nm")
            print(f"    Relative Area: {stats['area_mean']:.3f} ± {stats['area_std']:.3f}")
    
    return particle_stats

def analyze_kinetics_bayesian(particles, use_820=True, n_peaks=3, 
                             peak_type='gaussian', integration_range=None,
                             print_results=True, plot_fits=True,
                             intensity_threshold=None, auto_threshold_percentile=50,
                             noise_threshold=0.4):
    """
    Analyze kinetics data using Bayesian peak fitting
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing all particle data
    use_820 : bool
        True for analyzing 820nm data, False for 532nm data
    n_peaks : int
        Number of peaks to fit
    peak_type : str
        'gaussian' or 'lorentzian'
    integration_range : tuple
        Integration range, default None will automatically select based on wavelength
    print_results : bool
        Whether to print detailed results
    plot_fits : bool
        Whether to plot fits
    intensity_threshold : float, optional
        PL intensity threshold, particles below this value will be ignored
    auto_threshold_percentile : float
        If intensity_threshold is None, use this percentile of all particle
        initial intensities as threshold
    noise_threshold : float
        Noise threshold for filtering out low-intensity spectra
    
    Returns:
    --------
    dict
        Dictionary containing the fitting results for each particle
    """
    # Set default integration range
    if integration_range is None:
        integration_range = (600, 675) if use_820 else (550, 625)
    
    # Set data keys
    data_key = 'kinetics_820' if use_820 else 'kinetics_532'
    wavelength_key = f'{data_key}_wavelengths'
    time_key = f'{data_key}_int_time'
    
    # If no threshold provided, calculate auto threshold
    if intensity_threshold is None:
        initial_intensities = []
        for particle_name, data in particles.items():
            if data_key not in data or data[data_key] is None:
                continue
            kinetics_data = data[data_key]
            if len(kinetics_data) == 0:
                continue
            wavelengths = data[wavelength_key]
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                               integration_range[0], integration_range[1])
            initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")

    # Filter particles
    filtered_particles = []
    filtered_out_particles = []
    
    for particle_name, data in particles.items():
        if data_key not in data or data[data_key] is None:
            continue
            
        kinetics_data = data[data_key]
        if len(kinetics_data) == 0:
            continue
            
        wavelengths = data[wavelength_key]
        initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                           integration_range[0], integration_range[1])
            
        if intensity_threshold is not None and initial_intensity < intensity_threshold:
            filtered_out_particles.append((particle_name, initial_intensity))
            continue
            
        filtered_particles.append(particle_name)
    
    if filtered_out_particles:
        print("\nFiltered out particles due to low intensity:")
        for name, intensity in filtered_out_particles:
            print(f"{name}: {intensity:.2e}")
    
    # Analyze each particle
    all_results = {}
    valid_particle_count = 0
    total_particle_count = 0
    
    for particle_name in filtered_particles:
        total_particle_count += 1
        print(f"\nProcessing {particle_name}")
        data = particles[particle_name]
        kinetics_data = data[data_key]
        wavelengths = data[wavelength_key]
        int_time = data[time_key]
        
        # Apply wavelength range filter
        mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
        wl_filtered = wavelengths[mask]
        spectra_for_fitting = [spec[mask] for spec in kinetics_data]
        
        # Check if maximum intensity exceeds noise threshold
        max_pl_intensity = max([np.max(spec) for spec in spectra_for_fitting])
        if max_pl_intensity <= noise_threshold:
            print(f"Skipping: Max PL intensity ({max_pl_intensity:.3f}) below threshold")
            continue
            
        valid_particle_count += 1
        
        # Process each time point
        particle_results = []
        time_points = np.arange(1, len(kinetics_data) + 1) * int_time
        
        for time_idx, (spectrum, time) in enumerate(zip(spectra_for_fitting, time_points)):
            print(f"\nFitting time point: {time:.1f}s")
            
            # Skip initial fit to get better initial values
            try:
                # Perform simple curve fit first to get initial values
                if peak_type == 'gaussian':
                    peak_func = gaussian
                else:
                    peak_func = lorentzian
                
                def multi_peak_func(x, *params):
                    y = np.zeros_like(x)
                    for i in range(n_peaks):
                        amp = params[i*3]
                        cen = params[i*3 + 1]
                        wid = params[i*3 + 2]
                        y += peak_func(x, amp, cen, wid)
                    return y
                
                # Get maximum as reference
                max_idx = np.argmax(spectrum)
                max_center = wl_filtered[max_idx]
                
                # Initial guesses
                p0 = []
                for i in range(n_peaks):
                    offset = (i - n_peaks // 2) * 8
                    p0.extend([1.0, max_center + offset, 5.0])
                
                # Get initial parameters from curve_fit
                popt, _ = curve_fit(multi_peak_func, wl_filtered, spectrum / np.max(spectrum),
                                  p0=p0, maxfev=10000)
                
                # Extract fitted parameters
                initial_centers = [popt[i*3 + 1] for i in range(n_peaks)]
                initial_widths = [popt[i*3 + 2] for i in range(n_peaks)]
                
                # Define allowed ranges
                center_ranges = [(c - 10, c + 10) for c in initial_centers]
                width_ranges = [(max(1.0, w - 3), w + 3) for w in initial_widths]
                
            except:
                # Fallback to default initial values
                print("Initial curve_fit failed, using default initial values")
                # Evenly space peaks
                max_idx = np.argmax(spectrum)
                max_center = wl_filtered[max_idx]
                initial_centers = [max_center + (i - n_peaks // 2) * 8 for i in range(n_peaks)]
                initial_widths = [5.0] * n_peaks
                center_ranges = [(c - 15, c + 15) for c in initial_centers]
                width_ranges = [(1.0, 10.0)] * n_peaks
            
            # Perform Bayesian fitting
            try:
                # Run with fewer samples for speed during development
                # Increase samples and tune for production
                bayes_results = bayesian_spectral_fitting(
                    wl_filtered, spectrum, n_peaks=n_peaks, peak_type=peak_type,
                    initial_centers=initial_centers, center_ranges=center_ranges,
                    initial_widths=initial_widths, width_ranges=width_ranges,
                    samples=500, tune=500, chains=2, cores=2  # Use lower values for testing
                )
                
                # Plot if requested
                if plot_fits:
                    fit_metrics = plot_bayesian_fit(bayes_results)
                    plt.title(f"{particle_name} - Time: {time:.1f}s - {peak_type.capitalize()} Fit")
                    plt.show()
                elif print_results:
                    # Just print results without plotting
                    trace = bayes_results['trace']
                    print(f"\nTime: {time:.1f}s")
                    print("-" * 50)
                    
                    # Extract and print parameter summary
                    summary = az.summary(trace, var_names=["center_*", "width_*", "amplitude_*"])
                    print(summary)
                
                # Extract results for storage
                param_names = [f"center_{i}" for i in range(n_peaks)] + \
                             [f"width_{i}" for i in range(n_peaks)] + \
                             [f"amplitude_{i}" for i in range(n_peaks)]
                
                summary = az.summary(trace, var_names=param_names)
                
                # Reorganize into peak-by-peak format
                peaks_info = []
                for i in range(n_peaks):
                    center = summary.loc[f"center_{i}", "mean"]
                    center_std = summary.loc[f"center_{i}", "sd"]
                    width = summary.loc[f"width_{i}", "mean"]
                    width_std = summary.loc[f"width_{i}", "sd"]
                    amplitude = summary.loc[f"amplitude_{i}", "mean"]
                    amplitude_std = summary.loc[f"amplitude_{i}", "sd"]
                    
                    # Calculate area and uncertainty
                    if peak_type == 'gaussian':
                        area = amplitude * width * np.sqrt(2 * np.pi)
                        # Approximate error propagation for area
                        area_std = area * np.sqrt((amplitude_std/amplitude)**2 + (width_std/width)**2)
                    else:  # lorentzian
                        area = amplitude * np.pi * width
                        # Approximate error propagation for area
                        area_std = area * np.sqrt((amplitude_std/amplitude)**2 + (width_std/width)**2)
                    
                    peaks_info.append({
                        'center': center,
                        'center_std': center_std,
                        'width': width,
                        'width_std': width_std,
                        'amplitude': amplitude,
                        'amplitude_std': amplitude_std,
                        'area': area,
                        'area_std': area_std
                    })
                
                # Sort by center wavelength
                peaks_info.sort(key=lambda x: x['center'])
                
                # Calculate R-squared (approximation using median prediction)
                spectrum_norm = spectrum / np.max(spectrum)
                posterior_median = np.median(az.extract(trace, var_names=['background']).to_numpy())
                
                for i in range(n_peaks):
                    center = peaks_info[i]['center']
                    width = peaks_info[i]['width']
                    amplitude = peaks_info[i]['amplitude']
                    
                    if peak_type == 'gaussian':
                        peak = gaussian(wl_filtered, amplitude, center, width)
                    else:  # lorentzian
                        peak = lorentzian(wl_filtered, amplitude, center, width)
                    
                    posterior_median += peak
                
                residuals = spectrum_norm - posterior_median
                r_squared = 1 - np.sum(residuals**2) / np.sum((spectrum_norm - np.mean(spectrum_norm))**2)
                
                time_result = {
                    'time': time,
                    'peaks': peaks_info,
                    'n_peaks': n_peaks,
                    'peak_type': peak_type,
                    'r_squared': r_squared,
                    # Store trace reference for later analysis if needed
                    'trace': bayes_results['trace']
                }
                
                particle_results.append(time_result)
                
            except Exception as e:
                print(f"Bayesian fitting failed for time {time:.1f}s: {str(e)}")
                continue
        
        all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")
    
    # Analyze peak statistics across all particles
    if all_results:
        analyze_peak_statistics(all_results, n_peaks, peak_type, use_820)
    
    return all_results


def plot_combined_bayesian_results(results_820, results_532, 
                            peaks_820, peaks_532,
                            peak_type_820='gaussian', 
                            peak_type_532='gaussian'):
    """
    Plot combined results from Bayesian analysis of 820nm and 532nm data
    
    Parameters:
    -----------
    results_820 : dict
        Results from 820nm Bayesian analysis
    results_532 : dict
        Results from 532nm Bayesian analysis
    peaks_820 : int
        Number of peaks in 820nm data
    peaks_532 : int
        Number of peaks in 532nm data
    peak_type_820 : str
        Peak type used for 820nm
    peak_type_532 : str
        Peak type used for 532nm
    """
    # Collect statistics for each particle and wavelength
    particle_stats_820 = {}
    particle_stats_532 = {}
    
    for particle_name, results in results_820.items():
        peak_stats = {i: {'centers': [], 'widths': [], 'areas': []} for i in range(peaks_820)}
        
        # Collect data for each time point
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i]['centers'].append(peak['center'])
                peak_stats[i]['widths'].append(peak['width'])
                peak_stats[i]['areas'].append(peak['area'])
        
        # Calculate statistics
        particle_stats_820[particle_name] = {}
        for i in range(peaks_820):
            centers = np.array(peak_stats[i]['centers'])
            widths = np.array(peak_stats[i]['widths'])
            areas = np.array(peak_stats[i]['areas'])
            
            particle_stats_820[particle_name][i] = {
                'center_mean': np.mean(centers),
                'center_std': np.std(centers),
                'center_min': np.min(centers),
                'center_max': np.max(centers),
                'width_mean': np.mean(widths),
                'width_std': np.std(widths),
                'area_mean': np.mean(areas),
                'area_std': np.std(areas)
            }
    
    for particle_name, results in results_532.items():
        peak_stats = {i: {'centers': [], 'widths': [], 'areas': []} for i in range(peaks_532)}
        
        # Collect data for each time point
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i]['centers'].append(peak['center'])
                peak_stats[i]['widths'].append(peak['width'])
                peak_stats[i]['areas'].append(peak['area'])
        
        # Calculate statistics
        particle_stats_532[particle_name] = {}
        for i in range(peaks_532):
            centers = np.array(peak_stats[i]['centers'])
            widths = np.array(peak_stats[i]['widths'])
            areas = np.array(peak_stats[i]['areas'])
            
            particle_stats_532[particle_name][i] = {
                'center_mean': np.mean(centers),
                'center_std': np.std(centers),
                'center_min': np.min(centers),
                'center_max': np.max(centers),
                'width_mean': np.mean(widths),
                'width_std': np.std(widths),
                'area_mean': np.mean(areas),
                'area_std': np.std(areas)
            }
    
    # Get all particle names and sort them
    all_particles = sorted(set(list(particle_stats_820.keys()) + list(particle_stats_532.keys())),
                         key=lambda x: int(x.split('_')[1]))
    
    x_positions = np.arange(len(all_particles))
    
    # Create combined peak position plot
    plt.figure(figsize=(15, 8))
    
    # Colors for 820nm peaks
    colors_820 = plt.cm.Blues(np.linspace(0.5, 0.9, peaks_820))
    
    # Plot 820nm peak positions
    for peak_idx in range(peaks_820):
        means = []
        stds = []
        for name in all_particles:
            if name in particle_stats_820:
                stats = particle_stats_820[name][peak_idx]
                means.append(stats['center_mean'])
                stds.append(stats['center_std'])
            else:
                means.append(np.nan)
                stds.append(np.nan)
        
        means = np.array(means)
        stds = np.array(stds)
        valid_mask = ~np.isnan(means)
        
        plt.errorbar(x_positions[valid_mask], means[valid_mask],
                    yerr=stds[valid_mask],
                    fmt='o', color=colors_820[peak_idx],
                    label=f'820nm Peak {peak_idx+1} ({peak_type_820})',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    # Colors for 532nm peaks
    colors_532 = plt.cm.Oranges(np.linspace(0.5, 0.9, peaks_532))
    
    # Plot 532nm peak positions with square markers
    for peak_idx in range(peaks_532):
        means = []
        stds = []
        for name in all_particles:
            if name in particle_stats_532:
                stats = particle_stats_532[name][peak_idx]
                means.append(stats['center_mean'])
                stds.append(stats['center_std'])
            else:
                means.append(np.nan)
                stds.append(np.nan)
        
        means = np.array(means)
        stds = np.array(stds)
        valid_mask = ~np.isnan(means)
        
        plt.errorbar(x_positions[valid_mask], means[valid_mask],
                    yerr=stds[valid_mask],
                    fmt='s', color=colors_532[peak_idx],  # Square markers for 532nm
                    label=f'532nm Peak {peak_idx+1} ({peak_type_532})',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Position (nm)')
    plt.title(f'Combined Peak Positions from Bayesian Analysis: 820nm ({peaks_820} peaks) and 532nm ({peaks_532} peaks)')
    plt.xticks(x_positions, [name.split('_')[1] for name in all_particles])
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # Create combined peak width plot
    plt.figure(figsize=(15, 8))
    
    # Plot 820nm peak widths
    for peak_idx in range(peaks_820):
        means = []
        stds = []
        for name in all_particles:
            if name in particle_stats_820:
                stats = particle_stats_820[name][peak_idx]
                means.append(stats['width_mean'])
                stds.append(stats['width_std'])
            else:
                means.append(np.nan)
                stds.append(np.nan)
        
        means = np.array(means)
        stds = np.array(stds)
        valid_mask = ~np.isnan(means)
        
        plt.errorbar(x_positions[valid_mask], means[valid_mask],
                    yerr=stds[valid_mask],
                    fmt='o', color=colors_820[peak_idx],
                    label=f'820nm Peak {peak_idx+1} ({peak_type_820})',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    # Plot 532nm peak widths
    for peak_idx in range(peaks_532):
        means = []
        stds = []
        for name in all_particles:
            if name in particle_stats_532:
                stats = particle_stats_532[name][peak_idx]
                means.append(stats['width_mean'])
                stds.append(stats['width_std'])
            else:
                means.append(np.nan)
                stds.append(np.nan)
        
        means = np.array(means)
        stds = np.array(stds)
        valid_mask = ~np.isnan(means)
        
        plt.errorbar(x_positions[valid_mask], means[valid_mask],
                    yerr=stds[valid_mask],
                    fmt='s', color=colors_532[peak_idx],
                    label=f'532nm Peak {peak_idx+1} ({peak_type_532})',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Width (nm)')
    plt.title(f'Combined Peak Widths from Bayesian Analysis: 820nm ({peaks_820} peaks) and 532nm ({peaks_532} peaks)')
    plt.xticks(x_positions, [name.split('_')[1] for name in all_particles])
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # Print combined statistics
    print("\nCombined peak statistics from Bayesian analysis:")
    print("-" * 70)
    for particle_name in all_particles:
        print(f"\n{particle_name}:")
        if particle_name in particle_stats_820:
            print(f"  820nm peaks ({peak_type_820}):")
            for peak_idx in range(peaks_820):
                stats = particle_stats_820[particle_name][peak_idx]
                print(f"    Peak {peak_idx+1}: {stats['center_mean']:.2f} ± {stats['center_std']:.2f} nm, "
                      f"width: {stats['width_mean']:.2f} ± {stats['width_std']:.2f} nm")
        if particle_name in particle_stats_532:
            print(f"  532nm peaks ({peak_type_532}):")
            for peak_idx in range(peaks_532):
                stats = particle_stats_532[particle_name][peak_idx]
                print(f"    Peak {peak_idx+1}: {stats['center_mean']:.2f} ± {stats['center_std']:.2f} nm, "
                      f"width: {stats['width_mean']:.2f} ± {stats['width_std']:.2f} nm")

def analyze_both_wavelengths_bayesian(particles, 
                              peaks_820=3, 
                              peaks_532=3, 
                              peak_type_820='gaussian',
                              peak_type_532='gaussian',
                              plot_fits=True):
    """
    Analyze both 820nm and 532nm data using Bayesian peak fitting
    
    Parameters:
    -----------
    particles : dict
        Dictionary containing all particle data
    peaks_820 : int
        Number of peaks for 820nm data
    peaks_532 : int
        Number of peaks for 532nm data
    peak_type_820 : str
        Peak type for 820nm ('gaussian' or 'lorentzian')
    peak_type_532 : str
        Peak type for 532nm ('gaussian' or 'lorentzian')
    plot_fits : bool
        Whether to display fitting plots
        
    Returns:
    --------
    tuple
        Tuple containing results for 820nm and 532nm data
    """
    # First analyze 820nm data
    print("=" * 50)
    print(f"Analyzing 820nm data with {peaks_820} {peak_type_820} peaks using Bayesian approach")
    print("=" * 50)
    
    results_820 = analyze_kinetics_bayesian(
        particles,
        use_820=True,
        n_peaks=peaks_820,
        peak_type=peak_type_820,
        plot_fits=plot_fits
    )
    
    # Get filtered particle list based on 820nm results
    filtered_particles = list(results_820.keys())
    
    # Then analyze 532nm data with the same filtered particle list
    print("\n" + "=" * 50)
    print(f"Analyzing 532nm data with {peaks_532} {peak_type_532} peaks using Bayesian approach")
    print("=" * 50)
    
    # Create temporary filtered particle dictionary to pass to the analyzer
    filtered_particle_dict = {name: particles[name] for name in filtered_particles if name in particles}
    
    results_532 = analyze_kinetics_bayesian(
        filtered_particle_dict,
        use_820=False,
        n_peaks=peaks_532,
        peak_type=peak_type_532,
        plot_fits=plot_fits
    )
    
    # Plot combined results
    plot_combined_bayesian_results(results_820, results_532, 
                                peaks_820, peaks_532,
                                peak_type_820, peak_type_532)
    
    return results_820, results_532




#%%
def main():
    # 设置文件路径
    file_path = "2024-09-09_PROVA.h5"  # 主数据文件
    bg_file_path = "2024-09-09_PROVA.h5"  # 背景数据文件
    
    # 加载和处理数据
    particles_data = load_and_process_data(
        file_path=file_path,
        bg_file_path=bg_file_path,
        particle_range=(601, 957)  # 设置要分析的粒子范围
    )
    
    
    # 绘制热图
    #plot_kinetics_heatmap(particles_data)
    
    plot_average_temporal_evolution(particles_data, normalize=True)

    results = analyze_df_pl_correlation(
        particles_data,
        target_wl=820,  # 目标波长
        peak_window=40,  # 搜索窗口范围（±nm）
        min_prominence=0.2,  # 最小峰高度差
        save_path="analysis_results.png"  # 可选的保存路径
    )

    results_820, results_532 = analyze_both_wavelengths_bayesian(
    particles_data,
    peaks_820=3,        # Number of peaks for 820nm data
    peaks_532=3,        # Number of peaks for 532nm data
    peak_type_820='gaussian',  # 'gaussian' or 'lorentzian'
    peak_type_532='gaussian',  # 'gaussian' or 'lorentzian'
    plot_fits=True      # Whether to show fit plots
)



if __name__ == "__main__":
    main()
    
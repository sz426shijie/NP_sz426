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
def plot_simple_peak_ratios(results_820, results_532, ratio_type='area', time_index=0, save_path=None):
    """
    创建一个简化的散点图，用于比较所有粒子在820nm和532nm激发下的峰比例
    
    Parameters:
    -----------
    results_820 : dict
        820nm拟合结果
    results_532 : dict
        532nm拟合结果
    ratio_type : str
        要比较的比例类型: 'area'、'amplitude' 或 'width'
    time_index : int
        要使用的时间点索引，默认使用第一个时间点(0)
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
    all_particles_820 = sorted(results_820.keys(), key=lambda x: int(x.split('_')[1]))
    all_particles_532 = sorted(results_532.keys(), key=lambda x: int(x.split('_')[1]))
    
    # 定义比例类型的标签
    ratio_labels = {
        'area': 'Area',
        'amplitude': 'Amplitude',
        'width': 'width'
    }
    
    # 收集所有可能的比例组合
    # 为了简化，我们只考虑相邻峰之间的比例和首尾峰的比例
    ratios_820 = {}  # 格式：{ratio_name: [ratio_values_for_particles]}
    ratios_532 = {}
    
    # 处理820nm数据
    for particle_name in all_particles_820:
        # 检查时间点是否在范围内
        if time_index >= len(results_820[particle_name]):
            continue
            
        # 获取峰数据
        peaks = results_820[particle_name][time_index]['peaks']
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
        # 检查时间点是否在范围内
        if time_index >= len(results_532[particle_name]):
            continue
            
        # 获取峰数据
        peaks = results_532[particle_name][time_index]['peaks']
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
    plt.suptitle(f'{ratio_labels.get(ratio_type, ratio_type.capitalize())}ratio comparision: 820nm vs 532nm', 
                fontsize=12)
    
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
                     label=f'532nm')
            
            # 添加均值线
            mean_532 = np.mean(data_532)
            ax.axhline(mean_532, color=color_532, linestyle='--', alpha=0.7)
        
        # 设置轴标签和标题
        ax.set_xlabel('exitation wavelength')
        ax.set_ylabel(f'{ratio_labels.get(ratio_type, ratio_type.capitalize())} ratio')
        ax.set_title(f'{ratio_name}')
        
        # 设置x轴刻度
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['820nm', '532nm'])
        
        # 添加图例
        ax.legend()
        
        
        # 计算统计量
        if data_820 and data_532:
            # 计算p值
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
            if data_820 and data_532:
                stats_text = f"p value: {p_value:.3f}"
                ax.text(0.5, 0.02, stats_text, transform=ax.transAxes,
                      ha='center', va='bottom',
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    # 移除多余的子图
    for i in range(n_ratios, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)  # 为总标题腾出空间
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # 打印统计数据
    print(f"\n{ratio_labels.get(ratio_type, ratio_type.capitalize())}比例统计数据:")
    print("-" * 50)
    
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


def plot_comprehensive_peak_ratios(results_820, results_532, ratio_types=None, time_indices=None):
    """
    为多种比例类型和时间点绘制综合比较图
    
    Parameters:
    -----------
    results_820 : dict
        820nm拟合结果
    results_532 : dict
        532nm拟合结果
    ratio_types : list, optional
        要分析的比例类型列表, 默认为['area', 'amplitude']
    time_indices : list, optional
        要分析的时间点索引列表, 默认为[0, -1] (第一个和最后一个)
    """
    if ratio_types is None:
        ratio_types = ['area', 'amplitude']
    
    if time_indices is None:
        time_indices = [0, -1]  # 第一个和最后一个时间点
    
    # 定义时间点的标签
    time_labels = {
        0: "初始",
        -1: "最终"
    }
    
    # 为每种比例类型和每个时间点创建散点图
    for ratio_type in ratio_types:
        for time_idx in time_indices:
            time_label = time_labels.get(time_idx, f"时间点{time_idx}")
            print(f"\n{'-'*50}")
            print(f"分析 {ratio_type} 比例 - {time_label}时间点")
            print(f"{'-'*50}")
            
            # 确定保存路径
            save_path = f"{ratio_type}_ratio_{time_label}.png"
            
            # 创建散点图
            plot_simple_peak_ratios(results_820, results_532, 
                                  ratio_type=ratio_type, 
                                  time_index=time_idx,
                                  save_path=save_path)

#%%
def analyze_results_by_df_bins(particles_data, results_820, results_532, 
                             bin_width=20, bin_threshold=3, plot_results=True, bin_threshold_820 = 3):
    """
    根据暗场光谱特性对现有PL分析结果进行分组和比较
    
    Parameters:
    -----------
    particles_data : dict
        从load_and_process_data函数加载的粒子数据
    results_820 : dict
        820nm PL分析结果
    results_532 : dict
        532nm PL分析结果
    bin_width : float
        暗场光谱bin的宽度（nm）
    bin_threshold : int
        每个bin中最少粒子数
    plot_results : bool
        是否绘制结果图
    
    Returns:
    --------
    dict
        按暗场光谱区间分组的PL分析结果
    """
    print("\n根据暗场光谱特性对PL分析结果进行分组...")
    
    # 1. 从粒子数据中提取暗场峰位置
    df_peaks = {}
    for particle_name, data in particles_data.items():
        if ('df_before_spec' in data and data['df_before_spec'] is not None and 
            'df_wl' in data and data['df_wl'] is not None):
            # 寻找暗场光谱的峰
            df_spec = data['df_before_spec']
            df_wl = data['df_wl']
            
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
                df_spec = particles_data[name]['df_before_spec']
                if df_spec is not None:
                    bins[bin_key]['df_spectra'].append(df_spec)
                    if bins[bin_key]['df_wl'] is None:
                        bins[bin_key]['df_wl'] = particles_data[name]['df_wl']
                
                # 收集现有PL分析结果
                if name in results_820:
                    bins[bin_key]['results_820'][name] = results_820[name]
                
                if name in results_532:
                    bins[bin_key]['results_532'][name] = results_532[name]
    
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
    
    # 5. 收集每个bin的平均PL光谱和峰参数
    for bin_key, bin_data in valid_bins.items():
        # 收集此bin中的PL光谱数据
        pl_spectra_820 = []
        pl_wavelengths_820 = None
        pl_spectra_532 = []
        pl_wavelengths_532 = None
        
        # 提取峰参数
        peak_positions_820 = [[] for _ in range(10)]  # 假设最多10个峰
        peak_positions_532 = [[] for _ in range(10)]
        peak_areas_820 = [[] for _ in range(10)]
        peak_areas_532 = [[] for _ in range(10)]
        peak_widths_820 = [[] for _ in range(10)]
        peak_widths_532 = [[] for _ in range(10)]
        
        # 处理820nm结果
        for name, time_points in bin_data['results_820'].items():
            if time_points and len(time_points) > 0:
                # 收集光谱数据（使用第一个时间点）
                if ('kinetics_820' in particles_data[name] and 
                    particles_data[name]['kinetics_820'] is not None and 
                    len(particles_data[name]['kinetics_820']) > 0):
                    pl_spectra_820.append(particles_data[name]['kinetics_820'][0])
                    if pl_wavelengths_820 is None:
                        pl_wavelengths_820 = particles_data[name]['kinetics_820_wavelengths']
                
                # 收集峰参数（使用第一个时间点）
                for i, peak in enumerate(time_points[0]['peaks']):
                    peak_positions_820[i].append(peak['center'])
                    peak_areas_820[i].append(peak['area'])
                    peak_widths_820[i].append(peak['width'])
        
        # 处理532nm结果
        for name, time_points in bin_data['results_532'].items():
            if time_points and len(time_points) > 0:
                # 收集光谱数据（使用第一个时间点）
                if ('kinetics_532' in particles_data[name] and 
                    particles_data[name]['kinetics_532'] is not None and 
                    len(particles_data[name]['kinetics_532']) > 0):
                    pl_spectra_532.append(particles_data[name]['kinetics_532'][0])
                    if pl_wavelengths_532 is None:
                        pl_wavelengths_532 = particles_data[name]['kinetics_532_wavelengths']
                
                # 收集峰参数（使用第一个时间点）
                for i, peak in enumerate(time_points[0]['peaks']):
                    peak_positions_532[i].append(peak['center'])
                    peak_areas_532[i].append(peak['area'])
                    peak_widths_532[i].append(peak['width'])
        
        # 计算平均PL光谱
        if pl_spectra_820:
            bin_data['avg_pl_820'] = np.mean(pl_spectra_820, axis=0)
            bin_data['pl_wavelengths_820'] = pl_wavelengths_820
        else:
            bin_data['avg_pl_820'] = None
            bin_data['pl_wavelengths_820'] = None
            
        if pl_spectra_532:
            bin_data['avg_pl_532'] = np.mean(pl_spectra_532, axis=0)
            bin_data['pl_wavelengths_532'] = pl_wavelengths_532
        else:
            bin_data['avg_pl_532'] = None
            bin_data['pl_wavelengths_532'] = None
        
        # 计算平均峰参数
        bin_data['peak_stats_820'] = []
        for i in range(len(peak_positions_820)):
            if peak_positions_820[i]:
                bin_data['peak_stats_820'].append({
                    'position': {
                        'mean': np.mean(peak_positions_820[i]),
                        'std': np.std(peak_positions_820[i])
                    },
                    'area': {
                        'mean': np.mean(peak_areas_820[i]),
                        'std': np.std(peak_areas_820[i])
                    },
                    'width': {
                        'mean': np.mean(peak_widths_820[i]),
                        'std': np.std(peak_widths_820[i])
                    }
                })
            else:
                break
                
        bin_data['peak_stats_532'] = []
        for i in range(len(peak_positions_532)):
            if peak_positions_532[i]:
                bin_data['peak_stats_532'].append({
                    'position': {
                        'mean': np.mean(peak_positions_532[i]),
                        'std': np.std(peak_positions_532[i])
                    },
                    'area': {
                        'mean': np.mean(peak_areas_532[i]),
                        'std': np.std(peak_areas_532[i])
                    },
                    'width': {
                        'mean': np.mean(peak_widths_532[i]),
                        'std': np.std(peak_widths_532[i])
                    }
                })
            else:
                break
        
        # 计算峰面积比
        if len(bin_data['peak_stats_820']) >= 2:
            area_ratios = []
            for i, time_points in bin_data['results_820'].items():
                if time_points and len(time_points) > 0 and len(time_points[0]['peaks']) >= 2:
                    ratio = time_points[0]['peaks'][0]['area'] / time_points[0]['peaks'][1]['area']
                    area_ratios.append(ratio)
            
            if area_ratios:
                bin_data['area_ratio_820'] = {
                    'mean': np.mean(area_ratios),
                    'std': np.std(area_ratios)
                }
        
        if len(bin_data['peak_stats_532']) >= 2:
            area_ratios = []
            for i, time_points in bin_data['results_532'].items():
                if time_points and len(time_points) > 0 and len(time_points[0]['peaks']) >= 2:
                    ratio = time_points[0]['peaks'][0]['area'] / time_points[0]['peaks'][1]['area']
                    area_ratios.append(ratio)
            
            if area_ratios:
                bin_data['area_ratio_532'] = {
                    'mean': np.mean(area_ratios),
                    'std': np.std(area_ratios)
                }
    
    # 6. 绘制结果 (如果请求)
    if plot_results:
        plot_results_by_df_bins(valid_bins)
    
    return valid_bins

def plot_results_by_df_bins(bins_data):
    """绘制按暗场光谱分组的PL分析结果"""
    # 排序bins
    sorted_bins = sorted(bins_data.items(), key=lambda x: x[1]['center'])
    bin_labels = [bin_key.split('_')[2] for bin_key, _ in sorted_bins]
    
    # 设置颜色映射
    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=min(data['center'] for _, data in sorted_bins),
                       vmax=max(data['center'] for _, data in sorted_bins))
    
    # 创建包含三个共享x轴的子图的图形
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    
    # 1. 绘制平均暗场光谱 (顶部子图)
    ax1 = axes[0]
    for bin_key, data in sorted_bins:
        if data['avg_df_spectrum'] is not None and data['df_wl'] is not None:
            color = cmap(norm(data['center']))
            ax1.plot(data['df_wl'], data['avg_df_spectrum'], 
                   color=color, label=f"{bin_key}")
    
    ax1.set_ylabel('Scattering intensity (%)')
    ax1.set_title('Avg DF Spec of Each Bin')
    ax1.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. 绘制平均PL光谱 (820nm) (中间子图)
    ax2 = axes[1]
    for bin_key, data in sorted_bins:
        if data['avg_pl_820'] is not None and data['pl_wavelengths_820'] is not None:
            color = cmap(norm(data['center']))
            ax2.plot(data['pl_wavelengths_820'], reduceNoise(data['avg_pl_820'],factor=10,cutoff=500), 
                   color=color)
    
    ax2.set_ylabel('PL intensity (cts/mW/s)')
    ax2.set_title('DF Bins vs 820nm PL')
    ax2.grid(True, alpha=0.3)
    
    # 3. 绘制平均PL光谱 (532nm) (底部子图)
    ax3 = axes[2]
    for bin_key, data in sorted_bins:
        if data['avg_pl_532'] is not None and data['pl_wavelengths_532'] is not None:
            color = cmap(norm(data['center']))
            ax3.plot(data['pl_wavelengths_532'], data['avg_pl_532'], 
                   color=color)
    
    ax3.set_xlabel('Wavelength (nm)')
    ax3.set_ylabel('PL intensity (cts/mW/s)')
    ax3.set_xlim(500, 900)
    ax3.set_title('DF Bins vs 532nm PL')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 保持原有的其他图表 (4, 5, 6)
    # 4. 绘制峰位置随暗场峰位置的变化
    plt.figure(figsize=(12, 8))
    x = np.arange(len(bin_labels))
    width = 0.35
    
    # 绘制DF峰位置
    #df_centers = [data['center'] for _, data in sorted_bins]
    #plt.plot(x, df_centers, 'k--', marker='o', label='Dark field position')
    
    # 绘制每个bin的820nm PL峰位置
    for peak_idx in range(3):  # 假设最多3个峰
        peak_pos = []
        peak_err = []
        
        for _, data in sorted_bins:
            if ('peak_stats_820' in data and len(data['peak_stats_820']) > peak_idx):
                peak_pos.append(data['peak_stats_820'][peak_idx]['position']['mean'])
                peak_err.append(data['peak_stats_820'][peak_idx]['position']['std'])
            else:
                peak_pos.append(np.nan)
                peak_err.append(np.nan)
        
        plt.errorbar(x - width/3 + peak_idx*width/3, peak_pos, yerr=peak_err, 
                   fmt='o-', capsize=5, label=f'820nm peak {peak_idx+1}')
    
    # 绘制每个bin的532nm PL峰位置
    for peak_idx in range(3):  # 假设最多3个峰
        peak_pos = []
        peak_err = []
        
        for _, data in sorted_bins:
            if ('peak_stats_532' in data and len(data['peak_stats_532']) > peak_idx):
                peak_pos.append(data['peak_stats_532'][peak_idx]['position']['mean'])
                peak_err.append(data['peak_stats_532'][peak_idx]['position']['std'])
            else:
                peak_pos.append(np.nan)
                peak_err.append(np.nan)
        
        plt.errorbar(x + width/3 + peak_idx*width/3, peak_pos, yerr=peak_err, 
                   fmt='s-', capsize=5, label=f'532nm peak {peak_idx+1}')
    
    plt.xlabel('Darkfield bins')
    plt.ylabel('Peak position (nm)')
    plt.title('Darkfield bins vs Peak position')
    plt.xticks(x, bin_labels)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # 5. 绘制峰面积比随暗场峰位置的变化
    plt.figure(figsize=(12, 6))
    
    # 提取峰面积比数据
    area_ratio_820 = []
    area_ratio_err_820 = []
    area_ratio_532 = []
    area_ratio_err_532 = []
    
    for _, data in sorted_bins:
        if 'area_ratio_820' in data:
            area_ratio_820.append(data['area_ratio_820']['mean'])
            area_ratio_err_820.append(data['area_ratio_820']['std'])
        else:
            area_ratio_820.append(np.nan)
            area_ratio_err_820.append(np.nan)
        
        if 'area_ratio_532' in data:
            area_ratio_532.append(data['area_ratio_532']['mean'])
            area_ratio_err_532.append(data['area_ratio_532']['std'])
        else:
            area_ratio_532.append(np.nan)
            area_ratio_err_532.append(np.nan)
    
    plt.errorbar(x - width/2, area_ratio_820, yerr=area_ratio_err_820, 
               fmt='o-', capsize=5, label='820nm P1/P2 area ratio')
    plt.errorbar(x + width/2, area_ratio_532, yerr=area_ratio_err_532, 
               fmt='s-', capsize=5, label='532nm P1/P2 area ratio')
    
    plt.xlabel('Dark field bins')
    plt.ylabel('Peak area ratio (P1/P2)')
    plt.title('Dark field bins comparision with Peak area ratio')
    plt.xticks(x, bin_labels)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    # 6. 绘制峰宽随暗场峰位置的变化
    plt.figure(figsize=(12, 6))
    
    # 绘制第一个峰的宽度
    width_820 = []
    width_err_820 = []
    width_532 = []
    width_err_532 = []
    
    for _, data in sorted_bins:
        if 'peak_stats_820' in data and len(data['peak_stats_820']) > 0:
            width_820.append(data['peak_stats_820'][0]['width']['mean'])
            width_err_820.append(data['peak_stats_820'][0]['width']['std'])
        else:
            width_820.append(np.nan)
            width_err_820.append(np.nan)
        
        if 'peak_stats_532' in data and len(data['peak_stats_532']) > 0:
            width_532.append(data['peak_stats_532'][0]['width']['mean'])
            width_err_532.append(data['peak_stats_532'][0]['width']['std'])
        else:
            width_532.append(np.nan)
            width_err_532.append(np.nan)
    
    plt.errorbar(x - width/2, width_820, yerr=width_err_820, 
               fmt='o-', capsize=5, label='820nm first peak width')
    plt.errorbar(x + width/2, width_532, yerr=width_err_532, 
               fmt='s-', capsize=5, label='532nm first peak width')
    
    plt.xlabel('Darkfield bins')
    plt.ylabel('Peak width (nm)')
    plt.title('Different DF comparision with Peak width')
    plt.xticks(x, bin_labels)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
#%%


file_path = "2024-09-09_PROVA.h5"  # 主数据文件
bg_file_path = "2024-09-09_PROVA.h5"  # 背景数据文件

# 加载和处理数据
particles_data = load_and_process_data(
    file_path=file_path,
    bg_file_path=bg_file_path,
    particle_range=(510, 950)  # 设置要分析的粒子范围
)


# 绘制热图
#plot_kinetics_heatmap(particles_data)

plot_average_temporal_evolution(particles_data, normalize=True)

results = analyze_df_pl_correlation(
    particles_data,
    target_wl=820,  # 目标波长
    peak_window=40,  # 搜索窗口范围（±nm）
    min_prominence=0.2,  # 最小峰高度差
    save_path="analysis_results.png"  
)

results_820, results_532 = analyze_both_wavelengths_flexible(   
    particles_data, 
    peaks_820=3, 
    peaks_532=3,  # Changed from peak_type_532=3 to peaks_532=3
    peak_type_820='lorentzian', 
    peak_type_532='lorentzian',
    #width_820=5.0,width_532=6.0,
    centers_820=[625,635,645], 
    centers_532=None,
    shared_width_820=False,
    width_820=[6.0, 6.0, 6.0],  # Individual widths for 3 peaks
    shared_width_532=False,
    width_532=[6, 6, 6],  # Individual widths for 3 peaks
    plot_fits=False,
    compare_ratios=True        
)


plot_simple_peak_ratios(results_820, results_532, ratio_type='area', time_index=0, save_path=None)
#%%
valid_bins = analyze_results_by_df_bins(particles_data, results_820, results_532, 
                             bin_width=20, bin_threshold=10, plot_results=True, bin_threshold_820=5)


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



#%% Peak Fitting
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

def analyze_kinetics_820_with_fitting(particles, integration_range=(600, 675), 
                                  target_width=6.0, width_range=2.0,
                                  noise_threshold=0.4, plot_fits=True,
                                  intensity_threshold=None, auto_threshold_percentile=50):
    """
    分析820nm PL光谱并进行三峰拟合
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    integration_range : tuple
        积分范围，默认(600, 675)
    target_width : float
        目标峰宽（nm）
    width_range : float
        允许的峰宽变化范围
    noise_threshold : float
        噪声阈值
    plot_fits : bool
        是否显示拟合图
    intensity_threshold : float, optional
        PL强度阈值，低于此值的粒子将被忽略
    auto_threshold_percentile : float
        如果intensity_threshold为None，使用所有粒子初始强度的百分位数作为阈值
    """
    def fit_all_times(wavelengths, spectra, shared_width):
        """对所有时间点的光谱进行三峰拟合"""
        total_residual = 0
        all_fits = []
        
        for spectrum in spectra:
            # 归一化光谱
            spectrum_norm = spectrum / np.max(spectrum)
            
            # 获取最大强度位置作为参考
            max_intensity_idx = np.argmax(spectrum_norm)
            center_wavelength = wavelengths[max_intensity_idx]
            
            # 设置初始参数（三峰）
            initial_params = [
                0.6, center_wavelength - 8,  # peak 1
                1.0, center_wavelength,      # peak 2
                0.6, center_wavelength + 8   # peak 3
            ]
            
            # 设置参数边界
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
                    return multi_gaussian_shared_width(x, shared_width, *params)
                
                # 执行拟合
                popt, _ = curve_fit(fitting_function, wavelengths, spectrum_norm,
                                  p0=initial_params,
                                  bounds=(lower_bounds, upper_bounds))
                
                # 计算拟合结果和残差
                fit_result = fitting_function(wavelengths, *popt)
                residual = np.sum((spectrum_norm - fit_result)**2)
                total_residual += residual
                
                all_fits.append((popt, fit_result))
                
            except RuntimeError:
                return float('inf'), None
        
        # 添加偏离目标峰宽的惩罚项
        width_penalty = ((shared_width - target_width) / width_range) ** 2
        total_residual = total_residual * (1 + width_penalty)
        
        return total_residual, all_fits

    # 如果没有提供阈值，计算自动阈值
    if intensity_threshold is None:
        initial_intensities = []
        for particle_name, data in particles.items():
            if 'kinetics_820' not in data or data['kinetics_820'] is None:
                continue
            kinetics_data = data['kinetics_820']
            wavelengths = data['kinetics_820_wavelengths']
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                                integration_range[0], integration_range[1])
            initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")

    filtered_out_particles = []
    all_results = {}
    valid_particle_count = 0
    total_particle_count = 0
    
    for particle_name, data in particles.items():
        total_particle_count += 1
        print(f"\nProcessing {particle_name}")
        
        if 'kinetics_820' not in data or data['kinetics_820'] is None:
            print("No kinetics data found")
            continue
        
        kinetics_data = data['kinetics_820']
        wavelengths = data['kinetics_820_wavelengths']
        int_time = data['kinetics_820_int_time']
        
        # 检查初始PL强度
        initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                            integration_range[0], integration_range[1])
        if intensity_threshold is not None and initial_intensity < intensity_threshold:
            filtered_out_particles.append((particle_name, initial_intensity))
            print(f"Skipping due to low initial intensity: {initial_intensity:.2e}")
            continue
            
        # 应用波长范围筛选
        mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
        wl_filtered = wavelengths[mask]
        
        # 检查最大强度是否超过噪声阈值
        max_pl_intensity = max([np.max(spec[mask]) for spec in kinetics_data])
        if max_pl_intensity <= noise_threshold:
            print(f"Skipping: Max PL intensity ({max_pl_intensity:.3f}) below threshold")
            continue
            
        valid_particle_count += 1
        
        # 准备用于拟合的数据
        spectra_for_fitting = [spec[mask] for spec in kinetics_data]
        
        # 寻找最优峰宽
        width_values = np.linspace(target_width - width_range, 
                                 target_width + width_range, 
                                 41)
        
        best_width = target_width
        best_residual = float('inf')
        best_fits = None
        
        for width in width_values:
            residual, fits = fit_all_times(wl_filtered, spectra_for_fitting, width)
            if residual < best_residual:
                best_residual = residual
                best_width = width
                best_fits = fits
        
        print(f"Optimal width: {best_width:.1f} nm")
        
        # 处理拟合结果
        particle_results = []
        time_points = np.arange(1, len(kinetics_data) + 1) * int_time
        
        for time_idx, ((popt, fit_result), time) in enumerate(zip(best_fits, time_points)):
            # 归一化强度用于绘图
            intensity_norm = spectra_for_fitting[time_idx] / np.max(spectra_for_fitting[time_idx])
            
            # 计算R方
            residuals = intensity_norm - fit_result
            r_squared = 1 - np.sum(residuals**2) / np.sum((intensity_norm - np.mean(intensity_norm))**2)
            
            # 整理峰的信息并按中心波长排序
            peaks_info = []
            for i in range(0, len(popt), 2):
                peaks_info.append({
                    'amplitude': popt[i],
                    'center': popt[i+1],
                    'width': best_width,
                    'area': popt[i] * best_width * np.sqrt(2*np.pi)
                })
            
            # 按中心波长排序
            peaks_info.sort(key=lambda x: x['center'])
            
            results = {
                'time': time,
                'peaks': peaks_info,
                'shared_width': best_width,
                'r_squared': r_squared,
                'fitted_curve': fit_result
            }
            
            particle_results.append(results)
            
            if plot_fits:
                plt.figure(figsize=(10, 6))
                plt.plot(wl_filtered, intensity_norm, 'b-', label='Data')
                plt.plot(wl_filtered, fit_result, 'r--', label='Total Fit')
                
                for i, peak in enumerate(peaks_info):
                    single_gaussian = gaussian(wl_filtered, 
                                            peak['amplitude'],
                                            peak['center'],
                                            peak['width'])
                    plt.plot(wl_filtered, single_gaussian, '--',
                            label=f'Peak {i+1}: {peak["center"]:.1f}nm')
                
                plt.xlabel('Wavelength (nm)')
                plt.ylabel('Normalized PL Intensity')
                plt.title(f'{particle_name} - Time: {time:.1f}s\n'
                         f'R² = {r_squared:.3f}, Width = {best_width:.1f}nm')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()
                
                # 打印结果
                print(f"\nTime: {time:.1f}s")
                print("-" * 30)
                for i, peak in enumerate(peaks_info):
                    print(f"Peak {i+1}:")
                    print(f"  Center: {peak['center']:.1f} nm")
                    print(f"  Relative Area: {peak['area']:.3f}")
                print(f"R-squared: {r_squared:.3f}")
        
        all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")
    if filtered_out_particles:
        print("\nFiltered out particles due to low intensity:")
        for name, intensity in filtered_out_particles:
            print(f"{name}: {intensity:.2e}")

    # 收集每个粒子的峰位置统计
    if all_results:
        particle_stats = {}
        for particle_name, results in all_results.items():
            peak_stats = {i: [] for i in range(3)}  # 3个峰的统计
            
            # 收集每个峰在所有时间点的位置
            for time_point in results:
                for i, peak in enumerate(time_point['peaks']):
                    peak_stats[i].append(peak['center'])
            
            # 计算统计量
            particle_stats[particle_name] = {
                i: {
                    'mean': np.mean(positions),
                    'min': np.min(positions),
                    'max': np.max(positions)
                } for i, positions in peak_stats.items()
            }
        
        # 准备绘图数据
        particle_names = sorted(particle_stats.keys(), 
                              key=lambda x: int(x.split('_')[1]))  # 按编号排序
        x_positions = np.arange(len(particle_names))
        colors = ['b', 'g', 'r']
        
        plt.figure(figsize=(15, 8))
        
        # 绘制每个峰的统计信息
        for peak_idx in range(3):
            means = [particle_stats[name][peak_idx]['mean'] for name in particle_names]
            mins = [particle_stats[name][peak_idx]['min'] for name in particle_names]
            maxs = [particle_stats[name][peak_idx]['max'] for name in particle_names]
            
            plt.errorbar(x_positions, means,
                        yerr=[np.array(means) - np.array(mins), 
                              np.array(maxs) - np.array(means)],
                        fmt='o', color=colors[peak_idx],
                        label=f'Peak {peak_idx+1}',
                        capsize=5, markersize=8,
                        alpha=0.7)
        
        plt.xlabel('Particle')
        plt.ylabel('Peak Position (nm)')
        plt.title('820nm Peak Positions Distribution Across Particles')
        plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 打印详细统计数据
        print("\nPeak position statistics for each particle (820nm):")
        print("-" * 60)
        for particle_name in particle_names:
            print(f"\n{particle_name}:")
            for peak_idx in range(3):
                stats = particle_stats[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        
        plt.show()
    
    return all_results




def analyze_kinetics_532_with_fitting(particles, integration_range=(550, 625), 
                                  target_width=6.0, width_range=2.0,
                                  noise_threshold=0.4, plot_fits=True,
                                  intensity_threshold=None, auto_threshold_percentile=50):
    """
    分析532nm PL光谱并进行双峰拟合
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    integration_range : tuple
        积分范围，默认(550, 625)
    target_width : float
        目标峰宽（nm）
    width_range : float
        允许的峰宽变化范围
    noise_threshold : float
        噪声阈值
    plot_fits : bool
        是否显示拟合图
    intensity_threshold : float, optional
        PL强度阈值，低于此值的粒子将被忽略
    auto_threshold_percentile : float
        如果intensity_threshold为None，使用所有粒子初始强度的百分位数作为阈值
    """
    def fit_all_times(wavelengths, spectra, shared_width):
        """对所有时间点的光谱进行双峰拟合"""
        total_residual = 0
        all_fits = []
        
        for spectrum in spectra:
            # 归一化光谱
            spectrum_norm = spectrum / np.max(spectrum)
            
            # 获取最大强度位置作为参考
            max_intensity_idx = np.argmax(spectrum_norm)
            center_wavelength = wavelengths[max_intensity_idx]
            
            # 设置初始参数（双峰）
            initial_params = [
                0.8, center_wavelength - 5,  # peak 1
                1.0, center_wavelength + 5   # peak 2
            ]
            
            # 设置参数边界
            lower_bounds = [
                0.1, center_wavelength - 15,  # peak 1
                0.1, center_wavelength       # peak 2
            ]
            
            upper_bounds = [
                2.0, center_wavelength,      # peak 1
                2.0, center_wavelength + 15  # peak 2
            ]
            
            try:
                def fitting_function(x, *params):
                    return multi_gaussian_shared_width(x, shared_width, *params)
                
                # 执行拟合
                popt, _ = curve_fit(fitting_function, wavelengths, spectrum_norm,
                                  p0=initial_params,
                                  bounds=(lower_bounds, upper_bounds))
                
                # 计算拟合结果和残差
                fit_result = fitting_function(wavelengths, *popt)
                residual = np.sum((spectrum_norm - fit_result)**2)
                total_residual += residual
                
                all_fits.append((popt, fit_result))
                
            except RuntimeError:
                return float('inf'), None
        
        # 添加偏离目标峰宽的惩罚项
        width_penalty = ((shared_width - target_width) / width_range) ** 2
        total_residual = total_residual * (1 + width_penalty)
        
        return total_residual, all_fits

    # 如果没有提供阈值，计算自动阈值
    if intensity_threshold is None:
        initial_intensities = []
        for particle_name, data in particles.items():
            if 'kinetics_532' not in data or data['kinetics_532'] is None:
                continue
            kinetics_data = data['kinetics_532']
            wavelengths = data['kinetics_532_wavelengths']
            initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                                integration_range[0], integration_range[1])
            initial_intensities.append(initial_intensity)
        
        if initial_intensities:
            intensity_threshold = np.percentile(initial_intensities, auto_threshold_percentile)
            print(f"Auto-calculated intensity threshold: {intensity_threshold:.2e}")

    filtered_out_particles = []
    all_results = {}
    valid_particle_count = 0
    total_particle_count = 0
    
    for particle_name, data in particles.items():
        total_particle_count += 1
        print(f"\nProcessing {particle_name}")
        
        if 'kinetics_532' not in data or data['kinetics_532'] is None:
            print("No 532nm kinetics data found")
            continue
        
        kinetics_data = data['kinetics_532']
        wavelengths = data['kinetics_532_wavelengths']
        int_time = data['kinetics_532_int_time']
        
        # 检查初始PL强度
        initial_intensity = integrate_spectrum(kinetics_data[0], wavelengths,
                                            integration_range[0], integration_range[1])
        if intensity_threshold is not None and initial_intensity < intensity_threshold:
            filtered_out_particles.append((particle_name, initial_intensity))
            print(f"Skipping due to low initial intensity: {initial_intensity:.2e}")
            continue
            
        # 应用波长范围筛选
        mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
        wl_filtered = wavelengths[mask]
        
        # 检查最大强度是否超过噪声阈值
        max_pl_intensity = max([np.max(spec[mask]) for spec in kinetics_data])
        if max_pl_intensity <= noise_threshold:
            print(f"Skipping: Max PL intensity ({max_pl_intensity:.3f}) below threshold")
            continue
            
        valid_particle_count += 1
        
        # 准备用于拟合的数据
        spectra_for_fitting = [spec[mask] for spec in kinetics_data]
        
        # 寻找最优峰宽
        width_values = np.linspace(target_width - width_range, 
                                 target_width + width_range, 
                                 41)
        
        best_width = target_width
        best_residual = float('inf')
        best_fits = None
        
        for width in width_values:
            residual, fits = fit_all_times(wl_filtered, spectra_for_fitting, width)
            if residual < best_residual:
                best_residual = residual
                best_width = width
                best_fits = fits
        
        print(f"Optimal width: {best_width:.1f} nm")
        
        # 处理拟合结果
        particle_results = []
        time_points = np.arange(1, len(kinetics_data) + 1) * int_time
        
        for time_idx, ((popt, fit_result), time) in enumerate(zip(best_fits, time_points)):
            # 归一化强度用于绘图
            intensity_norm = spectra_for_fitting[time_idx] / np.max(spectra_for_fitting[time_idx])
            
            # 计算R方
            residuals = intensity_norm - fit_result
            r_squared = 1 - np.sum(residuals**2) / np.sum((intensity_norm - np.mean(intensity_norm))**2)
            
            # 整理峰的信息并按中心波长排序
            peaks_info = []
            for i in range(0, len(popt), 2):
                peaks_info.append({
                    'amplitude': popt[i],
                    'center': popt[i+1],
                    'width': best_width,
                    'area': popt[i] * best_width * np.sqrt(2*np.pi)
                })
            
            # 按中心波长排序
            peaks_info.sort(key=lambda x: x['center'])
            
            results = {
                'time': time,
                'peaks': peaks_info,
                'shared_width': best_width,
                'r_squared': r_squared,
                'fitted_curve': fit_result
            }
            
            particle_results.append(results)
            
            if plot_fits:
                plt.figure(figsize=(10, 6))
                plt.plot(wl_filtered, intensity_norm, 'b-', label='Data')
                plt.plot(wl_filtered, fit_result, 'r--', label='Total Fit')
                
                for i, peak in enumerate(peaks_info):
                    single_gaussian = gaussian(wl_filtered, 
                                            peak['amplitude'],
                                            peak['center'],
                                            peak['width'])
                    plt.plot(wl_filtered, single_gaussian, '--',
                            label=f'Peak {i+1}: {peak["center"]:.1f}nm')
                
                plt.xlabel('Wavelength (nm)')
                plt.ylabel('Normalized PL Intensity')
                plt.title(f'{particle_name} - Time: {time:.1f}s\n'
                         f'R² = {r_squared:.3f}, Width = {best_width:.1f}nm')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()
                
                # 打印结果
                print(f"\nTime: {time:.1f}s")
                print("-" * 30)
                for i, peak in enumerate(peaks_info):
                    print(f"Peak {i+1}:")
                    print(f"  Center: {peak['center']:.1f} nm")
                    print(f"  Relative Area: {peak['area']:.3f}")
                print(f"R-squared: {r_squared:.3f}")
        
        all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")
    if filtered_out_particles:
        print("\nFiltered out particles due to low intensity:")
        for name, intensity in filtered_out_particles:
            print(f"{name}: {intensity:.2e}")

    # 收集每个粒子的峰位置统计
    if all_results:
        particle_stats = {}
        for particle_name, results in all_results.items():
            peak_stats = {i: [] for i in range(2)}  # 2个峰的统计
            
            # 收集每个峰在所有时间点的位置
            for time_point in results:
                for i, peak in enumerate(time_point['peaks']):
                    peak_stats[i].append(peak['center'])
            
            # 计算统计量
            particle_stats[particle_name] = {
                i: {
                    'mean': np.mean(positions),
                    'min': np.min(positions),
                    'max': np.max(positions)
                } for i, positions in peak_stats.items()
            }
        
        # 准备绘图数据
        particle_names = sorted(particle_stats.keys(), 
                              key=lambda x: int(x.split('_')[1]))  # 按编号排序
        x_positions = np.arange(len(particle_names))
        colors = ['m', 'y']  # 使用不同的颜色以区别于820nm的峰
        
        plt.figure(figsize=(15, 8))
        
        # 绘制每个峰的统计信息
        for peak_idx in range(2):
            means = [particle_stats[name][peak_idx]['mean'] for name in particle_names]
            mins = [particle_stats[name][peak_idx]['min'] for name in particle_names]
            maxs = [particle_stats[name][peak_idx]['max'] for name in particle_names]
            
            plt.errorbar(x_positions, means,
                        yerr=[np.array(means) - np.array(mins), 
                              np.array(maxs) - np.array(means)],
                        fmt='o', color=colors[peak_idx],
                        label=f'532nm Peak {peak_idx+1}',
                        capsize=5, markersize=8,
                        alpha=0.7)
        
        plt.xlabel('Particle')
        plt.ylabel('Peak Position (nm)')
        plt.title('532nm Peak Positions Distribution Across Particles')
        plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # 打印详细统计数据
        print("\nPeak position statistics for each particle (532nm):")
        print("-" * 60)
        for particle_name in particle_names:
            print(f"\n{particle_name}:")
            for peak_idx in range(2):
                stats = particle_stats[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        
        plt.show()
    
    return all_results

def analyze_kinetics_with_fitting(particles, use_820=True, integration_range=None,
                                target_width=6.0, width_range=2.0,
                                noise_threshold=0.4, plot_fits=True,
                                intensity_threshold=None, auto_threshold_percentile=50,
                                filtered_particles=None):
    """
    分析PL光谱并进行峰拟合，支持820nm(三峰)和532nm(双峰)数据
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    use_820 : bool
        True表示分析820nm数据(三峰)，False表示分析532nm数据(双峰)
    integration_range : tuple
        积分范围，默认None会根据波长自动选择
    target_width : float
        目标峰宽（nm）
    width_range : float
        允许的峰宽变化范围
    noise_threshold : float
        噪声阈值
    plot_fits : bool
        是否显示拟合图
    intensity_threshold : float, optional
        PL强度阈值，低于此值的粒子将被忽略
    auto_threshold_percentile : float
        如果intensity_threshold为None，使用所有粒子初始强度的百分位数作为阈值
    filtered_particles : list, optional
        预先筛选的粒子列表，如果提供则只分析这些粒子
    """
    # 设置默认积分范围
    if integration_range is None:
        integration_range = (600, 675) if use_820 else (600, 675)
    
    # 设置数据键名
    data_key = 'kinetics_820' if use_820 else 'kinetics_532'
    wavelength_key = f'{data_key}_wavelengths'
    power_key = f'{data_key}_power'
    time_key = f'{data_key}_int_time'
    
    # 设置峰的数量
    n_peaks = 3 if use_820 else 2
    peak_colors = ['b', 'g', 'r'] if use_820 else ['m', 'y']
    
    def fit_all_times(wavelengths, spectra, shared_width):
        """对所有时间点的光谱进行拟合"""
        total_residual = 0
        all_fits = []
        
        for spectrum in spectra:
            # 归一化光谱
            spectrum_norm = spectrum / np.max(spectrum)
            
            # 获取最大强度位置作为参考
            max_intensity_idx = np.argmax(spectrum_norm)
            center_wavelength = wavelengths[max_intensity_idx]
            
            # 设置初始参数
            if use_820:
                initial_params = [
                    0.6, center_wavelength - 8,  # peak 1
                    1.0, center_wavelength,      # peak 2
                    0.6, center_wavelength + 8   # peak 3
                ]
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
            else:
                initial_params = [
                    0.8, center_wavelength - 5,  # peak 1
                    1.0, center_wavelength + 5   # peak 2
                ]
                lower_bounds = [
                    0.1, center_wavelength - 15,  # peak 1
                    0.1, center_wavelength       # peak 2
                ]
                upper_bounds = [
                    2.0, center_wavelength,      # peak 1
                    2.0, center_wavelength + 15  # peak 2
                ]
            
            try:
                def fitting_function(x, *params):
                    return multi_gaussian_shared_width(x, shared_width, *params)
                
                popt, _ = curve_fit(fitting_function, wavelengths, spectrum_norm,
                                  p0=initial_params,
                                  bounds=(lower_bounds, upper_bounds))
                
                fit_result = fitting_function(wavelengths, *popt)
                residual = np.sum((spectrum_norm - fit_result)**2)
                total_residual += residual
                
                all_fits.append((popt, fit_result))
                
            except RuntimeError:
                return float('inf'), None
            
        width_penalty = ((shared_width - target_width) / width_range) ** 2
        total_residual = total_residual * (1 + width_penalty)
        
        return total_residual, all_fits

    # 在这里进行筛选判断
    if filtered_particles is None and use_820:
        # 只有在分析820nm数据且没有提供筛选列表时才计算筛选阈值
        if intensity_threshold is None:
            initial_intensities = []
            for particle_name, data in particles.items():
                if data_key not in data or data[data_key] is None:
                    continue
                kinetics_data = data[data_key]
                wavelengths = data[wavelength_key]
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
        wavelengths = data[wavelength_key]
        int_time = data[time_key]
        
        # 应用波长范围筛选
        mask = (wavelengths >= integration_range[0]) & (wavelengths <= integration_range[1])
        wl_filtered = wavelengths[mask]
        
        # 检查最大强度是否超过噪声阈值
        spectra_for_fitting = [spec[mask] for spec in kinetics_data]
        max_pl_intensity = max([np.max(spec) for spec in spectra_for_fitting])
        if max_pl_intensity <= noise_threshold:
            print(f"Skipping: Max PL intensity ({max_pl_intensity:.3f}) below threshold")
            continue
            
        valid_particle_count += 1
        
        # 寻找最优峰宽
        width_values = np.linspace(target_width - width_range, 
                                 target_width + width_range, 
                                 41)
        
        best_width = target_width
        best_residual = float('inf')
        best_fits = None
        
        for width in width_values:
            residual, fits = fit_all_times(wl_filtered, spectra_for_fitting, width)
            if residual < best_residual:
                best_residual = residual
                best_width = width
                best_fits = fits
        
        print(f"Optimal width: {best_width:.1f} nm")
        
        # 处理拟合结果
        particle_results = []
        time_points = np.arange(1, len(kinetics_data) + 1) * int_time
        
        for time_idx, ((popt, fit_result), time) in enumerate(zip(best_fits, time_points)):
            # 归一化强度用于绘图
            intensity_norm = spectra_for_fitting[time_idx] / np.max(spectra_for_fitting[time_idx])
            
            # 计算R方
            residuals = intensity_norm - fit_result
            r_squared = 1 - np.sum(residuals**2) / np.sum((intensity_norm - np.mean(intensity_norm))**2)
            
            # 整理峰的信息并按中心波长排序
            peaks_info = []
            for i in range(0, len(popt), 2):
                peaks_info.append({
                    'amplitude': popt[i],
                    'center': popt[i+1],
                    'width': best_width,
                    'area': popt[i] * best_width * np.sqrt(2*np.pi)
                })
            
            # 按中心波长排序
            peaks_info.sort(key=lambda x: x['center'])
            
            results = {
                'time': time,
                'peaks': peaks_info,
                'shared_width': best_width,
                'r_squared': r_squared,
                'fitted_curve': fit_result
            }
            
            particle_results.append(results)
            
            if plot_fits:
                plt.figure(figsize=(10, 6))
                plt.plot(wl_filtered, intensity_norm, 'b-', label='Data')
                plt.plot(wl_filtered, fit_result, 'r--', label='Total Fit')
                
                for i, peak in enumerate(peaks_info):
                    single_gaussian = gaussian(wl_filtered, 
                                            peak['amplitude'],
                                            peak['center'],
                                            peak['width'])
                    plt.plot(wl_filtered, single_gaussian, '--',
                            label=f'Peak {i+1}: {peak["center"]:.1f}nm')
                
                plt.xlabel('Wavelength (nm)')
                plt.ylabel('Normalized PL Intensity')
                plt.title(f'{particle_name} - Time: {time:.1f}s\n'
                         f'R² = {r_squared:.3f}, Width = {best_width:.1f}nm')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.show()
                
                # 打印结果
                print(f"\nTime: {time:.1f}s")
                print("-" * 30)
                for i, peak in enumerate(peaks_info):
                    print(f"Peak {i+1}:")
                    print(f"  Center: {peak['center']:.1f} nm")
                    print(f"  Relative Area: {peak['area']:.3f}")
                print(f"R-squared: {r_squared:.3f}")
        
        all_results[particle_name] = particle_results
    
    print(f"\nAnalyzed {valid_particle_count} out of {total_particle_count} particles")

    # 收集每个粒子的峰位置统计
    if all_results:
        particle_stats = {}
        for particle_name, results in all_results.items():
            peak_stats = {i: [] for i in range(n_peaks)}  # 使用动态的峰数量
            
            # 收集每个峰在所有时间点的位置
            for time_point in results:
                for i, peak in enumerate(time_point['peaks']):
                    peak_stats[i].append(peak['center'])
            
            # 计算统计量
            particle_stats[particle_name] = {
                i: {
                    'mean': np.mean(positions),
                    'min': np.min(positions),
                    'max': np.max(positions)
                } for i, positions in peak_stats.items()
            }
        
        # 准备绘图数据
        particle_names = sorted(particle_stats.keys(), 
                              key=lambda x: int(x.split('_')[1]))  # 按编号排序
        x_positions = np.arange(len(particle_names))
        
        plt.figure(figsize=(15, 8))
        
        # 绘制每个峰的统计信息
        for peak_idx in range(n_peaks):
            means = [particle_stats[name][peak_idx]['mean'] for name in particle_names]
            mins = [particle_stats[name][peak_idx]['min'] for name in particle_names]
            maxs = [particle_stats[name][peak_idx]['max'] for name in particle_names]
            
            plt.errorbar(x_positions, means,
                        yerr=[np.array(means) - np.array(mins), 
                              np.array(maxs) - np.array(means)],
                        fmt='o', color=peak_colors[peak_idx],
                        label=f'{"820" if use_820 else "532"}nm Peak {peak_idx+1}',
                        capsize=5, markersize=8,
                        alpha=0.7)
        
        plt.xlabel('Particle')
        plt.ylabel('Peak Position (nm)')
        plt.title(f'{"820" if use_820 else "532"}nm Peak Positions Distribution Across Particles')
        plt.xticks(x_positions, [name.split('_')[1] for name in particle_names])
        plt.grid(True, alpha=0.3)
        plt.legend()
        
# 打印详细统计数据
        print(f"\nPeak position statistics for each particle ({'820' if use_820 else '532'}nm):")
        print("-" * 60)
        for particle_name in particle_names:
            print(f"\n{particle_name}:")
            for peak_idx in range(n_peaks):
                stats = particle_stats[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        
        plt.show()
    
    return all_results

def analyze_both_wavelengths_fitting(particles):
    """
    同时分析820nm和532nm的数据，使用相同的筛选标准
    """
    # 首先分析820nm数据并获取筛选列表
    results_820 = analyze_kinetics_with_fitting(
        particles,
        use_820=True,
        plot_fits=False
    )
    
    # 获取通过820nm筛选的粒子列表
    filtered_particles = list(results_820.keys())
    
    # 使用相同的筛选列表分析532nm数据
    results_532 = analyze_kinetics_with_fitting(
        particles,
        use_820=False,
        plot_fits=False,
        filtered_particles=filtered_particles  # 传入筛选后的粒子列表
    )
    
    # 绘制组合图表
    plot_combined_peak_positions(results_820, results_532)
    
    return results_820, results_532

#%%


def plot_combined_peak_positions(results_820, results_532):
    """
    将820nm和532nm的峰位置数据绘制在同一个图表中
    
    Parameters:
    -----------
    results_820 : dict
        820nm拟合的结果
    results_532 : dict
        532nm拟合的结果
    """
    # 收集820nm数据的统计
    particle_stats_820 = {}
    for particle_name, results in results_820.items():
        peak_stats = {i: [] for i in range(3)}  # 3个峰的统计
        
        # 收集每个峰在所有时间点的位置
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # 计算统计量
        particle_stats_820[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions)
            } for i, positions in peak_stats.items()
        }
    
    # 收集532nm数据的统计
    particle_stats_532 = {}
    for particle_name, results in results_532.items():
        peak_stats = {i: [] for i in range(2)}  # 2个峰的统计
        
        # 收集每个峰在所有时间点的位置
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # 计算统计量
        particle_stats_532[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions)
            } for i, positions in peak_stats.items()
        }
    
    # 获取所有粒子名称并排序
    all_particles = sorted(set(list(particle_stats_820.keys()) + list(particle_stats_532.keys())),
                         key=lambda x: int(x.split('_')[1]))
    
    x_positions = np.arange(len(all_particles))
    
    # 创建图表
    plt.figure(figsize=(15, 8))
    
    # 绘制820nm的峰
    colors_820 = ['b', 'g', 'r']  # 820nm的三个峰
    for peak_idx in range(3):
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
                    label=f'820nm Peak {peak_idx+1}',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    # 绘制532nm的峰
    colors_532 = ['m', 'y']  # 532nm的两个峰
    for peak_idx in range(2):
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
                    fmt='s', color=colors_532[peak_idx],  # 使用方形标记区分532nm
                    label=f'532nm Peak {peak_idx+1}',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Position (nm)')
    plt.title('Combined Peak Positions Distribution (820nm and 532nm)')
    plt.xticks(x_positions, [name.split('_')[1] for name in all_particles])
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    print("\nCombined peak position statistics:")
    print("-" * 60)
    for particle_name in all_particles:
        print(f"\n{particle_name}:")
        if particle_name in particle_stats_820:
            print("820nm peaks:")
            for peak_idx in range(3):
                stats = particle_stats_820[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        if particle_name in particle_stats_532:
            print("532nm peaks:")
            for peak_idx in range(2):
                stats = particle_stats_532[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")


def plot_combined_peak_positions_2peak820_2peak532(results_820, results_532):
    """
    将820nm和532nm的峰位置数据绘制在同一个图表中
    
    Parameters:
    -----------
    results_820 : dict
        820nm拟合的结果
    results_532 : dict
        532nm拟合的结果
    """
    # 收集820nm数据的统计
    particle_stats_820 = {}
    for particle_name, results in results_820.items():
        peak_stats = {i: [] for i in range(2)}  # 3个峰的统计
        
        # 收集每个峰在所有时间点的位置
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # 计算统计量
        particle_stats_820[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions)
            } for i, positions in peak_stats.items()
        }
    
    # 收集532nm数据的统计
    particle_stats_532 = {}
    for particle_name, results in results_532.items():
        peak_stats = {i: [] for i in range(2)}  # 2个峰的统计
        
        # 收集每个峰在所有时间点的位置
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # 计算统计量
        particle_stats_532[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions)
            } for i, positions in peak_stats.items()
        }
    
    # 获取所有粒子名称并排序
    all_particles = sorted(set(list(particle_stats_820.keys()) + list(particle_stats_532.keys())),
                         key=lambda x: int(x.split('_')[1]))
    
    x_positions = np.arange(len(all_particles))
    
    # 创建图表
    plt.figure(figsize=(15, 8))
    
    # 绘制820nm的峰
    colors_820 = ['b', 'g', 'r']  # 820nm的三个峰
    for peak_idx in range(3):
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
                    label=f'820nm Peak {peak_idx+1}',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    # 绘制532nm的峰
    colors_532 = ['m', 'y']  # 532nm的两个峰
    for peak_idx in range(2):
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
                    fmt='s', color=colors_532[peak_idx],  # 使用方形标记区分532nm
                    label=f'532nm Peak {peak_idx+1}',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Position (nm)')
    plt.title('Combined Peak Positions Distribution (820nm and 532nm)')
    plt.xticks(x_positions, [name.split('_')[1] for name in all_particles])
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    print("\nCombined peak position statistics:")
    print("-" * 60)
    for particle_name in all_particles:
        print(f"\n{particle_name}:")
        if particle_name in particle_stats_820:
            print("820nm peaks:")
            for peak_idx in range(3):
                stats = particle_stats_820[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        if particle_name in particle_stats_532:
            print("532nm peaks:")
            for peak_idx in range(2):
                stats = particle_stats_532[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")


def plot_combined_peak_positions_3peak820_3peak532(results_820, results_532):
    """
    将820nm和532nm的峰位置数据绘制在同一个图表中
    
    Parameters:
    -----------
    results_820 : dict
        820nm拟合的结果
    results_532 : dict
        532nm拟合的结果
    """
    # 收集820nm数据的统计
    particle_stats_820 = {}
    for particle_name, results in results_820.items():
        peak_stats = {i: [] for i in range(3)}  # 3个峰的统计
        
        # 收集每个峰在所有时间点的位置
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # 计算统计量
        particle_stats_820[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions)
            } for i, positions in peak_stats.items()
        }
    
    # 收集532nm数据的统计
    particle_stats_532 = {}
    for particle_name, results in results_532.items():
        peak_stats = {i: [] for i in range(3)}  # 2个峰的统计
        
        # 收集每个峰在所有时间点的位置
        for time_point in results:
            for i, peak in enumerate(time_point['peaks']):
                peak_stats[i].append(peak['center'])
        
        # 计算统计量
        particle_stats_532[particle_name] = {
            i: {
                'mean': np.mean(positions),
                'min': np.min(positions),
                'max': np.max(positions)
            } for i, positions in peak_stats.items()
        }
    
    # 获取所有粒子名称并排序
    all_particles = sorted(set(list(particle_stats_820.keys()) + list(particle_stats_532.keys())),
                         key=lambda x: int(x.split('_')[1]))
    
    x_positions = np.arange(len(all_particles))
    
    # 创建图表
    plt.figure(figsize=(15, 8))
    
    # 绘制820nm的峰
    colors_820 = ['b', 'g', 'r']  # 820nm的三个峰
    for peak_idx in range(3):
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
                    label=f'820nm Peak {peak_idx+1}',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    # 绘制532nm的峰
    colors_532 = ['m', 'y', 'c']  # 532nm的两个峰
    for peak_idx in range(2):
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
                    fmt='s', color=colors_532[peak_idx],  # 使用方形标记区分532nm
                    label=f'532nm Peak {peak_idx+1}',
                    capsize=5, markersize=8,
                    alpha=0.7)
    
    plt.xlabel('Particle')
    plt.ylabel('Peak Position (nm)')
    plt.title('Combined Peak Positions Distribution (820nm and 532nm)')
    plt.xticks(x_positions, [name.split('_')[1] for name in all_particles])
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    print("\nCombined peak position statistics:")
    print("-" * 60)
    for particle_name in all_particles:
        print(f"\n{particle_name}:")
        if particle_name in particle_stats_820:
            print("820nm peaks:")
            for peak_idx in range(3):
                stats = particle_stats_820[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")
        if particle_name in particle_stats_532:
            print("532nm peaks:")
            for peak_idx in range(2):
                stats = particle_stats_532[particle_name][peak_idx]
                print(f"  Peak {peak_idx+1}: {stats['mean']:.1f} nm "
                      f"(range: {stats['min']:.1f}-{stats['max']:.1f} nm)")



#%%


def main():
    # 设置文件路径
    file_path = "2024-09-09_PROVA.h5"  # 主数据文件
    bg_file_path = "2024-09-09_PROVA.h5"  # 背景数据文件
    
    # 加载和处理数据
    particles_data = load_and_process_data(
        file_path=file_path,
        bg_file_path=bg_file_path,
        particle_range=(601, 610)  # 设置要分析的粒子范围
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
    results_820, results_532 = analyze_both_wavelengths_fitting(particles_data)

    plot_combined_peak_positions(results_820, results_532)

if __name__ == "__main__":
    main()
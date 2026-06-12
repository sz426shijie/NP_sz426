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
    PL_WL_RANGE = (500, 750)  # 820nm数据的波长范围
    DF_WL_RANGE = (500, 950)  # 暗场数据的波长范围
    
    # 首先加载背景数据
    try:
        with h5py.File(bg_file_path, 'r') as f_bg:
            background_full = f_bg['NPoM_1000']['Power_Series820']['angle_100.0'][()]
            bg_wavelengths = f_bg['NPoM_1000']['Power_Series820']['angle_100.0'].attrs['wavelengths']

            print("Successfully loaded background data from separate file")
            print(f"Background shape: {background_full.shape}")
            background_full = wl_mask_splitting(bg_wavelengths, background_full, 500,750)
            print(f"Background range: {np.min(background_full)} to {np.max(background_full)}")

                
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
            except KeyError as e:
                print(f"Warning: Could not load dark field data: {e}")
                df_before_spec = None
                df_after_spec = None
                df_wl = None
             
            # 处理820nm动力学数据
            if 'Power_Series820' in particle_data:
                power_group = particle_data['Power_Series820']
                angle_name = 'angle_100.0'
                if angle_name in power_group:
                    # 获取原始数据
                    pl_series = power_group[angle_name][()]
                    power = power_group[angle_name].attrs['measured_power'] * POWER_CORRECTION_820
                    int_time = power_group[angle_name].attrs['integration_time']
                    wavelengths = power_group[angle_name].attrs['wavelengths']
                    
                    print(f"Original PL data shape: {pl_series.shape}")
                    print(f"Original wavelength range: {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm")
                    
                    # 波长范围筛选
                    wl_mask = (wavelengths >= PL_WL_RANGE[0]) & (wavelengths <= PL_WL_RANGE[1])
                    wavelengths = wavelengths[wl_mask]
                    pl_series = pl_series[:, wl_mask]
                    
                    print(f"PL data shape after wavelength filtering: {pl_series.shape}")
                    print(f"Filtered wavelength range: {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm")
                    
                    # 处理数据
                    processed_data = pl_series.copy()
                    
                    # 背景处理
                    if background_full is not None:
                        # 确保背景数据的波长范围与PL数据匹配
                        #background = background_full[:, :pl_series.shape[1]]  # 直接截取相同数量的点
                        processed_data = processed_data - background_full
                        
                    
                    # 每个光谱分别进行基线校正
                    for j in range(processed_data.shape[0]):
                        spectrum_min = np.min(processed_data[j])
                        processed_data[j] = processed_data[j] - spectrum_min
                    
                    # 功率和积分时间归一化
                    processed_data_not_power_norm = processed_data / ( int_time)
                    processed_data = processed_data_not_power_norm / power 
                    
                    
                    # 对每个时间点进行降噪处理
                    processed_spectra = np.zeros_like(processed_data)
                    for j in range(processed_data.shape[0]):
                        processed_spectra[j] = reduceNoise(processed_data[j])
                        # 确保每个光谱都是正的
                        #processed_spectra[j] = processed_spectra[j] - np.min(processed_spectra[j])
                    
                    # 存储处理后的数据
                    particles[particle_name] = {
                        'kinetics_820': processed_spectra,
                        'kinetics_wavelengths': wavelengths,
                        'kinetics_power': power,
                        'kinetics_int_time': int_time,
                        'df_before_spec': df_before_spec,
                        'df_after_spec': df_after_spec,
                        'df_wl': df_wl,
                        'wl_range': PL_WL_RANGE,
                        'processed_data_not_power_norm':processed_data_not_power_norm
                    }
    
    return particles


def plot_kinetics_heatmap(particles):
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
    
    for particle_name, data in particles.items():
        if 'kinetics_820' not in data:
            print(f"No kinetics data found for {particle_name}")
            continue
            
        kinetics_data = data['kinetics_820']
        wavelengths = data['kinetics_wavelengths']
        power = data['kinetics_power']
        int_time = data['kinetics_int_time']
        df_wl = data['df_wl']
        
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
def plot_average_temporal_evolution(particles, normalize=True, save_path=None):
    '''
    绘制所有粒子的平均时间演化图，包含误差线
    
    Parameters:
    -----------
    particles : dict
        包含所有粒子数据的字典
    normalize : bool
        是否归一化到第一个时间点
    save_path : str, optional
        如果提供，则保存图片到指定路径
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
    raw_intensities = []  # 存储原始数据用于打印
    reference_time = None
    INTEGRAL_RANGE = (600, 675)  # nm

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
        
        # 存储原始数据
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
        ax.set_title('Average Temporal Evolution\n(Normalized to t=0)')
    else:
        ax.set_ylabel(f'Integrated PL Intensity\n({INTEGRAL_RANGE[0]}-{INTEGRAL_RANGE[1]}nm)\n(cts mW$^{-1}$ s$^{-1}$)')
        ax.set_title('Average Temporal Evolution')
    
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

    # 打印统计数据
    print("\nStatistical Summary:")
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
            
def find_df_peaks(wavelengths, spectrum, min_prominence=5, distance=30, height=2):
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

def analyze_df_pl_correlation(particles, target_wl=820, peak_window=30, min_prominence=5, save_path=None):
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
        
        if 'kinetics_820' not in data or 'df_before_spec' not in data:
            print("Missing required data")
            continue
            
        # 分析暗场数据
        df_wl = data['df_wl']
        df_spec = data['df_before_spec']
        
        # 数据检查
        print(f"DF wavelength range: {df_wl[0]:.1f}-{df_wl[-1]:.1f} nm")
        print(f"DF spectrum range: {np.min(df_spec):.1f}-{np.max(df_spec):.1f}")
        
        # 查找所有峰
        peak_wavelengths, peak_intensities, properties = find_df_peaks(df_wl, df_spec, 
                                                                     min_prominence=min_prominence,
                                                                     distance=20)
        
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
        wavelengths = data['kinetics_wavelengths']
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

    # 创建图表
    fig = plt.figure(figsize=(15, 5))
    gs = fig.add_gridspec(1, 3)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    
    # 1. 散点图：峰位置与PL衰减的关系
    colors = ['blue' if has_peak else 'red' for has_peak in results['has_peak_near_820']]  # 修改颜色顺序
    
    # 分别绘制有峰和无峰的点，以便添加正确的图例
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


# 主程序
def main():
    # 设置文件路径
    file_path = "new.h5"  # 主数据文件
    bg_file_path = "new.h5"  # 背景数据文件
    
    # 加载和处理数据
    particles_data = load_and_process_data(
        file_path=file_path,
        bg_file_path=bg_file_path,
        particle_range=(0, 500)  # 设置要分析的粒子范围
    )
    

    
    # 绘制热图
    #plot_kinetics_heatmap(particles_data)
    
    plot_average_temporal_evolution(particles_data, normalize=True)
    
    results = analyze_df_pl_correlation(
        particles_data,
        target_wl=820,  # 目标波长
        peak_window=40,  # 搜索窗口范围（±nm）
        min_prominence=1,  # 最小峰高度差
        save_path="analysis_results.png"  # 可选的保存路径
    )
if __name__ == "__main__":
    main()
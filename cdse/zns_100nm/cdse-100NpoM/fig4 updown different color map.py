# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 17:42:10 2025

@author: cj
"""
'''
 figure 4 plot updown different color map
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
                'label': f'{power_value:.1f} µW{direction_symbol}' if power_value else f'P{power_index}',
                'direction_symbol': direction_symbol
            }
            
            # 绘制单个光谱（半透明）
            for spectrum in power_spectra:
                ax1.plot(wavelengths, spectrum, color=color, alpha=0.3, linewidth=1.2)
            
            # 绘制一条代表性的光谱（用于图例）
            label = f'{power_value:.1f} µW{direction_symbol} (n={len(power_spectra)})' if power_value else f'P{power_index} (n={len(power_spectra)})'
            ax1.plot(wavelengths, power_spectra[0], color=color, alpha=0.8, linewidth=2.5, 
                    label=label)
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('PL Intensity (cts/mW/s)')
    ax1.set_title(f'{title_prefix} Individual Spectra in {bin_label}nm Bin')
    
    # 为图例标题添加颜色方案说明
    if use_820:
        legend_title = 'Laser Power\n(Purple↑ Orange↓)'
    else:
        legend_title = 'Laser Power\n(Blue↑ Green↓)'
    
    ax1.legend(title=legend_title, bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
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
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    ax2.set_xlim(600, 700)
    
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



#%%
'''
just twilight color map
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
    else:
        data_key = 'pl_532'
        wavelength_key = 'pl_532_wavelengths'
        power_key = 'pl_532_powers'
        results_key = 'results_532'
        power_indices_key = 'power_indices_532'
        title_prefix = '532nm'
    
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
    })
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 使用berlin或twilight colormap，直接按索引分配颜色
    # 可以选择：plt.cm.berlin 或 plt.cm.twilight
    color_map = plt.cm.twilight_r  # 或者改成 plt.cm.twilight
    colors = [color_map(i / max(len(power_indices)-1, 1)) for i in range(len(power_indices))]
    
    # 收集功率值用于标签
    power_index_to_value = {}
    for power_index in power_indices:
        for particle_name in selected_bin_data['particles']:
            if particle_name in selected_bin_data.get(results_key, {}):
                for result in selected_bin_data[results_key][particle_name]:
                    if result.get('power_index') == power_index:
                        power_val = result.get('power')
                        if power_val is not None:
                            power_index_to_value[power_index] = power_val
                        break
                if power_index in power_index_to_value:
                    break
    
    # 存储每个功率的数据
    power_spectra_data = {}
    
    # 第一个子图：显示所有功率下的单个光谱
    for idx, power_index in enumerate(power_indices):
        color = colors[idx]  # 直接按索引取颜色
        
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
            power_spectra_data[power_index] = {
                'spectra': power_spectra,
                'wavelengths': wavelengths,
                'color': color,
                'power_value': power_value,
                'label': f'{power_value:.1f} µW' if power_value else f'P{power_index}'
            }
            
            # 绘制单个光谱（半透明）
            for spectrum in power_spectra:
                ax1.plot(wavelengths, spectrum, color=color, alpha=0.3, linewidth=1.2)
            
            # 绘制一条代表性的光谱（用于图例）
            label = f'{power_value:.1f} µW (n={len(power_spectra)})' if power_value else f'P{power_index} (n={len(power_spectra)})'
            ax1.plot(wavelengths, power_spectra[0], color=color, alpha=0.8, linewidth=2.5, 
                    label=label)
    
    ax1.set_xlabel('Wavelength (nm)')
    ax1.set_ylabel('PL Intensity (cts/mW/s)')
    ax1.set_title(f'{title_prefix} Individual Spectra in {bin_label}nm Bin')
    ax1.legend(title='Laser Power', bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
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
    ax2.legend(title='Laser Power')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(direction='in', which='both', top=True, right=True)
    ax2.set_xlim(600, 700)
    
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
            power_str = f"{power_val:.1f} µW" if power_val else f"Index {power_index}"
            print(f"功率 {power_str}: {n_spectra} 个光谱")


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
    
    # 使用berlin colormap，根据实际的bin中心位置分配颜色
    # 可以选择：plt.cm.berlin 或 plt.cm.twilight
    def get_bin_color(center):
        if max_center > min_center:
            normalized_center = (center - min_center) / (max_center - min_center)
        else:
            normalized_center = 0.5
        # 使用berlin colormap的0.1-0.9范围
        return plt.cm.berlin(0.1 + 0.8 * normalized_center)  # 或者改成 plt.cm.twilight
    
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


def get_power_based_colors(power_values, colormap_name='berlin', use_index=True):
    """
    通用函数：根据功率值或索引生成颜色映射
    
    Parameters:
    -----------
    power_values : list
        功率值列表
    colormap_name : str
        colormap名称，可以是 'berlin', 'twilight', 'plasma', 'viridis', 'Reds', 'Greens' 等
    use_index : bool
        True: 按索引分配颜色（loopback中相同功率有不同颜色）
        False: 按实际功率值分配颜色（相同功率相同颜色）
    
    Returns:
    --------
    colors : list
        对应的颜色列表
    """
    import matplotlib.cm as cm
    import numpy as np
    
    if not power_values:
        return []
    
    cmap = getattr(cm, colormap_name)
    
    if use_index:
        # 按索引分配颜色
        colors = [cmap(i / max(len(power_values)-1, 1)) for i in range(len(power_values))]
    else:
        # 按实际功率值分配颜色
        min_power = min(power_values)
        max_power = max(power_values)
        
        colors = []
        for power in power_values:
            if max_power > min_power:
                normalized_power = (power - min_power) / (max_power - min_power)
            else:
                normalized_power = 0.5
            
            # 映射到colormap的0.1-0.9范围（使用更宽的范围）
            color_intensity = 0.1 + 0.8 * normalized_power
            colors.append(cmap(color_intensity))
    
    return colors

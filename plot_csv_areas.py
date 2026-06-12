import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import re


def load_fit_csvs(folder='.', pattern=None, xlim=(600, 675),
                  filtered_particles=None, use_real_intensity=False):
    """
    从文件夹读取所有 Particle_X-820-PY.csv / Particle_X-532-PY.csv
    
    Parameters:
    -----------
    folder : str
        CSV文件所在的文件夹路径
    pattern : str or None
        自定义glob pattern
    xlim : tuple
        积分范围 (nm)
    filtered_particles : dict or None
        原始数据，用于还原真实intensity。
        如果提供，会用 np.max(原始spectrum) 乘回归一化的peak值
    use_real_intensity : bool
        是否使用真实intensity（需要 filtered_particles）
    """
    if pattern is None:
        pattern = os.path.join(folder, 'Particle_*-*-P*.csv')
    
    files = glob.glob(pattern)
    
    if not files:
        print(f"No CSV files found with pattern: {pattern}")
        print(f"Looking in: {os.path.abspath(folder)}")
        return None
    
    print(f"Found {len(files)} CSV files")
    
    if use_real_intensity and filtered_particles is None:
        print("WARNING: use_real_intensity=True but no filtered_particles provided. Using normalized.")
        use_real_intensity = False
    
    data = {'820': {}, '532': {}}
    
    for fpath in sorted(files):
        fname = os.path.basename(fpath)
        
        match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
        if not match:
            print(f"  Skipping (unrecognized name): {fname}")
            continue
        
        particle_num = int(match.group(1))
        wavelength = match.group(2)
        power_idx = int(match.group(3))
        
        if wavelength not in data:
            print(f"  Skipping (unknown wavelength {wavelength}): {fname}")
            continue
        
        try:
            df = pd.read_csv(fpath)
        except Exception as e:
            print(f"  Error reading {fname}: {e}")
            continue
        
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols = [c for c in df.columns if c not in non_peak_cols]
        
        if 'wavelength' not in df.columns:
            print(f"  Skipping (no wavelength column): {fname}")
            continue
        
        # 获取真实intensity缩放因子
        scale_factor = 1.0
        if use_real_intensity:
            pname = f'Particle_{particle_num}'
            if pname in filtered_particles:
                particle = filtered_particles[pname]
                spec_key = f'pl_{wavelength}'
                if spec_key in particle and particle[spec_key] is not None:
                    if power_idx < len(particle[spec_key]):
                        scale_factor = np.max(particle[spec_key][power_idx])
                    else:
                        print(f"  WARNING: {fname} power_idx={power_idx} out of range")
                else:
                    print(f"  WARNING: {pname} has no {spec_key} data")
            else:
                print(f"  WARNING: {pname} not in filtered_particles")
        
        mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
        df_range = df[mask].sort_values('wavelength')
        
        if len(df_range) < 2:
            print(f"  Skipping (no data in xlim range): {fname}")
            continue
        
        wl = df_range['wavelength'].values
        
        peaks_areas = {}
        peaks_centers = {}
        for col in peak_cols:
            vals = df_range[col].values * scale_factor
            area = abs(np.trapz(vals, wl))
            peaks_areas[col] = area
            idx_max = df_range[col].values.argmax()
            peaks_centers[col] = wl[idx_max]
        
        total_area = sum(peaks_areas.values())
        
        data[wavelength][particle_num] = {
            'power_index': power_idx,
            'peaks': peaks_areas,
            'peaks_centers': peaks_centers,
            'total_area': total_area,
            'n_peaks': len(peak_cols),
            'peak_labels': peak_cols,
            'df': df,
            'filename': fname,
            'scale_factor': scale_factor
        }
    
    mode = 'REAL intensity' if use_real_intensity else 'normalized'
    for wl_key in ['820', '532']:
        n = len(data[wl_key])
        if n > 0:
            particles = sorted(data[wl_key].keys())
            print(f"\n  {wl_key}nm: {n} particles loaded ({mode}) "
                  f"(Particle_{particles[0]} to Particle_{particles[-1]})")
    
    return data


def plot_areas_clean(data,
                     figsize=(12, 7),
                     marker_size=50,
                     marker_alpha=0.4,
                     avg_marker_size=200,
                     show_errorbars=True,
                     log_scale=False,
                     save_fig=None):
    """
    干净的散点图 + 平均值
    - 无particle编号标注、无grid、无连线
    - 颜色按peak编号，marker区分820(圆)/532(方)
    - 大标记 = 平均位置和平均area（带std error bar）
    """
    if data is None:
        print("No data.")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    stats = {}
    
    for wl_key, marker in [('820', 'o'), ('532', 's')]:
        if not data[wl_key]:
            continue
        
        particles = sorted(data[wl_key].keys())
        
        for p_num in particles:
            d = data[wl_key][p_num]
            
            for i, lbl in enumerate(d['peak_labels']):
                center = d['peaks_centers'][lbl]
                area = d['peaks'][lbl]
                color = peak_colors[i % len(peak_colors)]
                
                ax.scatter(center, area,
                          c=color, s=marker_size, marker=marker,
                          edgecolors='none', alpha=marker_alpha, zorder=3)
                
                key = (wl_key, i)
                if key not in stats:
                    stats[key] = {'centers': [], 'areas': [], 'label': lbl}
                stats[key]['centers'].append(center)
                stats[key]['areas'].append(area)
    
    # 平均值大标记
    for (wl_key, peak_idx), s in stats.items():
        marker = 'o' if wl_key == '820' else 's'
        color = peak_colors[peak_idx % len(peak_colors)]
        
        mean_center = np.mean(s['centers'])
        mean_area = np.mean(s['areas'])
        std_center = np.std(s['centers'])
        std_area = np.std(s['areas'])
        
        ax.scatter(mean_center, mean_area,
                  c=color, s=avg_marker_size, marker=marker,
                  edgecolors='black', linewidths=1.5, zorder=10)
        
        if show_errorbars and len(s['centers']) > 1:
            ax.errorbar(mean_center, mean_area,
                       xerr=std_center, yerr=std_area,
                       fmt='none', ecolor=color, elinewidth=1.5,
                       capsize=4, capthick=1.5, zorder=9, alpha=0.8)
    
    # Legend
    all_peak_labels = []
    for wl_key in ['820', '532']:
        for p_num in data[wl_key]:
            for lbl in data[wl_key][p_num]['peak_labels']:
                if lbl not in all_peak_labels:
                    all_peak_labels.append(lbl)
    
    for i, lbl in enumerate(all_peak_labels):
        ax.scatter([], [], c=peak_colors[i % len(peak_colors)],
                  marker='o', s=80, edgecolors='black', linewidths=0.5,
                  label=f'{lbl}')
    
    ax.scatter([], [], c='gray', marker='o', s=80, edgecolors='black',
              linewidths=1, label='820nm')
    ax.scatter([], [], c='gray', marker='s', s=80, edgecolors='black',
              linewidths=1, label='532nm')
    ax.scatter([], [], c='black', marker='o', s=150, edgecolors='black',
              linewidths=1.5, label='Mean', alpha=0.5)
    
    ax.legend(fontsize=10, loc='best', framealpha=0.9)
    ax.set_xlabel('Peak Center Wavelength (nm)', fontsize=12)
    ax.set_ylabel('Integrated Area', fontsize=12)
    ax.set_title('Peak Areas vs Wavelength', fontsize=13)
    if log_scale:
        ax.set_yscale('log')
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    plt.show()
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"  Average Peak Positions and Areas")
    print(f"{'='*80}")
    print(f"  {'Wavelength':>10s}  {'Peak':>6s}  {'Mean Center':>12s}  {'Std Center':>11s}  "
          f"{'Mean Area':>10s}  {'Std Area':>10s}  {'N':>4s}")
    print(f"  {'-'*72}")
    
    for (wl_key, peak_idx), s in sorted(stats.items()):
        n = len(s['centers'])
        print(f"  {wl_key+'nm':>10s}  {s['label']:>6s}  {np.mean(s['centers']):12.1f}  "
              f"{np.std(s['centers']):11.1f}  {np.mean(s['areas']):10.2f}  "
              f"{np.std(s['areas']):10.2f}  {n:4d}")
    print(f"{'='*80}")


def plot_areas_combined(data,
                        figsize=(12, 7),
                        marker_size=60,
                        log_scale=False,
                        save_fig=None):
    """
    820和532画在同一张图上
    颜色按peak编号，marker区分820(圆)/532(方)
    无连线、无particle标注、无grid
    """
    if data is None:
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    for wl_key, marker in [('820', 'o'), ('532', 's')]:
        if not data[wl_key]:
            continue
        
        particles = sorted(data[wl_key].keys())
        
        for p_num in particles:
            d = data[wl_key][p_num]
            
            for i, lbl in enumerate(d['peak_labels']):
                center = d['peaks_centers'][lbl]
                area = d['peaks'][lbl]
                color = peak_colors[i % len(peak_colors)]
                
                ax.scatter(center, area,
                          c=color, s=marker_size, marker=marker,
                          edgecolors='black', linewidths=0.5, zorder=5)
    
    # Legend
    all_peak_labels = []
    for wl_key in ['820', '532']:
        for p_num in data[wl_key]:
            for lbl in data[wl_key][p_num]['peak_labels']:
                if lbl not in all_peak_labels:
                    all_peak_labels.append(lbl)
    
    for i, lbl in enumerate(all_peak_labels):
        ax.scatter([], [], c=peak_colors[i % len(peak_colors)],
                  marker='o', s=60, edgecolors='black', linewidths=0.5,
                  label=f'{lbl}')
    
    ax.scatter([], [], c='gray', marker='o', s=60, edgecolors='black',
              linewidths=0.5, label='820nm')
    ax.scatter([], [], c='gray', marker='s', s=60, edgecolors='black',
              linewidths=0.5, label='532nm')
    
    ax.legend(fontsize=10, loc='best')
    ax.set_xlabel('Peak Center Wavelength (nm)', fontsize=12)
    ax.set_ylabel('Integrated Area', fontsize=12)
    ax.set_title('Peak Areas vs Wavelength (all particles)', fontsize=13)
    if log_scale:
        ax.set_yscale('log')
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    plt.show()


def plot_areas_per_particle(data,
                            particle_num,
                            figsize=(10, 6),
                            bar_width=1.5,
                            save_fig=None):
    """
    单个particle的820和532 peak areas对比柱状图
    X轴 = peak center wavelength
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors_820 = ['#e41a1c', '#ff7f00', '#984ea3', '#a65628', '#f781bf']
    colors_532 = ['#377eb8', '#4daf4a', '#00ced1', '#2f4f4f', '#6495ed']
    
    offset = bar_width / 2 + 0.3
    
    for wl_key, colors, direction, hatch in [('820', colors_820, -1, ''), ('532', colors_532, 1, '//')]:
        if particle_num not in data[wl_key]:
            continue
        d = data[wl_key][particle_num]
        
        for i, lbl in enumerate(d['peak_labels']):
            center = d['peaks_centers'][lbl]
            area = d['peaks'][lbl]
            ax.bar(center + direction * offset, area,
                  width=bar_width,
                  color=colors[i % len(colors)],
                  edgecolor='black', linewidth=0.5,
                  alpha=0.8, hatch=hatch,
                  label=f'{wl_key}nm {lbl} ({center:.0f}nm)')
    
    ax.set_xlabel('Peak Center Wavelength (nm)', fontsize=12)
    ax.set_ylabel('Integrated Area', fontsize=12)
    ax.set_title(f'Particle_{particle_num} - Peak Areas', fontsize=13)
    ax.legend(fontsize=9)
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
    plt.show()


def print_areas_table(data, normalize=False):
    """打印汇总表"""
    for wl_key in ['820', '532']:
        if not data[wl_key]:
            continue
        
        particles = sorted(data[wl_key].keys())
        
        all_labels = []
        for p in particles:
            for lbl in data[wl_key][p]['peak_labels']:
                if lbl not in all_labels:
                    all_labels.append(lbl)
        
        print(f"\n{'='*100}")
        print(f"  {wl_key}nm Peak Areas {'(fraction)' if normalize else ''}")
        print(f"{'='*100}")
        
        header = f"  {'Particle':>10s}"
        for lbl in all_labels:
            header += f"  {lbl+'_cen':>10s}  {lbl+'_area':>10s}"
        header += f"  {'Total':>10s}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        
        for p in particles:
            d = data[wl_key][p]
            total = d['total_area']
            
            row = f"  {'P_'+str(p):>10s}"
            for lbl in all_labels:
                if lbl in d['peaks']:
                    c = d['peaks_centers'][lbl]
                    a = d['peaks'][lbl]
                    if normalize and total > 0:
                        row += f"  {c:10.1f}  {a/total:10.1%}"
                    else:
                        row += f"  {c:10.1f}  {a:10.4f}"
                else:
                    row += f"  {'---':>10s}  {'---':>10s}"
            row += f"  {total:10.4f}"
            print(row)
        
        print(f"{'='*100}")


def compare_820_532(data, save_fig=None, figsize=(12, 7), log_scale=False):
    """对比820和532总area"""
    if not data['820'] or not data['532']:
        print("Need both 820nm and 532nm data.")
        return
    
    common = sorted(set(data['820'].keys()) & set(data['532'].keys()))
    if not common:
        print("No common particles.")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    total_820 = [data['820'][p]['total_area'] for p in common]
    total_532 = [data['532'][p]['total_area'] for p in common]
    
    x = np.arange(len(common))
    width = 0.35
    
    ax = axes[0]
    ax.bar(x - width/2, total_820, width, label='820nm', color='#e41a1c', alpha=0.8)
    ax.bar(x + width/2, total_532, width, label='532nm', color='#377eb8', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{p}' for p in common], rotation=45, fontsize=8)
    ax.set_ylabel('Total Integrated Area')
    ax.set_title('Total Area: 820nm vs 532nm')
    ax.legend()
    if log_scale:
        ax.set_yscale('log')
    
    ax = axes[1]
    ratios = [t8/t5 if t5 > 0 else 0 for t8, t5 in zip(total_820, total_532)]
    ax.bar(x, ratios, color='#984ea3', alpha=0.8)
    ax.axhline(1, color='red', linestyle='--', alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f'P{p}' for p in common], rotation=45, fontsize=8)
    ax.set_ylabel('Ratio (820nm / 532nm)')
    ax.set_title('820/532 Ratio')
    if log_scale:
        ax.set_yscale('log')
    
    plt.tight_layout()
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
    plt.show()


def load_peak_intensities(data, filtered_particles=None, use_real_intensity=False, xlim=(600, 675)):
    """
    从已load的data里提取每个peak的最大intensity（不是area）
    
    Returns:
    --------
    dict: {
        '820': {
            particle_num: {
                'peak_intensities': {'P1': float, 'P2': float, ...},
                'peaks_centers': {'P1': float, ...},
                'peak_labels': [...]
            }, ...
        },
        '532': { ... }
    }
    """
    result = {'820': {}, '532': {}}
    
    for wl_key in ['820', '532']:
        if not data[wl_key]:
            continue
        
        for p_num, d in data[wl_key].items():
            df = d['df']
            mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
            df_range = df[mask]
            
            # Scale factor
            scale_factor = 1.0
            if use_real_intensity and filtered_particles:
                pname = f'Particle_{p_num}'
                spec_key = f'pl_{wl_key}'
                if pname in filtered_particles:
                    p = filtered_particles[pname]
                    pidx = d['power_index']
                    if spec_key in p and p[spec_key] is not None and pidx < len(p[spec_key]):
                        scale_factor = np.max(p[spec_key][pidx])
            
            intensities = {}
            centers = {}
            for col in d['peak_labels']:
                vals = df_range[col].values * scale_factor
                intensities[col] = np.max(vals)
                idx_max = df_range[col].values.argmax()
                centers[col] = df_range['wavelength'].values[idx_max]
            
            result[wl_key][p_num] = {
                'peak_intensities': intensities,
                'peaks_centers': centers,
                'peak_labels': d['peak_labels']
            }
    
    return result


def plot_peak_intensity_diff(data,
                              filtered_particles=None,
                              use_real_intensity=False,
                              xlim=(600, 675),
                              pairs=None,
                              figsize=(14, 10),
                              marker_size=60,
                              log_scale=False,
                              save_fig=None):
    """
    画每个peak的intensity以及peak之间的intensity差
    
    Parameters:
    -----------
    data : dict
        load_fit_csvs 返回的数据
    filtered_particles : dict or None
        原始数据，用于真实intensity
    use_real_intensity : bool
    xlim : tuple
    pairs : list of tuples or None
        要算差值的peak对，例如 [('P1','P2'), ('P2','P3')]
        None = 自动生成相邻peak对
    log_scale : bool
    save_fig : str or None
    
    Usage:
    ------
    # 自动相邻peak对
    plot_peak_intensity_diff(hand_fit_data, 
                              filtered_particles=filtered_particles,
                              use_real_intensity=True)
    
    # 指定peak对
    plot_peak_intensity_diff(hand_fit_data, 
                              pairs=[('P1','P2'), ('P1','P3')])
    """
    
    intensities = load_peak_intensities(data, filtered_particles, use_real_intensity, xlim)
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    diff_colors = ['#ff69b4', '#00ced1', '#ffd700', '#8b008b', '#32cd32']
    
    # Determine number of subplots
    has_820 = bool(intensities['820'])
    has_532 = bool(intensities['532'])
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    
    if n_cols == 0:
        print("No data.")
        return
    
    fig, axes = plt.subplots(2, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    all_stats = {}
    
    for wl_key in ['820', '532']:
        if not intensities[wl_key]:
            continue
        
        particles = sorted(intensities[wl_key].keys())
        
        # Collect all peak labels
        all_labels = []
        for p in particles:
            for lbl in intensities[wl_key][p]['peak_labels']:
                if lbl not in all_labels:
                    all_labels.append(lbl)
        
        # Auto-generate pairs if not specified
        if pairs is None:
            auto_pairs = [(all_labels[i], all_labels[i+1]) for i in range(len(all_labels)-1)]
        else:
            auto_pairs = pairs
        
        # ---- Top: absolute intensity of each peak ----
        ax_top = axes[0, col]
        
        for i, lbl in enumerate(all_labels):
            x_vals = []
            y_vals = []
            for p in particles:
                d = intensities[wl_key][p]
                if lbl in d['peak_intensities']:
                    x_vals.append(p)
                    y_vals.append(d['peak_intensities'][lbl])
            
            if x_vals:
                color = peak_colors[i % len(peak_colors)]
                ax_top.scatter(x_vals, y_vals, c=color, s=marker_size,
                              edgecolors='black', linewidths=0.5, zorder=5,
                              label=f'{lbl}')
        
        ax_top.set_xlabel('Particle Number', fontsize=11)
        ax_top.set_ylabel('Peak Intensity', fontsize=11)
        ax_top.set_title(f'{wl_key}nm - Peak Intensities', fontsize=12)
        ax_top.legend(fontsize=9)
        if log_scale:
            ax_top.set_yscale('log')
        
        # ---- Bottom: intensity differences ----
        ax_bot = axes[1, col]
        
        for j, (lbl_a, lbl_b) in enumerate(auto_pairs):
            x_vals = []
            y_vals = []
            for p in particles:
                d = intensities[wl_key][p]
                if lbl_a in d['peak_intensities'] and lbl_b in d['peak_intensities']:
                    diff = d['peak_intensities'][lbl_a] - d['peak_intensities'][lbl_b]
                    x_vals.append(p)
                    y_vals.append(diff)
            
            if x_vals:
                color = diff_colors[j % len(diff_colors)]
                ax_bot.scatter(x_vals, y_vals, c=color, s=marker_size,
                              edgecolors='black', linewidths=0.5, zorder=5,
                              label=f'{lbl_a} - {lbl_b}')
        
        ax_bot.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax_bot.set_xlabel('Particle Number', fontsize=11)
        ax_bot.set_ylabel('Intensity Difference', fontsize=11)
        ax_bot.set_title(f'{wl_key}nm - Intensity Differences', fontsize=12)
        ax_bot.legend(fontsize=9)
        
        col += 1
        
        # Print table
        all_stats[wl_key] = {'particles': particles, 'labels': all_labels, 
                              'pairs': auto_pairs, 'intensities': intensities[wl_key]}
    
    plt.suptitle('Peak Intensity & Differences', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    plt.show()
    
    # Print summary
    for wl_key, s in all_stats.items():
        print(f"\n{'='*90}")
        print(f"  {wl_key}nm Peak Intensities")
        print(f"{'='*90}")
        
        header = f"  {'Particle':>10s}"
        for lbl in s['labels']:
            header += f"  {lbl:>12s}"
        for lbl_a, lbl_b in s['pairs']:
            header += f"  {lbl_a+'-'+lbl_b:>12s}"
        print(header)
        print(f"  {'-'*(len(header)-2)}")
        
        for p in s['particles']:
            d = s['intensities'][p]
            row = f"  {'P_'+str(p):>10s}"
            for lbl in s['labels']:
                val = d['peak_intensities'].get(lbl, 0)
                row += f"  {val:12.4f}"
            for lbl_a, lbl_b in s['pairs']:
                va = d['peak_intensities'].get(lbl_a, 0)
                vb = d['peak_intensities'].get(lbl_b, 0)
                row += f"  {va-vb:12.4f}"
            print(row)
        
        print(f"{'='*90}")


def plot_intensity_diff_vs_wavelength(data,
                                       filtered_particles=None,
                                       use_real_intensity=False,
                                       xlim=(600, 675),
                                       pairs=None,
                                       figsize=(12, 7),
                                       marker_size=60,
                                       marker_alpha=0.4,
                                       avg_marker_size=200,
                                       show_errorbars=True,
                                       log_scale=False,
                                       save_fig=None):
    """
    类似 plot_areas_clean，但X轴是peak中心波长，Y轴是peak intensity（不是area）
    带平均值 + error bar
    同一个peak编号820和532同色，marker区分
    """
    
    int_data = load_peak_intensities(data, filtered_particles, use_real_intensity, xlim)
    
    if not int_data['820'] and not int_data['532']:
        print("No data.")
        return
    
    fig, ax = plt.subplots(figsize=figsize)
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    stats = {}
    
    for wl_key, marker in [('820', 'o'), ('532', 's')]:
        if not int_data[wl_key]:
            continue
        
        for p_num, d in int_data[wl_key].items():
            for i, lbl in enumerate(d['peak_labels']):
                center = d['peaks_centers'][lbl]
                intensity = d['peak_intensities'][lbl]
                color = peak_colors[i % len(peak_colors)]
                
                ax.scatter(center, intensity,
                          c=color, s=marker_size, marker=marker,
                          edgecolors='none', alpha=marker_alpha, zorder=3)
                
                key = (wl_key, i)
                if key not in stats:
                    stats[key] = {'centers': [], 'intensities': [], 'label': lbl}
                stats[key]['centers'].append(center)
                stats[key]['intensities'].append(intensity)
    
    # Average markers
    for (wl_key, peak_idx), s in stats.items():
        marker = 'o' if wl_key == '820' else 's'
        color = peak_colors[peak_idx % len(peak_colors)]
        
        mean_c = np.mean(s['centers'])
        mean_i = np.mean(s['intensities'])
        std_c = np.std(s['centers'])
        std_i = np.std(s['intensities'])
        
        ax.scatter(mean_c, mean_i,
                  c=color, s=avg_marker_size, marker=marker,
                  edgecolors='black', linewidths=1.5, zorder=10)
        
        if show_errorbars and len(s['centers']) > 1:
            ax.errorbar(mean_c, mean_i,
                       xerr=std_c, yerr=std_i,
                       fmt='none', ecolor=color, elinewidth=1.5,
                       capsize=4, capthick=1.5, zorder=9, alpha=0.8)
    
    # Legend
    all_peak_labels = []
    for wl_key in ['820', '532']:
        for p_num in int_data[wl_key]:
            for lbl in int_data[wl_key][p_num]['peak_labels']:
                if lbl not in all_peak_labels:
                    all_peak_labels.append(lbl)
    
    for i, lbl in enumerate(all_peak_labels):
        ax.scatter([], [], c=peak_colors[i % len(peak_colors)],
                  marker='o', s=80, edgecolors='black', linewidths=0.5,
                  label=f'{lbl}')
    
    ax.scatter([], [], c='gray', marker='o', s=80, edgecolors='black',
              linewidths=1, label='820nm')
    ax.scatter([], [], c='gray', marker='s', s=80, edgecolors='black',
              linewidths=1, label='532nm')
    
    ax.legend(fontsize=10, loc='best', framealpha=0.9)
    ax.set_xlabel('Peak Center Wavelength (nm)', fontsize=12)
    ax.set_ylabel('Peak Intensity', fontsize=12)
    ax.set_title('Peak Intensity vs Wavelength', fontsize=13)
    if log_scale:
        ax.set_yscale('log')
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    plt.show()

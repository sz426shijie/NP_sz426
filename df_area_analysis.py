import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import re


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def calc_df_area_adaptive(filtered_particles,
                           df_peak_type='before',
                           wl_start=600.0,
                           extend_fraction=0.5,
                           plot_example=None,
                           figsize=(8, 4)):
    """
    计算每个particle的DF spectrum在自适应范围内的area
    
    范围计算:
        L = first_df_peak - wl_start
        wl_end = first_df_peak + L * extend_fraction
        area = integral of DF spectrum from wl_start to wl_end
    
    Parameters:
    -----------
    filtered_particles : dict
    df_peak_type : str
        'before' or 'after'
    wl_start : float
        积分起点 (nm), 默认600
    extend_fraction : float
        超过第一个peak多少倍的L，默认0.5
        例如 peak在680nm, L=80nm, extend=0.5 → wl_end=680+40=720nm
    plot_example : str or int or None
        如果指定，画一个示例图。'Particle_5' 或 5
    
    Returns:
    --------
    dict: {
        particle_num: {
            'df_area': float,
            'first_peak': float,
            'wl_start': float,
            'wl_end': float,
            'L': float,
            'n_df_peaks': int
        }, ...
    }
    """
    
    results = {}
    
    for pname, pdata in filtered_particles.items():
        # 提取particle number
        match = re.match(r'Particle_(\d+)', pname)
        if not match:
            continue
        p_num = int(match.group(1))
        
        # 需要DF spectrum和peaks
        df_wl = pdata.get('df_wavelengths', None)
        df_spec = pdata.get(f'df_{df_peak_type}', None)
        
        if df_wl is None or df_spec is None:
            continue
        
        # 获取DF peaks
        if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
            continue
        
        df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
        if not df_peaks:
            continue
        
        # 第一个peak (最短波长)
        first_peak = min(df_peaks)
        
        # 计算范围
        L = first_peak - wl_start
        if L <= 0:
            continue  # peak在start之前，跳过
        
        wl_end = first_peak + L * extend_fraction
        
        # 积分
        mask = (df_wl >= wl_start) & (df_wl <= wl_end)
        wl_range = df_wl[mask]
        spec_range = df_spec[mask]
        
        if len(wl_range) < 2:
            continue
        
        # 确保升序
        sort_idx = np.argsort(wl_range)
        wl_range = wl_range[sort_idx]
        spec_range = spec_range[sort_idx]
        
        area = abs(np.trapz(spec_range, wl_range))
        
        # 计算总DF area (从wl_start往后)
        mask_total = df_wl >= wl_start
        wl_total = df_wl[mask_total]
        spec_total = df_spec[mask_total]
        sort_full = np.argsort(wl_total)
        total_area = abs(np.trapz(spec_total[sort_full], wl_total[sort_full]))
        
        results[p_num] = {
            'df_area': area,
            'df_total_area': total_area,
            'df_area_remainder': total_area - area,
            'df_area_ratio': area / total_area if total_area > 0 else 0,
            'df_area_ratio_inv': total_area / area if area > 0 else 0,
            'first_peak': first_peak,
            'wl_start': wl_start,
            'wl_end': wl_end,
            'L': L,
            'n_df_peaks': len(df_peaks)
        }
    
    print(f"\n  DF area ({df_peak_type}): {len(results)} particles")
    print(f"  Range: {wl_start}nm to first_peak + {extend_fraction}×L")
    if results:
        areas = [r['df_area'] for r in results.values()]
        print(f"  Area range: {min(areas):.1f} - {max(areas):.1f}")
        print(f"  Mean area: {np.mean(areas):.1f} ± {np.std(areas):.1f}")
    
    # Plot example
    if plot_example is not None:
        if isinstance(plot_example, int):
            plot_example = f'Particle_{plot_example}'
        _plot_df_area_example(filtered_particles, plot_example, 
                              df_peak_type, results, figsize)
    
    return results


def _plot_df_area_example(filtered_particles, pname, df_peak_type, results, figsize):
    """画一个示例图展示积分范围"""
    if pname not in filtered_particles:
        print(f"  {pname} not found")
        return
    
    match = re.match(r'Particle_(\d+)', pname)
    if not match:
        return
    p_num = int(match.group(1))
    
    if p_num not in results:
        print(f"  {pname} not in results")
        return
    
    r = results[p_num]
    pdata = filtered_particles[pname]
    df_wl = pdata['df_wavelengths']
    df_spec = pdata[f'df_{df_peak_type}']
    df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(df_wl, df_spec, 'k-', linewidth=1.5, label='DF spectrum')
    
    # 填充积分范围
    mask = (df_wl >= r['wl_start']) & (df_wl <= r['wl_end'])
    ax.fill_between(df_wl[mask], 0, df_spec[mask], 
                   alpha=0.3, color='#377eb8', label=f'Integration area')
    
    # 标注范围
    ax.axvline(r['wl_start'], color='green', linestyle='--', alpha=0.7, linewidth=1)
    ax.axvline(r['first_peak'], color='red', linestyle='--', alpha=0.7, linewidth=1,
              label=f'1st peak: {r["first_peak"]:.0f} nm')
    ax.axvline(r['wl_end'], color='orange', linestyle='--', alpha=0.7, linewidth=1,
              label=f'End: {r["wl_end"]:.0f} nm')
    
    # Mark all DF peaks
    for peak_wl in df_peaks:
        idx = np.argmin(np.abs(df_wl - peak_wl))
        ax.plot(peak_wl, df_spec[idx], 'r*', markersize=12, 
               markeredgecolor='black', markeredgewidth=0.5, zorder=10)
    
    # Annotation
    ax.annotate(f'L = {r["L"]:.0f} nm', 
               xy=((r['wl_start'] + r['first_peak'])/2, ax.get_ylim()[1]*0.9),
               ha='center', fontsize=9, color='gray')
    
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('DF scattering')
    ax.set_title(f'{pname} — DF area = {r["df_area"]:.1f}')
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(550, 850)
    plt.tight_layout()
    plt.show()


def calc_peak_ratio_from_csv(folder, numerator='P1', denominator='P2',
                              filtered_particles=None,
                              use_real_intensity=False,
                              xlim=(600, 675),
                              method='area'):
    """
    (跟dominance_analysis里的calc_peak_ratio一样，这里独立一份避免依赖)
    """
    pattern = os.path.join(folder, 'Particle_*-*-P*.csv')
    files = glob.glob(pattern)
    
    if not files:
        return None
    
    data = {'820': {}, '532': {}}
    
    for fpath in sorted(files):
        fname = os.path.basename(fpath)
        match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
        if not match:
            continue
        
        particle_num = int(match.group(1))
        wavelength = match.group(2)
        power_idx = int(match.group(3))
        
        if wavelength not in data:
            continue
        
        try:
            df = pd.read_csv(fpath)
        except:
            continue
        
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols = [c for c in df.columns if c not in non_peak_cols]
        
        if numerator not in peak_cols or denominator not in peak_cols:
            continue
        
        scale_factor = 1.0
        if use_real_intensity and filtered_particles:
            pname = f'Particle_{particle_num}'
            spec_key = f'pl_{wavelength}'
            if pname in filtered_particles:
                p = filtered_particles[pname]
                if spec_key in p and p[spec_key] is not None and power_idx < len(p[spec_key]):
                    scale_factor = np.max(p[spec_key][power_idx])
        
        mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
        df_range = df[mask].sort_values('wavelength')
        
        if len(df_range) < 2:
            continue
        
        wl = df_range['wavelength'].values
        num_vals = df_range[numerator].values * scale_factor
        den_vals = df_range[denominator].values * scale_factor
        
        if method == 'area':
            num_val = abs(np.trapz(num_vals, wl))
            den_val = abs(np.trapz(den_vals, wl))
        else:
            num_val = np.max(num_vals)
            den_val = np.max(den_vals)
        
        if den_val <= 0:
            continue
        
        data[wavelength][particle_num] = {
            'ratio': num_val / den_val,
            'num_label': numerator,
            'den_label': denominator
        }
    
    return data


def plot_df_area_vs_peak_ratio(filtered_particles,
                                csv_folder,
                                numerator='P1',
                                denominator='P2',
                                df_peak_type='before',
                                wl_start=600.0,
                                extend_fraction=0.5,
                                normalize_df_area='none',
                                use_real_intensity=False,
                                xlim_pl=(600, 690),
                                method='area',
                                figsize=(8, 6),
                                marker_size=60,
                                combined=True,
                                show_individual=True,
                                font_family='Arial',
                                font_size=11,
                                save_fig=None):
    """
    画 DF adaptive area vs PL peak ratio
    
    Parameters:
    -----------
    filtered_particles : dict
    csv_folder : str
        PL fit CSV 文件夹
    numerator, denominator : str
        PL peak ratio 的分子分母, e.g. 'P1', 'P2'
    df_peak_type : str
        'before' or 'after'
    wl_start : float
        DF积分起点 (nm)
    extend_fraction : float
        超过first peak多少倍L
    normalize_df_area : str
        'none'      = 直接用 adaptive area (raw)
        'ratio'     = adaptive_area / total_area (0-1之间)
        'inverse'   = total_area / adaptive_area (>1)
        'remainder' = total_area - adaptive_area (剩余部分的面积)
    use_real_intensity : bool
    xlim_pl : tuple
        PL积分范围
    method : str
        'area' or 'intensity'
    combined : bool
        True = 820和532在同一张图
    show_individual : bool
        True = 每个particle一个点
        False = 按DF area分bin只画mean±SEM
    
    Usage:
    ------
    # Raw DF area
    plot_df_area_vs_peak_ratio(..., normalize_df_area='none')
    
    # Normalized: what fraction of total DF is in this range
    plot_df_area_vs_peak_ratio(..., normalize_df_area='ratio')
    
    # Inverse: how much bigger is total vs this range
    plot_df_area_vs_peak_ratio(..., normalize_df_area='inverse')
    """
    
    # Paper style
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'legend.fontsize': font_size - 1,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.linewidth': 1.2,
    })
    
    # 1. Calculate DF areas
    df_areas = calc_df_area_adaptive(
        filtered_particles, df_peak_type=df_peak_type,
        wl_start=wl_start, extend_fraction=extend_fraction
    )
    
    # 2. Calculate PL peak ratios
    ratio_data = calc_peak_ratio_from_csv(
        csv_folder, numerator=numerator, denominator=denominator,
        filtered_particles=filtered_particles,
        use_real_intensity=use_real_intensity,
        xlim=xlim_pl, method=method
    )
    
    if ratio_data is None:
        print("  No PL ratio data found.")
        return
    
    # Determine which df_area key to use
    if normalize_df_area == 'ratio':
        area_key = 'df_area_ratio'
        x_label = f'DF area fraction ({df_peak_type})'
    elif normalize_df_area == 'inverse':
        area_key = 'df_area_ratio_inv'
        x_label = f'DF total/adaptive area ({df_peak_type})'
    elif normalize_df_area == 'remainder':
        area_key = 'df_area_remainder'
        x_label = f'DF area outside adaptive range ({df_peak_type})'
    else:
        area_key = 'df_area'
        x_label = f'DF area ({df_peak_type}, {wl_start:.0f}nm to peak+{extend_fraction}L)'
    
    has_820 = bool(ratio_data['820'])
    has_532 = bool(ratio_data['532'])
    
    if not has_820 and not has_532:
        print("  No PL ratio data.")
        return
    
    if combined:
        fig, ax = plt.subplots(figsize=figsize)
        
        for wl_key, marker, color in [('820', 'o', '#e41a1c'), ('532', 's', '#377eb8')]:
            if not ratio_data[wl_key]:
                continue
            
            x_vals = []
            y_vals = []
            
            for p_num in sorted(ratio_data[wl_key].keys()):
                if p_num not in df_areas:
                    continue
                
                x_vals.append(df_areas[p_num][area_key])
                y_vals.append(ratio_data[wl_key][p_num]['ratio'])
            
            if not x_vals:
                continue
            
            x_vals = np.array(x_vals)
            y_vals = np.array(y_vals)
            
            if show_individual:
                ax.scatter(x_vals, y_vals, c=color, marker=marker, s=marker_size,
                          edgecolors='black', linewidths=0.5, alpha=0.7,
                          zorder=5, label=f'{wl_key} nm')
            else:
                # Bin by DF area quartiles
                n_bins = min(5, len(x_vals) // 2)
                if n_bins < 2:
                    n_bins = 2
                bin_edges = np.percentile(x_vals, np.linspace(0, 100, n_bins + 1))
                bin_edges[-1] += 1  # include max
                
                bin_means_x = []
                bin_means_y = []
                bin_sems_y = []
                
                for i in range(len(bin_edges) - 1):
                    in_bin = (x_vals >= bin_edges[i]) & (x_vals < bin_edges[i+1])
                    n_in = np.sum(in_bin)
                    if n_in > 0:
                        bin_means_x.append(np.mean(x_vals[in_bin]))
                        bin_means_y.append(np.mean(y_vals[in_bin]))
                        sem = np.std(y_vals[in_bin], ddof=1) / np.sqrt(n_in) if n_in > 1 else 0
                        bin_sems_y.append(sem)
                
                if bin_means_x:
                    ax.errorbar(bin_means_x, bin_means_y, yerr=bin_sems_y,
                               fmt=marker, color=color, markersize=10,
                               markerfacecolor=color, markeredgecolor='black',
                               markeredgewidth=0.8, capsize=5, capthick=1.5,
                               elinewidth=1.5, label=f'{wl_key} nm', zorder=5)
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(f'{numerator} / {denominator}')
        ax.legend(frameon=False)
        plt.tight_layout()
        
        if save_fig:
            _save_fig(save_fig)
        plt.show()
    
    else:
        n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
        fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False)
        
        col = 0
        for wl_key in ['820', '532']:
            if not ratio_data[wl_key]:
                continue
            
            ax = axes[0, col]
            
            x_vals = []
            y_vals = []
            
            for p_num in sorted(ratio_data[wl_key].keys()):
                if p_num not in df_areas:
                    continue
                x_vals.append(df_areas[p_num][area_key])
                y_vals.append(ratio_data[wl_key][p_num]['ratio'])
            
            if x_vals:
                color = '#e41a1c' if wl_key == '820' else '#377eb8'
                ax.scatter(x_vals, y_vals, c=color, s=marker_size,
                          edgecolors='black', linewidths=0.5, alpha=0.7, zorder=5)
            
            ax.set_xlabel(x_label)
            ax.set_ylabel(f'{numerator} / {denominator}')
            ax.set_title(f'{wl_key} nm')
            ax.legend(frameon=False)
            
            col += 1
        
        plt.tight_layout()
        
        if save_fig:
            _save_fig(save_fig)
        plt.show()
    
    # Print summary
    _print_df_area_ratio_table(df_areas, ratio_data, numerator, denominator)
    
    return df_areas, ratio_data


def _print_df_area_ratio_table(df_areas, ratio_data, num_lbl, den_lbl):
    """Print combined table"""
    for wl_key in ['820', '532']:
        if not ratio_data[wl_key]:
            continue
        
        common = sorted(set(ratio_data[wl_key].keys()) & set(df_areas.keys()))
        if not common:
            continue
        
        print(f"\n{'='*80}")
        print(f"  {wl_key}nm - DF Area vs {num_lbl}/{den_lbl}")
        print(f"{'='*80}")
        print(f"  {'Particle':>10s}  {'1st peak':>10s}  {'Range':>18s}  {'DF area':>12s}  {f'{num_lbl}/{den_lbl}':>12s}")
        print(f"  {'-'*68}")
        
        for p in common:
            d = df_areas[p]
            r = ratio_data[wl_key][p]['ratio']
            print(f"  {'P_'+str(p):>10s}  {d['first_peak']:10.1f}  "
                  f"{d['wl_start']:.0f}-{d['wl_end']:.0f}nm  "
                  f"{d['df_area']:12.1f}  {r:12.3f}")
        
        print(f"{'='*80}")


def get_df_intensity_at_wavelength(filtered_particles, target_wl,
                                    df_peak_type='before',
                                    window=5.0):
    """
    获取每个particle在指定波长处的DF scattering intensity
    
    Parameters:
    -----------
    target_wl : float
        目标波长 (nm), e.g. 532 or 820
    df_peak_type : str
        'before' or 'after'
    window : float
        在 target_wl ± window 范围内取平均 (避免噪声), 默认 ±5nm
        设为0则取最近的单个点
    
    Returns:
    --------
    dict: { particle_num: {'intensity': float, 'wavelength_used': float} }
    """
    results = {}
    
    for pname, pdata in filtered_particles.items():
        match = re.match(r'Particle_(\d+)', pname)
        if not match:
            continue
        p_num = int(match.group(1))
        
        df_wl = pdata.get('df_wavelengths', None)
        df_spec = pdata.get(f'df_{df_peak_type}', None)
        
        if df_wl is None or df_spec is None:
            continue
        
        if window > 0:
            mask = (df_wl >= target_wl - window) & (df_wl <= target_wl + window)
            if np.sum(mask) > 0:
                intensity = np.mean(df_spec[mask])
                wl_used = target_wl
            else:
                continue
        else:
            idx = np.argmin(np.abs(df_wl - target_wl))
            intensity = df_spec[idx]
            wl_used = df_wl[idx]
        
        results[p_num] = {
            'intensity': intensity,
            'wavelength_used': wl_used
        }
    
    return results


def plot_df_excitation_vs_peak_ratio(filtered_particles,
                                      csv_folder,
                                      numerator='P1',
                                      denominator='P2',
                                      df_peak_type='before',
                                      window=5.0,
                                      use_real_intensity=False,
                                      xlim_pl=(600, 690),
                                      method='area',
                                      figsize=(8, 6),
                                      marker_size=60,
                                      combined=True,
                                      show_individual=True,
                                      n_bins=5,
                                      font_family='Arial',
                                      font_size=11,
                                      save_fig=None):
    """
    X轴 = DF scattering intensity at excitation wavelength (532 or 820nm)
    Y轴 = PL peak ratio
    
    对于820nm的PL数据，x取DF在820nm处的scattering intensity
    对于532nm的PL数据，x取DF在532nm处的scattering intensity
    
    Parameters:
    -----------
    filtered_particles : dict
    csv_folder : str
    numerator, denominator : str
        PL peak ratio e.g. 'P1', 'P2'
    df_peak_type : str
        'before' or 'after'
    window : float
        DF取值范围 ±nm (0=单点, 5=±5nm平均)
    combined : bool
        True = 820和532同一张图
    show_individual : bool
        True = 每个particle一个点
        False = 分bin画mean±SEM
    n_bins : int
        show_individual=False时分几个bin
    
    Usage:
    ------
    plot_df_excitation_vs_peak_ratio(
        filtered_particles,
        r'C:\\np_python\\lab1',
        numerator='P1', denominator='P2',
        combined=True,
        save_fig='df_exc_vs_ratio'
    )
    """
    
    # Paper style
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'legend.fontsize': font_size - 1,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.linewidth': 1.2,
    })
    
    # Get PL peak ratios
    ratio_data = calc_peak_ratio_from_csv(
        csv_folder, numerator=numerator, denominator=denominator,
        filtered_particles=filtered_particles,
        use_real_intensity=use_real_intensity,
        xlim=xlim_pl, method=method
    )
    
    if ratio_data is None:
        print("  No PL ratio data.")
        return
    
    # Get DF intensities at excitation wavelengths
    df_int_532 = get_df_intensity_at_wavelength(
        filtered_particles, 532.0, df_peak_type=df_peak_type, window=window)
    df_int_820 = get_df_intensity_at_wavelength(
        filtered_particles, 820.0, df_peak_type=df_peak_type, window=window)
    
    has_820 = bool(ratio_data['820'])
    has_532 = bool(ratio_data['532'])
    
    if not has_820 and not has_532:
        print("  No data.")
        return
    
    if combined:
        fig, ax = plt.subplots(figsize=figsize)
        
        for wl_key, marker, color, df_int in [
            ('820', 'o', '#e41a1c', df_int_820),
            ('532', 's', '#377eb8', df_int_532)
        ]:
            if not ratio_data[wl_key]:
                continue
            
            x_vals = []
            y_vals = []
            
            for p_num in sorted(ratio_data[wl_key].keys()):
                if p_num not in df_int:
                    continue
                x_vals.append(df_int[p_num]['intensity'])
                y_vals.append(ratio_data[wl_key][p_num]['ratio'])
            
            if not x_vals:
                continue
            
            x_vals = np.array(x_vals)
            y_vals = np.array(y_vals)
            
            if show_individual:
                ax.scatter(x_vals, y_vals, c=color, marker=marker, s=marker_size,
                          edgecolors='black', linewidths=0.5, alpha=0.7,
                          zorder=5, label=f'{wl_key} nm')
            else:
                # Bin by DF intensity
                nb = min(n_bins, len(x_vals) // 2)
                if nb < 2:
                    nb = 2
                bin_edges = np.percentile(x_vals, np.linspace(0, 100, nb + 1))
                bin_edges[-1] += 1e-10
                
                bx, by, be = [], [], []
                for i in range(len(bin_edges) - 1):
                    in_bin = (x_vals >= bin_edges[i]) & (x_vals < bin_edges[i+1])
                    n_in = np.sum(in_bin)
                    if n_in > 0:
                        bx.append(np.mean(x_vals[in_bin]))
                        by.append(np.mean(y_vals[in_bin]))
                        sem = np.std(y_vals[in_bin], ddof=1) / np.sqrt(n_in) if n_in > 1 else 0
                        be.append(sem)
                
                if bx:
                    ax.errorbar(bx, by, yerr=be,
                               fmt=marker, color=color, markersize=10,
                               markerfacecolor=color, markeredgecolor='black',
                               markeredgewidth=0.8, capsize=5, capthick=1.5,
                               elinewidth=1.5, label=f'{wl_key} nm', zorder=5)
        
        ax.set_xlabel(f'DF scattering at excitation wavelength ({df_peak_type})')
        ax.set_ylabel(f'{numerator} / {denominator}')
        ax.legend(frameon=False)
        plt.tight_layout()
        
        if save_fig:
            _save_fig(save_fig)
        plt.show()
    
    else:
        n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
        fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False)
        
        col = 0
        for wl_key, df_int in [('820', df_int_820), ('532', df_int_532)]:
            if not ratio_data[wl_key]:
                continue
            
            ax = axes[0, col]
            color = '#e41a1c' if wl_key == '820' else '#377eb8'
            
            x_vals = []
            y_vals = []
            
            for p_num in sorted(ratio_data[wl_key].keys()):
                if p_num not in df_int:
                    continue
                x_vals.append(df_int[p_num]['intensity'])
                y_vals.append(ratio_data[wl_key][p_num]['ratio'])
            
            if x_vals:
                x_vals = np.array(x_vals)
                y_vals = np.array(y_vals)
                
                if show_individual:
                    ax.scatter(x_vals, y_vals, c=color, s=marker_size,
                              edgecolors='black', linewidths=0.5, alpha=0.7, zorder=5)
                else:
                    nb = min(n_bins, len(x_vals) // 2)
                    if nb < 2:
                        nb = 2
                    bin_edges = np.percentile(x_vals, np.linspace(0, 100, nb + 1))
                    bin_edges[-1] += 1e-10
                    
                    bx, by, be = [], [], []
                    for i in range(len(bin_edges) - 1):
                        in_bin = (x_vals >= bin_edges[i]) & (x_vals < bin_edges[i+1])
                        n_in = np.sum(in_bin)
                        if n_in > 0:
                            bx.append(np.mean(x_vals[in_bin]))
                            by.append(np.mean(y_vals[in_bin]))
                            sem = np.std(y_vals[in_bin], ddof=1) / np.sqrt(n_in) if n_in > 1 else 0
                            be.append(sem)
                    
                    if bx:
                        ax.errorbar(bx, by, yerr=be,
                                   fmt='o', color=color, markersize=10,
                                   markerfacecolor=color, markeredgecolor='black',
                                   markeredgewidth=0.8, capsize=5, capthick=1.5,
                                   elinewidth=1.5, zorder=5)
            
            ax.set_xlabel(f'DF scattering at {wl_key} nm ({df_peak_type})')
            ax.set_ylabel(f'{numerator} / {denominator}')
            ax.set_title(f'{wl_key} nm')
            
            col += 1
        
        plt.tight_layout()
        
        if save_fig:
            _save_fig(save_fig)
        plt.show()
    
    # Print summary
    for wl_key, df_int in [('820', df_int_820), ('532', df_int_532)]:
        if not ratio_data[wl_key]:
            continue
        
        common = sorted(set(ratio_data[wl_key].keys()) & set(df_int.keys()))
        if not common:
            continue
        
        print(f"\n{'='*70}")
        print(f"  {wl_key}nm - DF@{wl_key}nm vs {numerator}/{denominator}")
        print(f"{'='*70}")
        print(f"  {'Particle':>10s}  {'DF intensity':>14s}  {f'{numerator}/{denominator}':>12s}")
        print(f"  {'-'*40}")
        
        for p in common:
            print(f"  {'P_'+str(p):>10s}  {df_int[p]['intensity']:14.2f}  "
                  f"{ratio_data[wl_key][p]['ratio']:12.3f}")
        
        print(f"{'='*70}")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import re

# ==================== Wavelength colors (edit these) ====================
COLOR_820 = '#db732b'
COLOR_532 = '#1fb45c'
# ========================================================================


def _save_figure(save_fig, dpi=300):
    """Save figure as both PDF and PNG. 
    If save_fig has an extension it's replaced with .pdf and .png.
    If no extension, both are appended."""
    if save_fig is None:
        return
    
    base, ext = os.path.splitext(save_fig)
    if not ext:
        base = save_fig
    
    pdf_path = base + '.pdf'
    png_path = base + '.png'
    
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(png_path, dpi=dpi, bbox_inches='tight')
    print(f"  Figure saved to: {pdf_path} and {png_path}")


def calc_dominance_from_csv(folder, filtered_particles=None,
                             use_real_intensity=False,
                             xlim=(600, 675),
                             method='area',
                             dominant_peak=None):
    """
    从hand-fit的CSV读取PL peak数据，计算每个particle的dominance (beta factor)
    
    beta_mode = Gamma_main / Gamma_total
    
    用area或intensity来近似:
        beta = max_peak_area / total_area   (method='area')
        beta = max_peak_intensity / sum(all_peak_intensities)  (method='intensity')
    
    Parameters:
    -----------
    folder : str
        CSV文件所在文件夹
    filtered_particles : dict or None
        原始数据，用于获取真实intensity
    use_real_intensity : bool
    xlim : tuple
        积分范围
    method : str
        'area' = 用integrated area算dominance
        'intensity' = 用peak最大值算dominance
    dominant_peak : str or None
        指定哪个peak算dominance，例如 'P2'
        None = 自动选最强的peak
    
    Returns:
    --------
    dict: {
        '820': {
            particle_num: {
                'dominance': float,           # beta of dominant peak
                'dominant_peak': str,          # label of dominant peak
                'dominant_center': float,      # center of dominant peak (nm)
                'all_peaks': {label: {'area': float, 'intensity': float, 'center': float, 'fraction': float}},
                'total_area': float,
                'n_peaks': int,
                'power_index': int
            }, ...
        },
        '532': { ... }
    }
    """
    pattern = os.path.join(folder, 'Particle_*-*-P*.csv')
    files = glob.glob(pattern)
    
    if not files:
        print(f"No CSV files found in {folder}")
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
        
        if 'wavelength' not in df.columns or len(peak_cols) == 0:
            continue
        
        # Scale factor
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
        
        # 计算每个peak的area和intensity
        peak_info = {}
        total_area = 0
        total_intensity = 0
        
        for col in peak_cols:
            vals = df_range[col].values * scale_factor
            area = abs(np.trapz(vals, wl))
            intensity = np.max(vals)
            idx_max = df_range[col].values.argmax()
            center = wl[idx_max]
            
            peak_info[col] = {
                'area': area,
                'intensity': intensity,
                'center': center
            }
            total_area += area
            total_intensity += intensity
        
        # 计算fraction和dominance
        if method == 'area':
            for col in peak_cols:
                peak_info[col]['fraction'] = peak_info[col]['area'] / total_area if total_area > 0 else 0
            if dominant_peak is not None and dominant_peak in peak_info:
                chosen_peak = dominant_peak
            else:
                chosen_peak = max(peak_info, key=lambda k: peak_info[k]['area'])
            dominance = peak_info[chosen_peak]['fraction']
        else:  # intensity
            for col in peak_cols:
                peak_info[col]['fraction'] = peak_info[col]['intensity'] / total_intensity if total_intensity > 0 else 0
            if dominant_peak is not None and dominant_peak in peak_info:
                chosen_peak = dominant_peak
            else:
                chosen_peak = max(peak_info, key=lambda k: peak_info[k]['intensity'])
            dominance = peak_info[chosen_peak]['fraction']
        
        data[wavelength][particle_num] = {
            'dominance': dominance,
            'dominant_peak': chosen_peak,
            'dominant_center': peak_info[chosen_peak]['center'],
            'all_peaks': peak_info,
            'total_area': total_area,
            'total_intensity': total_intensity,
            'n_peaks': len(peak_cols),
            'power_index': power_idx,
            'peak_labels': peak_cols
        }
    
    # Print summary
    mode_str = f"fixed={dominant_peak}" if dominant_peak else "auto (strongest)"
    print(f"\n  Dominance mode: {mode_str}, method={method}")
    for wl_key in ['820', '532']:
        n = len(data[wl_key])
        if n > 0:
            particles = sorted(data[wl_key].keys())
            dominances = [data[wl_key][p]['dominance'] for p in particles]
            dom_peaks = [data[wl_key][p]['dominant_peak'] for p in particles]
            print(f"\n  {wl_key}nm: {n} particles")
            print(f"    Dominant peak used: {set(dom_peaks)}")
            print(f"    Dominance range: {min(dominances):.3f} - {max(dominances):.3f}")
            print(f"    Mean dominance: {np.mean(dominances):.3f} +/- {np.std(dominances):.3f}")
    
    return data


def plot_dominance(dom_data, 
                   figsize=(14, 10),
                   save_fig=None):
    """
    画dominance总览图
    
    Parameters:
    -----------
    dom_data : dict
        calc_dominance_from_csv 返回的数据
    """
    if dom_data is None:
        return
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    has_820 = bool(dom_data['820'])
    has_532 = bool(dom_data['532'])
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    
    if n_cols == 0:
        print("No data.")
        return
    
    fig, axes = plt.subplots(3, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    for wl_key in ['820', '532']:
        if not dom_data[wl_key]:
            continue
        
        particles = sorted(dom_data[wl_key].keys())
        
        # ---- Row 0: Dominance per particle ----
        ax = axes[0, col]
        dominances = [dom_data[wl_key][p]['dominance'] for p in particles]
        dominant_labels = [dom_data[wl_key][p]['dominant_peak'] for p in particles]
        
        # Color by which peak is dominant
        all_labels = []
        for p in particles:
            for lbl in dom_data[wl_key][p]['peak_labels']:
                if lbl not in all_labels:
                    all_labels.append(lbl)
        
        for p, dom, dlbl in zip(particles, dominances, dominant_labels):
            idx = all_labels.index(dlbl) if dlbl in all_labels else 0
            color = peak_colors[idx % len(peak_colors)]
            ax.scatter(p, dom, c=color, s=60, edgecolors='black', linewidths=0.5, zorder=5)
        
        ax.axhline(np.mean(dominances), color='red', linestyle='--', alpha=0.5,
                  label=f'Mean: {np.mean(dominances):.3f}')
        ax.set_xlabel('Particle Number', fontsize=11)
        ax.set_ylabel('Dominance (beta)', fontsize=11)
        ax.set_title(f'{wl_key}nm - Dominance per Particle', fontsize=12)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=9)
        
        # ---- Row 1: All peak fractions stacked ----
        ax = axes[1, col]
        x = np.arange(len(particles))
        bottom = np.zeros(len(particles))
        
        for i, lbl in enumerate(all_labels):
            fracs = []
            for p in particles:
                d = dom_data[wl_key][p]
                if lbl in d['all_peaks']:
                    fracs.append(d['all_peaks'][lbl]['fraction'])
                else:
                    fracs.append(0)
            
            color = peak_colors[i % len(peak_colors)]
            ax.bar(x, fracs, bottom=bottom, color=color, alpha=0.8,
                  label=lbl, edgecolor='white', linewidth=0.5)
            bottom += np.array(fracs)
        
        ax.set_xticks(x[::max(1, len(x)//15)])
        ax.set_xticklabels([f'{particles[i]}' for i in range(0, len(particles), max(1, len(particles)//15))],
                          rotation=45, fontsize=7)
        ax.set_xlabel('Particle Number', fontsize=11)
        ax.set_ylabel('Fraction', fontsize=11)
        ax.set_title(f'{wl_key}nm - Peak Fractions (Stacked)', fontsize=12)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=9)
        
        # ---- Row 2: Dominance histogram ----
        ax = axes[2, col]
        ax.hist(dominances, bins=np.linspace(0, 1, 21), color='steelblue',
               edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(dominances), color='red', linestyle='--', linewidth=2,
                  label=f'Mean: {np.mean(dominances):.3f}')
        ax.axvline(np.median(dominances), color='orange', linestyle='--', linewidth=2,
                  label=f'Median: {np.median(dominances):.3f}')
        ax.set_xlabel('Dominance (beta)', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'{wl_key}nm - Dominance Distribution', fontsize=12)
        ax.legend(fontsize=9)
        
        col += 1
    
    plt.suptitle('PL Mode Dominance Analysis', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        _save_figure(save_fig)
    plt.show()


def plot_dominance_vs_df(dom_data, filtered_particles,
                          df_peak_type='before',
                          df_binning='highest_intensity',
                          figsize=(14, 10),
                          marker_size=60,
                          save_fig=None):
    """
    画 PL dominance vs DF peak wavelength
    看 plasmonic mode 位置如何影响 PL 的 mode selection
    
    Parameters:
    -----------
    dom_data : dict
        calc_dominance_from_csv 返回的数据
    filtered_particles : dict
        原始数据（含df_peaks信息）
    df_peak_type : str
        'before' or 'after' - 用哪个DF峰
    df_binning : str
        'highest_intensity' - 用DF最强峰的位置
        'first_peak' - 用DF第一个峰（最短波长）
        'all_peaks' - 画所有DF峰（一个particle可能出现多次）
    """
    if dom_data is None:
        return
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    has_820 = bool(dom_data['820'])
    has_532 = bool(dom_data['532'])
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    
    if n_cols == 0:
        return
    
    fig, axes = plt.subplots(2, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    for wl_key in ['820', '532']:
        if not dom_data[wl_key]:
            continue
        
        particles = sorted(dom_data[wl_key].keys())
        
        # 收集DF peak + PL dominance
        df_wavelengths = []
        pl_dominances = []
        pl_dominant_centers = []
        n_df_peaks_list = []
        particle_nums = []
        
        for p_num in particles:
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            if not df_peaks:
                continue
            
            n_df_peaks = len(df_peaks)
            dom = dom_data[wl_key][p_num]['dominance']
            dom_center = dom_data[wl_key][p_num]['dominant_center']
            
            if df_binning == 'highest_intensity':
                # 找DF最强峰
                df_key = f'df_{df_peak_type}'
                df_spectrum = pdata.get(df_key, None)
                df_wl = pdata.get('df_wavelengths', None)
                
                if df_spectrum is not None and df_wl is not None:
                    best_peak = None
                    best_intensity = -np.inf
                    for peak_wl in df_peaks:
                        idx = np.argmin(np.abs(df_wl - peak_wl))
                        if df_spectrum[idx] > best_intensity:
                            best_intensity = df_spectrum[idx]
                            best_peak = peak_wl
                    
                    if best_peak is not None:
                        df_wavelengths.append(best_peak)
                        pl_dominances.append(dom)
                        pl_dominant_centers.append(dom_center)
                        n_df_peaks_list.append(n_df_peaks)
                        particle_nums.append(p_num)
            
            elif df_binning == 'first_peak':
                first_peak = sorted(df_peaks)[0]
                df_wavelengths.append(first_peak)
                pl_dominances.append(dom)
                pl_dominant_centers.append(dom_center)
                n_df_peaks_list.append(n_df_peaks)
                particle_nums.append(p_num)
            
            elif df_binning == 'all_peaks':
                for peak_wl in df_peaks:
                    df_wavelengths.append(peak_wl)
                    pl_dominances.append(dom)
                    pl_dominant_centers.append(dom_center)
                    n_df_peaks_list.append(n_df_peaks)
                    particle_nums.append(p_num)
        
        if not df_wavelengths:
            col += 1
            continue
        
        df_wavelengths = np.array(df_wavelengths)
        pl_dominances = np.array(pl_dominances)
        pl_dominant_centers = np.array(pl_dominant_centers)
        n_df_peaks_arr = np.array(n_df_peaks_list)
        
        # ---- Top: Dominance vs DF peak wavelength ----
        ax = axes[0, col]
        scatter = ax.scatter(df_wavelengths, pl_dominances, 
                            c=n_df_peaks_arr, cmap='viridis',
                            s=marker_size, edgecolors='black', linewidths=0.5,
                            zorder=5, alpha=0.7)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('# DF peaks', fontsize=10)
        
        ax.set_xlabel(f'DF peak wavelength (nm)', fontsize=11)
        ax.set_ylabel('PL Dominance (beta)', fontsize=11)
        ax.set_title(f'{wl_key}nm - Dominance vs DF Peak', fontsize=12)
        ax.set_ylim(0, 1)
        
        # ---- Bottom: PL dominant center vs DF peak wavelength ----
        ax = axes[1, col]
        scatter2 = ax.scatter(df_wavelengths, pl_dominant_centers,
                             c=pl_dominances, cmap='RdYlGn',
                             s=marker_size, edgecolors='black', linewidths=0.5,
                             zorder=5, alpha=0.7, vmin=0, vmax=1)
        cbar2 = plt.colorbar(scatter2, ax=ax)
        cbar2.set_label('Dominance', fontsize=10)
        
        # 画对角线 (DF peak = PL peak)
        lims = [min(df_wavelengths.min(), pl_dominant_centers.min()) - 10,
                max(df_wavelengths.max(), pl_dominant_centers.max()) + 10]
        ax.plot(lims, lims, 'k--', alpha=0.3, label='DF = PL')
        
        ax.set_xlabel(f'DF peak wavelength (nm)', fontsize=11)
        ax.set_ylabel('PL Dominant Peak Center (nm)', fontsize=11)
        ax.set_title(f'{wl_key}nm - PL vs DF Peak Position', fontsize=12)
        ax.legend(fontsize=9)
        
        col += 1
    
    plt.suptitle('PL Dominance vs DF Scattering Peaks', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        _save_figure(save_fig)
    plt.show()


def plot_dominance_by_df_bin(dom_data, filtered_particles,
                              df_peak_type='before',
                              bin_edges=None,
                              bin_size=10,
                              wavelength_range=(650, 750),
                              peak_count_range=(1, 10),
                              figsize=(14, 8),
                              save_fig=None):
    """
    按DF peak wavelength bin分组，画每个bin的PL dominance分布
    
    Parameters:
    -----------
    dom_data : dict
    filtered_particles : dict
    bin_edges : list or None
    bin_size : float
    peak_count_range : tuple
        只包含有这么多DF peaks的particles
    """
    if dom_data is None:
        return
    
    if bin_edges is None:
        bin_edges = np.arange(wavelength_range[0], wavelength_range[1] + bin_size, bin_size)
    
    bin_labels = [f'{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}' for i in range(len(bin_edges)-1)]
    
    has_820 = bool(dom_data['820'])
    has_532 = bool(dom_data['532'])
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    
    if n_cols == 0:
        return
    
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    for wl_key in ['820', '532']:
        if not dom_data[wl_key]:
            continue
        
        # 按bin收集dominance
        bin_dominances = {lbl: [] for lbl in bin_labels}
        
        for p_num in sorted(dom_data[wl_key].keys()):
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            n_peaks = len(df_peaks)
            
            if not (peak_count_range[0] <= n_peaks <= peak_count_range[1]):
                continue
            
            # 用最强DF峰做binning
            df_key = f'df_{df_peak_type}'
            df_spectrum = pdata.get(df_key, None)
            df_wl_arr = pdata.get('df_wavelengths', None)
            
            best_peak = sorted(df_peaks)[0]  # default to first peak
            if df_spectrum is not None and df_wl_arr is not None:
                best_intensity = -np.inf
                for peak_wl in df_peaks:
                    idx = np.argmin(np.abs(df_wl_arr - peak_wl))
                    if df_spectrum[idx] > best_intensity:
                        best_intensity = df_spectrum[idx]
                        best_peak = peak_wl
            
            bin_idx = np.digitize(best_peak, bin_edges) - 1
            if 0 <= bin_idx < len(bin_labels):
                dom = dom_data[wl_key][p_num]['dominance']
                bin_dominances[bin_labels[bin_idx]].append(dom)
        
        # Box plot
        ax = axes[0, col]
        
        non_empty = [(lbl, vals) for lbl, vals in bin_dominances.items() if vals]
        if non_empty:
            labels_plot = [item[0] for item in non_empty]
            values_plot = [item[1] for item in non_empty]
            
            bp = ax.boxplot(values_plot, labels=labels_plot, patch_artist=True)
            
            colors_box = plt.cm.viridis(np.linspace(0.3, 0.9, len(non_empty)))
            for patch, color in zip(bp['boxes'], colors_box):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            # Overlay scatter
            for i, vals in enumerate(values_plot):
                x_jitter = np.random.normal(i + 1, 0.05, len(vals))
                ax.scatter(x_jitter, vals, c='black', s=20, alpha=0.5, zorder=5)
            
            # 标注n
            for i, vals in enumerate(values_plot):
                ax.text(i + 1, ax.get_ylim()[1] * 0.95, f'n={len(vals)}',
                       ha='center', fontsize=8, color='gray')
        
        ax.set_xlabel(f'DF peak bin (nm)', fontsize=11)
        ax.set_ylabel('PL Dominance (beta)', fontsize=11)
        ax.set_title(f'{wl_key}nm', fontsize=12)
        ax.set_ylim(0, 1)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        
        col += 1
    
    plt.suptitle('PL Dominance by DF Peak Wavelength Bin', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        _save_figure(save_fig)
    plt.show()


def print_dominance_table(dom_data):
    """打印dominance详细表"""
    for wl_key in ['820', '532']:
        if not dom_data[wl_key]:
            continue
        
        particles = sorted(dom_data[wl_key].keys())
        
        print(f"\n{'='*100}")
        print(f"  {wl_key}nm - Dominance Table")
        print(f"{'='*100}")
        
        # 收集所有labels
        all_labels = []
        for p in particles:
            for lbl in dom_data[wl_key][p]['peak_labels']:
                if lbl not in all_labels:
                    all_labels.append(lbl)
        
        header = f"  {'Particle':>10s}  {'Dominant':>10s}  {'Beta':>8s}"
        for lbl in all_labels:
            header += f"  {lbl+'_frac':>10s}"
        print(header)
        print(f"  {'-'*(len(header)-2)}")
        
        for p in particles:
            d = dom_data[wl_key][p]
            row = f"  {'P_'+str(p):>10s}  {d['dominant_peak']:>10s}  {d['dominance']:8.3f}"
            for lbl in all_labels:
                if lbl in d['all_peaks']:
                    row += f"  {d['all_peaks'][lbl]['fraction']:10.1%}"
                else:
                    row += f"  {'---':>10s}"
            print(row)
        
        print(f"{'='*100}")


def plot_dominance_vs_df_peak_count(dom_data, filtered_particles,
                                     df_peak_type='before',
                                     figsize=(14, 6),
                                     marker_size=50,
                                     jitter=0.15,
                                     save_fig=None):
    """
    画 PL dominance (beta) vs DF peak数量
    
    物理意义：cavity支持的mode越多(DF peak越多)，PL的mode selectivity是否下降？
    如果beta随DF peak数量下降，说明更多的cavity mode在"抢"QD的发射，
    每个mode分到的Purcell增强比例变小。
    
    Parameters:
    -----------
    dom_data : dict
        calc_dominance_from_csv 返回的数据
    filtered_particles : dict
        原始数据（含df_peaks信息）
    df_peak_type : str
        'before' or 'after'
    jitter : float
        散点水平抖动量（避免重叠）
    
    Usage:
    ------
    plot_dominance_vs_df_peak_count(dom_data, filtered_particles,
        df_peak_type='before', save_fig='beta_vs_npeaks.png')
    """
    if dom_data is None:
        return
    
    has_820 = bool(dom_data['820'])
    has_532 = bool(dom_data['532'])
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    
    if n_cols == 0:
        return
    
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    for wl_key in ['820', '532']:
        if not dom_data[wl_key]:
            continue
        
        ax = axes[0, col]
        
        # 收集 (n_df_peaks, dominance) pairs
        by_n_peaks = {}
        
        for p_num in sorted(dom_data[wl_key].keys()):
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            n_df = len(df_peaks)
            
            if n_df == 0:
                continue
            
            dom = dom_data[wl_key][p_num]['dominance']
            
            if n_df not in by_n_peaks:
                by_n_peaks[n_df] = []
            by_n_peaks[n_df].append(dom)
        
        if not by_n_peaks:
            col += 1
            continue
        
        # Box plot
        sorted_n = sorted(by_n_peaks.keys())
        box_data = [by_n_peaks[n] for n in sorted_n]
        
        bp = ax.boxplot(box_data, positions=sorted_n, widths=0.5,
                       patch_artist=True, showfliers=False)
        
        colors_box = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_n)))
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for median in bp['medians']:
            median.set_visible(False)
        
        # Overlay scatter with jitter
        for n, vals in by_n_peaks.items():
            x_jitter = np.random.normal(n, jitter, len(vals))
            ax.scatter(x_jitter, vals, c='black', s=marker_size,
                      alpha=0.5, edgecolors='white', linewidths=0.5, zorder=5)
        
        # Mean trend line
        means = [np.mean(by_n_peaks[n]) for n in sorted_n]
        ax.plot(sorted_n, means, 'r-o', linewidth=2, markersize=8,
               markerfacecolor='red', markeredgecolor='black',
               label='Mean', zorder=6)
        
        # Annotate counts
        for n, vals in zip(sorted_n, box_data):
            ax.text(n, 1.02, f'n={len(vals)}', ha='center', fontsize=9, color='gray')
        
        ax.set_xlabel(f'Number of DF peaks', fontsize=12)
        ax.set_ylabel('PL Dominance (beta)', fontsize=12)
        ax.set_title(f'{wl_key}nm', fontsize=13)
        ax.set_ylim(0, 1.08)
        ax.set_xticks(sorted_n)
        ax.legend(fontsize=10)
        
        col += 1
    
    plt.suptitle('PL Mode Dominance vs Number of DF Peaks', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        _save_figure(save_fig)
    plt.show()
    
    # Print summary
    for wl_key in ['820', '532']:
        if not dom_data[wl_key]:
            continue
        
        print(f"\n{'='*60}")
        print(f"  {wl_key}nm - Beta vs DF Peak Count")
        print(f"{'='*60}")
        print(f"  {'# DF peaks':>12s}  {'N particles':>12s}  {'Mean beta':>10s}  {'Std':>8s}  {'Median':>8s}")
        print(f"  {'-'*56}")
        
        by_n = {}
        for p_num in sorted(dom_data[wl_key].keys()):
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            n_df = len(df_peaks)
            if n_df == 0:
                continue
            dom = dom_data[wl_key][p_num]['dominance']
            if n_df not in by_n:
                by_n[n_df] = []
            by_n[n_df].append(dom)
        
        for n in sorted(by_n.keys()):
            vals = by_n[n]
            print(f"  {n:12d}  {len(vals):12d}  {np.mean(vals):10.3f}  "
                  f"{np.std(vals):8.3f}  {np.median(vals):8.3f}")
        
        print(f"{'='*60}")


def calc_peak_ratio(folder, numerator='P1', denominator='P2',
                    filtered_particles=None,
                    use_real_intensity=False,
                    xlim=(600, 675),
                    method='area',
                    df_peak_count_range=None,
                    df_peak_type='before'):
    """
    计算每个particle的两个peak的比值 (例如 P1/P2)
    
    Parameters:
    -----------
    folder : str
    numerator : str
        分子peak的label，例如 'P1'
    denominator : str
        分母peak的label，例如 'P2'
    method : str
        'area' or 'intensity'
    df_peak_count_range : tuple or None
        (min, max) - 只包含有这么多DF peaks的particles
        e.g. (1, 3) = 只看1-3个DF peak的
        None = 不过滤
    df_peak_type : str
        'before' or 'after' - 用哪个DF peaks来计数
    
    Returns:
    --------
    dict: { '820': {particle_num: {'ratio': float, 'num_val': float, 'den_val': float, ...}}, '532': {...} }
    """
    pattern = os.path.join(folder, 'Particle_*-*-P*.csv')
    files = glob.glob(pattern)
    
    if not files:
        print(f"No CSV files found in {folder}")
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
        
        # 必须两个peak都有
        if numerator not in peak_cols or denominator not in peak_cols:
            continue
        
        # Scale factor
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
        
        # 算分子和分母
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
        
        ratio = num_val / den_val
        
        # peak centers
        idx_n = df_range[numerator].values.argmax()
        idx_d = df_range[denominator].values.argmax()
        
        data[wavelength][particle_num] = {
            'ratio': ratio,
            'num_val': num_val,
            'den_val': den_val,
            'num_label': numerator,
            'den_label': denominator,
            'num_center': wl[idx_n],
            'den_center': wl[idx_d],
            'power_index': power_idx
        }
    
    print(f"\n  Ratio: {numerator}/{denominator}, method={method}")
    for wl_key in ['820', '532']:
        n = len(data[wl_key])
        if n > 0:
            ratios = [data[wl_key][p]['ratio'] for p in data[wl_key]]
            print(f"  {wl_key}nm: {n} particles | "
                  f"ratio range {min(ratios):.3f}-{max(ratios):.3f} | "
                  f"mean {np.mean(ratios):.3f} +/- {np.std(ratios):.3f}")
    
    return data


def plot_peak_ratio_vs_df(ratio_data, filtered_particles,
                          df_peak_type='before',
                          df_binning='highest_intensity',
                          figsize=(8, 6),
                          marker_size=60,
                          log_ratio=False,
                          combined=False,
                          show_individual=True,
                          show_fit_line=False,
                          show_fit_annotation=True,
                          plot_xlim=None,
                          bin_size=10,
                          wavelength_range=(600, 750),
                          font_family='Arial',
                          font_size=11,
                          save_fig=None):
    """
    画 PL peak ratio vs DF peak wavelength
    
    Parameters:
    -----------
    ratio_data : dict
        calc_peak_ratio 返回的数据
    df_binning : str
        'highest_intensity', 'first_peak', 'all_peaks'
    log_ratio : bool
        Y轴用log
    combined : bool
        True = 820和532画在同一张图上
    show_individual : bool
        True = 显示每个particle的散点
        False = 只显示按wavelength分bin的平均值+errorbar
    bin_size : float
        当 show_individual=False 时用的bin大小 (nm)
    wavelength_range : tuple
        bin的范围
    font_family, font_size : str, int
        字体设置
    """
    if ratio_data is None:
        return
    
    # Paper style
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'axes.titlesize': font_size + 2,
        'legend.fontsize': font_size - 1,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': False,
        'ytick.right': False,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
        'axes.linewidth': 1.2,
    })
    
    has_820 = bool(ratio_data['820'])
    has_532 = bool(ratio_data['532'])
    
    if not has_820 and not has_532:
        return
    
    if combined:
        fig, ax = plt.subplots(figsize=figsize)
        
        for wl_key, marker, color_base in [('820', 'o', COLOR_820), ('532', 's', COLOR_532)]:
            if not ratio_data[wl_key]:
                continue
            
            df_wls = []
            ratios = []
            n_df_list = []
            
            for p_num in sorted(ratio_data[wl_key].keys()):
                pname = f'Particle_{p_num}'
                if pname not in filtered_particles:
                    continue
                pdata = filtered_particles[pname]
                if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                    continue
                df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
                if not df_peaks:
                    continue
                
                ratio = ratio_data[wl_key][p_num]['ratio']
                n_df = len(df_peaks)
                
                if df_binning == 'highest_intensity':
                    df_key = f'df_{df_peak_type}'
                    df_spec = pdata.get(df_key, None)
                    df_wl = pdata.get('df_wavelengths', None)
                    best_peak = sorted(df_peaks)[0]
                    if df_spec is not None and df_wl is not None:
                        best_int = -np.inf
                        for pw in df_peaks:
                            idx = np.argmin(np.abs(df_wl - pw))
                            if df_spec[idx] > best_int:
                                best_int = df_spec[idx]
                                best_peak = pw
                    df_wls.append(best_peak)
                    ratios.append(ratio)
                    n_df_list.append(n_df)
                elif df_binning == 'first_peak':
                    df_wls.append(sorted(df_peaks)[0])
                    ratios.append(ratio)
                    n_df_list.append(n_df)
                elif df_binning == 'all_peaks':
                    for pw in df_peaks:
                        df_wls.append(pw)
                        ratios.append(ratio)
                        n_df_list.append(n_df)
            
            if df_wls:
                df_wls = np.array(df_wls)
                ratios = np.array(ratios)
                n_df_arr = np.array(n_df_list)
                
                if show_individual:
                    ax.scatter(df_wls, ratios, c=color_base,
                              marker=marker, s=marker_size,
                              edgecolors='black', linewidths=0.5,
                              alpha=0.7, zorder=5, label=f'{wl_key}nm')
                    fit_x_range = (df_wls.min(), df_wls.max())
                else:
                    # Bin by wavelength and show mean+errorbar
                    bin_edges = np.arange(wavelength_range[0], wavelength_range[1] + bin_size, bin_size)
                    bin_centers_arr = (bin_edges[:-1] + bin_edges[1:]) / 2
                    bin_means = []
                    bin_sems = []
                    bin_n = []
                    bin_x = []
                    
                    for i in range(len(bin_edges) - 1):
                        in_bin = (df_wls >= bin_edges[i]) & (df_wls < bin_edges[i+1])
                        n_in = np.sum(in_bin)
                        if n_in > 0:
                            bin_means.append(np.mean(ratios[in_bin]))
                            sem = np.std(ratios[in_bin], ddof=1) / np.sqrt(n_in) if n_in > 1 else 0
                            bin_sems.append(sem)
                            bin_n.append(n_in)
                            bin_x.append(bin_centers_arr[i])
                    
                    if bin_x:
                        line_color = COLOR_820 if wl_key == '820' else COLOR_532
                        ax.errorbar(bin_x, bin_means, yerr=bin_sems,
                                   fmt=marker, color=line_color, markersize=10,
                                   markerfacecolor=line_color, markeredgecolor='black',
                                   markeredgewidth=0.8, capsize=4, capthick=1.5,
                                   elinewidth=1.5, label=f'{wl_key}nm', zorder=5)
                    fit_x_range = (min(bin_x), max(bin_x)) if bin_x else (df_wls.min(), df_wls.max())
                
                # Fit line on raw (unbinned) data
                if show_fit_line and len(df_wls) >= 2:
                    line_color = COLOR_820 if wl_key == '820' else COLOR_532
                    coeffs = np.polyfit(df_wls, ratios, 1)
                    x_fit = np.linspace(fit_x_range[0], fit_x_range[1], 100)
                    y_fit = np.polyval(coeffs, x_fit)
                    ax.plot(x_fit, y_fit, '--', color=line_color, linewidth=1.5, 
                           alpha=0.7, zorder=4)
                    
                    # R²
                    ss_res = np.sum((ratios - np.polyval(coeffs, df_wls))**2)
                    ss_tot = np.sum((ratios - np.mean(ratios))**2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                    slope = coeffs[0]
                    
                    # Annotate
                    if show_fit_annotation:
                        x_anno = x_fit[len(x_fit)//2]
                        y_anno = np.polyval(coeffs, x_anno)
                        ax.text(x_anno, y_anno, f' slope={slope:.4f}\n R²={r2:.3f}',
                               fontsize=font_size - 3, color=line_color, va='bottom')
        
        
        # Get labels
        first_wl = '820' if has_820 else '532'
        first_p = list(ratio_data[first_wl].keys())[0]
        num_lbl = ratio_data[first_wl][first_p]['num_label']
        den_lbl = ratio_data[first_wl][first_p]['den_label']
        
        ax.set_xlabel(f'DF peak wavelength (nm)')
        ax.set_ylabel(f'{num_lbl} / {den_lbl}')
        if plot_xlim is not None:
            ax.set_xlim(plot_xlim)
        if log_ratio:
            ax.set_yscale('log')
        ax.legend(frameon=False)
        plt.tight_layout()
        
        if save_fig:
            _save_figure(save_fig)
        plt.show()
        return
    
    # Non-combined: original two-subplot version
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    for wl_key in ['820', '532']:
        if not ratio_data[wl_key]:
            continue
        
        ax = axes[0, col]
        
        df_wls = []
        ratios = []
        n_df_list = []
        
        for p_num in sorted(ratio_data[wl_key].keys()):
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            if not df_peaks:
                continue
            
            ratio = ratio_data[wl_key][p_num]['ratio']
            n_df = len(df_peaks)
            
            if df_binning == 'highest_intensity':
                df_key = f'df_{df_peak_type}'
                df_spec = pdata.get(df_key, None)
                df_wl = pdata.get('df_wavelengths', None)
                
                best_peak = sorted(df_peaks)[0]
                if df_spec is not None and df_wl is not None:
                    best_int = -np.inf
                    for pw in df_peaks:
                        idx = np.argmin(np.abs(df_wl - pw))
                        if df_spec[idx] > best_int:
                            best_int = df_spec[idx]
                            best_peak = pw
                
                df_wls.append(best_peak)
                ratios.append(ratio)
                n_df_list.append(n_df)
            
            elif df_binning == 'first_peak':
                df_wls.append(sorted(df_peaks)[0])
                ratios.append(ratio)
                n_df_list.append(n_df)
            
            elif df_binning == 'all_peaks':
                for pw in df_peaks:
                    df_wls.append(pw)
                    ratios.append(ratio)
                    n_df_list.append(n_df)
        
        if not df_wls:
            col += 1
            continue
        
        df_wls = np.array(df_wls)
        ratios = np.array(ratios)
        n_df_arr = np.array(n_df_list)
        
        # Ratio = 1 reference
        
        if show_individual:
            scatter = ax.scatter(df_wls, ratios, c=n_df_arr, cmap='viridis',
                                s=marker_size, edgecolors='black', linewidths=0.5,
                                alpha=0.8, zorder=5)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('# DF peaks', fontsize=10)
            fit_x_range = (df_wls.min(), df_wls.max())
        else:
            # Bin and average
            bin_edges = np.arange(wavelength_range[0], wavelength_range[1] + bin_size, bin_size)
            bin_centers_arr = (bin_edges[:-1] + bin_edges[1:]) / 2
            bin_means = []
            bin_sems = []
            bin_n = []
            bin_x = []
            
            for i in range(len(bin_edges) - 1):
                in_bin = (df_wls >= bin_edges[i]) & (df_wls < bin_edges[i+1])
                n_in = np.sum(in_bin)
                if n_in > 0:
                    bin_means.append(np.mean(ratios[in_bin]))
                    sem = np.std(ratios[in_bin], ddof=1) / np.sqrt(n_in) if n_in > 1 else 0
                    bin_sems.append(sem)
                    bin_n.append(n_in)
                    bin_x.append(bin_centers_arr[i])
            
            if bin_x:
                line_color = COLOR_820 if wl_key == '820' else COLOR_532
                ax.errorbar(bin_x, bin_means, yerr=bin_sems,
                           fmt='o', color=line_color, markersize=10,
                           markerfacecolor=line_color, markeredgecolor='black',
                           markeredgewidth=0.8, capsize=4, capthick=1.5,
                           elinewidth=1.5, label=f'binned mean', zorder=5)
            fit_x_range = (min(bin_x), max(bin_x)) if bin_x else (df_wls.min(), df_wls.max())
        
        # Fit line on raw (unbinned) data
        if show_fit_line and len(df_wls) >= 2:
            line_color = COLOR_820 if wl_key == '820' else COLOR_532
            coeffs = np.polyfit(df_wls, ratios, 1)
            x_fit = np.linspace(fit_x_range[0], fit_x_range[1], 100)
            y_fit = np.polyval(coeffs, x_fit)
            ax.plot(x_fit, y_fit, '--', color=line_color, linewidth=1.5,
                   alpha=0.7, zorder=4)
            
            ss_res = np.sum((ratios - np.polyval(coeffs, df_wls))**2)
            ss_tot = np.sum((ratios - np.mean(ratios))**2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            slope = coeffs[0]
            
            if show_fit_annotation:
                x_anno = x_fit[len(x_fit)//2]
                y_anno = np.polyval(coeffs, x_anno)
                ax.text(x_anno, y_anno, f' slope={slope:.4f}\n R²={r2:.3f}',
                       fontsize=font_size - 3, color=line_color, va='bottom')
        
        # Get labels from first data point
        first_p = list(ratio_data[wl_key].keys())[0]
        num_lbl = ratio_data[wl_key][first_p]['num_label']
        den_lbl = ratio_data[wl_key][first_p]['den_label']
        
        ax.set_xlabel(f'DF peak wavelength (nm)')
        ax.set_ylabel(f'{num_lbl} / {den_lbl}')
        ax.set_title(f'{wl_key} nm')
        if plot_xlim is not None:
            ax.set_xlim(plot_xlim)
        if log_ratio:
            ax.set_yscale('log')
        ax.legend(frameon=False)
        
        col += 1
    
    plt.tight_layout()
    
    if save_fig:
        _save_figure(save_fig)
    plt.show()


def plot_peak_ratio_vs_df_peak_count(ratio_data, filtered_particles,
                                      df_peak_type='before',
                                      peak_count_range=None,
                                      figsize=(8, 6),
                                      marker_size=50,
                                      jitter=0.15,
                                      log_ratio=False,
                                      combined=False,
                                      show_individual=True,
                                      show_fit_line=False,
                                      show_fit_annotation=True,
                                      font_family='Arial',
                                      font_size=11,
                                      save_fig=None):
    """
    画 PL peak ratio vs DF peak数量 (mean ± SEM errorbar)
    
    peak_count_range : tuple or None
        只包含这个范围内的DF peak数量, e.g. (1, 3)
        None = 不限制
    combined : bool
        True = 820和532在同一张图（offset并排显示）
    show_individual : bool
        True = 显示每个particle的散点
        False = 只显示errorbar
    font_family : str
        字体 (e.g. 'Arial', 'Times New Roman')
    font_size : int
        字号
    """
    if ratio_data is None:
        return
    
    has_820 = bool(ratio_data['820'])
    has_532 = bool(ratio_data['532'])
    
    if not has_820 and not has_532:
        return
    
    # Paper style
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'axes.titlesize': font_size + 2,
        'legend.fontsize': font_size - 1,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': False,
        'ytick.right': False,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.minor.size': 3,
        'ytick.minor.size': 3,
        'axes.linewidth': 1.2,
    })
    
    if combined:
        fig, ax = plt.subplots(figsize=figsize)
        
        offset = 0.08
        
        for wl_key, color, dx, marker_face in [
            ('820', COLOR_820, -offset, 'o'),
            ('532', COLOR_532, +offset, 's')
        ]:
            if not ratio_data[wl_key]:
                continue
            
            by_n = {}
            for p_num in sorted(ratio_data[wl_key].keys()):
                pname = f'Particle_{p_num}'
                if pname not in filtered_particles:
                    continue
                pdata = filtered_particles[pname]
                if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                    continue
                df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
                n_df = len(df_peaks)
                if n_df == 0:
                    continue
                if peak_count_range is not None and not (peak_count_range[0] <= n_df <= peak_count_range[1]):
                    continue
                ratio = ratio_data[wl_key][p_num]['ratio']
                if n_df not in by_n:
                    by_n[n_df] = []
                by_n[n_df].append(ratio)
            
            if not by_n:
                continue
            
            sorted_n = sorted(by_n.keys())
            positions = [n + dx for n in sorted_n]
            means = [np.mean(by_n[n]) for n in sorted_n]
            sems = [np.std(by_n[n], ddof=1) / np.sqrt(len(by_n[n])) if len(by_n[n]) > 1 else 0 for n in sorted_n]
            
            ax.errorbar(positions, means, yerr=sems,
                       fmt=marker_face, color=color, markersize=10,
                       markerfacecolor=color, markeredgecolor='black',
                       markeredgewidth=0.8, capsize=5, capthick=1.5,
                       elinewidth=1.5, label=f'{wl_key}nm', zorder=5)
            
            # Scatter
            if show_individual:
                for n, vals in by_n.items():
                    x_jit = np.random.normal(n + dx, jitter * 0.3, len(vals))
                    ax.scatter(x_jit, vals, c=color, marker=marker_face, s=marker_size,
                              alpha=0.4, edgecolors='black', linewidths=0.5, zorder=4)
            
            # (n= annotations removed)
            
            # Fit line on raw data
            if show_fit_line:
                raw_x = []
                raw_y = []
                for n, vals in by_n.items():
                    for v in vals:
                        raw_x.append(n)
                        raw_y.append(v)
                raw_x = np.array(raw_x)
                raw_y = np.array(raw_y)
                if len(raw_x) >= 2:
                    coeffs = np.polyfit(raw_x, raw_y, 1)
                    x_fit = np.linspace(raw_x.min() - 0.3, raw_x.max() + 0.1, 100)
                    y_fit = np.polyval(coeffs, x_fit)
                    ax.plot(x_fit, y_fit, '--', color=color, linewidth=1.5,
                           alpha=0.7, zorder=3)
                    
                    ss_res = np.sum((raw_y - np.polyval(coeffs, raw_x))**2)
                    ss_tot = np.sum((raw_y - np.mean(raw_y))**2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                    
                    if show_fit_annotation:
                        ax.text(x_fit[-1], y_fit[-1],
                               f' slope={coeffs[0]:.3f}\n R²={r2:.3f}',
                               fontsize=font_size - 3, color=color, va='center')
        
        # (ratio=1 reference line removed)
        
        first_wl = '820' if has_820 else '532'
        first_p = list(ratio_data[first_wl].keys())[0]
        num_lbl = ratio_data[first_wl][first_p]['num_label']
        den_lbl = ratio_data[first_wl][first_p]['den_label']
        
        # Get all unique n_df values for x-ticks
        all_n = set()
        for wl_key in ['820', '532']:
            if not ratio_data[wl_key]:
                continue
            for p_num in ratio_data[wl_key]:
                pname = f'Particle_{p_num}'
                if pname in filtered_particles:
                    pdata = filtered_particles[pname]
                    if 'df_peaks' in pdata and df_peak_type in pdata['df_peaks']:
                        n_df = len(pdata['df_peaks'][df_peak_type].get('all_wavelengths', []))
                        if n_df > 0:
                            if peak_count_range is None or (peak_count_range[0] <= n_df <= peak_count_range[1]):
                                all_n.add(n_df)
        
        ax.set_xticks(sorted(all_n))
        ax.set_xticklabels(sorted(all_n))
        ax.set_xlabel(f'Number of DF peaks')
        ax.set_ylabel(f'{num_lbl} / {den_lbl}')
        if log_ratio:
            ax.set_yscale('log')
        ax.legend(frameon=False)
        plt.tight_layout()
        
        if save_fig:
            _save_figure(save_fig)
        plt.show()
        return
    
    # Non-combined: original two-subplot version
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False)
    
    col = 0
    for wl_key in ['820', '532']:
        if not ratio_data[wl_key]:
            continue
        
        ax = axes[0, col]
        
        by_n = {}
        for p_num in sorted(ratio_data[wl_key].keys()):
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            n_df = len(df_peaks)
            if n_df == 0:
                continue
            if peak_count_range is not None and not (peak_count_range[0] <= n_df <= peak_count_range[1]):
                continue
            
            ratio = ratio_data[wl_key][p_num]['ratio']
            if n_df not in by_n:
                by_n[n_df] = []
            by_n[n_df].append(ratio)
        
        if not by_n:
            col += 1
            continue
        
        sorted_n = sorted(by_n.keys())
        means = [np.mean(by_n[n]) for n in sorted_n]
        sems = [np.std(by_n[n], ddof=1) / np.sqrt(len(by_n[n])) if len(by_n[n]) > 1 else 0 for n in sorted_n]
        
        line_color = COLOR_820 if wl_key == '820' else COLOR_532
        ax.errorbar(sorted_n, means, yerr=sems,
                   fmt='o', color=line_color, markersize=10,
                   markerfacecolor=line_color, markeredgecolor='black',
                   markeredgewidth=0.8, capsize=5, capthick=1.5,
                   elinewidth=1.5, label=f'{wl_key}nm mean ± SEM', zorder=5)
        
        if show_individual:
            for n, vals in by_n.items():
                x_jitter = np.random.normal(n, jitter, len(vals))
                ax.scatter(x_jitter, vals, c='black', s=marker_size,
                          alpha=0.4, edgecolors='white', linewidths=0.5, zorder=4)
        
        # Fit line on raw data
        if show_fit_line:
            raw_x = []
            raw_y = []
            for n, vals in by_n.items():
                for v in vals:
                    raw_x.append(n)
                    raw_y.append(v)
            raw_x = np.array(raw_x)
            raw_y = np.array(raw_y)
            if len(raw_x) >= 2:
                coeffs = np.polyfit(raw_x, raw_y, 1)
                x_fit = np.linspace(raw_x.min() - 0.3, raw_x.max() + 0.1, 100)
                y_fit = np.polyval(coeffs, x_fit)
                ax.plot(x_fit, y_fit, '--', color=line_color, linewidth=1.5,
                       alpha=0.7, zorder=3)
                
                ss_res = np.sum((raw_y - np.polyval(coeffs, raw_x))**2)
                ss_tot = np.sum((raw_y - np.mean(raw_y))**2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                
                if show_fit_annotation:
                    ax.text(x_fit[-1], y_fit[-1],
                           f' slope={coeffs[0]:.3f}\n R²={r2:.3f}',
                           fontsize=font_size - 3, color=line_color, va='center')
        
        first_p = list(ratio_data[wl_key].keys())[0]
        num_lbl = ratio_data[wl_key][first_p]['num_label']
        den_lbl = ratio_data[wl_key][first_p]['den_label']
        
        ax.set_xlabel(f'Number of DF peaks')
        ax.set_ylabel(f'{num_lbl} / {den_lbl}')
        ax.set_title(f'{wl_key} nm')
        ax.set_xticks(sorted_n)
        if log_ratio:
            ax.set_yscale('log')
        ax.legend(frameon=False)
        
        col += 1
    
    plt.tight_layout()
    
    if save_fig:
        _save_figure(save_fig)
    plt.show()
    
    # Print summary
    for wl_key in ['820', '532']:
        if not ratio_data[wl_key]:
            continue
        first_p = list(ratio_data[wl_key].keys())[0]
        num_lbl = ratio_data[wl_key][first_p]['num_label']
        den_lbl = ratio_data[wl_key][first_p]['den_label']
        
        print(f"\n{'='*60}")
        print(f"  {wl_key}nm - {num_lbl}/{den_lbl} vs DF Peak Count")
        print(f"{'='*60}")
        print(f"  {'# DF peaks':>12s}  {'N':>6s}  {'Mean':>10s}  {'Std':>10s}  {'Median':>10s}")
        
        by_n = {}
        for p_num in sorted(ratio_data[wl_key].keys()):
            pname = f'Particle_{p_num}'
            if pname not in filtered_particles:
                continue
            pdata = filtered_particles[pname]
            if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
                continue
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            n_df = len(df_peaks)
            if n_df == 0:
                continue
            if peak_count_range is not None and not (peak_count_range[0] <= n_df <= peak_count_range[1]):
                continue
            ratio = ratio_data[wl_key][p_num]['ratio']
            if n_df not in by_n:
                by_n[n_df] = []
            by_n[n_df].append(ratio)
        
        for n in sorted(by_n.keys()):
            vals = by_n[n]
            print(f"  {n:12d}  {len(vals):6d}  {np.mean(vals):10.3f}  "
                  f"{np.std(vals):10.3f}  {np.median(vals):10.3f}")
        print(f"{'='*60}")

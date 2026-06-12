import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import glob
import re


def power_dependence_from_csv(folder, particle_num,
                               filtered_particles=None,
                               use_real_intensity=False,
                               xlim=(600, 675),
                               figsize=(14, 10),
                               save_fig=None):
    """
    从已有的hand-fit CSV文件直接读取power dependence数据
    不需要重新fit，直接读CSV里的peak数据
    
    Parameters:
    -----------
    folder : str
        CSV文件所在的文件夹
    particle_num : int
        particle编号，例如 1
    filtered_particles : dict or None
        原始数据，用于获取power值和还原真实intensity
    use_real_intensity : bool
        True=乘回原始spectrum最大值
    xlim : tuple
        积分范围
    save_fig : str or None
        保存图片
    
    Usage:
    ------
    result = power_dependence_from_csv(
        r'C:\\np_python\\lab1', 
        particle_num=1,
        filtered_particles=filtered_particles,
        use_real_intensity=True,
        save_fig='P1_power_dep.png'
    )
    """
    
    pname = f'Particle_{particle_num}'
    
    output = {'820': None, '532': None}
    
    for wl in ['820', '532']:
        pattern = os.path.join(folder, f'Particle_{particle_num}-{wl}-P*.csv')
        files = glob.glob(pattern)
        
        if not files:
            print(f"  No CSV files found for {pname}-{wl}")
            continue
        
        print(f"\n  Found {len(files)} files for {pname}-{wl}nm")
        
        file_info = []
        for fpath in files:
            fname = os.path.basename(fpath)
            match = re.match(r'Particle_\d+-\d+-P(\d+)\.csv', fname)
            if match:
                pidx = int(match.group(1))
                file_info.append((pidx, fpath, fname))
        
        file_info.sort(key=lambda x: x[0])
        
        spec_key = f'pl_{wl}'
        power_key = f'pl_{wl}_powers'
        
        powers = []
        all_centers = {}
        all_areas = {}
        all_total_areas = []
        all_power_indices = []
        
        for pidx, fpath, fname in file_info:
            df = pd.read_csv(fpath)
            
            non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
            peak_cols = [c for c in df.columns if c not in non_peak_cols]
            
            if 'wavelength' not in df.columns:
                print(f"    Skipping {fname}: no wavelength column")
                continue
            
            power = None
            if filtered_particles and pname in filtered_particles:
                p = filtered_particles[pname]
                if power_key in p and pidx < len(p[power_key]):
                    power = p[power_key][pidx]
            
            if power is None:
                power = float(pidx)
                print(f"    WARNING: Cannot find power for {fname}, using index={pidx}")
            
            scale_factor = 1.0
            if use_real_intensity and filtered_particles and pname in filtered_particles:
                p = filtered_particles[pname]
                if spec_key in p and p[spec_key] is not None and pidx < len(p[spec_key]):
                    scale_factor = np.max(p[spec_key][pidx])
            
            mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
            df_range = df[mask].sort_values('wavelength')
            wl_arr = df_range['wavelength'].values
            
            if len(wl_arr) < 2:
                continue
            
            total_area = 0
            for col in peak_cols:
                vals = df_range[col].values * scale_factor
                area = abs(np.trapz(vals, wl_arr))
                
                idx_max = df_range[col].values.argmax()
                center = wl_arr[idx_max]
                
                if col not in all_centers:
                    all_centers[col] = []
                    all_areas[col] = []
                
                all_centers[col].append(center)
                all_areas[col].append(area)
                total_area += area
            
            powers.append(power)
            all_total_areas.append(total_area)
            all_power_indices.append(pidx)
            
            print(f"    P{pidx}: {power:.1f}uW | "
                  + ' | '.join([f"{col}={all_centers[col][-1]:.1f}nm" for col in peak_cols]))
        
        if powers:
            output[wl] = {
                'powers': np.array(powers),
                'power_indices': all_power_indices,
                'centers': {k: np.array(v) for k, v in all_centers.items()},
                'areas': {k: np.array(v) for k, v in all_areas.items()},
                'total_areas': np.array(all_total_areas),
                'peak_labels': list(all_centers.keys())
            }
    
    _plot_power_dep(output, pname, figsize, save_fig)
    _print_table(output, pname)
    
    return output


def _plot_power_dep(output, particle_name, figsize=(14, 10), save_fig=None):
    """画 peak center shift + area vs power"""
    
    has_820 = output['820'] is not None
    has_532 = output['532'] is not None
    n_cols = (1 if has_820 else 0) + (1 if has_532 else 0)
    
    if n_cols == 0:
        print("No data to plot.")
        return
    
    fig, axes = plt.subplots(2, n_cols, figsize=figsize, squeeze=False)
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    markers = ['o', 's', 'D', '^', 'v']
    
    col = 0
    for wl_label in ['820', '532']:
        if output[wl_label] is None:
            continue
        
        d = output[wl_label]
        powers = d['powers']
        
        ax_top = axes[0, col]
        
        for i, lbl in enumerate(d['peak_labels']):
            centers = d['centers'][lbl]
            color = peak_colors[i % len(peak_colors)]
            mk = markers[i % len(markers)]
            
            ax_top.scatter(powers, centers, c=color, marker=mk, s=60,
                          edgecolors='black', linewidths=0.5, zorder=5,
                          label=f'{lbl} ({centers[0]:.0f}nm)')
            ax_top.plot(powers, centers, color=color, alpha=0.4, linewidth=1)
        
        ax_top.set_ylabel('Peak Center (nm)', fontsize=11)
        ax_top.set_title(f'{particle_name} - {wl_label}nm\nPeak Position vs Power', fontsize=12)
        ax_top.legend(fontsize=9)
        
        ax_bot = axes[1, col]
        
        for i, lbl in enumerate(d['peak_labels']):
            areas = d['areas'][lbl]
            color = peak_colors[i % len(peak_colors)]
            mk = markers[i % len(markers)]
            
            ax_bot.scatter(powers, areas, c=color, marker=mk, s=60,
                          edgecolors='black', linewidths=0.5, zorder=5,
                          label=f'{lbl}')
            ax_bot.plot(powers, areas, color=color, alpha=0.4, linewidth=1)
        
        ax_bot.scatter(powers, d['total_areas'], c='gray', marker='*', s=100,
                      edgecolors='black', linewidths=0.5, zorder=5,
                      label='Total')
        ax_bot.plot(powers, d['total_areas'], color='gray', alpha=0.3, linewidth=2)
        
        ax_bot.set_xlabel('Power (uW)', fontsize=11)
        ax_bot.set_ylabel('Integrated Area', fontsize=11)
        ax_bot.set_title(f'Area vs Power', fontsize=12)
        ax_bot.legend(fontsize=9)
        
        col += 1
    
    plt.suptitle(f'{particle_name} - Power Dependence', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
        print(f"  Figure saved to: {save_fig}")
    plt.show()


def _print_table(output, particle_name):
    """打印数据表"""
    
    for wl_label in ['820', '532']:
        if output[wl_label] is None:
            continue
        
        d = output[wl_label]
        powers = d['powers']
        labels = d['peak_labels']
        
        print(f"\n{'='*100}")
        print(f"  {particle_name} - {wl_label}nm Power Dependence")
        print(f"{'='*100}")
        
        header = f"  {'Power(uW)':>10s}"
        for lbl in labels:
            header += f"  {lbl+'_cen':>10s}  {lbl+'_area':>12s}"
        header += f"  {'Total':>12s}"
        print(header)
        print(f"  {'-'*(len(header)-2)}")
        
        for j, p in enumerate(powers):
            row = f"  {p:10.2f}"
            for lbl in labels:
                c = d['centers'][lbl][j]
                a = d['areas'][lbl][j]
                row += f"  {c:10.1f}  {a:12.2f}"
            row += f"  {d['total_areas'][j]:12.2f}"
            print(row)
        
        print(f"\n  Peak shifts (first -> last power):")
        for lbl in labels:
            centers = d['centers'][lbl]
            shift = centers[-1] - centers[0]
            print(f"    {lbl}: {centers[0]:.1f} -> {centers[-1]:.1f} nm  "
                  f"(shift = {shift:+.1f} nm)")
        
        print(f"{'='*100}")


def power_law_fit(output, wl_label='820', figsize=(12, 5), save_fig=None):
    """
    log-log 线性拟合: Area = A * Power^n
    n ~ 1: 单光子, n ~ 2: 双光子
    """
    if output[wl_label] is None:
        print(f"No {wl_label}nm data.")
        return
    
    d = output[wl_label]
    powers = d['powers']
    
    peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    print(f"\n  Power law fits (Area = A * Power^n):")
    print(f"  {'Peak':>8s}  {'n (exponent)':>14s}  {'R2':>8s}")
    print(f"  {'-'*35}")
    
    for i, lbl in enumerate(d['peak_labels']):
        areas = d['areas'][lbl]
        color = peak_colors[i % len(peak_colors)]
        
        valid = (powers > 0) & (areas > 0)
        log_p = np.log10(powers[valid])
        log_a = np.log10(areas[valid])
        
        if len(log_p) >= 2:
            coeffs = np.polyfit(log_p, log_a, 1)
            n_exp = coeffs[0]
            fit_line = np.polyval(coeffs, log_p)
            
            ss_res = np.sum((log_a - fit_line)**2)
            ss_tot = np.sum((log_a - np.mean(log_a))**2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            
            ax.scatter(powers[valid], areas[valid], c=color, s=60,
                      edgecolors='black', linewidths=0.5, zorder=5,
                      label=f'{lbl}: n={n_exp:.2f}')
            
            p_range = np.linspace(powers[valid].min(), powers[valid].max(), 100)
            a_fit = 10**np.polyval(coeffs, np.log10(p_range))
            ax.plot(p_range, a_fit, color=color, alpha=0.5, linewidth=2)
            
            print(f"  {lbl:>8s}  {n_exp:14.3f}  {r2:8.4f}")
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Power (uW)', fontsize=12)
    ax.set_ylabel('Integrated Area', fontsize=12)
    ax.set_title(f'{wl_label}nm - Power Law Fit', fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    
    if save_fig:
        plt.savefig(save_fig, dpi=200, bbox_inches='tight')
    plt.show()

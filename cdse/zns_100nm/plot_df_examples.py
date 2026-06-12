import numpy as np
import matplotlib.pyplot as plt
import os
import re


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def plot_df_examples(filtered_particles,
                     peak_counts=[1, 2, 3, 4],
                     n_examples=3,
                     df_peak_type='before',
                     xlim=(550, 850),
                     figsize=None,
                     random_seed=42,
                     specific_particles=None,
                     show_peaks=True,
                     show_after=False,
                     normalize=False,
                     offset=0,
                     peak_marker='*',
                     peak_marker_size=14,
                     font_family='Arial',
                     font_size=10,
                     save_fig=None):
    """
    Paper-quality figure showing example DF spectra grouped by peak count
    
    Parameters:
    -----------
    filtered_particles : dict
    peak_counts : list of int
        要展示几个peak的categories, e.g. [1, 2, 3, 4]
    n_examples : int
        每个category随机选几个particle
    df_peak_type : str
        'before' or 'after' - 用哪个DF peaks来分类
    xlim : tuple
        波长显示范围
    figsize : tuple or None
        None = 自动根据grid大小决定
    random_seed : int
        随机种子（保证每次选的一样）
    specific_particles : dict or None
        手动指定每个peak count用哪些particle
        e.g. {1: ['Particle_5', 'Particle_10'], 3: ['Particle_2']}
        没指定的category会随机选
    show_peaks : bool
        在spectrum上标注peak位置
    show_after : bool
        同时画after laser的spectrum（淡色叠加）
    normalize : bool
        True = 每个spectrum归一化到0-1
    offset : float
        同一个panel里多条spectrum的纵向偏移（0=不偏移）
    peak_marker : str
        peak标记的marker样式
    peak_marker_size : float
    font_family : str
    font_size : int
    save_fig : str or None
    
    Usage:
    ------
    # 基础用法
    plot_df_examples(filtered_particles, peak_counts=[1, 2, 3, 4])
    
    # 手动指定某些particle
    plot_df_examples(filtered_particles, 
        peak_counts=[1, 2, 3],
        specific_particles={2: ['Particle_5', 'Particle_12']},
        save_fig='df_examples'
    )
    
    # 每行一个particle，归一化
    plot_df_examples(filtered_particles,
        peak_counts=[1, 2, 3, 4],
        n_examples=1,
        normalize=True,
        save_fig='df_single_examples'
    )
    """
    
    # Paper style
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'axes.titlesize': font_size + 2,
        'legend.fontsize': font_size - 2,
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
    
    rng = np.random.RandomState(random_seed)
    
    # Group particles by peak count
    groups = {n: [] for n in peak_counts}
    
    for pname, pdata in filtered_particles.items():
        if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
            continue
        n_peaks = pdata['df_peaks'][df_peak_type].get('n_peaks', 0)
        if n_peaks in groups:
            groups[n_peaks].append(pname)
    
    # Select particles
    selected = {}
    if specific_particles is None:
        specific_particles = {}
    
    for n in peak_counts:
        manually_specified = specific_particles.get(n, [])
        available = [p for p in groups[n] if p not in manually_specified]
        
        # Start with manually specified
        chosen = list(manually_specified)
        
        # Fill remaining with random
        n_remaining = n_examples - len(chosen)
        if n_remaining > 0 and available:
            n_pick = min(n_remaining, len(available))
            chosen.extend(rng.choice(available, n_pick, replace=False).tolist())
        
        selected[n] = chosen
        
        if not chosen:
            print(f"  {n}-peak: no particles found")
        else:
            print(f"  {n}-peak: {len(chosen)} particles — {chosen}")
    
    # Remove empty categories
    peak_counts_valid = [n for n in peak_counts if selected[n]]
    if not peak_counts_valid:
        print("  No particles to plot!")
        return
    
    n_cols = len(peak_counts_valid)
    n_rows = max(len(selected[n]) for n in peak_counts_valid)
    
    if figsize is None:
        figsize = (3.2 * n_cols, 2.2 * n_rows)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False,
                             sharex=True)
    
    # Colors for spectra
    spec_colors = ['#2c3e50', '#34495e', '#7f8c8d', '#95a5a6', '#bdc3c7']
    peak_color = '#e74c3c'
    after_color = '#3498db'
    
    for col, n_peak in enumerate(peak_counts_valid):
        particles = selected[n_peak]
        
        for row in range(n_rows):
            ax = axes[row, col]
            
            if row >= len(particles):
                ax.axis('off')
                continue
            
            pname = particles[row]
            pdata = filtered_particles[pname]
            df_wl = pdata['df_wavelengths']
            df_spec = pdata[f'df_{df_peak_type}']
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            
            # Filter to xlim
            mask = (df_wl >= xlim[0]) & (df_wl <= xlim[1])
            wl_plot = df_wl[mask]
            spec_plot = df_spec[mask].copy()
            
            if normalize and np.max(spec_plot) > 0:
                spec_plot = spec_plot / np.max(spec_plot)
            
            # Plot spectrum
            line_color = spec_colors[row % len(spec_colors)]
            ax.plot(wl_plot, spec_plot, color=line_color, linewidth=1.5)
            
            # After laser (faded)
            if show_after and 'df_after' in pdata:
                df_after = pdata['df_after']
                after_plot = df_after[mask].copy()
                if normalize and np.max(after_plot) > 0:
                    after_plot = after_plot / np.max(after_plot)
                ax.plot(wl_plot, after_plot, color=after_color,
                       linewidth=1, alpha=0.4, linestyle='--')
            
            # Mark peaks
            if show_peaks:
                for peak_wl in df_peaks:
                    if xlim[0] <= peak_wl <= xlim[1]:
                        idx = np.argmin(np.abs(df_wl - peak_wl))
                        peak_y = df_spec[idx]
                        if normalize and np.max(df_spec[mask]) > 0:
                            peak_y = peak_y / np.max(df_spec[mask])
                        
                        ax.plot(peak_wl, peak_y, peak_marker,
                               color=peak_color, markersize=peak_marker_size,
                               markeredgecolor='black', markeredgewidth=0.5,
                               zorder=10)
                        
                        ax.annotate(f'{peak_wl:.0f}',
                                   xy=(peak_wl, peak_y),
                                   xytext=(0, 8), textcoords='offset points',
                                   ha='center', fontsize=font_size - 2,
                                   color=peak_color)
            
            # Particle label (small, in corner)
            p_match = re.match(r'Particle_(\d+)', pname)
            p_label = f'P{p_match.group(1)}' if p_match else pname
            ax.text(0.03, 0.92, p_label,
                   transform=ax.transAxes, fontsize=font_size - 1,
                   color='gray', va='top')
            
            ax.set_xlim(xlim)
            ax.set_ylim(bottom=0)
            
            # Y label only on leftmost column
            if col == 0:
                if normalize:
                    ax.set_ylabel('Norm. DF')
                else:
                    ax.set_ylabel('DF scattering')
        
        # Column title (peak count)
        axes[0, col].set_title(f'{n_peak} peak{"s" if n_peak > 1 else ""}')
        
        # X label only on bottom row
        axes[n_rows - 1, col].set_xlabel('Wavelength (nm)')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, axes, selected


def plot_df_examples_stacked(filtered_particles,
                              peak_counts=[1, 2, 3, 4],
                              n_examples=3,
                              df_peak_type='before',
                              xlim=(550, 850),
                              figsize=None,
                              random_seed=42,
                              specific_particles=None,
                              show_peaks=True,
                              normalize=True,
                              vertical_spacing=1.2,
                              font_family='Arial',
                              font_size=10,
                              save_fig=None):
    """
    Stacked version: 每个peak count一个panel，spectra纵向堆叠
    更紧凑，适合横向空间有限的figure
    
    Parameters:
    -----------
    vertical_spacing : float
        纵向间距（归一化后的倍数）
    """
    
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
        'axes.labelsize': font_size + 1,
        'axes.titlesize': font_size + 2,
        'legend.fontsize': font_size - 2,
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
    
    rng = np.random.RandomState(random_seed)
    
    # Group and select (same logic)
    groups = {n: [] for n in peak_counts}
    for pname, pdata in filtered_particles.items():
        if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
            continue
        n_peaks = pdata['df_peaks'][df_peak_type].get('n_peaks', 0)
        if n_peaks in groups:
            groups[n_peaks].append(pname)
    
    if specific_particles is None:
        specific_particles = {}
    
    selected = {}
    for n in peak_counts:
        manually = specific_particles.get(n, [])
        available = [p for p in groups[n] if p not in manually]
        chosen = list(manually)
        n_rem = n_examples - len(chosen)
        if n_rem > 0 and available:
            chosen.extend(rng.choice(available, min(n_rem, len(available)), replace=False).tolist())
        selected[n] = chosen
    
    peak_counts_valid = [n for n in peak_counts if selected[n]]
    if not peak_counts_valid:
        print("  No particles to plot!")
        return
    
    n_cols = len(peak_counts_valid)
    if figsize is None:
        figsize = (3.2 * n_cols, 4)
    
    fig, axes = plt.subplots(1, n_cols, figsize=figsize, squeeze=False, sharex=True)
    
    spec_colors = ['#2c3e50', '#c0392b', '#2980b9', '#27ae60', '#8e44ad']
    peak_color = '#e74c3c'
    
    for col, n_peak in enumerate(peak_counts_valid):
        ax = axes[0, col]
        particles = selected[n_peak]
        
        for i, pname in enumerate(particles):
            pdata = filtered_particles[pname]
            df_wl = pdata['df_wavelengths']
            df_spec = pdata[f'df_{df_peak_type}']
            df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
            
            mask = (df_wl >= xlim[0]) & (df_wl <= xlim[1])
            wl_plot = df_wl[mask]
            spec_plot = df_spec[mask].copy()
            
            if normalize and np.max(spec_plot) > 0:
                spec_plot = spec_plot / np.max(spec_plot)
            
            y_offset = i * vertical_spacing
            spec_shifted = spec_plot + y_offset
            
            color = spec_colors[i % len(spec_colors)]
            ax.plot(wl_plot, spec_shifted, color=color, linewidth=1.5)
            
            if show_peaks:
                for peak_wl in df_peaks:
                    if xlim[0] <= peak_wl <= xlim[1]:
                        idx = np.argmin(np.abs(df_wl - peak_wl))
                        peak_y = df_spec[idx]
                        if normalize and np.max(df_spec[mask]) > 0:
                            peak_y = peak_y / np.max(df_spec[mask])
                        peak_y += y_offset
                        
                        ax.plot(peak_wl, peak_y, '*',
                               color=peak_color, markersize=12,
                               markeredgecolor='black', markeredgewidth=0.5, zorder=10)
            
            # Label
            p_match = re.match(r'Particle_(\d+)', pname)
            p_label = f'P{p_match.group(1)}' if p_match else pname
            ax.text(xlim[0] + 5, y_offset + 0.05, p_label,
                   fontsize=font_size - 2, color=color, va='bottom')
        
        ax.set_title(f'{n_peak} peak{"s" if n_peak > 1 else ""}')
        ax.set_xlabel('Wavelength (nm)')
        ax.set_xlim(xlim)
        ax.set_yticks([])
        
        if col == 0:
            ax.set_ylabel('DF scattering (stacked)')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, axes, selected


def plot_df_examples_single(filtered_particles,
                             peak_counts=[1, 2, 3, 4],
                             df_peak_type='before',
                             xlim=(550, 850),
                             figsize=(5, 5),
                             random_seed=42,
                             specific_particles=None,
                             show_peaks=True,
                             normalize=True,
                             vertical_spacing=1.2,
                             peak_marker_size=14,
                             font_family='Arial',
                             font_size=10,
                             save_fig=None):
    """
    所有peak count categories画在同一张图里，每类一条spectrum，纵向堆叠
    
    Parameters:
    -----------
    peak_counts : list
        e.g. [1, 2, 3, 4]
    specific_particles : dict or None
        {peak_count: 'Particle_X'} 手动指定
    vertical_spacing : float
        纵向间距
    
    Usage:
    ------
    plot_df_examples_single(filtered_particles, 
        peak_counts=[1, 2, 3, 4],
        specific_particles={2: 'Particle_5'},
        save_fig='df_overview'
    )
    """
    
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
    
    rng = np.random.RandomState(random_seed)
    
    # Group particles by peak count
    groups = {n: [] for n in peak_counts}
    for pname, pdata in filtered_particles.items():
        if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
            continue
        n_peaks = pdata['df_peaks'][df_peak_type].get('n_peaks', 0)
        if n_peaks in groups:
            groups[n_peaks].append(pname)
    
    if specific_particles is None:
        specific_particles = {}
    
    # Select one particle per category
    selected = {}
    for n in peak_counts:
        manual = specific_particles.get(n, None)
        if manual is not None:
            if isinstance(manual, list):
                manual = manual[0]
            selected[n] = manual
        elif groups[n]:
            selected[n] = rng.choice(groups[n])
        else:
            print(f"  {n}-peak: no particles found, skipping")
    
    valid = [n for n in peak_counts if n in selected]
    if not valid:
        print("  No particles to plot!")
        return
    
    for n in valid:
        print(f"  {n}-peak: {selected[n]}")
    
    # Plot
    colors = ['#2c3e50', '#c0392b', '#2980b9', '#27ae60', '#8e44ad', '#e67e22']
    peak_color = '#e74c3c'
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for i, n_peak in enumerate(valid):
        pname = selected[n_peak]
        pdata = filtered_particles[pname]
        df_wl = pdata['df_wavelengths']
        df_spec = pdata[f'df_{df_peak_type}']
        df_peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
        
        mask = (df_wl >= xlim[0]) & (df_wl <= xlim[1])
        wl_plot = df_wl[mask]
        spec_plot = df_spec[mask].copy()
        
        if normalize and np.max(spec_plot) > 0:
            spec_plot = spec_plot / np.max(spec_plot)
        
        # 1-peak on top, most peaks on bottom
        y_offset = (len(valid) - 1 - i) * vertical_spacing
        spec_shifted = spec_plot + y_offset
        
        color = colors[i % len(colors)]
        p_match = re.match(r'Particle_(\d+)', pname)
        p_label = f'P{p_match.group(1)}' if p_match else pname
        
        ax.plot(wl_plot, spec_shifted, color=color, linewidth=1.5,
               label=f'{n_peak} peak{"s" if n_peak > 1 else ""} ')
        
        # Mark peaks
        if show_peaks:
            for peak_wl in df_peaks:
                if xlim[0] <= peak_wl <= xlim[1]:
                    idx = np.argmin(np.abs(df_wl - peak_wl))
                    peak_y = df_spec[idx]
                    if normalize and np.max(df_spec[mask]) > 0:
                        peak_y = peak_y / np.max(df_spec[mask])
                    peak_y += y_offset
                    
                    ax.plot(peak_wl, peak_y, '*',
                           color=peak_color, markersize=peak_marker_size,
                           markeredgecolor='black', markeredgewidth=0.5, zorder=10)
                    
                    ax.annotate(f'{peak_wl:.0f}',
                               xy=(peak_wl, peak_y),
                               xytext=(0, 8), textcoords='offset points',
                               ha='center', fontsize=font_size - 2,
                               color=peak_color)
    
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('DF scattering (stacked, norm.)' if normalize else 'DF scattering (stacked)')
    ax.set_xlim(xlim)
    ax.set_yticks([])
    
    # 上方留空给legend
    y_top = (len(valid) - 1) * vertical_spacing + (1.0 if normalize else ax.get_ylim()[1] * 0.3)
    ax.set_ylim(bottom=0, top=y_top + vertical_spacing * 0.6)
    ax.legend(frameon=False, loc='upper right')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, ax, selected

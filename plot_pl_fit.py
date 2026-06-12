import numpy as np
import pandas as pd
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


def plot_pl_with_fit(csv_path,
                     filtered_particles=None,
                     use_real_intensity=False,
                     xlim=(600, 680),
                     figsize=(6, 5),
                     data_as_scatter=True,
                     scatter_every_n=8,
                     scatter_size=25,
                     scatter_alpha=0.6,
                     data_color='black',
                     fit_color='#e41a1c',
                     peak_colors=None,
                     show_individual_peaks=True,
                     fill_peaks=True,
                     fill_alpha=0.15,
                     linewidth=2,
                     auto_532_scale=True,
                     title=None,
                     xlabel='Wavelength (nm)',
                     ylabel=None,
                     legend_loc='best',
                     font_family='Arial',
                     font_size=11,
                     save_fig=None):
    """
    Paper-quality plot of PL spectrum with hand-fit curves (from saved CSV)
    Data is already normalized (cts/mW/s) — no further normalization applied.
    
    Parameters:
    -----------
    csv_path : str
        Path to the hand-fit CSV
    filtered_particles : dict or None
        Raw data, needed if use_real_intensity=True
    use_real_intensity : bool
        Multiply back the normalization factor to show real cts/mW/s
    auto_532_scale : bool
        532nm y-axis in units of x10^5
    """
    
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
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.linewidth': 1.2,
    })
    
    if peak_colors is None:
        peak_colors = ['#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#f781bf']
    
    # Load CSV
    df = pd.read_csv(csv_path)
    non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
    peak_cols = [c for c in df.columns if c not in non_peak_cols]
    
    if 'wavelength' not in df.columns:
        raise ValueError(f"No 'wavelength' column in {csv_path}")
    
    # Parse filename
    fname = os.path.basename(csv_path)
    match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
    if match:
        p_num = int(match.group(1))
        wl_laser = match.group(2)
        pidx = int(match.group(3))
    else:
        p_num, wl_laser, pidx = None, None, None
    
    # Scale factor: multiply back np.max(spectrum) to get real cts/mW/s
    scale = 1.0
    if use_real_intensity and filtered_particles and p_num is not None:
        pname = f'Particle_{p_num}'
        spec_key = f'pl_{wl_laser}'
        if pname in filtered_particles:
            p = filtered_particles[pname]
            if spec_key in p and p[spec_key] is not None and pidx < len(p[spec_key]):
                scale = np.max(p[spec_key][pidx])
    
    # 532 unit scaling
    unit_divisor = 1.0
    unit_label = ''
    if auto_532_scale and wl_laser == '532' and use_real_intensity:
        unit_divisor = 1e5
        unit_label = r' ($\times 10^{5}$)'
    
    total_scale = scale / unit_divisor
    
    # Filter to xlim
    mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
    df_range = df[mask].sort_values('wavelength').reset_index(drop=True)
    
    wl = df_range['wavelength'].values
    spectrum = df_range['spectrum'].values * total_scale
    total_fit = df_range['total_fit'].values * total_scale
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Data
    if data_as_scatter:
        idx = np.arange(0, len(wl), scatter_every_n)
        ax.scatter(wl[idx], spectrum[idx],
                  s=scatter_size, color=data_color, alpha=scatter_alpha,
                  edgecolors='none', zorder=3, label='Data')
    else:
        ax.plot(wl, spectrum, color=data_color, linewidth=linewidth,
               alpha=0.8, label='Data', zorder=3)
    
    # Individual peaks
    if show_individual_peaks and peak_cols:
        for i, col in enumerate(peak_cols):
            peak_vals = df_range[col].values * total_scale
            color = peak_colors[i % len(peak_colors)]
            
            idx_max = df_range[col].values.argmax()
            center = wl[idx_max]
            
            ax.plot(wl, peak_vals, '--', color=color, linewidth=linewidth * 0.75,
                   alpha=0.9, zorder=4, label=f'{col} ({center:.0f} nm)')
            
            if fill_peaks:
                ax.fill_between(wl, 0, peak_vals, color=color, alpha=fill_alpha, zorder=2)
    
    # Total fit
    ax.plot(wl, total_fit, color=fit_color, linewidth=linewidth,
           label='Total fit', zorder=5)
    
    # Y label
    if ylabel is None:
        if use_real_intensity:
            ylabel = r'PL (cts mW$^{-1}$ s$^{-1}$)' + unit_label
        else:
            ylabel = 'PL intensity (norm.)'
    
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_xlim(xlim)
    ax.set_ylim(bottom=0)
    
    if title is None and p_num is not None:
        title = f'Particle {p_num} \u2014 {wl_laser} nm excitation'
    if title:
        ax.set_title(title)
    
    ax.legend(loc=legend_loc, frameon=False, handlelength=1.8)
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, ax


def plot_pl_dual(folder, particle_num, power_idx_532=3, power_idx_820=3,
                 filtered_particles=None,
                 use_real_intensity=True,
                 auto_532_scale=True,
                 xlim=(600, 690),
                 figsize=(3.5, 5),
                 data_as_scatter=True,
                 scatter_every_n=12,
                 scatter_size=25,
                 scatter_alpha=0.6,
                 data_color='black',
                 fit_color='#e41a1c',
                 peak_colors=None,
                 show_individual_peaks=True,
                 fill_peaks=True,
                 fill_alpha=0.15,
                 linewidth=2,
                 title=None,
                 font_family='Arial',
                 font_size=10,
                 height_ratios=None,
                 save_fig=None):
    """
    Plot 532nm and 820nm PL fits for the same particle, sharing x-axis.
    Data is already normalized (cts/mW/s) — no further normalization applied.
    
    Parameters:
    -----------
    power_idx_532 : int
        Power index for 532nm CSV
    power_idx_820 : int
        Power index for 820nm CSV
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
        'xtick.top': False,
        'ytick.right': False,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.linewidth': 1.2,
    })
    
    if peak_colors is None:
        peak_colors = ['#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#f781bf']
    
    csv_532 = os.path.join(folder, f'Particle_{particle_num}-532-P{power_idx_532}.csv')
    csv_820 = os.path.join(folder, f'Particle_{particle_num}-820-P{power_idx_820}.csv')
    
    has_532 = os.path.exists(csv_532)
    has_820 = os.path.exists(csv_820)
    
    if not has_532 and not has_820:
        print(f"  No CSV found for Particle_{particle_num}")
        return None, None
    
    if not has_532 or not has_820:
        csv = csv_532 if has_532 else csv_820
        print(f"  Only found: {os.path.basename(csv)}")
        return plot_pl_with_fit(csv, filtered_particles=filtered_particles,
                                use_real_intensity=use_real_intensity,
                                xlim=xlim, figsize=figsize, save_fig=save_fig)
    
    if height_ratios is None:
        height_ratios = [1, 1]
    
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True,
                             gridspec_kw={'height_ratios': height_ratios, 'hspace': 0.08})
    
    def _plot_panel(ax, csv_path, wl_laser, pidx, show_xlabel=False):
        df = pd.read_csv(csv_path)
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols_local = [c for c in df.columns if c not in non_peak_cols]
        
        pname = f'Particle_{particle_num}'
        
        # Scale factor
        scale = 1.0
        if use_real_intensity and filtered_particles and pname in filtered_particles:
            p = filtered_particles[pname]
            spec_key = f'pl_{wl_laser}'
            if spec_key in p and p[spec_key] is not None and pidx < len(p[spec_key]):
                scale = np.max(p[spec_key][pidx])
        
        # 532 unit scaling
        unit_divisor = 1.0
        unit_label = ''
        if auto_532_scale and wl_laser == '532' and use_real_intensity:
            unit_divisor = 1e5
            unit_label = r' ($\times 10^{5}$)'
        
        total_scale = scale / unit_divisor
        
        # Filter to xlim
        mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
        df_range = df[mask].sort_values('wavelength').reset_index(drop=True)
        wl = df_range['wavelength'].values
        spectrum = df_range['spectrum'].values * total_scale
        total_fit = df_range['total_fit'].values * total_scale
        
        # Data
        if data_as_scatter:
            idx = np.arange(0, len(wl), scatter_every_n)
            ax.scatter(wl[idx], spectrum[idx],
                      s=scatter_size, color=data_color, alpha=scatter_alpha,
                      edgecolors='none', zorder=3, label='Data')
        else:
            ax.plot(wl, spectrum, color=data_color, linewidth=linewidth,
                   alpha=0.8, label='Data', zorder=3)
        
        # Individual peaks
        if show_individual_peaks:
            for i, col in enumerate(peak_cols_local):
                peak_vals = df_range[col].values * total_scale
                color = peak_colors[i % len(peak_colors)]
                
                idx_max = df_range[col].values.argmax()
                center = wl[idx_max]
                
                ax.plot(wl, peak_vals, '--', color=color, linewidth=linewidth * 0.75,
                       alpha=0.9, zorder=4, label=f'{col} ({center:.0f} nm)')
                
                if fill_peaks:
                    ax.fill_between(wl, 0, peak_vals, color=color, alpha=fill_alpha, zorder=2)
        
        # Total fit
        ax.plot(wl, total_fit, color=fit_color, linewidth=linewidth,
               label='Total fit', zorder=5)
        
        # Y label
        if use_real_intensity:
            ylabel = r'PL (cts mW$^{-1}$ s$^{-1}$)' + unit_label
        else:
            ylabel = 'PL (norm.)'
        
        ax.set_ylabel(ylabel)
        ax.set_xlim(xlim)
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper left', frameon=False, handlelength=1.5)
        
        # Excitation label
        ax.text(0.97, 0.93, f'{wl_laser} nm exc.',
               transform=ax.transAxes, ha='right', va='top',
               fontsize=font_size,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                        alpha=0.8, edgecolor='none'))
        
        if show_xlabel:
            ax.set_xlabel('Wavelength (nm)')
    
    _plot_panel(axes[0], csv_532, '532', power_idx_532, show_xlabel=False)
    _plot_panel(axes[1], csv_820, '820', power_idx_820, show_xlabel=True)
    
    axes[0].tick_params(labelbottom=False)
    
    if title is None:
        title = f'Particle {particle_num}'
    if title:
        axes[0].set_title(title)
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, axes


def plot_multiple_pl_fits(csv_paths,
                          filtered_particles=None,
                          use_real_intensity=False,
                          xlim=(600, 680),
                          figsize=None,
                          ncols=2,
                          scatter_every_n=8,
                          scatter_size=20,
                          auto_532_scale=True,
                          save_fig=None):
    """
    Plot multiple PL+fit in a grid.
    Data is already normalized (cts/mW/s) — no further normalization applied.
    """
    n = len(csv_paths)
    nrows = (n + ncols - 1) // ncols
    
    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    
    peak_colors = ['#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#f781bf']
    
    for idx, csv_path in enumerate(csv_paths):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]
        
        df = pd.read_csv(csv_path)
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols = [c for c in df.columns if c not in non_peak_cols]
        
        fname = os.path.basename(csv_path)
        match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
        if match:
            p_num = int(match.group(1))
            wl_laser = match.group(2)
            pidx = int(match.group(3))
        else:
            p_num, wl_laser, pidx = None, None, None
        
        # Scale factor
        scale = 1.0
        if use_real_intensity and filtered_particles and p_num is not None:
            pname = f'Particle_{p_num}'
            spec_key = f'pl_{wl_laser}'
            if pname in filtered_particles:
                p = filtered_particles[pname]
                if spec_key in p and p[spec_key] is not None and pidx < len(p[spec_key]):
                    scale = np.max(p[spec_key][pidx])
        
        # 532 unit scaling
        unit_divisor = 1.0
        unit_label_sub = ''
        if auto_532_scale and wl_laser == '532' and use_real_intensity:
            unit_divisor = 1e5
            unit_label_sub = r' ($\times 10^{5}$)'
        
        total_scale = scale / unit_divisor
        
        mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
        df_r = df[mask].sort_values('wavelength').reset_index(drop=True)
        wl = df_r['wavelength'].values
        spectrum = df_r['spectrum'].values * total_scale
        total_fit = df_r['total_fit'].values * total_scale
        
        # Data
        idx_s = np.arange(0, len(wl), scatter_every_n)
        ax.scatter(wl[idx_s], spectrum[idx_s],
                  s=scatter_size, color='black', alpha=0.6,
                  edgecolors='none', zorder=3)
        
        # Individual peaks
        for i, pk in enumerate(peak_cols):
            vals = df_r[pk].values * total_scale
            color = peak_colors[i % len(peak_colors)]
            ax.plot(wl, vals, '--', color=color, linewidth=1.2, alpha=0.9, zorder=4)
            ax.fill_between(wl, 0, vals, color=color, alpha=0.12, zorder=2)
        
        # Total fit
        ax.plot(wl, total_fit, color='#e41a1c', linewidth=1.8, zorder=5)
        
        ax.set_xlim(xlim)
        ax.set_ylim(bottom=0)
        ax.tick_params(direction='in')
        
        title = f'P{p_num} - {wl_laser}nm' if p_num else fname
        ax.set_title(title, fontsize=10)
        
        if row == nrows - 1:
            ax.set_xlabel('Wavelength (nm)')
        if col == 0:
            if use_real_intensity:
                ax.set_ylabel(r'PL (cts mW$^{-1}$ s$^{-1}$)' + unit_label_sub)
            else:
                ax.set_ylabel('PL (norm.)')
    
    # Hide unused axes
    for idx in range(n, nrows * ncols):
        row = idx // ncols
        col = idx % ncols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, axes

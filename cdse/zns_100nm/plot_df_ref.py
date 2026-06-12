import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def load_ref_df(csv_path, method='max', smooth=0):
    """
    Load reference DF from z-scan CSV
    
    CSV format: each row = one wavelength, columns are pairs of (wl, value)
    for different z-positions. Wavelength is repeated in every even column.
    
    Parameters:
    -----------
    csv_path : str
        Path to CSV file
    method : str
        'max' = take max value at each wavelength (best focus)
        'mean' = take mean value
    smooth : int
        Moving average window, 0 = no smoothing
    
    Returns:
    --------
    wl : ndarray
        Wavelength array
    spectrum : ndarray
        DF scattering spectrum (max or mean across z-positions)
    """
    
    wavelengths = []
    spectra = []
    
    with open(csv_path, 'r') as f:
        for line in f:
            vals = line.strip().split(',')
            if len(vals) < 2:
                continue
            
            try:
                wl = float(vals[0])
            except ValueError:
                continue
            
            # Extract all scattering values (odd indices: 1, 3, 5, ...)
            z_vals = []
            for i in range(1, len(vals), 2):
                try:
                    z_vals.append(float(vals[i]))
                except (ValueError, IndexError):
                    continue
            
            if not z_vals:
                continue
            
            wavelengths.append(wl)
            if method == 'max':
                spectra.append(np.max(z_vals))
            elif method == 'mean':
                spectra.append(np.mean(z_vals))
            else:
                spectra.append(np.max(z_vals))
    
    wl = np.array(wavelengths)
    spectrum = np.array(spectra)
    
    # Sort by wavelength
    sort_idx = np.argsort(wl)
    wl = wl[sort_idx]
    spectrum = spectrum[sort_idx]
    
    # Smooth
    if smooth > 1:
        kernel = np.ones(smooth) / smooth
        spectrum = np.convolve(spectrum, kernel, mode='same')
    
    print(f"  Ref DF loaded: {len(wl)} points, "
          f"{wl.min():.1f}-{wl.max():.1f} nm, "
          f"method='{method}', smooth={smooth}")
    
    return wl, spectrum


def plot_df_with_ref(filtered_particles,
                      ref_csv,
                      particle_list=None,
                      df_peak_type='before',
                      ref_method='max',
                      ref_smooth=5,
                      ref_normalize=True,
                      particle_normalize=True,
                      ref_color='gray',
                      ref_linewidth=2,
                      ref_alpha=0.5,
                      ref_label='hBN 10nm ref',
                      particle_color='#1f77b4',
                      xlim=(500, 850),
                      figsize=None,
                      ncols=3,
                      font_family='Arial',
                      font_size=10,
                      save_fig=None):
    """
    Plot particle DF spectra with a reference DF spectrum overlaid
    
    Parameters:
    -----------
    filtered_particles : dict
    ref_csv : str
        Path to reference DF z-scan CSV
    particle_list : list or None
        List of particle names/numbers to plot. None = all.
    ref_method : str
        'max' or 'mean' for z-scan processing
    ref_smooth : int
        Smoothing window for reference
    ref_normalize, particle_normalize : bool
        Normalize each spectrum to 0-1
    ref_color : str
        Color for reference spectrum
    ref_label : str
        Legend label for reference
    particle_color : str
        Color for particle DF spectrum
    ncols : int
        Number of columns in grid (for multiple particles)
    
    Usage:
    ------
    # Single particle
    plot_df_with_ref(filtered_particles,
        r'C:\\NP_python\\uv-vis\\cdse-zns_maxwell\\hbn_10nm.csv',
        particle_list=[5],
        save_fig='df_with_ref_P5'
    )
    
    # Multiple particles in grid
    plot_df_with_ref(filtered_particles,
        r'C:\\NP_python\\uv-vis\\cdse-zns_maxwell\\hbn_10nm.csv',
        particle_list=[1, 5, 10, 15],
        ncols=2,
        save_fig='df_with_ref_grid'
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
        'xtick.top': False,
        'ytick.right': False,
        'xtick.major.size': 5,
        'ytick.major.size': 5,
        'xtick.minor.visible': False,
        'ytick.minor.visible': False,
        'axes.linewidth': 1.2,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    
    # Load reference
    ref_wl, ref_spec = load_ref_df(ref_csv, method=ref_method, smooth=ref_smooth)
    
    # Select particles
    if particle_list is None:
        pnames = list(filtered_particles.keys())
    else:
        pnames = []
        for p in particle_list:
            if isinstance(p, int):
                pnames.append(f'Particle_{p}')
            else:
                pnames.append(p)
    
    n = len(pnames)
    nrows = (n + ncols - 1) // ncols
    
    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    
    for idx, pname in enumerate(pnames):
        row = idx // ncols
        col = idx % ncols
        ax = axes[row, col]
        
        if pname not in filtered_particles:
            ax.text(0.5, 0.5, f'{pname}\nnot found', transform=ax.transAxes,
                   ha='center', va='center')
            continue
        
        pdata = filtered_particles[pname]
        df_wl = pdata['df_wavelengths']
        df_spec = pdata[f'df_{df_peak_type}']
        
        # Filter to xlim
        mask_p = (df_wl >= xlim[0]) & (df_wl <= xlim[1])
        mask_r = (ref_wl >= xlim[0]) & (ref_wl <= xlim[1])
        
        wl_p = df_wl[mask_p]
        spec_p = df_spec[mask_p].copy()
        wl_r = ref_wl[mask_r]
        spec_r = ref_spec[mask_r].copy()
        
        if particle_normalize and np.max(spec_p) > 0:
            spec_p = spec_p / np.max(spec_p)
        if ref_normalize and np.max(spec_r) > 0:
            spec_r = spec_r / np.max(spec_r)
        
        # Plot reference (behind)
        ax.plot(wl_r, spec_r, color=ref_color, linewidth=ref_linewidth,
               alpha=ref_alpha, label=ref_label, zorder=2)
        
        # Plot particle DF (on top)
        ax.plot(wl_p, spec_p, color=particle_color, linewidth=1.5,
               label=f'{pname}', zorder=3)
        
        ax.set_xlim(xlim)
        ax.set_ylim(bottom=0)
        
        import re
        p_match = re.match(r'Particle_(\d+)', pname)
        p_label = f'P{p_match.group(1)}' if p_match else pname
        ax.text(0.03, 0.93, p_label, transform=ax.transAxes,
               fontsize=font_size, color='gray', va='top')
        
        if row == 0 and col == 0:
            ax.legend(frameon=False, fontsize=font_size - 2)
        
        if row == nrows - 1:
            ax.set_xlabel('Wavelength (nm)')
        if col == 0:
            ax.set_ylabel('Norm. DF' if particle_normalize else 'DF scattering')
    
    # Hide unused
    for idx in range(n, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis('off')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    plt.show()
    
    return fig, axes

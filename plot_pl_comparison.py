import numpy as np
import matplotlib.pyplot as plt
import os


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def plot_pl_comparison(particles_data,
                        particle_no_npom='Particle_6',
                        particle_npom='Particle_1',
                        filtered_particles=None,
                        wl_key='820',
                        power_idx_no_npom=3,
                        power_idx_npom=3,
                        normalize=True,
                        smooth=True,
                        smooth_window=15,
                        xlim=(600, 690),
                        x_unit='nm',
                        figsize=(6, 4.5),
                        linewidth=1.8,
                        no_npom_color='#2980b9',
                        npom_color='#e41a1c',
                        no_npom_label=None,
                        npom_label=None,
                        font_family='Arial',
                        font_size=14,
                        save_fig=None):
    """
    Compare no-NPoM (QD on Au) vs NPoM particle PL spectrum.
    Data is already normalized (cts/mW/s) — no further normalization applied.
    
    Parameters:
    -----------
    particles_data : dict
        Data containing no-NPoM particle
    particle_no_npom : str
        no-NPoM particle name, e.g. 'Particle_6'
    particle_npom : str
        NPoM particle name, e.g. 'Particle_1'
    filtered_particles : dict or None
        NPoM data source. None = use particles_data
    wl_key : str
        '820' or '532'
    power_idx_no_npom, power_idx_npom : int
        Power point index for each
    normalize : bool
        Normalize both spectra to 0-1
    smooth : bool
        Apply Savitzky-Golay smoothing
    smooth_window : int
        Smoothing window size
    xlim : tuple
        Wavelength range in nm (auto-converted if x_unit='eV')
    x_unit : str
        'nm' = wavelength in nm
        'eV' = energy in eV (E = 1240/lambda)
    no_npom_label, npom_label : str or None
        Custom legend labels
    """
    from scipy.signal import savgol_filter
    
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
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    
    spec_key = f'pl_{wl_key}'
    wl_key_name = f'pl_{wl_key}_wavelengths'
    power_key = f'pl_{wl_key}_powers'
    int_key = f'pl_{wl_key}_int_times'
    
    # Helper to load one spectrum
    def _load_spectrum(data_dict, pname, pidx):
        if pname not in data_dict:
            print(f"  {pname} not found!")
            return None, None, None, None
        
        p = data_dict[pname]
        if spec_key not in p or p[spec_key] is None:
            print(f"  {pname} has no {spec_key} data!")
            return None, None, None, None
        
        if pidx >= len(p[spec_key]):
            print(f"  {pname} only has {len(p[spec_key])} power points, requested index {pidx}")
            return None, None, None, None
        
        wl = p[wl_key_name]
        spec = p[spec_key][pidx].astype(float).copy()
        power_uW = p[power_key][pidx] if power_key in p else None
        int_time = float(p[int_key][pidx]) if int_key in p else None
        
        return wl, spec, power_uW, int_time
    
    # Load no-NPoM
    wl1, spec1, pwr1, it1 = _load_spectrum(particles_data, particle_no_npom, power_idx_no_npom)
    if wl1 is None:
        return
    
    # Load NPoM
    npom_source = filtered_particles if filtered_particles is not None else particles_data
    wl2, spec2, pwr2, it2 = _load_spectrum(npom_source, particle_npom, power_idx_npom)
    if wl2 is None:
        return
    
    # Smooth
    if smooth:
        win = smooth_window if smooth_window % 2 == 1 else smooth_window + 1
        if len(spec1) > win:
            spec1 = savgol_filter(spec1, win, 3)
        if len(spec2) > win:
            spec2 = savgol_filter(spec2, win, 3)
    
    # Crop to xlim (always in nm)
    mask1 = (wl1 >= xlim[0]) & (wl1 <= xlim[1])
    mask2 = (wl2 >= xlim[0]) & (wl2 <= xlim[1])
    
    wl1_plot = wl1[mask1]
    spec1_plot = spec1[mask1]
    wl2_plot = wl2[mask2]
    spec2_plot = spec2[mask2]
    
    # Normalize to 0-1
    if normalize:
        max1 = np.max(spec1_plot) if np.max(spec1_plot) > 0 else 1
        max2 = np.max(spec2_plot) if np.max(spec2_plot) > 0 else 1
        spec1_plot = spec1_plot / max1
        spec2_plot = spec2_plot / max2
    
    # Labels
    if no_npom_label is None:
        no_npom_label = 'QD on Au'
    if npom_label is None:
        npom_label = 'NPoM'
    
    # Convert to eV if needed
    if x_unit == 'eV':
        wl1_plot = 1240.0 / wl1_plot
        wl2_plot = 1240.0 / wl2_plot
        plot_xlim = (1240.0 / xlim[1], 1240.0 / xlim[0])
        x_label = 'Energy (eV)'
    else:
        plot_xlim = xlim
        x_label = 'Wavelength (nm)'
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(wl1_plot, spec1_plot, color=no_npom_color, linewidth=linewidth,
           label=no_npom_label, zorder=4)
    ax.plot(wl2_plot, spec2_plot, color=npom_color, linewidth=linewidth,
           label=npom_label, zorder=5)
    
    ax.set_xlabel(x_label)
    if normalize:
        ax.set_ylabel('Normalised PL')
    else:
        ax.set_ylabel(r'PL (cts $\mu$W$^{-1}$ s$^{-1}$)')
    
    ax.set_xlim(plot_xlim)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    
    # Excitation label
    if x_unit == 'eV':
        exc_text = f'{1240.0 / float(wl_key):.2f} eV exc.'
    else:
        exc_text = f'{wl_key} nm exc.'
    ax.text(0.97, 0.93, exc_text,
           transform=ax.transAxes, ha='right', va='top',
           fontsize=font_size,
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                    alpha=0.8, edgecolor='none'))
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    print(f"\n  No-NPoM: {particle_no_npom}, power={pwr1:.2f} \u00b5W, int_time={it1}")
    print(f"  NPoM:    {particle_npom}, power={pwr2:.2f} \u00b5W, int_time={it2}")
    
    return fig, ax

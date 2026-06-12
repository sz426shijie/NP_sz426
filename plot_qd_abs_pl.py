import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import h5py
import os


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def plot_qd_abs_pl(abs_csv=r'C:\NP_python\uv-vis\cdse-zns_maxwell\abs.csv',
                    h5_path=r'C:\NP_python\lab5\07-05-2026CdSe_ZnS_on_glass\2026-05-27.h5',
                    glass_key='/AndorData/glass_448_0.001mW_1s',
                    gold_key='/AndorData/0.05mW_1s_448_on_Au',
                    solution_key='/AndorData/1s_448_on_glass_solution_vial',
                    bg_key='/AndorData/bg_1s',
                    abs_xlim=(350, 700),
                    pl_xlim=(500, 750),
                    abs_normalize=True,
                    pl_normalize=True,
                    pl_smooth=0,
                    show_abs=True,
                    show_glass=True,
                    show_gold=True,
                    show_solution=True,
                    abs_color='#2c3e50',
                    glass_color='#2980b9',
                    gold_color='#e67e22',
                    solution_color='#27ae60',
                    figsize=(7, 5),
                    linewidth=2,
                    font_family='Arial',
                    font_size=12,
                    save_fig=None):
    """
    Plot QD absorption (from CSV) and PL spectra (from H5) together.
    Abs on left y-axis, PL on right y-axis.
    
    Parameters:
    -----------
    abs_csv : str
        Path to absorption CSV. Row 0 is title (skipped), row 1 is column headers.
    h5_path : str
        Path to H5 file with PL data
    glass_key, gold_key, solution_key : str
        H5 dataset paths for PL spectra
    bg_key : str
        H5 dataset path for background (subtracted from all PL)
    abs_normalize, pl_normalize : bool
        Normalize to 0-1
    pl_smooth : int
        Moving average window size for PL smoothing. 0 or 1 = no smoothing.
    show_abs / show_glass / show_gold / show_solution : bool
        Toggle each spectrum on/off
    abs_color, glass_color, gold_color, solution_color : str
        Colors for each spectrum
    show_abs / show_glass / show_gold / show_solution : bool
        Toggle each spectrum on/off
    
    Usage:
    ------
    fig, ax1, ax2 = plot_qd_abs_pl(save_fig='abs_pl')
    
    # Only PL, no absorption
    fig, ax1, ax2 = plot_qd_abs_pl(show_abs=False, save_fig='pl_only')
    
    # Only absorption + gold
    fig, ax1, ax2 = plot_qd_abs_pl(show_glass=False, show_solution=False, save_fig='abs_gold')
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
    
    fig, ax1 = plt.subplots(figsize=figsize)
    
    # ==================== Absorption ====================
    if show_abs and abs_csv is not None:
        try:
            # Skip first row (title), second row becomes column names
            df_abs = pd.read_csv(abs_csv, skiprows=1)
            
            # First column = wavelength, second = absorbance
            wl_col = df_abs.columns[0]
            abs_col = df_abs.columns[1]
            
            wl_abs = pd.to_numeric(df_abs[wl_col], errors='coerce').dropna().values
            absorbance = pd.to_numeric(df_abs[abs_col], errors='coerce').dropna().values
            n_min = min(len(wl_abs), len(absorbance))
            wl_abs = wl_abs[:n_min]
            absorbance = absorbance[:n_min]
            
            # Filter
            mask = (wl_abs >= abs_xlim[0]) & (wl_abs <= abs_xlim[1])
            wl_abs = wl_abs[mask]
            absorbance = absorbance[mask]
            
            if abs_normalize and np.max(absorbance) > 0:
                absorbance = absorbance / np.max(absorbance)
            
            ax1.plot(wl_abs, absorbance, color=abs_color, linewidth=linewidth,
                    label='Absorption', zorder=3)
            
            ax1.set_ylabel('Absorbance (norm.)' if abs_normalize else 'Absorbance',
                          color=abs_color)
            ax1.tick_params(axis='y', labelcolor=abs_color)
            
            print(f"  Absorption: {len(wl_abs)} points, "
                  f"{wl_abs.min():.0f}-{wl_abs.max():.0f} nm, "
                  f"columns: '{wl_col}', '{abs_col}'")
            
        except Exception as e:
            print(f"  Error loading absorption: {e}")
    
    # ==================== PL spectra from H5 ====================
    any_pl = show_glass or show_gold or show_solution
    ax2 = ax1.twinx() if (show_abs and any_pl) else ax1
    
    pl_spectra = {}
    
    if any_pl and h5_path is not None:
        try:
            with h5py.File(h5_path, 'r') as f:
                # Load background
                bg = None
                if bg_key in f:
                    bg = f[bg_key][()].astype(float)
                    print(f"  Background: shape={bg.shape}")
                else:
                    print(f"  Warning: '{bg_key}' not found")
                
                # Try to get wavelengths
                pl_wl = None
                for key in [glass_key, gold_key, solution_key]:
                    if key in f and 'wavelengths' in f[key].attrs:
                        pl_wl = f[key].attrs['wavelengths']
                        print(f"  PL wavelengths from '{key}': {len(pl_wl)} points")
                        break
                
                # Load each spectrum
                for name, key, show, color in [
                    ('Glass', glass_key, show_glass, glass_color),
                    ('On Au', gold_key, show_gold, gold_color),
                    ('Solution', solution_key, show_solution, solution_color),
                ]:
                    if not show:
                        continue
                    if key not in f:
                        print(f"  Warning: '{key}' not found")
                        continue
                    
                    spec = f[key][()].astype(float)
                    
                    # Wavelengths
                    if 'wavelengths' in f[key].attrs:
                        wl = f[key].attrs['wavelengths']
                    elif pl_wl is not None:
                        wl = pl_wl
                    else:
                        wl = np.arange(len(spec))
                        print(f"  Warning: no wavelengths for {name}, using pixel index")
                    
                    # Background subtract
                    if bg is not None:
                        if spec.shape == bg.shape:
                            spec = spec - bg
                        else:
                            print(f"  Warning: bg shape mismatch for {name}")
                    
                    # Remove negatives
                    spec = spec - np.min(spec)
                    
                    pl_spectra[name] = {'wl': wl, 'spec': spec, 'color': color}
                    print(f"  {name}: {len(spec)} points, "
                          f"max={np.max(spec):.1f}")
        
        except Exception as e:
            print(f"  Error loading H5: {e}")
    
    # Plot PL
    for name, data in pl_spectra.items():
        wl = data['wl']
        spec = data['spec']
        color = data['color']
        
        mask = (wl >= pl_xlim[0]) & (wl <= pl_xlim[1])
        wl_plot = wl[mask]
        spec_plot = spec[mask].copy()
        
        # Smoothing (moving average)
        if pl_smooth > 1:
            kernel = np.ones(pl_smooth) / pl_smooth
            spec_plot = np.convolve(spec_plot, kernel, mode='same')
        
        if pl_normalize and np.max(spec_plot) > 0:
            spec_plot = spec_plot / np.max(spec_plot)
        
        ax2.plot(wl_plot, spec_plot, color=color, linewidth=linewidth,
                label=f'PL — {name}', zorder=4)
    
    # Y labels
    if show_abs and any_pl:
        first_color = list(pl_spectra.values())[0]['color'] if pl_spectra else 'black'
        ax2.set_ylabel('PL intensity (norm.)' if pl_normalize else 'PL intensity',
                       rotation=270, labelpad=20)
    elif not show_abs:
        ax1.set_ylabel('PL intensity (norm.)' if pl_normalize else 'PL intensity')
    
    ax1.set_xlabel('Wavelength (nm)')
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels() if ax2 is not ax1 else ([], [])
    target_ax = ax2 if ax2 is not ax1 else ax1
    target_ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc='upper right')
    
    # X limits
    if show_abs and any_pl:
        ax1.set_xlim(min(abs_xlim[0], pl_xlim[0]), max(abs_xlim[1], pl_xlim[1]))
    elif show_abs:
        ax1.set_xlim(abs_xlim)
    else:
        ax1.set_xlim(pl_xlim)
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, ax1, ax2

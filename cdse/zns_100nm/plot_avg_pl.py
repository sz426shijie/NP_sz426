import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
import re


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def get_power_based_colors(power_values, power_sequence, use_820=True):
    if not power_values:
        return [], []
    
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
        is_ascending = True
        direction_symbol = ""
        
        if i > 0:
            prev_power = power_sequence[i - 1]
            if power > prev_power:
                is_ascending = True
                direction_symbol = " \u2191"
            elif power < prev_power:
                is_ascending = False
                direction_symbol = " \u2193"
            else:
                direction_symbol = " ="
        elif i == 0:
            direction_symbol = " \u25cf"
        
        colormap = up_cmap if is_ascending else down_cmap
        
        if max_power > min_power:
            normalized_power = (power - min_power) / (max_power - min_power)
        else:
            normalized_power = 0.5
        
        color_intensity = 0.4 + 0.5 * normalized_power
        colors.append(colormap(color_intensity))
        direction_symbols.append(direction_symbol)
    
    return colors, direction_symbols


def _paper_style(font_family='Arial', font_size=10):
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


def _get_ylabel(wl_label, auto_532_scale):
    """Data is already in cts/mW/s from process_pl"""
    unit_label = ''
    unit_divisor = 1.0
    if auto_532_scale and wl_label == '532':
        unit_divisor = 1e5
        unit_label = r' ($\times 10^{5}$)'
    ylabel = r'PL (cts mW$^{-1}$ s$^{-1}$)' + unit_label
    return ylabel, unit_divisor


def plot_average_pl(filtered_particles,
                    xlim=(600, 690),
                    figsize=(12, 5),
                    auto_532_scale=True,
                    particles_to_use=None,
                    label_every_n=None,
                    skip_first_last_820=True,
                    linewidth=1.5,
                    alpha=0.9,
                    show_std=False,
                    std_alpha=0.15,
                    font_family='Arial',
                    font_size=10,
                    save_fig=None):
    """
    Plot average PL spectra across all particles, one curve per power point
    Left = 532nm (1PPL), Right = 820nm (2PPL)
    Data is already normalized (cts/mW/s) — no further normalization applied.
    
    Parameters:
    -----------
    label_every_n : int or None
        Only for 820nm: only plot every n-th power. None = all.
        532nm always plots all powers.
    skip_first_last_820 : bool
        Skip first and last 820nm power point
    show_std : bool
        Show ±std shading
    """
    
    _paper_style(font_family, font_size)
    
    if particles_to_use is None:
        particles_to_use = list(filtered_particles.keys())
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    for ax, wl_label, use_820 in [(axes[0], '532', False), (axes[1], '820', True)]:
        spec_key = f'pl_{wl_label}'
        wl_key = f'pl_{wl_label}_wavelengths'
        power_key = f'pl_{wl_label}_powers'
        
        # Find reference structure
        ref_powers = None
        ref_wl = None
        
        for pname in particles_to_use:
            if pname not in filtered_particles:
                continue
            p = filtered_particles[pname]
            if spec_key in p and p[spec_key] is not None and len(p[spec_key]) > 0:
                ref_powers = p[power_key]
                ref_wl = p[wl_key]
                n_powers = len(ref_powers)
                break
        
        if ref_powers is None:
            ax.text(0.5, 0.5, f'No {wl_label}nm data', transform=ax.transAxes,
                   ha='center', va='center')
            continue
        
        wl_mask = (ref_wl >= xlim[0]) & (ref_wl <= xlim[1])
        wl_plot = ref_wl[wl_mask]
        
        # Collect spectra per power index
        all_spectra = {pi: [] for pi in range(n_powers)}
        
        for pname in particles_to_use:
            if pname not in filtered_particles:
                continue
            p = filtered_particles[pname]
            if spec_key not in p or p[spec_key] is None or len(p[spec_key]) != n_powers:
                continue
            
            p_wl = p[wl_key]
            for pi in range(n_powers):
                spec = p[spec_key][pi]
                if len(p_wl) != len(ref_wl) or not np.allclose(p_wl, ref_wl):
                    spec = np.interp(ref_wl, p_wl, spec)
                all_spectra[pi].append(spec[wl_mask])
        
        n_particles = len(all_spectra[0]) if all_spectra[0] else 0
        print(f"  {wl_label}nm: {n_particles} particles, {n_powers} power points")
        
        if n_particles == 0:
            continue
        
        ylabel, unit_divisor = _get_ylabel(wl_label, auto_532_scale)
        
        powers_list = list(ref_powers)
        colors, symbols = get_power_based_colors(powers_list, powers_list, use_820=use_820)
        
        # Which powers to plot
        if use_820:
            start = 1 if skip_first_last_820 else 0
            end = n_powers - 1 if skip_first_last_820 else n_powers
            if label_every_n is not None:
                plot_indices = [pi for pi in range(start, end)
                              if (pi - start) % label_every_n == 0]
            else:
                plot_indices = list(range(start, end))
        else:
            plot_indices = list(range(n_powers))
        
        for pi in plot_indices:
            spectra_arr = np.array(all_spectra[pi])
            mean_spec = np.mean(spectra_arr, axis=0) / unit_divisor
            
            power = ref_powers[pi]
            label = f'{power:.1f} \u00b5W{symbols[pi]}'
            
            ax.plot(wl_plot, mean_spec, color=colors[pi], linewidth=linewidth,
                   alpha=alpha, label=label, zorder=3 + pi * 0.1)
            
            if show_std and spectra_arr.shape[0] > 1:
                std_spec = np.std(spectra_arr, axis=0) / unit_divisor
                ax.fill_between(wl_plot, mean_spec - std_spec, mean_spec + std_spec,
                               color=colors[pi], alpha=std_alpha, zorder=2)
        
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_xlim(xlim)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc='upper right')
        
        exc_text = '1PPL' if wl_label == '532' else '2PPL'
        ax.text(0.03, 0.93, exc_text,
               transform=ax.transAxes, ha='left', va='top',
               fontsize=font_size + 4, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                        alpha=0.8, edgecolor='none'))
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, axes


def plot_individual_pl(filtered_particles,
                       particle_list,
                       xlim=(600, 690),
                       figsize=None,
                       auto_532_scale=True,
                       label_every_n=None,
                       skip_first_last_820=True,
                       linewidth=1.5,
                       alpha=0.9,
                       font_family='Arial',
                       font_size=10,
                       save_fig=None):
    """
    Plot individual particles' PL spectra
    Each row = one particle, left = 532nm (1PPL), right = 820nm (2PPL)
    Data is already normalized (cts/mW/s) — no further normalization applied.
    
    - Only top row has legend
    - Only bottom row has x-axis tick labels
    - No top/right ticks
    - 820nm skips first & last power by default
    
    Parameters:
    -----------
    particle_list : list of str or int
        e.g. [1, 5, 10] or ['Particle_1', 'Particle_5']
    label_every_n : int or None
        Only for 820nm: plot every n-th power. None = all.
    skip_first_last_820 : bool
        Skip first and last 820nm power point
    """
    
    _paper_style(font_family, font_size)
    
    # Normalize particle names
    pnames = []
    for p in particle_list:
        if isinstance(p, int):
            pnames.append(f'Particle_{p}')
        else:
            pnames.append(p)
    
    n_rows = len(pnames)
    n_cols = 2
    
    if figsize is None:
        figsize = (10, 3.5 * n_rows)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    
    for row, pname in enumerate(pnames):
        if pname not in filtered_particles:
            print(f"  {pname} not found, skipping")
            for col in range(n_cols):
                axes[row, col].axis('off')
            continue
        
        pdata = filtered_particles[pname]
        
        for col, wl_label, use_820 in [(0, '532', False), (1, '820', True)]:
            ax = axes[row, col]
            
            spec_key = f'pl_{wl_label}'
            wl_key = f'pl_{wl_label}_wavelengths'
            power_key = f'pl_{wl_label}_powers'
            
            if spec_key not in pdata or pdata[spec_key] is None or len(pdata[spec_key]) == 0:
                ax.text(0.5, 0.5, f'No {wl_label}nm data', transform=ax.transAxes,
                       ha='center', va='center')
                continue
            
            ref_wl = pdata[wl_key]
            ref_powers = pdata[power_key]
            n_powers = len(ref_powers)
            
            wl_mask = (ref_wl >= xlim[0]) & (ref_wl <= xlim[1])
            wl_plot = ref_wl[wl_mask]
            
            ylabel, unit_divisor = _get_ylabel(wl_label, auto_532_scale)
            
            powers_list = list(ref_powers)
            colors, symbols = get_power_based_colors(powers_list, powers_list, use_820=use_820)
            
            # Which powers to plot
            if use_820:
                start = 1 if skip_first_last_820 else 0
                end = n_powers - 1 if skip_first_last_820 else n_powers
                if label_every_n is not None:
                    plot_indices = [pi for pi in range(start, end)
                                  if (pi - start) % label_every_n == 0]
                else:
                    plot_indices = list(range(start, end))
            else:
                plot_indices = list(range(n_powers))
            
            # Plot spectra — data already in cts/mW/s, no normalization
            for pi in plot_indices:
                spec = pdata[spec_key][pi].copy()
                spec_plot = spec[wl_mask] / unit_divisor
                
                power_uW = ref_powers[pi]
                label = f'{power_uW:.1f} \u00b5W{symbols[pi]}'
                
                ax.plot(wl_plot, spec_plot, color=colors[pi], linewidth=linewidth,
                       alpha=alpha, label=label, zorder=3 + pi * 0.1)
            
            ax.set_ylabel(ylabel)
            ax.set_xlim(xlim)
            ax.set_ylim(bottom=0)
            
            # Legend: only top row
            if row == 0:
                ax.legend(frameon=False, loc='upper right')
            
            # 1PPL / 2PPL label
            exc_text = '1PPL' if wl_label == '532' else '2PPL'
            ax.text(0.03, 0.93, exc_text,
                   transform=ax.transAxes, ha='left', va='top',
                   fontsize=font_size + 4, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            alpha=0.8, edgecolor='none'))
            
            # X label + tick labels: only bottom row
            if row == n_rows - 1:
                ax.set_xlabel('Wavelength (nm)')
            else:
                ax.tick_params(labelbottom=False)
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, axes

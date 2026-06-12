import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.ticker import MaxNLocator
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
    Load reference DF from z-scan CSV.
    Each row = one wavelength, columns = pairs of (wl, value) at different z-positions.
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
            else:
                spectra.append(np.mean(z_vals))
    
    wl = np.array(wavelengths)
    spectrum = np.array(spectra)
    sort_idx = np.argsort(wl)
    wl = wl[sort_idx]
    spectrum = spectrum[sort_idx]
    
    if smooth > 1:
        kernel = np.ones(smooth) / smooth
        spectrum = np.convolve(spectrum, kernel, mode='same')
    
    print(f"  Ref DF loaded: {len(wl)} points, {wl.min():.1f}-{wl.max():.1f} nm")
    return wl, spectrum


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


def nm_to_ev(nm):
    """Convert wavelength (nm) to energy (eV): E = 1240 / lambda"""
    return 1240.0 / np.asarray(nm, dtype=float)


def plot_pl_and_df_combined(particles, peak_results=None,
                            particle_selection=None,
                            indices_532=None, indices_820=None,
                            normalize_820=False,
                            show_power_direction=False,
                            plot_df_spectra='both',
                            log_scale_532=False,
                            log_scale_820=False,
                            x_unit='nm',
                            pl_xlim_nm=(600, 690),
                            df_xlim_nm=(500, 880),
                            ref_df_csv=None,
                            ref_df_smooth=5,
                            ref_df_color='gray',
                            ref_df_alpha=0.5,
                            ref_df_label='hBN 10nm',
                            ref_df_normalize=True,
                            figsize_pl=(10, 5),
                            figsize_df=(10, 4),
                            save_path=None,
                            dpi=300):
    """
    Combined PL + DF plot per particle.
    Top panel: 532nm PL (left y-axis) + 820nm PL (right y-axis)
    Bottom panel: DF spectrum with optional reference overlay
    
    Parameters:
    -----------
    x_unit : str
        'nm' = wavelength in nm (default)
        'eV' = energy in eV (1240/lambda)
    pl_xlim_nm : tuple
        PL x-axis range in nm (converted to eV if x_unit='eV')
    df_xlim_nm : tuple
        DF x-axis range in nm
    ref_df_csv : str or None
        Path to reference DF z-scan CSV. None = no reference.
    ref_df_smooth : int
        Smoothing window for reference
    ref_df_color : str
    ref_df_alpha : float
    ref_df_label : str
    ref_df_normalize : bool
        Normalize ref to match particle DF amplitude
    """

    def get_selected_particles(particles, selection):
        particle_list = list(particles.items())
        if selection is None:
            return particle_list
        elif isinstance(selection, int):
            return [particle_list[selection]] if 0 <= selection < len(particle_list) else []
        elif isinstance(selection, tuple):
            return particle_list[selection[0]:selection[1]]
        elif isinstance(selection, list):
            selected = []
            for item in selection:
                if isinstance(item, int) and 0 <= item < len(particle_list):
                    selected.append(particle_list[item])
                elif isinstance(item, str) and item in particles:
                    selected.append((item, particles[item]))
            return selected
        elif isinstance(selection, str):
            return [(selection, particles[selection])] if selection in particles else []
        return []

    def process_indices(requested_indices, max_length):
        if requested_indices is None:
            return list(range(max_length))
        if isinstance(requested_indices, int):
            requested_indices = [requested_indices]
        return [idx for idx in requested_indices if 0 <= idx < max_length]

    def convert_x(x_nm):
        """Convert nm array to display units"""
        if x_unit == 'eV':
            return nm_to_ev(x_nm)
        return x_nm

    def convert_xlim(xlim_nm):
        """Convert xlim from nm to display units (note: eV reverses order)"""
        if x_unit == 'eV':
            return (nm_to_ev(xlim_nm[1]), nm_to_ev(xlim_nm[0]))  # reversed
        return xlim_nm

    COLOR_532 = '#1fb45c'
    COLOR_820 = '#db732b'
    SCALE_532 = 1e5

    plt.rcParams.update({
        'font.family':           'Arial',
        'font.size':             16,
        'axes.labelsize':        16,
        'axes.titlesize':        18,
        'xtick.labelsize':       14,
        'ytick.labelsize':       14,
        'legend.fontsize':       13,
        'legend.title_fontsize': 11,
        'legend.frameon':        False,
        'xtick.direction':       'in',
        'ytick.direction':       'in',
        'xtick.major.size':      6,
        'ytick.major.size':      6,
        'xtick.minor.visible':   False,
        'ytick.minor.visible':   False,
        'pdf.fonttype':          42,
        'ps.fonttype':           42,
    })

    selected_particles = get_selected_particles(particles, particle_selection)
    if not selected_particles:
        print("No particles selected!")
        return

    if save_path:
        png_dir = os.path.join(save_path, 'png')
        pdf_dir = os.path.join(save_path, 'pdf')
        os.makedirs(png_dir, exist_ok=True)
        os.makedirs(pdf_dir, exist_ok=True)

    # Load reference DF once
    ref_wl, ref_spec = None, None
    if ref_df_csv is not None:
        ref_wl, ref_spec = load_ref_df(ref_df_csv, method='max', smooth=ref_df_smooth)

    n_particles = len(selected_particles)
    print(f"\nCreating {n_particles} combined plot(s)...")

    total_h  = figsize_pl[1] + figsize_df[1]
    fig_w    = max(figsize_pl[0], figsize_df[0])
    ratio_pl = figsize_pl[1] / total_h
    ratio_df = figsize_df[1] / total_h

    x_label = 'Energy (eV)' if x_unit == 'eV' else 'Wavelength (nm)'
    pl_xlim = convert_xlim(pl_xlim_nm)
    df_xlim = convert_xlim(df_xlim_nm)

    figures = []

    for p_idx, (particle_name, data) in enumerate(selected_particles):
        print(f"\n[{p_idx+1}/{n_particles}] {particle_name}")

        fig = plt.figure(figsize=(fig_w, total_h), constrained_layout=True)
        gs  = fig.add_gridspec(2, 1, height_ratios=[ratio_pl, ratio_df])

        ax_pl1 = fig.add_subplot(gs[0])
        ax_pl2 = ax_pl1.twinx()
        ax_df  = fig.add_subplot(gs[1])
        figures.append(fig)

        # ══════════════════════════════════════════════════════════════
        # TOP: PL panel
        # ══════════════════════════════════════════════════════════════

        plotted_532 = False
        if data.get('pl_532') is not None and len(data['pl_532']) > 0:
            x532       = convert_x(data['pl_532_wavelengths'])
            all_pow532 = data['pl_532_powers']
            vidx532    = process_indices(indices_532, len(all_pow532))
            sel_pow532 = [all_pow532[i] for i in vidx532]

            if show_power_direction:
                cols532, syms532 = get_power_based_colors(
                    sel_pow532, all_pow532, use_820=False)
            else:
                cols532 = [COLOR_532 for _ in vidx532]
                syms532 = ['' for _ in vidx532]

            for idx, col, sym in zip(vidx532, cols532, syms532):
                pw = all_pow532[idx]
                ax_pl1.plot(x532, data['pl_532'][idx] / SCALE_532,
                            color=col, linewidth=2.5, linestyle='-',
                            label=f'532 nm \u2013 {pw:.1f} \u00b5W{sym}',
                            alpha=0.85)
            plotted_532 = True

        plotted_820 = False
        if data.get('pl_820') is not None and len(data['pl_820']) > 0:
            x820       = convert_x(data['pl_820_wavelengths'])
            all_pow820 = data['pl_820_powers']
            vidx820    = process_indices(indices_820, len(all_pow820))
            sel_pow820 = [all_pow820[i] for i in vidx820]

            if show_power_direction:
                cols820, syms820 = get_power_based_colors(
                    sel_pow820, all_pow820, use_820=True)
            else:
                cols820 = [COLOR_820 for _ in vidx820]
                syms820 = ['' for _ in vidx820]

            for idx, col, sym in zip(vidx820, cols820, syms820):
                pw      = all_pow820[idx]
                pl_data = data['pl_820'][idx] ** 0.5 if normalize_820 else data['pl_820'][idx]
                ax_pl2.plot(x820, pl_data,
                            color=col, linewidth=2.5, linestyle='--',
                            label=f'820 nm \u2013 {pw:.1f} \u00b5W{sym}',
                            alpha=0.85)
            plotted_820 = True

        # Labels & spines
        ax_pl1.set_xlabel(x_label)

        if plotted_532:
            if log_scale_532:
                ylabel_532 = r'532 nm PL (cts mW$^{-1}$ s$^{-1}$)'
            else:
                ylabel_532 = r'532 nm PL ($\times10^{5}$ cts mW$^{-1}$ s$^{-1}$)'
            ax_pl1.set_ylabel(ylabel_532, color=COLOR_532)
            ax_pl1.tick_params(axis='y', labelcolor=COLOR_532)
            ax_pl1.spines['left'].set_color(COLOR_532)
            ax_pl1.spines['left'].set_linewidth(2)
        else:
            ax_pl1.set_ylabel('No 532 nm data', color='gray')

        if plotted_820:
            yl820 = r'820 nm PL (cts mW$^{-1}$ s$^{-1}$)'
            ax_pl2.set_ylabel(yl820, color=COLOR_820,
                             rotation=270, labelpad=20)
            ax_pl2.tick_params(axis='y', labelcolor=COLOR_820)
            ax_pl2.spines['right'].set_color(COLOR_820)
            ax_pl2.spines['right'].set_linewidth(2)
        else:
            ax_pl2.set_ylabel('No 820 nm data', color='gray')

        ax_pl1.set_xlim(pl_xlim)
        ax_pl1.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=(x_unit == 'nm')))

        if log_scale_532:
            ax_pl1.set_yscale('log')
        else:
            ax_pl1.yaxis.set_major_locator(MaxNLocator(nbins=4))

        if log_scale_820:
            ax_pl2.set_yscale('log')
        else:
            ax_pl2.yaxis.set_major_locator(MaxNLocator(nbins=4))

        ax_pl1.tick_params(which='major', top=True)
        ax_pl2.tick_params(which='major')

        if plotted_532:
            l1, lb1 = ax_pl1.get_legend_handles_labels()
            ax_pl1.legend(l1, lb1, loc='upper left')
        if plotted_820:
            l2, lb2 = ax_pl2.get_legend_handles_labels()
            ax_pl2.legend(l2, lb2, loc='upper right')

        # ══════════════════════════════════════════════════════════════
        # BOTTOM: DF panel
        # ══════════════════════════════════════════════════════════════

        x_df = convert_x(data['df_wavelengths'])

        # Reference DF
        if ref_wl is not None and ref_spec is not None:
            ref_x = convert_x(ref_wl)
            ref_mask = (ref_wl >= df_xlim_nm[0]) & (ref_wl <= df_xlim_nm[1])
            ref_x_plot = ref_x[ref_mask]
            ref_spec_plot = ref_spec[ref_mask].copy()
            
            if ref_df_normalize and np.max(ref_spec_plot) > 0:
                ref_spec_plot = ref_spec_plot / np.max(ref_spec_plot)
                # Scale to match particle DF amplitude
                if plot_df_spectra in ('before', 'both'):
                    particle_max = np.max(data['df_before'])
                elif plot_df_spectra == 'after':
                    particle_max = np.max(data['df_after'])
                else:
                    particle_max = 1.0
                ref_spec_plot = ref_spec_plot * particle_max
            
            ax_df.plot(ref_x_plot, ref_spec_plot, color=ref_df_color,
                      linewidth=2, alpha=ref_df_alpha,
                      label=ref_df_label, zorder=1)

        # Particle DF
        if plot_df_spectra in ('before', 'both'):
            ax_df.plot(x_df, data['df_before'],
                       color='#1f77b4', linewidth=2.5,
                       label='QD-NPoM', alpha=0.9, zorder=2)

        if plot_df_spectra in ('after', 'both'):
            ax_df.plot(x_df, data['df_after'],
                       color='#d62728', linewidth=2.5,
                       label='After laser', alpha=0.9, zorder=2)

        # Peak markers
        if peak_results is not None and particle_name in peak_results:
            pr = peak_results[particle_name]
            for stype, spec_arr, mcol, yo_main, yo_shldr in [
                ('before', data['df_before'], '#003f7f', +18, +30),
                ('after',  data['df_after'],  '#7f0000', -25, -38),
            ]:
                if plot_df_spectra != 'both' and stype != plot_df_spectra:
                    continue
                pd_ = pr.get(stype, {})
                for wl in pd_.get('main_wavelengths', []):
                    i_wl = np.argmin(np.abs(data['df_wavelengths'] - wl))
                    x_peak = convert_x(np.array([wl]))[0]
                    ax_df.plot(x_peak, spec_arr[i_wl], '*',
                               color=mcol, markersize=13,
                               markeredgecolor='white', markeredgewidth=0.8,
                               zorder=5)
                    peak_label = f'{wl:.0f} nm' if x_unit == 'nm' else f'{nm_to_ev(wl):.2f} eV'
                    ax_df.annotate(peak_label,
                                   xy=(x_peak, spec_arr[i_wl]),
                                   xytext=(0, yo_main),
                                   textcoords='offset points',
                                   ha='center', fontsize=10, color=mcol,
                                   bbox=dict(boxstyle='round,pad=0.25',
                                             facecolor='white', alpha=0.75,
                                             edgecolor=mcol, linewidth=0.8))
                for wl in pd_.get('shoulder_wavelengths', []):
                    i_wl = np.argmin(np.abs(data['df_wavelengths'] - wl))
                    x_peak = convert_x(np.array([wl]))[0]
                    ax_df.plot(x_peak, spec_arr[i_wl], 'D',
                               color=mcol, markersize=8,
                               markeredgecolor='white', markeredgewidth=0.8,
                               zorder=5)
                    peak_label = f'{wl:.0f} nm (s)' if x_unit == 'nm' else f'{nm_to_ev(wl):.2f} eV (s)'
                    ax_df.annotate(peak_label,
                                   xy=(x_peak, spec_arr[i_wl]),
                                   xytext=(0, yo_shldr),
                                   textcoords='offset points',
                                   ha='center', fontsize=9, color=mcol,
                                   bbox=dict(boxstyle='round,pad=0.25',
                                             facecolor='white', alpha=0.75,
                                             edgecolor=mcol, linewidth=0.8))

        ax_df.set_xlabel(x_label)
        ax_df.set_ylabel('Scattering intensity (%)')
        ax_df.set_xlim(df_xlim)
        ax_df.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=(x_unit == 'nm')))
        ax_df.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_df.tick_params(which='major', top=False, right=False)
        ax_df.legend(frameon=False, fontsize=11, loc='upper right')

        # Save
        if save_path:
            fig.savefig(os.path.join(png_dir, f'{particle_name}_combined.png'),
                        dpi=dpi, bbox_inches='tight')
            fig.savefig(os.path.join(pdf_dir, f'{particle_name}_combined.pdf'),
                        bbox_inches='tight')
            print(f"  Saved \u2192 png/ and pdf/")

        plt.show()
        if p_idx < n_particles - 1:
            plt.pause(0.1)

    print(f"\nDone. {n_particles} figure(s) created.")
    return figures

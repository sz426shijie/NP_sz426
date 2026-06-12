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


def _paper_style(font_family='Arial', font_size=12):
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


def plot_df_peak_histogram(filtered_particles,
                            df_peak_type='before',
                            xlim=(550, 850),
                            bin_size=10,
                            figsize=(6, 4),
                            color='#2c3e50',
                            edgecolor='black',
                            alpha=0.7,
                            show_mean=True,
                            show_median=False,
                            font_family='Arial',
                            font_size=12,
                            save_fig=None):
    """
    Histogram of all DF peak positions
    
    Parameters:
    -----------
    filtered_particles : dict
    df_peak_type : str
        'before' or 'after'
    xlim : tuple
        Wavelength range for histogram
    bin_size : float
        Bin width (nm)
    show_mean : bool
        Show mean line
    show_median : bool
        Show median line
    """
    
    _paper_style(font_family, font_size)
    
    # Collect all DF peak positions
    all_peaks = []
    for pname, pdata in filtered_particles.items():
        if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
            continue
        peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
        all_peaks.extend(peaks)
    
    all_peaks = np.array(all_peaks)
    
    if len(all_peaks) == 0:
        print("  No DF peaks found.")
        return
    
    print(f"  DF peaks ({df_peak_type}): {len(all_peaks)} peaks from "
          f"{len(filtered_particles)} particles")
    print(f"  Range: {all_peaks.min():.1f} - {all_peaks.max():.1f} nm")
    print(f"  Mean: {np.mean(all_peaks):.1f} nm, Median: {np.median(all_peaks):.1f} nm")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bins = np.arange(xlim[0], xlim[1] + bin_size, bin_size)
    ax.hist(all_peaks, bins=bins, color=color, edgecolor=edgecolor,
           alpha=alpha, linewidth=1)
    
    if show_mean:
        ax.axvline(np.mean(all_peaks), color='#e74c3c', linestyle='--',
                  linewidth=2, label=f'Mean: {np.mean(all_peaks):.0f} nm')
    if show_median:
        ax.axvline(np.median(all_peaks), color='#f39c12', linestyle='--',
                  linewidth=2, label=f'Median: {np.median(all_peaks):.0f} nm')
    
    ax.set_xlabel('DF peak wavelength (nm)')
    ax.set_ylabel('Count')
    ax.set_xlim(xlim)
    if show_mean or show_median:
        ax.legend(frameon=False)
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    plt.show()
    
    return fig, ax


def plot_pl_peak_histogram(csv_folder,
                            xlim=(600, 700),
                            bin_size=5,
                            figsize=(6, 4),
                            color_820='#db732b',
                            color_532='#1fb45c',
                            peak_colors=None,
                            edgecolor='black',
                            alpha=0.6,
                            show_mean=True,
                            separate=False,
                            color_by='wavelength',
                            peak_labels=None,
                            font_family='Arial',
                            font_size=12,
                            save_fig=None):
    """
    Histogram of all PL peak positions (from hand-fit CSVs)
    
    Parameters:
    -----------
    csv_folder : str
        Folder with hand-fit CSVs
    xlim : tuple
        Wavelength range
    bin_size : float
        Bin width (nm)
    separate : bool
        True = 820 and 532 in separate subplots (only for color_by='wavelength')
        False = overlaid in one plot
    color_by : str
        'wavelength' = color by 820/532 (default)
        'peak' = color by peak label (P1, P2, P3...)
    peak_colors : list or None
        Colors for each peak label when color_by='peak'
        Default: ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    """
    
    _paper_style(font_family, font_size)
    
    if peak_colors is None:
        peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    # Read CSVs and extract peak centers
    pattern = os.path.join(csv_folder, 'Particle_*-*-P*.csv')
    files = glob.glob(pattern)
    
    if not files:
        print(f"  No CSV files found in {csv_folder}")
        return
    
    peaks_820 = []
    peaks_532 = []
    peaks_by_label = {}  # {'P1': [centers], 'P2': [centers], ...}
    
    for fpath in sorted(files):
        fname = os.path.basename(fpath)
        match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
        if not match:
            continue
        
        wavelength = match.group(2)
        
        try:
            df = pd.read_csv(fpath)
        except:
            continue
        
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols = [c for c in df.columns if c not in non_peak_cols]
        
        if 'wavelength' not in df.columns:
            continue
        
        mask = (df['wavelength'] >= xlim[0]) & (df['wavelength'] <= xlim[1])
        df_range = df[mask]
        
        if len(df_range) < 2:
            continue
        
        wl = df_range['wavelength'].values
        
        for col in peak_cols:
            vals = df_range[col].values
            idx_max = vals.argmax()
            center = wl[idx_max]
            
            if wavelength == '820':
                peaks_820.append(center)
            elif wavelength == '532':
                peaks_532.append(center)
            
            # Collect by peak label (all)
            if col not in peaks_by_label:
                peaks_by_label[col] = {'all': [], '820': [], '532': []}
            peaks_by_label[col]['all'].append(center)
            if wavelength in ('820', '532'):
                peaks_by_label[col][wavelength].append(center)
    
    peaks_820 = np.array(peaks_820)
    peaks_532 = np.array(peaks_532)
    
    print(f"  PL peaks from CSVs:")
    if len(peaks_820) > 0:
        print(f"    820nm: {len(peaks_820)} peaks, "
              f"range {peaks_820.min():.1f}-{peaks_820.max():.1f} nm, "
              f"mean {np.mean(peaks_820):.1f} nm")
    if len(peaks_532) > 0:
        print(f"    532nm: {len(peaks_532)} peaks, "
              f"range {peaks_532.min():.1f}-{peaks_532.max():.1f} nm, "
              f"mean {np.mean(peaks_532):.1f} nm")
    for lbl in sorted(peaks_by_label.keys()):
        vals = peaks_by_label[lbl]['all']
        print(f"    {lbl}: {len(vals)} peaks, mean {np.mean(vals):.1f} nm")
    
    bins = np.arange(xlim[0], xlim[1] + bin_size, bin_size)
    
    # ==================== color_by='peak' ====================
    if color_by == 'peak':
        all_labels = sorted(peaks_by_label.keys())
        sorted_labels = [l for l in all_labels if peak_labels is None or l in peak_labels]
        
        if separate:
            fig, axes = plt.subplots(1, 2, figsize=figsize)
            
            for ax_i, wl_key, title in [(axes[0], '532', '1PPL'), (axes[1], '820', '2PPL')]:
                for i, lbl in enumerate(sorted_labels):
                    vals = np.array(peaks_by_label[lbl][wl_key])
                    if len(vals) == 0:
                        continue
                    color = peak_colors[i % len(peak_colors)]
                    ax_i.hist(vals, bins=bins, color=color, edgecolor=edgecolor,
                             alpha=alpha, linewidth=1, label=lbl)
                    if show_mean:
                        ax_i.axvline(np.mean(vals), color=color, linestyle='--',
                                    linewidth=1.5, alpha=0.8)
                
                ax_i.set_xlabel('PL peak wavelength (nm)')
                ax_i.set_ylabel('Count')
                ax_i.set_xlim(xlim)
                ax_i.legend(frameon=False)
                ax_i.text(0.03, 0.93, title, transform=ax_i.transAxes,
                         fontsize=font_size + 2, fontweight='bold', va='top')
            
            plt.tight_layout()
        else:
            fig, ax = plt.subplots(figsize=figsize)
            axes = ax
            
            for i, lbl in enumerate(sorted_labels):
                vals = np.array(peaks_by_label[lbl]['all'])
                color = peak_colors[i % len(peak_colors)]
                ax.hist(vals, bins=bins, color=color, edgecolor=edgecolor,
                       alpha=alpha, linewidth=1, label=lbl)
                if show_mean:
                    ax.axvline(np.mean(vals), color=color, linestyle='--',
                              linewidth=1.5, alpha=0.8)
            
            ax.set_xlabel('PL peak wavelength (nm)')
            ax.set_ylabel('Count')
            ax.set_xlim(xlim)
            ax.legend(frameon=False)
            
            plt.tight_layout()
        
        if save_fig:
            _save_fig(save_fig)
        plt.show()
        return fig, axes
    
    # ==================== color_by='wavelength' ====================
    if separate:
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        if len(peaks_820) > 0:
            axes[0].hist(peaks_820, bins=bins, color=color_820, edgecolor=edgecolor,
                        alpha=alpha, linewidth=1)
            if show_mean:
                axes[0].axvline(np.mean(peaks_820), color=color_820, linestyle='--',
                              linewidth=2, label=f'Mean: {np.mean(peaks_820):.0f} nm')
                axes[0].legend(frameon=False)
            axes[0].set_xlabel('PL peak wavelength (nm)')
            axes[0].set_ylabel('Count')
            axes[0].set_xlim(xlim)
            axes[0].text(0.03, 0.93, '2PPL', transform=axes[0].transAxes,
                        fontsize=font_size + 2, fontweight='bold', va='top')
        
        if len(peaks_532) > 0:
            axes[1].hist(peaks_532, bins=bins, color=color_532, edgecolor=edgecolor,
                        alpha=alpha, linewidth=1)
            if show_mean:
                axes[1].axvline(np.mean(peaks_532), color=color_532, linestyle='--',
                              linewidth=2, label=f'Mean: {np.mean(peaks_532):.0f} nm')
                axes[1].legend(frameon=False)
            axes[1].set_xlabel('PL peak wavelength (nm)')
            axes[1].set_ylabel('Count')
            axes[1].set_xlim(xlim)
            axes[1].text(0.03, 0.93, '1PPL', transform=axes[1].transAxes,
                        fontsize=font_size + 2, fontweight='bold', va='top')
        
        plt.tight_layout()
    
    else:
        fig, ax = plt.subplots(figsize=figsize)
        
        if len(peaks_820) > 0:
            ax.hist(peaks_820, bins=bins, color=color_820, edgecolor=edgecolor,
                   alpha=alpha, linewidth=1, label='820 nm (2PPL)')
            if show_mean:
                ax.axvline(np.mean(peaks_820), color=color_820, linestyle='--',
                          linewidth=2)
        
        if len(peaks_532) > 0:
            ax.hist(peaks_532, bins=bins, color=color_532, edgecolor=edgecolor,
                   alpha=alpha, linewidth=1, label='532 nm (1PPL)')
            if show_mean:
                ax.axvline(np.mean(peaks_532), color=color_532, linestyle='--',
                          linewidth=2)
        
        ax.set_xlabel('PL peak wavelength (nm)')
        ax.set_ylabel('Count')
        ax.set_xlim(xlim)
        ax.legend(frameon=False)
        
        plt.tight_layout()
        axes = ax
    
    if save_fig:
        _save_fig(save_fig)
    plt.show()
    
    return fig, axes


def plot_df_pl_peak_histograms(filtered_particles,
                                csv_folder,
                                df_peak_type='before',
                                df_xlim=(550, 850),
                                pl_xlim=(600, 700),
                                df_bin_size=10,
                                pl_bin_size=5,
                                figsize=(12, 4),
                                color_df='#2c3e50',
                                color_820='#db732b',
                                color_532='#1fb45c',
                                peak_colors=None,
                                color_by='wavelength',
                                peak_labels=None,
                                show_mean=True,
                                font_family='Arial',
                                font_size=12,
                                save_fig=None):
    """
    Combined figure: DF peak histogram (left) + PL peak histogram (right)
    
    color_by : str
        'wavelength' = color by 820/532
        'peak' = color by P1/P2/P3
    """
    
    _paper_style(font_family, font_size)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # ==================== Left: DF peaks ====================
    ax = axes[0]
    all_df_peaks = []
    for pname, pdata in filtered_particles.items():
        if 'df_peaks' not in pdata or df_peak_type not in pdata['df_peaks']:
            continue
        peaks = pdata['df_peaks'][df_peak_type].get('all_wavelengths', [])
        all_df_peaks.extend(peaks)
    
    all_df_peaks = np.array(all_df_peaks)
    
    if len(all_df_peaks) > 0:
        bins_df = np.arange(df_xlim[0], df_xlim[1] + df_bin_size, df_bin_size)
        ax.hist(all_df_peaks, bins=bins_df, color=color_df, edgecolor='black',
               alpha=0.7, linewidth=1)
        if show_mean:
            ax.axvline(np.mean(all_df_peaks), color='#e74c3c', linestyle='--',
                      linewidth=2, label=f'Mean: {np.mean(all_df_peaks):.0f} nm')
            ax.legend(frameon=False)
        print(f"  DF: {len(all_df_peaks)} peaks, mean={np.mean(all_df_peaks):.1f} nm")
    
    ax.set_xlabel('DF peak wavelength (nm)')
    ax.set_ylabel('Count')
    ax.set_xlim(df_xlim)
    ax.text(0.03, 0.93, 'DF', transform=ax.transAxes,
           fontsize=font_size + 4, fontweight='bold', va='top')
    
    # ==================== Right: PL peaks ====================
    ax = axes[1]
    
    pattern = os.path.join(csv_folder, 'Particle_*-*-P*.csv')
    files = glob.glob(pattern)
    
    peaks_820 = []
    peaks_532 = []
    peaks_by_label = {}
    
    for fpath in sorted(files):
        fname = os.path.basename(fpath)
        match = re.match(r'Particle_(\d+)-(\d+)-P(\d+)\.csv', fname)
        if not match:
            continue
        
        wavelength = match.group(2)
        
        try:
            df = pd.read_csv(fpath)
        except:
            continue
        
        non_peak_cols = ['wavelength', 'spectrum', 'total_fit', 'residual']
        peak_cols = [c for c in df.columns if c not in non_peak_cols]
        
        if 'wavelength' not in df.columns:
            continue
        
        mask = (df['wavelength'] >= pl_xlim[0]) & (df['wavelength'] <= pl_xlim[1])
        df_range = df[mask]
        if len(df_range) < 2:
            continue
        
        wl = df_range['wavelength'].values
        for col in peak_cols:
            idx_max = df_range[col].values.argmax()
            center = wl[idx_max]
            if wavelength == '820':
                peaks_820.append(center)
            elif wavelength == '532':
                peaks_532.append(center)
            if col not in peaks_by_label:
                peaks_by_label[col] = {'all': [], '820': [], '532': []}
            peaks_by_label[col]['all'].append(center)
            if wavelength in ('820', '532'):
                peaks_by_label[col][wavelength].append(center)
    
    bins_pl = np.arange(pl_xlim[0], pl_xlim[1] + pl_bin_size, pl_bin_size)
    
    if peak_colors is None:
        peak_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    
    if color_by == 'peak':
        all_labels = sorted(peaks_by_label.keys())
        sorted_labels = [l for l in all_labels if peak_labels is None or l in peak_labels]
        for i, lbl in enumerate(sorted_labels):
            vals = np.array(peaks_by_label[lbl]['all'])
            color = peak_colors[i % len(peak_colors)]
            ax.hist(vals, bins=bins_pl, color=color, edgecolor='black',
                   alpha=0.6, linewidth=1, label=lbl)
            if show_mean and len(vals) > 0:
                ax.axvline(np.mean(vals), color=color, linestyle='--',
                          linewidth=1.5, alpha=0.8)
            print(f"  PL {lbl}: {len(vals)} peaks, mean={np.mean(vals):.1f} nm")
    else:
        if peaks_820:
            ax.hist(peaks_820, bins=bins_pl, color=color_820, edgecolor='black',
                   alpha=0.6, linewidth=1, label='2PPL')
            if show_mean:
                ax.axvline(np.mean(peaks_820), color=color_820, linestyle='--', linewidth=2)
            print(f"  PL 820nm: {len(peaks_820)} peaks, mean={np.mean(peaks_820):.1f} nm")
        
        if peaks_532:
            ax.hist(peaks_532, bins=bins_pl, color=color_532, edgecolor='black',
                   alpha=0.6, linewidth=1, label='1PPL')
            if show_mean:
                ax.axvline(np.mean(peaks_532), color=color_532, linestyle='--', linewidth=2)
            print(f"  PL 532nm: {len(peaks_532)} peaks, mean={np.mean(peaks_532):.1f} nm")
    
    ax.set_xlabel('PL peak wavelength (nm)')
    ax.set_ylabel('Count')
    ax.set_xlim(pl_xlim)
    ax.legend(frameon=False)
    ax.text(0.03, 0.93, 'PL', transform=ax.transAxes,
           fontsize=font_size + 4, fontweight='bold', va='top')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    plt.show()
    
    return fig, axes

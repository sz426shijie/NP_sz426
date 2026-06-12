import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os


def _save_fig(save_path, dpi=300):
    if save_path is None:
        return
    base, _ = os.path.splitext(save_path)
    plt.savefig(base + '.pdf', bbox_inches='tight')
    plt.savefig(base + '.png', dpi=dpi, bbox_inches='tight')
    print(f"  Saved: {base}.pdf and {base}.png")


def plot_tpa_schematic(figsize=(6, 5),
                       font_family='Arial',
                       font_size=11,
                       show_purcell=False,
                       show_npom=False,
                       save_fig=None):
    """
    Paper-quality schematic of 1-photon vs 2-photon absorption in QDs
    
    Parameters:
    -----------
    show_purcell : bool
        Show Purcell enhancement annotation
    show_npom : bool
        Show NPoM cavity cartoon at the bottom
    """
    
    plt.rcParams.update({
        'font.family': font_family,
        'font.size': font_size,
    })
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.5, 6.5)
    ax.set_ylim(-0.5, 5.5)
    ax.axis('off')
    
    # ==================== Energy levels ====================
    level_width = 1.8
    lw_level = 2.5
    
    # Positions
    x_1ppl = 1.5   # center of 1PPL column
    x_2ppl = 5.0   # center of 2PPL column
    
    y_ground = 0.5
    y_virtual = 2.5
    y_excited = 4.0
    y_emission = 1.5  # where PL emission ends (relaxed excited state or lower)
    
    # Ground state - solid line
    for x_center in [x_1ppl, x_2ppl]:
        ax.plot([x_center - level_width/2, x_center + level_width/2],
               [y_ground, y_ground], 'k-', linewidth=lw_level)
    
    # Excited state - solid line
    for x_center in [x_1ppl, x_2ppl]:
        ax.plot([x_center - level_width/2, x_center + level_width/2],
               [y_excited, y_excited], 'k-', linewidth=lw_level)
    
    # Virtual state (2PPL only) - dashed line
    ax.plot([x_2ppl - level_width/2, x_2ppl + level_width/2],
           [y_virtual, y_virtual], 'k--', linewidth=1.5, alpha=0.6)
    
    # ==================== Labels for energy levels ====================
    # Ground state
    ax.text(x_1ppl, y_ground - 0.25, '|g⟩', ha='center', va='top',
           fontsize=font_size + 1, fontstyle='italic')
    ax.text(x_2ppl, y_ground - 0.25, '|g⟩', ha='center', va='top',
           fontsize=font_size + 1, fontstyle='italic')
    
    # Excited state
    ax.text(x_1ppl, y_excited + 0.15, '|e⟩', ha='center', va='bottom',
           fontsize=font_size + 1, fontstyle='italic')
    ax.text(x_2ppl, y_excited + 0.15, '|e⟩', ha='center', va='bottom',
           fontsize=font_size + 1, fontstyle='italic')
    
    # Virtual state
    ax.text(x_2ppl + level_width/2 + 0.1, y_virtual, 'virtual\nstate',
           ha='left', va='center', fontsize=font_size - 1,
           fontstyle='italic', color='gray')
    
    # ==================== Arrows ====================
    arrow_props_abs = dict(
        arrowstyle='->', linewidth=2.5, mutation_scale=20
    )
    arrow_props_em = dict(
        arrowstyle='->', linewidth=2.5, mutation_scale=20,
        linestyle=(0, (3, 2))  # dashed emission
    )
    
    # --- 1PPL: single green arrow up ---
    x_abs_1 = x_1ppl - 0.15
    ax.annotate('', xy=(x_abs_1, y_excited - 0.1), xytext=(x_abs_1, y_ground + 0.1),
               arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=2.8, 
                              mutation_scale=22))
    ax.text(x_abs_1 - 0.3, (y_ground + y_excited) / 2, '532 nm',
           ha='right', va='center', fontsize=font_size, color='#2ca02c',
           fontweight='bold', rotation=90)
    
    # --- 1PPL: emission arrow down (wavy-style, use dashed) ---
    x_em_1 = x_1ppl + 0.25
    ax.annotate('', xy=(x_em_1, y_emission), xytext=(x_em_1, y_excited - 0.1),
               arrowprops=dict(arrowstyle='->', color='#d62728', lw=2.5,
                              mutation_scale=20, linestyle='dashed'))
    ax.text(x_em_1 + 0.3, (y_emission + y_excited) / 2, 'PL\n~633 nm',
           ha='left', va='center', fontsize=font_size, color='#d62728',
           fontweight='bold')
    
    # --- 2PPL: two red arrows up ---
    x_abs_2a = x_2ppl - 0.25
    x_abs_2b = x_2ppl - 0.05
    
    # First photon: ground → virtual
    ax.annotate('', xy=(x_abs_2a, y_virtual - 0.1), xytext=(x_abs_2a, y_ground + 0.1),
               arrowprops=dict(arrowstyle='->', color='#8c1a1a', lw=2.8,
                              mutation_scale=22))
    
    # Second photon: virtual → excited
    ax.annotate('', xy=(x_abs_2b, y_excited - 0.1), xytext=(x_abs_2b, y_virtual + 0.1),
               arrowprops=dict(arrowstyle='->', color='#8c1a1a', lw=2.8,
                              mutation_scale=22))
    
    # Labels for 820nm photons
    ax.text(x_abs_2a - 0.3, (y_ground + y_virtual) / 2, '820 nm',
           ha='right', va='center', fontsize=font_size, color='#8c1a1a',
           fontweight='bold', rotation=90)
    ax.text(x_abs_2b - 0.3, (y_virtual + y_excited) / 2, '820 nm',
           ha='right', va='center', fontsize=font_size, color='#8c1a1a',
           fontweight='bold', rotation=90)
    
    # --- 2PPL: emission arrow down ---
    x_em_2 = x_2ppl + 0.35
    ax.annotate('', xy=(x_em_2, y_emission), xytext=(x_em_2, y_excited - 0.1),
               arrowprops=dict(arrowstyle='->', color='#d62728', lw=2.5,
                              mutation_scale=20, linestyle='dashed'))
    ax.text(x_em_2 + 0.3, (y_emission + y_excited) / 2, 'PL\n~633 nm',
           ha='left', va='center', fontsize=font_size, color='#d62728',
           fontweight='bold')
    
    # ==================== Column titles ====================
    ax.text(x_1ppl, 5.2, '1-Photon PL', ha='center', va='bottom',
           fontsize=font_size + 3, fontweight='bold')
    ax.text(x_2ppl, 5.2, '2-Photon PL', ha='center', va='bottom',
           fontsize=font_size + 3, fontweight='bold')
    
    # ==================== Energy annotation ====================
    # Bandgap bracket on the side
    bracket_x = -0.1
    ax.annotate('', xy=(bracket_x, y_excited), xytext=(bracket_x, y_ground),
               arrowprops=dict(arrowstyle='<->', color='gray', lw=1.5))
    ax.text(bracket_x - 0.2, (y_ground + y_excited) / 2, 
           '$E_g$\n(CdSe)', ha='right', va='center',
           fontsize=font_size - 1, color='gray', fontstyle='italic')
    
    # ==================== Photon energy note ====================
    ax.text(3.25, -0.3, 
           r'$E_{532} = h\nu_{532} > E_g$          $2 \times E_{820} = 2h\nu_{820} > E_g$',
           ha='center', va='top', fontsize=font_size - 1, color='gray')
    
    # ==================== Optional: Purcell annotation ====================
    if show_purcell:
        ax.text(3.25, y_emission - 0.5, 
               r'Emission enhanced by Purcell effect ($F_P$) in NPoM cavity',
               ha='center', va='top', fontsize=font_size - 2,
               color='#666', fontstyle='italic',
               bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                        edgecolor='#ccc', alpha=0.9))
    
    # ==================== Optional: NPoM cartoon ====================
    if show_npom:
        # Simple NPoM: gold nanoparticle on mirror with QD in gap
        npom_y = -0.3
        npom_x = 3.25
        
        # Mirror (rectangle)
        mirror = mpatches.FancyBboxPatch((npom_x - 1.2, npom_y - 0.3), 2.4, 0.15,
                                         boxstyle="round,pad=0.02",
                                         facecolor='#FFD700', edgecolor='#B8860B',
                                         linewidth=1.5)
        ax.add_patch(mirror)
        
        # Nanoparticle (circle)
        np_circle = plt.Circle((npom_x, npom_y + 0.35), 0.3,
                               facecolor='#FFD700', edgecolor='#B8860B',
                               linewidth=1.5, zorder=10)
        ax.add_patch(np_circle)
        
        # QD (small circle in gap)
        qd = plt.Circle((npom_x, npom_y + 0.0), 0.06,
                        facecolor='red', edgecolor='darkred',
                        linewidth=1, zorder=11)
        ax.add_patch(qd)
        
        ax.text(npom_x + 1.4, npom_y + 0.1, 'NPoM\ncavity',
               ha='left', va='center', fontsize=font_size - 2,
               fontstyle='italic', color='gray')
    
    plt.tight_layout()
    
    if save_fig:
        _save_fig(save_fig)
    
    plt.show()
    
    return fig, ax


# Run
if __name__ == '__main__':
    plot_tpa_schematic(save_fig='tpa_schematic')
    plot_tpa_schematic(show_purcell=True, show_npom=True, save_fig='tpa_schematic_full')


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import json
from datetime import datetime


class DFPeakPicker:
    """
    交互式DF peak手动标注工具
    
    操作方式:
    - 左键点击: 添加一个peak
    - 右键点击: 删除最近的peak
    - 按 'b' 键: 切换到 before laser 谱
    - 按 'a' 键: 切换到 after laser 谱
    - 按 'n' 键: 下一个particle
    - 按 'p' 键: 上一个particle
    - 按 's' 键: 保存当前进度到文件
    - 按 'd' 键: 删除当前spectrum的所有peaks
    - 按 'q' 键: 退出
    """
    
    def __init__(self, particles_data, save_path='df_peaks_handfit.json',
                 wavelength_range=(550, 850),
                 particle_selection=None):
        """
        Parameters:
        -----------
        particles_data : dict
            原始的particles字典 (含 df_wavelengths, df_before, df_after)
        save_path : str
            保存路径，可以是 .json 或 .csv
        wavelength_range : tuple
            显示范围 (min_wl, max_wl)
        particle_selection : list, tuple, str, or None
            None = 所有particles
            tuple (start, end) = 切片
            list of names = 指定particle名字
        """
        self.particles_data = particles_data
        self.save_path = save_path
        self.wavelength_range = wavelength_range
        
        # 选择particles
        if particle_selection is None:
            self.particle_names = list(particles_data.keys())
        elif isinstance(particle_selection, tuple):
            start, end = particle_selection
            self.particle_names = list(particles_data.keys())[start:end]
        elif isinstance(particle_selection, list):
            self.particle_names = [n for n in particle_selection if n in particles_data]
        else:
            self.particle_names = [particle_selection] if particle_selection in particles_data else []
        
        if not self.particle_names:
            raise ValueError("No particles selected!")
        
        # 加载已有的picks
        self.picks = self._load_existing()
        
        # 当前状态
        self.current_idx = 0
        self.current_spectrum_type = 'before'  # 'before' or 'after'
        
        # 跳过已经标注完的particles (可选: 从第一个未完成的开始)
        self._jump_to_next_unfinished()
        
        # 设置figure
        self.fig, self.ax = plt.subplots(figsize=(12, 7))
        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        
        self._draw()
        
        print("\n" + "="*70)
        print("  DF Peak Hand-Picker")
        print("="*70)
        print("  左键 = 添加peak")
        print("  右键 = 删除最近的peak")
        print("  'b' = 切换 before  |  'a' = 切换 after")
        print("  'n' = 下一个      |  'p' = 上一个")
        print("  'd' = 清除当前spectrum的peaks")
        print("  's' = 保存进度")
        print("  'q' = 退出 (会自动保存)")
        print("="*70)
        print(f"  保存路径: {os.path.abspath(save_path)}")
        print(f"  Particles: {len(self.particle_names)}")
        print("="*70 + "\n")
        
        plt.show()
    
    def _load_existing(self):
        """从已有文件加载"""
        if os.path.exists(self.save_path):
            try:
                if self.save_path.endswith('.json'):
                    with open(self.save_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    print(f"  Loaded existing picks from {self.save_path}")
                    return data
                elif self.save_path.endswith('.csv'):
                    df = pd.read_csv(self.save_path)
                    data = {}
                    for _, row in df.iterrows():
                        pname = row['particle']
                        stype = row['spectrum_type']
                        if pname not in data:
                            data[pname] = {}
                        if stype not in data[pname]:
                            data[pname][stype] = []
                        data[pname][stype].append(float(row['wavelength']))
                    print(f"  Loaded existing picks from {self.save_path}")
                    return data
            except Exception as e:
                print(f"  Could not load existing file: {e}")
        return {}
    
    def _jump_to_next_unfinished(self):
        """跳到第一个还没有任何picks的particle"""
        for i, pname in enumerate(self.particle_names):
            if pname not in self.picks or (
                'before' not in self.picks[pname] and 'after' not in self.picks[pname]
            ):
                self.current_idx = i
                return
    
    def _get_current(self):
        pname = self.particle_names[self.current_idx]
        pdata = self.particles_data[pname]
        wl = pdata['df_wavelengths']
        
        if self.current_spectrum_type == 'before':
            spec = pdata['df_before']
        else:
            spec = pdata['df_after']
        
        return pname, wl, spec
    
    def _get_picks(self, pname=None, stype=None):
        if pname is None:
            pname = self.particle_names[self.current_idx]
        if stype is None:
            stype = self.current_spectrum_type
        
        if pname not in self.picks:
            self.picks[pname] = {}
        if stype not in self.picks[pname]:
            self.picks[pname][stype] = []
        
        return self.picks[pname][stype]
    
    def _draw(self):
        self.ax.clear()
        
        pname, wl, spec = self._get_current()
        
        # 限制波长范围
        mask = (wl >= self.wavelength_range[0]) & (wl <= self.wavelength_range[1])
        wl_plot = wl[mask]
        spec_plot = spec[mask]
        
        color = '#3498db' if self.current_spectrum_type == 'before' else '#e74c3c'
        self.ax.plot(wl_plot, spec_plot, color=color, linewidth=2,
                    label=f'{self.current_spectrum_type.upper()} laser')
        
        # 也叠加另一个spectrum (淡色)
        other_type = 'after' if self.current_spectrum_type == 'before' else 'before'
        other_spec = self.particles_data[pname][f'df_{other_type}']
        other_color = '#e74c3c' if other_type == 'after' else '#3498db'
        self.ax.plot(wl_plot, other_spec[mask], color=other_color,
                    linewidth=1, alpha=0.3, linestyle='--',
                    label=f'{other_type.upper()} (faded)')
        
        # 画当前的picks
        picks = self._get_picks()
        for peak_wl in picks:
            # 找到对应的intensity
            idx = np.argmin(np.abs(wl - peak_wl))
            self.ax.axvline(peak_wl, color='green', linestyle='--', alpha=0.6, linewidth=1.5)
            self.ax.plot(peak_wl, spec[idx], 'g*', markersize=20,
                        markeredgecolor='black', markeredgewidth=1, zorder=10)
            self.ax.annotate(f'{peak_wl:.0f}nm',
                           xy=(peak_wl, spec[idx]),
                           xytext=(0, 15), textcoords='offset points',
                           ha='center', fontsize=10, color='darkgreen',
                           fontweight='bold',
                           bbox=dict(boxstyle='round,pad=0.3',
                                   facecolor='white', alpha=0.8,
                                   edgecolor='green'))
        
        # 也画另一个spectrum的picks (淡色)
        other_picks = self._get_picks(stype=other_type)
        for peak_wl in other_picks:
            self.ax.axvline(peak_wl, color='gray', linestyle=':', alpha=0.3, linewidth=1)
        
        # Title
        n_picks = len(picks)
        progress = f'[{self.current_idx + 1}/{len(self.particle_names)}]'
        self.ax.set_title(
            f'{progress} {pname} - {self.current_spectrum_type.upper()} '
            f'({n_picks} peaks picked)',
            fontsize=14
        )
        
        self.ax.set_xlabel('Wavelength (nm)', fontsize=12)
        self.ax.set_ylabel('DF Scattering', fontsize=12)
        self.ax.set_xlim(self.wavelength_range)
        self.ax.legend(loc='upper right', fontsize=10)
        self.ax.grid(True, alpha=0.3)
        
        self.fig.canvas.draw_idle()
    
    def _on_click(self, event):
        if event.inaxes != self.ax:
            return
        
        x = event.xdata
        if x is None:
            return
        
        picks = self._get_picks()
        
        if event.button == 1:  # Left click - add
            # 自动snap到最近的local maximum (在±5nm内)
            pname, wl, spec = self._get_current()
            mask = (wl >= x - 5) & (wl <= x + 5)
            if np.any(mask):
                local_idx = np.argmax(spec[mask])
                snapped_wl = wl[mask][local_idx]
            else:
                snapped_wl = x
            
            picks.append(float(snapped_wl))
            picks.sort()
            print(f"  + Added peak at {snapped_wl:.1f}nm  (total: {len(picks)})")
            self._draw()
        
        elif event.button == 3:  # Right click - delete nearest
            if picks:
                distances = [abs(p - x) for p in picks]
                nearest_idx = np.argmin(distances)
                removed = picks.pop(nearest_idx)
                print(f"  - Removed peak at {removed:.1f}nm  (total: {len(picks)})")
                self._draw()
    
    def _on_key(self, event):
        if event.key == 'b':
            self.current_spectrum_type = 'before'
            self._draw()
        elif event.key == 'a':
            self.current_spectrum_type = 'after'
            self._draw()
        elif event.key == 'n':
            if self.current_idx < len(self.particle_names) - 1:
                self.current_idx += 1
                self._draw()
                self._save()  # 自动保存
        elif event.key == 'p':
            if self.current_idx > 0:
                self.current_idx -= 1
                self._draw()
        elif event.key == 'd':
            picks = self._get_picks()
            n = len(picks)
            picks.clear()
            print(f"  Cleared {n} peaks from {self.current_spectrum_type}")
            self._draw()
        elif event.key == 's':
            self._save()
        elif event.key == 'q':
            self._save()
            plt.close(self.fig)
    
    def _save(self):
        """保存到文件"""
        # 清理空的entries
        clean = {}
        for pname, types in self.picks.items():
            cleaned_types = {k: v for k, v in types.items() if v}
            if cleaned_types:
                clean[pname] = cleaned_types
        
        try:
            if self.save_path.endswith('.json'):
                with open(self.save_path, 'w', encoding='utf-8') as f:
                    json.dump(clean, f, indent=2, ensure_ascii=False)
            elif self.save_path.endswith('.csv'):
                rows = []
                for pname, types in clean.items():
                    for stype, wls in types.items():
                        for wl in wls:
                            rows.append({
                                'particle': pname,
                                'spectrum_type': stype,
                                'wavelength': wl
                            })
                df = pd.DataFrame(rows)
                df.to_csv(self.save_path, index=False)
            
            n_total = sum(len(wls) for types in clean.values() for wls in types.values())
            print(f"  ✓ Saved {len(clean)} particles, {n_total} peaks to {self.save_path}")
        except Exception as e:
            print(f"  Save failed: {e}")


def load_handfit_peaks(filepath):
    """
    从手动fit的文件加载，返回跟原 peak_results 一样的格式
    
    Parameters:
    -----------
    filepath : str
        '.json' or '.csv'
    
    Returns:
    --------
    dict: { particle_name: { 'before': {...}, 'after': {...} }, ... }
        格式跟原来 plot_data_improved_peaks 返回的一样
    """
    if filepath.endswith('.json'):
        with open(filepath, 'r', encoding='utf-8') as f:
            raw = json.load(f)
    elif filepath.endswith('.csv'):
        df = pd.read_csv(filepath)
        raw = {}
        for _, row in df.iterrows():
            pname = row['particle']
            stype = row['spectrum_type']
            if pname not in raw:
                raw[pname] = {}
            if stype not in raw[pname]:
                raw[pname][stype] = []
            raw[pname][stype].append(float(row['wavelength']))
    else:
        raise ValueError("Filepath must end in .json or .csv")
    
    # 转换成 peak_results 的格式
    peak_results = {}
    for pname, types in raw.items():
        peak_results[pname] = {}
        for stype in ['before', 'after']:
            wls = sorted(types.get(stype, []))
            peak_results[pname][stype] = {
                'all_wavelengths': wls,
                'main_wavelengths': wls,      # 手动fit不区分main/shoulder
                'shoulder_wavelengths': [],
                'n_peaks': len(wls),
                'n_main': len(wls),
                'n_shoulders': 0
            }
    
    print(f"  Loaded hand-fit peaks for {len(peak_results)} particles from {filepath}")
    return peak_results


def inject_handfit_into_filtered_particles(filtered_particles, handfit_path):
    """
    把手动fit的DF peaks注入到 filtered_particles['df_peaks']
    这样后续的 dominance_analysis 等function可以直接用
    
    Parameters:
    -----------
    filtered_particles : dict
        原始数据
    handfit_path : str
        手动fit的JSON/CSV文件
    
    Returns:
    --------
    filtered_particles : dict (修改过的)
    """
    peak_results = load_handfit_peaks(handfit_path)
    
    n_updated = 0
    for pname, peaks in peak_results.items():
        if pname in filtered_particles:
            filtered_particles[pname]['df_peaks'] = peaks
            n_updated += 1
    
    print(f"  Injected DF peaks into {n_updated} particles in filtered_particles")
    return filtered_particles

# -*- coding: utf-8 -*-
"""
Created on Wed May  6 09:49:24 2026

@author: cj
"""
exec(open(r'C:\np_python\lab1\plot_qd_abs_pl.py', encoding='utf-8').read())

# 自定义
fig, ax1, ax2 = plot_qd_abs_pl(
    pl_smooth=10,     
    abs_xlim=(550, 700),
    pl_xlim=(550, 700),
    glass_color='#ef767a',        # ← 自定义颜色
    gold_color='#456990',
    solution_color='#48C0AA',
    abs_normalize=True,
    pl_normalize=True,
    figsize=(8, 3),
    font_size=16,
    save_fig='abs_pl_paper'
)

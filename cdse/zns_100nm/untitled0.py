# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 12:57:02 2024

@author: cj
"""

import h5py

def copy_groups(source_file, target_file, start_idx=0, end_idx=500, extra_groups=None):
    """
    从源HDF5文件复制指定范围的NPoM组到目标文件
    
    Parameters:
    source_file (str): 源文件路径
    target_file (str): 目标文件路径
    start_idx (int): 起始索引（包含）
    end_idx (int): 结束索引（包含）
    extra_groups (list): 额外需要复制的组名列表
    """
    with h5py.File(source_file, 'r') as source, h5py.File(target_file, 'w') as target:
        # 复制指定范围的NPoM组
        for i in range(start_idx, end_idx + 1):
            group_name = f'NPoM_{i}'
            if group_name in source:
                print(f'正在复制 {group_name}...')
                source.copy(source[group_name], target, name=group_name)
            else:
                print(f'警告: {group_name} 在源文件中不存在')
        
        # 复制额外的组
        if extra_groups:
            for group_name in extra_groups:
                if group_name in source:
                    print(f'正在复制额外组 {group_name}...')
                    source.copy(source[group_name], target, name=group_name)
                else:
                    print(f'警告: {group_name} 在源文件中不存在')


source_path = r'X:\Data\sz426\raw_data\lab1\cdseQD-100NPoM_kinetic\2024-12-13-CdSe_NPoM_100nm.h5'  # 替换为你的源文件路径
target_path = r'X:\Data\sz426\raw_data\lab1\cdseQD-100NPoM_kinetic\new.h5'  # 替换为你想要创建的新文件路径

# 复制NPoM_0到NPoM_500以及多个额外组
extra_groups_to_copy = ['NPoM_999', 'NPoM_1000']  # 可以添加任意多个组名
copy_groups(
    source_file=source_path,
    target_file=target_path,
    start_idx=0,
    end_idx=500,
    extra_groups=extra_groups_to_copy
)
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  2 20:31:19 2024

@author: cj
"""
import h5py

def reorganize_h5_data(input_file, output_file):
    """
    重组H5文件数据，将特定数据集移动到新的组。
    
    Args:
        input_file (str): 输入H5文件路径
        output_file (str): 输出H5文件路径
    """
    with h5py.File(input_file, 'r') as source, h5py.File(output_file, 'w') as target:
        # 创建新的AndorData组
        andor_group = target.create_group('AndorData')
        
        # 要移动到AndorData的数据集
        datasets_to_move = [
            'bg_laser_off_5s',
            'bg_laser_off_10',
            'bg_laser_off_15s'
        ]
        
        # 复制指定数据集到AndorData组
        source_path = 'scan_1/Particle_0/Power_Series820'
        for dataset_name in datasets_to_move:
            full_path = f'{source_path}/{dataset_name}'
            if full_path in source:
                source.copy(full_path, andor_group, name=dataset_name)
        
        # 创建新的scan_1组
        new_scan_group = target.create_group('scan_1')
        
        # 递归复制函数
        def copy_group_except(source_group, target_group, exclude_path):
            for name, item in source_group.items():
                if isinstance(item, h5py.Group):
                    # 如果是组，递归复制
                    new_group = target_group.create_group(name)
                    copy_group_except(item, new_group, exclude_path)
                elif isinstance(item, h5py.Dataset):
                    # 如果是数据集，检查是否需要排除
                    item_path = f'{source_group.name}/{name}'
                    if not any(excluded in item_path for excluded in datasets_to_move):
                        source.copy(item_path, target_group, name=name)
        
        # 复制scan_1组的其余数据（排除指定的数据集）
        copy_group_except(source['scan_1'], new_scan_group, datasets_to_move)

if __name__ == '__main__':
    # 使用示例
    input_file = '2024-11-08.h5'
    output_file = 'new.h5'
    reorganize_h5_data(input_file, output_file)

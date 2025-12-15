import os
import shutil
import numpy as np
from pathlib import Path

def convert_phase2_data():
    """
    将phase2_gdata.npz文件转换为TGN模型需要的格式
    """
    # 源文件路径
    source_path = Path("/home/lzc/code/GTN/graph-master/data/phase2_gdata.npz")
    
    # 目标目录
    target_dir = Path("/home/lzc/code/GTN/graph-master/data/")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # 目标文件路径
    target_path = target_dir / "phase2.npz"
    
    # 检查源文件是否存在
    if not source_path.exists():
        print(f"错误: 源文件 {source_path} 不存在")
        return False
    
    # 复制文件
    try:
        shutil.copy(source_path, target_path)
        print(f"成功将 {source_path} 复制到 {target_path}")
        
        # 验证文件内容
        data = np.load(target_path)
        print("文件包含以下键:")
        for key in data.files:
            print(f"  - {key}: {data[key].shape}")
        
        return True
    except Exception as e:
        print(f"复制文件时出错: {e}")
        return False

if __name__ == "__main__":
    success = convert_phase2_data()
    if success:
        print("数据转换成功完成!")
    else:
        print("数据转换失败!")
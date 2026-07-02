#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
F盘PyTorch环境配置脚本
用于配置安装在F盘x64目录下的PyTorch环境
"""

import sys
import os
import site

def setup_f_drive_environment():
    """设置F盘环境"""
    print("设置F盘PyTorch环境...")
    
    # F盘PyTorch安装路径
    f_drive_path = r"F:\x64\python_packages"
    
    # 检查路径是否存在
    if not os.path.exists(f_drive_path):
        print(f"错误: 路径 {f_drive_path} 不存在")
        return False
    
    # 将F盘路径添加到Python路径
    if f_drive_path not in sys.path:
        sys.path.insert(0, f_drive_path)
        print(f"✓ 已添加路径到Python搜索路径: {f_drive_path}")
    
    # 添加到site-packages
    site.addsitedir(f_drive_path)
    print("✓ 已添加到site-packages目录")
    
    return True

def verify_pytorch_installation():
    """验证PyTorch安装"""
    print("\n验证PyTorch安装...")
    
    try:
        import torch
        print(f"✓ PyTorch版本: {torch.__version__}")
        print(f"✓ CUDA可用: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA设备数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  设备 {i}: {torch.cuda.get_device_name(i)}")
            print(f"✓ CUDA版本: {torch.version.cuda}")
        
        return True
    except ImportError as e:
        print(f"✗ PyTorch导入失败: {e}")
        return False
    except Exception as e:
        print(f"✗ PyTorch验证出错: {e}")
        return False

def create_startup_script():
    """创建启动脚本"""
    script_content = '''@echo off
REM F盘PyTorch环境启动脚本

REM 设置Python路径
set PYTHONPATH=F:\\x64\\python_packages;%PYTHONPATH%

REM 激活虚拟环境（如果需要）
call F:\\AI\\yolov8-traffic-detection-main\\.venv\\Scripts\\activate.bat

REM 启动应用程序
python F:\\AI\\yolov8-traffic-detection-main\\main.py

pause
'''
    
    script_path = r"F:\x64\start_traffic_detection.bat"
    try:
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        print(f"✓ 已创建启动脚本: {script_path}")
        return True
    except Exception as e:
        print(f"✗ 创建启动脚本失败: {e}")
        return False

def update_python_path_permanently():
    """永久更新Python路径（Windows）"""
    import winreg
    
    try:
        # 打开环境变量注册表项
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, 
                           r"Environment", 
                           0, 
                           winreg.KEY_ALL_ACCESS)
        
        # 获取当前PYTHONPATH
        try:
            current_path, _ = winreg.QueryValueEx(key, "PYTHONPATH")
        except FileNotFoundError:
            current_path = ""
        
        # 添加F盘路径
        f_path = r"F:\x64\python_packages"
        if f_path not in current_path:
            if current_path:
                new_path = f"{current_path};{f_path}"
            else:
                new_path = f_path
            
            # 设置新的PYTHONPATH
            winreg.SetValueEx(key, "PYTHONPATH", 0, winreg.REG_SZ, new_path)
            print("✓ 已永久设置PYTHONPATH环境变量")
            print("  注意: 需要重启命令提示符才能生效")
        
        winreg.CloseKey(key)
        return True
        
    except Exception as e:
        print(f"✗ 更新环境变量失败: {e}")
        print("  建议手动设置环境变量:")
        print(f"  PYTHONPATH = F:\\x64\\python_packages")
        return False

def main():
    """主函数"""
    print("F盘PyTorch环境配置工具")
    print("=" * 40)
    
    # 设置环境
    if setup_f_drive_environment():
        print("✓ 环境设置完成")
    else:
        print("✗ 环境设置失败")
        return
    
    # 验证安装
    if verify_pytorch_installation():
        print("✓ PyTorch验证通过")
    else:
        print("✗ PyTorch验证失败")
        print("请确保PyTorch已正确安装到F盘")
        return
    
    # 创建启动脚本
    create_startup_script()
    
    # 更新环境变量
    update_python_path_permanently()
    
    print("\n" + "=" * 40)
    print("配置完成!")
    print("\n使用方法:")
    print("1. 直接运行: F:\\x64\\start_traffic_detection.bat")
    print("2. 或在命令行中:")
    print("   set PYTHONPATH=F:\\x64\\python_packages")
    print("   python main.py")

if __name__ == "__main__":
    main()
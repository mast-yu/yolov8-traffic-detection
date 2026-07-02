#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量级热力图生成器 - 避免复杂绘图导致的闪退问题
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from datetime import datetime

class LightweightHeatmapGenerator:
    """轻量级热力图生成器"""
    
    def __init__(self, data_dir: str = "saved_data"):
        self.data_dir = Path(data_dir)
        # 设置中文字体支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def generate_lightweight_trajectory_map(self, csv_file: str, output_path: str = None) -> str:
        """
        生成轻量级轨迹热力图（简化版本，避免闪退）
        """
        try:
            # 读取数据
            file_path = self.data_dir / csv_file
            if not file_path.exists():
                print(f"文件不存在: {file_path}")
                return ""
            
            df = pd.read_csv(file_path, encoding='utf-8')
            print(f"加载数据: {len(df)} 条记录")
            
            # 简化处理 - 只生成2个核心子图
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle('车辆轨迹分析报告', fontsize=16, fontweight='bold')
            
            # 子图1: 轨迹分布散点图
            if '中心X' in df.columns and '中心Y' in df.columns:
                # 采样避免数据过多
                sample_size = min(500, len(df))
                sample_df = df.sample(n=sample_size)
                
                axes[0].scatter(sample_df['中心X'], sample_df['中心Y'], 
                               alpha=0.6, s=1, c='blue')
                axes[0].set_xlabel('X坐标')
                axes[0].set_ylabel('Y坐标')
                axes[0].set_title('车辆轨迹分布图')
                axes[0].grid(True, alpha=0.3)
            else:
                axes[0].text(0.5, 0.5, '缺少坐标数据', ha='center', va='center')
                axes[0].set_title('轨迹分布')
            
            # 子图2: 速度统计直方图
            if '速度X' in df.columns and '速度Y' in df.columns:
                # 计算速度大小
                speed = np.sqrt(df['速度X']**2 + df['速度Y']**2)
                speed = speed.dropna()
                
                if len(speed) > 10:
                    axes[1].hist(speed, bins=30, alpha=0.7, color='green', edgecolor='black')
                    axes[1].set_xlabel('速度 (像素/帧)')
                    axes[1].set_ylabel('频次')
                    axes[1].set_title(f'速度分布图\n平均速度: {speed.mean():.2f}')
                    axes[1].grid(True, alpha=0.3)
                else:
                    axes[1].text(0.5, 0.5, '速度数据不足', ha='center', va='center')
                    axes[1].set_title('速度分析')
            else:
                axes[1].text(0.5, 0.5, '缺少速度数据', ha='center', va='center')
                axes[1].set_title('速度分析')
            
            plt.tight_layout()
            
            # 保存图片
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"light_trajectory_{timestamp}.png"
            
            plt.savefig(output_path, dpi=200, bbox_inches='tight')
            plt.close()
            
            if Path(output_path).exists():
                size_kb = Path(output_path).stat().st_size / 1024
                print(f"✅ 轻量级轨迹热力图生成成功: {output_path} ({size_kb:.1f} KB)")
                return output_path
            else:
                print("❌ 图片文件未生成")
                return ""
                
        except Exception as e:
            print(f"❌ 生成轻量级轨迹热力图时出错: {e}")
            return ""
    
    def generate_lightweight_flow_map(self, csv_file: str, output_path: str = None) -> str:
        """
        生成轻量级流量热力图
        """
        try:
            # 读取数据
            file_path = self.data_dir / csv_file
            if not file_path.exists():
                print(f"文件不存在: {file_path}")
                return ""
            
            df = pd.read_csv(file_path, encoding='utf-8')
            print(f"加载流量数据: {len(df)} 条记录")
            
            # 简化处理 - 只生成2个核心子图
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            fig.suptitle('区域车流量分析报告', fontsize=16, fontweight='bold')
            
            # 子图1: 进出流量对比
            if '进入数量' in df.columns and '离开数量' in df.columns:
                enter_total = df['进入数量'].sum()
                exit_total = df['离开数量'].sum()
                
                axes[0].bar(['进入', '离开'], [enter_total, exit_total], 
                           color=['green', 'red'], alpha=0.7)
                axes[0].set_ylabel('车辆数')
                axes[0].set_title(f'总流量统计\n进入:{enter_total} 离开:{exit_total}')
                axes[0].grid(True, alpha=0.3)
            else:
                axes[0].text(0.5, 0.5, '缺少流量数据', ha='center', va='center')
                axes[0].set_title('流量统计')
            
            # 子图2: 密度分析
            if '密度指数' in df.columns:
                density_data = df['密度指数'].dropna()
                if len(density_data) > 5:
                    axes[1].hist(density_data, bins=20, alpha=0.7, color='orange', edgecolor='black')
                    axes[1].set_xlabel('密度指数')
                    axes[1].set_ylabel('频次')
                    axes[1].set_title(f'密度分布\n平均密度: {density_data.mean():.3f}')
                    axes[1].grid(True, alpha=0.3)
                else:
                    axes[1].text(0.5, 0.5, '密度数据不足', ha='center', va='center')
                    axes[1].set_title('密度分析')
            else:
                axes[1].text(0.5, 0.5, '缺少密度数据', ha='center', va='center')
                axes[1].set_title('密度分析')
            
            plt.tight_layout()
            
            # 保存图片
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"light_flow_{timestamp}.png"
            
            plt.savefig(output_path, dpi=200, bbox_inches='tight')
            plt.close()
            
            if Path(output_path).exists():
                size_kb = Path(output_path).stat().st_size / 1024
                print(f"✅ 轻量级流量热力图生成成功: {output_path} ({size_kb:.1f} KB)")
                return output_path
            else:
                print("❌ 流量图片文件未生成")
                return ""
                
        except Exception as e:
            print(f"❌ 生成轻量级流量热力图时出错: {e}")
            return ""

def main():
    """测试轻量级热力图生成"""
    print("开始测试轻量级热力图生成...")
    
    generator = LightweightHeatmapGenerator()
    
    # 测试轨迹热力图
    trajectory_file = "轨迹数据_20260228_171238.csv"
    trajectory_result = generator.generate_lightweight_trajectory_map(trajectory_file)
    
    # 测试流量热力图
    flow_file = "流量分析_20260228_171238.csv"
    flow_result = generator.generate_lightweight_flow_map(flow_file)
    
    print("\n测试结果:")
    print(f"轨迹热力图: {'✅ 成功' if trajectory_result else '❌ 失败'}")
    print(f"流量热力图: {'✅ 成功' if flow_result else '❌ 失败'}")

if __name__ == "__main__":
    main()
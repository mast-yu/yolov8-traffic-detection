"""
高级热力图可视化器
提供车辆轨迹分析、区域车流量热力图、交通流模式分析等功能
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端避免GUI阻塞
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import cv2
from collections import defaultdict

class AdvancedHeatmapVisualizer:
    """高级交通热力图可视化器"""
    
    def __init__(self, data_dir: str = "saved_data"):
        """
        初始化高级热力图可视化器
        
        Args:
            data_dir: 数据文件目录
        """
        self.data_dir = Path(data_dir)
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def load_trajectory_data(self, csv_file: str) -> pd.DataFrame:
        """
        加载轨迹数据
        
        Args:
            csv_file: 轨迹数据CSV文件
            
        Returns:
            DataFrame: 轨迹数据
        """
        try:
            file_path = self.data_dir / csv_file
            if not file_path.exists():
                print(f"轨迹文件不存在: {file_path}")
                return pd.DataFrame()
            
            # 尝试不同编码
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                print(f"无法读取轨迹文件: {file_path}")
                return pd.DataFrame()
            
            # 处理列名映射
            column_mapping = {
                '时间戳': 'timestamp',
                '帧数': 'frame_id',
                '追踪ID': 'track_id',
                '类别': 'class_name',
                '中心X': 'center_x',
                '中心Y': 'center_y',
                '速度X': 'velocity_x',
                '速度Y': 'velocity_y',
                '方向': 'direction',
                '累计距离': 'distance_traveled'
            }
            
            df = df.rename(columns=column_mapping)
            
            # 处理数值列
            numeric_columns = ['center_x', 'center_y', 'velocity_x', 'velocity_y', 'direction', 'distance_traveled']
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 处理时间列
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            
            print(f"成功加载轨迹数据: {len(df)} 条记录")
            return df
            
        except Exception as e:
            print(f"加载轨迹数据出错: {e}")
            return pd.DataFrame()
    
    def create_trajectory_heatmap(self, csv_file: str, output_path: str = None) -> str:
        """
        创建车辆轨迹热力图
        
        Args:
            csv_file: 轨迹数据CSV文件
            output_path: 输出图片路径
            
        Returns:
            str: 生成的图片路径
        """
        df = self.load_trajectory_data(csv_file)
        if df.empty:
            print("警告: 轨迹数据为空")
            return ""
        
        print(f"开始生成轨迹热力图，数据量: {len(df)} 条记录")
        
        plt.figure(figsize=(16, 12))
        
        # 子图1: 轨迹密度热力图
        plt.subplot(2, 3, 1)
        if 'center_x' in df.columns and 'center_y' in df.columns and len(df) > 10:
            try:
                # 创建2D直方图显示轨迹密度
                plt.hist2d(df['center_x'], df['center_y'], bins=30, cmap='hot', alpha=0.8)
                plt.colorbar(label='轨迹点密度')
                plt.xlabel('X坐标')
                plt.ylabel('Y坐标')
                plt.title('车辆轨迹密度热力图')
            except Exception as e:
                print(f"绘制轨迹密度图时出错: {e}")
                plt.text(0.5, 0.5, '数据不足\n无法生成密度图', ha='center', va='center')
                plt.title('轨迹密度图')
        else:
            plt.text(0.5, 0.5, '数据不足或缺少坐标\n至少需要10条有效记录', ha='center', va='center')
            plt.title('轨迹密度图')
        
        # 子图2: 速度分布热力图
        plt.subplot(2, 3, 2)
        if 'velocity_x' in df.columns and 'velocity_y' in df.columns:
            try:
                # 计算速度大小
                speed = np.sqrt(df['velocity_x']**2 + df['velocity_y']**2)
                speed = speed.dropna()
                
                if len(speed) > 5:
                    # 创建速度分布直方图
                    plt.hist(speed, bins=max(10, len(speed)//5), alpha=0.7, edgecolor='black')
                    plt.xlabel('速度 (像素/帧)')
                    plt.ylabel('频次')
                    plt.title(f'车辆速度分布\n(平均: {speed.mean():.2f})')
                else:
                    plt.text(0.5, 0.5, '速度数据不足', ha='center', va='center')
                    plt.title('速度分布')
            except Exception as e:
                print(f"绘制速度分布图时出错: {e}")
                plt.text(0.5, 0.5, '速度数据处理错误', ha='center', va='center')
                plt.title('速度分布')
        else:
            plt.text(0.5, 0.5, '缺少速度数据', ha='center', va='center')
            plt.title('速度分布')
        
        # 子图3: 方向分布玫瑰图
        plt.subplot(2, 3, 3, projection='polar')
        if 'direction' in df.columns:
            try:
                directions = df['direction'].dropna()
                if len(directions) > 5:
                    # 转换为弧度
                    angles = np.radians(directions)
                    # 创建方向分布直方图
                    bins = np.linspace(0, 2*np.pi, 25)  # 24个方向bins
                    counts, bin_edges = np.histogram(angles, bins=bins)
                    
                    # 绘制玫瑰图
                    widths = np.diff(bin_edges)
                    bars = plt.bar(bin_edges[:-1], counts, width=widths, alpha=0.7, color='blue')
                    plt.title('车辆行驶方向分布', pad=20)
                else:
                    plt.text(0, 0, '方向数据不足', transform=plt.gca().transAxes, 
                            ha='center', va='center')
                    plt.title('方向分布')
            except Exception as e:
                print(f"绘制方向分布图时出错: {e}")
                plt.text(0, 0, '方向数据错误', transform=plt.gca().transAxes, 
                        ha='center', va='center')
                plt.title('方向分布')
        else:
            plt.text(0, 0, '缺少方向数据', transform=plt.gca().transAxes, 
                    ha='center', va='center')
            plt.title('方向分布')
        
        # 子图4: 轨迹长度分析
        plt.subplot(2, 3, 4)
        if 'track_id' in df.columns and 'distance_traveled' in df.columns:
            try:
                # 按追踪ID分组计算轨迹长度
                track_distances = df.groupby('track_id')['distance_traveled'].max()
                if len(track_distances) > 2:
                    plt.hist(track_distances, bins=max(8, len(track_distances)//2), alpha=0.7, edgecolor='black')
                    plt.xlabel('轨迹长度 (像素)')
                    plt.ylabel('车辆数')
                    plt.title(f'车辆轨迹长度分布\n(总计: {len(track_distances)} 辆车)')
                else:
                    plt.text(0.5, 0.5, '追踪车辆太少', ha='center', va='center')
                    plt.title('轨迹长度分析')
            except Exception as e:
                print(f"绘制轨迹长度图时出错: {e}")
                plt.text(0.5, 0.5, '轨迹数据错误', ha='center', va='center')
                plt.title('轨迹长度分析')
        else:
            plt.text(0.5, 0.5, '缺少轨迹长度数据', ha='center', va='center')
            plt.title('轨迹长度分析')
        
        # 子图5: 时间-空间轨迹图
        plt.subplot(2, 3, 5)
        if 'timestamp' in df.columns and 'center_x' in df.columns and 'center_y' in df.columns and len(df) > 20:
            try:
                # 采样数据以避免过于密集
                sample_size = min(500, len(df))
                sample_df = df.sample(n=sample_size)
                scatter = plt.scatter(sample_df['center_x'], sample_df['center_y'], 
                                    c=sample_df['timestamp'].astype('int64')//10**9, 
                                    cmap='viridis', alpha=0.6, s=2)
                plt.colorbar(scatter, label='时间 (秒)')
                plt.xlabel('X坐标')
                plt.ylabel('Y坐标')
                plt.title('时空轨迹分布')
            except Exception as e:
                print(f"绘制时空轨迹图时出错: {e}")
                plt.text(0.5, 0.5, '时空数据错误', ha='center', va='center')
                plt.title('时空轨迹图')
        else:
            plt.text(0.5, 0.5, '数据不足或缺少时空信息\n至少需要20条有效记录', ha='center', va='center')
            plt.title('时空轨迹图')
        
        # 子图6: 综合统计面板
        plt.subplot(2, 3, 6)
        self._draw_trajectory_dashboard(df)
        
        plt.tight_layout()
        
        # 保存图片
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"trajectory_analysis_{timestamp}.png"
        
        print(f"准备保存图片到: {output_path}")
        try:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"图片保存成功: {output_path}")
        except Exception as e:
            print(f"保存图片时出错: {e}")
            # 尝试不同的保存方式
            try:
                plt.savefig(output_path, dpi=150, bbox_inches='tight', format='png')
                print(f"使用备用方式保存成功: {output_path}")
            except Exception as e2:
                print(f"备用保存方式也失败: {e2}")
                output_path = ""
        finally:
            plt.close()
        
        if output_path and os.path.exists(output_path):
            print(f"轨迹热力图已保存: {output_path}")
        else:
            print("图片文件未生成")
        return output_path
    
    def create_flow_heatmap(self, csv_file: str, output_path: str = None) -> str:
        """
        创建区域车流量热力图
        
        Args:
            csv_file: 流量分析CSV文件
            output_path: 输出图片路径
            
        Returns:
            str: 生成的图片路径
        """
        try:
            file_path = self.data_dir / csv_file
            if not file_path.exists():
                print(f"流量分析文件不存在: {file_path}")
                return ""
            
            # 加载数据
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                print(f"无法读取流量分析文件: {file_path}")
                return ""
            
            print(f"成功加载流量数据: {len(df)} 条记录")
            
            # 列名映射
            column_mapping = {
                '时间戳': 'timestamp',
                '帧数': 'frame_id',
                '区域ID': 'area_id',
                '进入数量': 'enter_count',
                '离开数量': 'exit_count',
                '净流量': 'net_flow',
                '平均速度': 'avg_speed',
                '密度指数': 'density'
            }
            
            df = df.rename(columns=column_mapping)
            
            # 处理数值列
            numeric_columns = ['enter_count', 'exit_count', 'net_flow', 'avg_speed', 'density']
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            if df.empty:
                print("警告: 流量数据为空")
                return ""
            
            plt.figure(figsize=(16, 12))
            
            # 子图1: 各区域流量对比
            plt.subplot(2, 3, 1)
            if 'area_id' in df.columns and 'enter_count' in df.columns and 'exit_count' in df.columns:
                try:
                    area_stats = df.groupby('area_id')[['enter_count', 'exit_count']].sum()
                    if not area_stats.empty and len(area_stats) > 0:
                        area_stats.plot(kind='bar', ax=plt.gca())
                        plt.xlabel('区域ID')
                        plt.ylabel('车辆数')
                        plt.title(f'各区域进出流量对比\n(总计: {area_stats.sum().sum()} 辆车)')
                        plt.legend(['进入', '离开'])
                        plt.xticks(rotation=45)
                    else:
                        plt.text(0.5, 0.5, '无有效区域数据', ha='center', va='center')
                        plt.title('区域流量对比')
                except Exception as e:
                    print(f"绘制区域流量对比图时出错: {e}")
                    plt.text(0.5, 0.5, '数据处理错误', ha='center', va='center')
                    plt.title('区域流量对比')
            else:
                plt.text(0.5, 0.5, '缺少必要的流量数据', ha='center', va='center')
                plt.title('区域流量对比')
            
            # 子图2: 流量时间序列
            plt.subplot(2, 3, 2)
            if 'timestamp' in df.columns and 'enter_count' in df.columns and 'exit_count' in df.columns:
                try:
                    df_sorted = df.sort_values('timestamp')
                    if len(df_sorted) > 2:
                        plt.plot(df_sorted['timestamp'], df_sorted['enter_count'], 
                                label='进入', alpha=0.7, linewidth=2)
                        plt.plot(df_sorted['timestamp'], df_sorted['exit_count'], 
                                label='离开', alpha=0.7, linewidth=2)
                        plt.xlabel('时间')
                        plt.ylabel('流量')
                        plt.title('流量时间变化趋势')
                        plt.legend()
                        plt.xticks(rotation=45)
                    else:
                        plt.text(0.5, 0.5, '时间数据不足', ha='center', va='center')
                        plt.title('流量趋势')
                except Exception as e:
                    print(f"绘制流量时间序列图时出错: {e}")
                    plt.text(0.5, 0.5, '时间序列数据错误', ha='center', va='center')
                    plt.title('流量趋势')
            else:
                plt.text(0.5, 0.5, '缺少时间或流量数据', ha='center', va='center')
                plt.title('流量趋势')
            
            # 子图3: 速度-密度关系散点图
            plt.subplot(2, 3, 3)
            if 'avg_speed' in df.columns and 'density' in df.columns:
                try:
                    speed_data = df['avg_speed'].dropna()
                    density_data = df['density'].dropna()
                    if len(speed_data) > 5 and len(density_data) > 5:
                        plt.scatter(density_data, speed_data, alpha=0.6, s=30)
                        plt.xlabel('密度指数')
                        plt.ylabel('平均速度')
                        plt.title(f'速度-密度关系\n(相关系数: {np.corrcoef(density_data, speed_data)[0,1]:.3f})')
                        
                        # 添加趋势线
                        if len(df) > 2:
                            z = np.polyfit(density_data, speed_data, 1)
                            p = np.poly1d(z)
                            x_range = np.linspace(density_data.min(), density_data.max(), 100)
                            plt.plot(x_range, p(x_range), "r--", alpha=0.8, linewidth=2)
                    else:
                        plt.text(0.5, 0.5, '数据不足无法分析', ha='center', va='center')
                        plt.title('速度-密度关系')
                except Exception as e:
                    print(f"绘制速度-密度关系图时出错: {e}")
                    plt.text(0.5, 0.5, '数据分析错误', ha='center', va='center')
                    plt.title('速度-密度关系')
            else:
                plt.text(0.5, 0.5, '缺少速度或密度数据', ha='center', va='center')
                plt.title('速度-密度关系')
            
            # 子图4: 流量密度热力图
            plt.subplot(2, 3, 4)
            if 'area_id' in df.columns and 'density' in df.columns:
                try:
                    pivot_data = df.pivot_table(values='density', index='area_id', aggfunc='mean')
                    if not pivot_data.empty and len(pivot_data) > 1:
                        sns.heatmap(pivot_data, annot=True, cmap='YlOrRd', fmt='.3f', cbar_kws={'label': '密度指数'})
                        plt.title('区域密度热力图')
                        plt.xlabel('密度指数')
                        plt.ylabel('区域ID')
                    else:
                        plt.text(0.5, 0.5, '区域密度过少', ha='center', va='center')
                        plt.title('密度热力图')
                except Exception as e:
                    print(f"绘制密度热力图时出错: {e}")
                    plt.text(0.5, 0.5, '密度数据错误', ha='center', va='center')
                    plt.title('密度热力图')
            else:
                plt.text(0.5, 0.5, '缺少密度或区域数据', ha='center', va='center')
                plt.title('密度热力图')
            
            # 子图5: 净流量分析
            plt.subplot(2, 3, 5)
            if 'net_flow' in df.columns:
                try:
                    net_flow_data = df['net_flow'].dropna()
                    if len(net_flow_data) > 5:
                        plt.hist(net_flow_data, bins=max(10, len(net_flow_data)//3), alpha=0.7, edgecolor='black')
                        plt.xlabel('净流量')
                        plt.ylabel('频次')
                        plt.title(f'净流量分布\n(平均: {net_flow_data.mean():.2f})')
                        plt.axvline(x=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
                    else:
                        plt.text(0.5, 0.5, '净流量数据不足', ha='center', va='center')
                        plt.title('净流量分析')
                except Exception as e:
                    print(f"绘制净流量分析图时出错: {e}")
                    plt.text(0.5, 0.5, '净流量数据错误', ha='center', va='center')
                    plt.title('净流量分析')
            else:
                plt.text(0.5, 0.5, '缺少净流量数据', ha='center', va='center')
                plt.title('净流量分析')
            
            # 子图6: 综合流量仪表板
            plt.subplot(2, 3, 6)
            self._draw_flow_dashboard(df)
            
            plt.tight_layout()
            
            # 保存图片
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"flow_analysis_{timestamp}.png"
            
            print(f"准备保存流量热力图到: {output_path}")
            try:
                plt.savefig(output_path, dpi=300, bbox_inches='tight')
                print(f"流量热力图保存成功: {output_path}")
            except Exception as e:
                print(f"保存流量热力图时出错: {e}")
                # 尝试不同的保存方式
                try:
                    plt.savefig(output_path, dpi=150, bbox_inches='tight', format='png')
                    print(f"使用备用方式保存流量热力图成功: {output_path}")
                except Exception as e2:
                    print(f"备用保存方式也失败: {e2}")
                    output_path = ""
            finally:
                plt.close()
            
            if output_path and os.path.exists(output_path):
                print(f"流量热力图已保存: {output_path}")
            else:
                print("流量热力图文件未生成")
            return output_path
            
        except Exception as e:
            print(f"创建流量热力图时出错: {e}")
            return ""
    
    def create_comprehensive_analysis(self, trajectory_file: str, flow_file: str, 
                                    output_dir: str = None) -> List[str]:
        """
        创建综合交通分析报告
        
        Args:
            trajectory_file: 轨迹数据文件
            flow_file: 流量分析文件
            output_dir: 输出目录
            
        Returns:
            List[str]: 生成的图片文件路径列表
        """
        if output_dir is None:
            output_dir = "traffic_analysis_reports"
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        generated_files = []
        
        # 生成轨迹分析图
        if trajectory_file:
            traj_heatmap = self.create_trajectory_heatmap(
                trajectory_file,
                output_path / f"comprehensive_trajectory_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            if traj_heatmap:
                generated_files.append(traj_heatmap)
        
        # 生成流量分析图
        if flow_file:
            flow_heatmap = self.create_flow_heatmap(
                flow_file,
                output_path / f"comprehensive_flow_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            if flow_heatmap:
                generated_files.append(flow_heatmap)
        
        print(f"综合分析报告生成完成，共生成 {len(generated_files)} 个文件")
        return generated_files
    
    def _draw_trajectory_dashboard(self, df: pd.DataFrame):
        """绘制轨迹综合统计面板"""
        dashboard_text = "轨迹统计摘要:\n\n"
        
        if 'track_id' in df.columns:
            unique_tracks = df['track_id'].nunique()
            dashboard_text += f"追踪车辆数: {unique_tracks}\n"
        
        if 'distance_traveled' in df.columns:
            avg_distance = df['distance_traveled'].mean()
            max_distance = df['distance_traveled'].max()
            dashboard_text += f"平均轨迹长度: {avg_distance:.1f}\n"
            dashboard_text += f"最长轨迹: {max_distance:.1f}\n"
        
        if 'velocity_x' in df.columns and 'velocity_y' in df.columns:
            speed = np.sqrt(df['velocity_x']**2 + df['velocity_y']**2)
            avg_speed = speed.mean()
            max_speed = speed.max()
            dashboard_text += f"平均速度: {avg_speed:.2f}\n"
            dashboard_text += f"最高速度: {max_speed:.2f}\n"
        
        plt.text(0.1, 0.9, dashboard_text, transform=plt.gca().transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        plt.axis('off')
        plt.title('轨迹综合统计')
    
    def _draw_flow_dashboard(self, df: pd.DataFrame):
        """绘制流量综合统计面板"""
        dashboard_text = "流量统计摘要:\n\n"
        
        if 'enter_count' in df.columns:
            total_enter = df['enter_count'].sum()
            dashboard_text += f"总进入车辆: {total_enter}\n"
        
        if 'exit_count' in df.columns:
            total_exit = df['exit_count'].sum()
            dashboard_text += f"总离开车辆: {total_exit}\n"
        
        if 'net_flow' in df.columns:
            total_net = df['net_flow'].sum()
            dashboard_text += f"净流量: {total_net}\n"
        
        if 'avg_speed' in df.columns:
            overall_avg_speed = df['avg_speed'].mean()
            dashboard_text += f"整体平均速度: {overall_avg_speed:.2f}\n"
        
        if 'density' in df.columns:
            avg_density = df['density'].mean()
            dashboard_text += f"平均密度指数: {avg_density:.3f}\n"
        
        plt.text(0.1, 0.9, dashboard_text, transform=plt.gca().transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        plt.axis('off')
        plt.title('流量综合统计')

# 使用示例
if __name__ == "__main__":
    # 创建可视化器实例
    visualizer = AdvancedHeatmapVisualizer()
    
    # 查找最新的数据文件
    data_dir = Path("saved_data")
    if data_dir.exists():
        # 查找轨迹文件
        trajectory_files = list(data_dir.glob("轨迹数据_*.csv"))
        flow_files = list(data_dir.glob("流量分析_*.csv"))
        
        if trajectory_files:
            latest_traj = sorted(trajectory_files)[-1]
            print(f"使用轨迹文件: {latest_traj.name}")
            visualizer.create_trajectory_heatmap(latest_traj.name)
        
        if flow_files:
            latest_flow = sorted(flow_files)[-1]
            print(f"使用流量文件: {latest_flow.name}")
            visualizer.create_flow_heatmap(latest_flow.name)
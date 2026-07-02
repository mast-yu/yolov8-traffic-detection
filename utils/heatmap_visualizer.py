import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import os
from typing import Dict, List, Tuple, Optional
import cv2
from pathlib import Path

class HeatmapVisualizer:
    """交通热力图可视化器"""
    
    def __init__(self, data_dir: str = "saved_data"):
        """
        初始化热力图可视化器
        
        Args:
            data_dir: 数据文件目录
        """
        self.data_dir = Path(data_dir)
        self.heatmap_data = {}
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    
    def load_csv_data(self, csv_file: str) -> pd.DataFrame:
        """
        加载CSV数据文件
        
        Args:
            csv_file: CSV文件路径
            
        Returns:
            DataFrame: 加载的数据
        """
        try:
            file_path = self.data_dir / csv_file
            if not file_path.exists():
                print(f"文件不存在: {file_path}")
                return pd.DataFrame()
            
            # 尝试不同的编码格式
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                print(f"无法读取文件: {file_path}")
                return pd.DataFrame()
            
            # 处理列名映射（中英文兼容）
            column_mapping = {
                '时间戳': 'timestamp',
                '帧数': 'frame_id',
                '追踪ID': 'track_id',
                '类别': 'class_name',
                '置信度': 'confidence',
                'X坐标': 'x',
                'Y坐标': 'y',
                '宽度': 'width',
                '高度': 'height',
                '中心X': 'center_x',
                '中心Y': 'center_y',
                '线条ID': 'line_id',
                '方向': 'direction',
                '区域ID': 'area_id',
                '活跃对象数': 'active_objects',
                '总追踪对象': 'total_tracked',
                '进入计数': 'enter_count',
                '离开计数': 'exit_count',
                '当前对象': 'current_objects'
            }
            
            # 应用列名映射
            df = df.rename(columns=column_mapping)
            
            # 处理时间列
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            
            print(f"成功加载数据: {len(df)} 条记录")
            print(f"列名: {list(df.columns)}")
            return df
            
        except Exception as e:
            print(f"加载CSV文件出错: {e}")
            return pd.DataFrame()
    
    def create_detection_heatmap(self, csv_file: str, output_path: str = None) -> str:
        """
        创建检测数据热力图
        
        Args:
            csv_file: 检测数据CSV文件
            output_path: 输出图片路径
            
        Returns:
            str: 生成的图片路径
        """
        df = self.load_csv_data(csv_file)
        if df.empty:
            return ""
        
        # 筛选有效的检测数据
        valid_df = df.dropna(subset=['class_name'])
        
        # 如果没有类别数据，尝试使用数值类别
        if valid_df.empty and 'class_name' in df.columns:
            # 尝试将类别列转换为字符串
            df['class_name'] = df['class_name'].astype(str)
            valid_df = df[df['class_name'] != 'nan']
        
        # 如果仍然没有有效数据，使用所有数据
        if valid_df.empty:
            valid_df = df.copy()
            print("警告: 未找到有效的类别数据，使用全部数据进行分析")
        
        # 统计各类别检测频率
        if 'class_name' in valid_df.columns:
            # 处理NaN值和空值
            class_data = valid_df['class_name'].dropna()
            if len(class_data) > 0:
                class_counts = class_data.value_counts()
            else:
                class_counts = pd.Series([len(valid_df)], index=['未知类别'])
        else:
            class_counts = pd.Series([len(valid_df)], index=['总检测数'])
        
        print(f"类别统计: {class_counts.to_dict()}")
        
        # 创建图表
        plt.figure(figsize=(12, 8))
        
        # 子图1: 置信度分布（总是有数据的）
        plt.subplot(2, 2, 1)
        if 'confidence' in valid_df.columns and not valid_df['confidence'].isna().all():
            plt.hist(valid_df['confidence'].dropna(), bins=20, alpha=0.7, edgecolor='black')
            plt.xlabel('置信度')
            plt.ylabel('频次')
            plt.title('检测置信度分布')
        else:
            plt.text(0.5, 0.5, '无置信度数据', ha='center', va='center')
            plt.title('置信度分布')
        
        # 子图2: 时间分布热力图
        plt.subplot(2, 2, 2)
        if 'timestamp' in valid_df.columns and not valid_df['timestamp'].isna().all():
            # 按小时统计
            valid_df['hour'] = valid_df['timestamp'].dt.hour
            hourly_counts = valid_df['hour'].value_counts().sort_index()
            
            # 创建24小时的完整序列
            all_hours = pd.Series(range(24), name='hour')
            hourly_data = all_hours.to_frame().merge(
                hourly_counts.to_frame('count'), 
                left_on='hour', 
                right_index=True, 
                how='left'
            ).fillna(0)
            
            plt.bar(hourly_data['hour'], hourly_data['count'])
            plt.xlabel('小时')
            plt.ylabel('检测数量')
            plt.title('24小时检测分布')
            plt.xticks(range(0, 24, 2))
        else:
            plt.text(0.5, 0.5, '无时间数据', ha='center', va='center')
            plt.title('时间分布')
        
        # 子图3: 帧数分布
        plt.subplot(2, 2, 3)
        if 'frame_id' in valid_df.columns and not valid_df['frame_id'].isna().all():
            plt.hist(valid_df['frame_id'].dropna(), bins=50, alpha=0.7, edgecolor='black')
            plt.xlabel('帧ID')
            plt.ylabel('检测数量')
            plt.title('帧分布直方图')
        else:
            plt.text(0.5, 0.5, '无帧数数据', ha='center', va='center')
            plt.title('帧分布')
        
        # 子图4: 数据概览
        plt.subplot(2, 2, 4)
        stats_text = f"数据统计概览:\n\n总检测数: {len(valid_df):,}\n"
        if 'confidence' in valid_df.columns:
            conf_data = valid_df['confidence'].dropna()
            if len(conf_data) > 0:
                stats_text += f"平均置信度: {conf_data.mean():.3f}\n"
                stats_text += f"置信度范围: {conf_data.min():.3f} - {conf_data.max():.3f}\n"
        
        if 'timestamp' in valid_df.columns and not valid_df['timestamp'].isna().all():
            time_span = valid_df['timestamp'].max() - valid_df['timestamp'].min()
            stats_text += f"时间跨度: {time_span}\n"
        
        plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        plt.axis('off')
        plt.title('数据概览')
        
        plt.tight_layout()
        
        # 保存图片
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"traffic_detection_heatmap_{timestamp}.png"
        
        print(f"准备保存图片到: {output_path}")
        try:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"图片保存成功: {output_path}")
        except Exception as e:
            print(f"保存图片时出错: {e}")
            # 尝试不同的保存方式
            try:
                plt.savefig(output_path, dpi=100, bbox_inches='tight', format='png')
                print(f"使用备用方式保存成功: {output_path}")
            except Exception as e2:
                print(f"备用保存方式也失败: {e2}")
                output_path = ""
        finally:
            plt.close()
        
        if output_path and os.path.exists(output_path):
            print(f"检测热力图已保存: {output_path}")
        else:
            print("图片文件未生成")
        return output_path
    
    def create_tracking_heatmap(self, csv_file: str, output_path: str = None) -> str:
        """
        创建追踪数据热力图
        
        Args:
            csv_file: 追踪数据CSV文件
            output_path: 输出图片路径
            
        Returns:
            str: 生成的图片路径
        """
        df = self.load_csv_data(csv_file)
        if df.empty:
            return ""
        
        plt.figure(figsize=(15, 10))
        
        # 子图1: 活跃对象数量趋势
        plt.subplot(2, 3, 1)
        if 'active_objects' in df.columns:
            if 'timestamp' in df.columns and not df['timestamp'].isna().all():
                plt.plot(df['timestamp'], df['active_objects'], marker='o', linewidth=2)
                plt.xlabel('时间')
                plt.ylabel('活跃对象数')
                plt.title('活跃对象数量趋势')
                plt.xticks(rotation=45)
            else:
                plt.bar(range(len(df)), df['active_objects'])
                plt.xlabel('帧序号')
                plt.ylabel('活跃对象数')
                plt.title('活跃对象数量')
        else:
            plt.text(0.5, 0.5, '无活跃对象数据', ha='center', va='center')
            plt.title('活跃对象统计')
        
        # 子图2: 总追踪对象增长趋势
        plt.subplot(2, 3, 2)
        if 'total_tracked' in df.columns:
            if 'timestamp' in df.columns and not df['timestamp'].isna().all():
                plt.plot(df['timestamp'], df['total_tracked'], color='red', marker='s', linewidth=2)
                plt.xlabel('时间')
                plt.ylabel('总追踪对象')
                plt.title('总追踪对象增长趋势')
                plt.xticks(rotation=45)
            else:
                plt.plot(range(len(df)), df['total_tracked'], color='red', marker='s')
                plt.xlabel('帧序号')
                plt.ylabel('总追踪对象')
                plt.title('总追踪对象增长')
        else:
            plt.text(0.5, 0.5, '无总追踪数据', ha='center', va='center')
            plt.title('总追踪统计')
        
        # 子图3: 类别追踪分布
        plt.subplot(2, 3, 3)
        if 'class_name' in df.columns and not df['class_name'].isna().all():
            class_counts = df['class_name'].value_counts()
            if len(class_counts) > 0:
                # 只显示前5个类别，避免标签过长
                top_classes = class_counts.head(5)
                plt.pie(top_classes.values, labels=top_classes.index, autopct='%1.1f%%', startangle=90)
                plt.title('类别追踪分布 (Top 5)')
            else:
                plt.text(0.5, 0.5, '无类别数据', ha='center', va='center')
                plt.title('类别分布')
        else:
            plt.text(0.5, 0.5, '无类别追踪数据', ha='center', va='center')
            plt.title('类别追踪分布')
        
        # 子图4: 追踪稳定性分析
        plt.subplot(2, 3, 4)
        if 'active_objects' in df.columns:
            active_std = df['active_objects'].std()
            active_mean = df['active_objects'].mean()
            stability_metric = 1 - (active_std / (active_mean + 1e-8))  # 稳定性指标
            
            metrics = ['稳定性', '平均活跃数', '标准差']
            values = [stability_metric, active_mean, active_std]
            colors = ['green' if stability_metric > 0.7 else 'orange' if stability_metric > 0.4 else 'red',
                     'blue', 'red']
            
            bars = plt.bar(metrics, values, color=colors)
            plt.ylabel('数值')
            plt.title('追踪稳定性分析')
            plt.ylim(0, max(values) * 1.2)
            
            # 添加数值标签
            for bar, value in zip(bars, values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.2f}', ha='center', va='bottom')
        else:
            plt.text(0.5, 0.5, '无法计算稳定性', ha='center', va='center')
            plt.title('追踪稳定性')
        
        # 子图5: 追踪效率热力图概念
        plt.subplot(2, 3, 5)
        self._draw_tracking_efficiency_map(df)
        
        # 子图6: 综合统计
        plt.subplot(2, 3, 6)
        self._draw_tracking_summary(df)
        
        plt.tight_layout()
        
        # 保存图片
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"tracking_heatmap_{timestamp}.png"
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"追踪热力图已保存: {output_path}")
        return output_path
    
    def create_crossing_heatmap(self, csv_file: str, output_path: str = None) -> str:
        """
        创建越线数据热力图
        
        Args:
            csv_file: 越线数据CSV文件
            output_path: 输出图片路径
            
        Returns:
            str: 生成的图片路径
        """
        df = self.load_csv_data(csv_file)
        if df.empty:
            return ""
        
        plt.figure(figsize=(15, 12))
        
        # 子图1: 各线条越线统计
        plt.subplot(2, 3, 1)
        if 'line_id' in df.columns:
            line_counts = df['line_id'].value_counts()
            plt.bar(line_counts.index, line_counts.values)
            plt.xlabel('线条ID')
            plt.ylabel('越线次数')
            plt.title('各线条越线统计')
            plt.xticks(rotation=45)
        else:
            plt.text(0.5, 0.5, '无线条数据', ha='center', va='center')
            plt.title('线条越线统计')
        
        # 子图2: 方向分布
        plt.subplot(2, 3, 2)
        if 'direction' in df.columns:
            direction_counts = df['direction'].value_counts()
            plt.pie(direction_counts.values, labels=direction_counts.index, autopct='%1.1f%%', startangle=90)
            plt.title('越线方向分布')
        else:
            plt.text(0.5, 0.5, '无方向数据', ha='center', va='center')
            plt.title('方向分布')
        
        # 子图3: 时间段越线热力图
        plt.subplot(2, 3, 3)
        if 'timestamp' in df.columns and not df['timestamp'].isna().all():
            # 创建小时-星期的热力图
            df['hour'] = df['timestamp'].dt.hour
            df['weekday'] = df['timestamp'].dt.dayofweek
            
            # 创建透视表
            heatmap_data = df.groupby(['weekday', 'hour']).size().unstack(fill_value=0)
            
            # 确保所有小时都有数据
            for hour in range(24):
                if hour not in heatmap_data.columns:
                    heatmap_data[hour] = 0
            
            heatmap_data = heatmap_data.reindex(columns=range(24), fill_value=0)
            
            # 绘制热力图
            im = plt.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
            plt.colorbar(im)
            plt.xlabel('小时')
            plt.ylabel('星期几 (0=周一)')
            plt.title('时间段越线热力图')
            plt.xticks(range(0, 24, 2))
            plt.yticks(range(7))
        else:
            plt.text(0.5, 0.5, '无时间数据', ha='center', va='center')
            plt.title('时间热力图')
        
        # 子图4: 类别越线统计
        plt.subplot(2, 3, 4)
        if 'class_name' in df.columns:
            class_counts = df['class_name'].value_counts()
            plt.barh(class_counts.index[:10], class_counts.values[:10])  # 显示前10个类别
            plt.xlabel('越线次数')
            plt.title('类别越线统计 (Top 10)')
        else:
            plt.text(0.5, 0.5, '无类别数据', ha='center', va='center')
            plt.title('类别统计')
        
        # 子图5: 越线频率趋势
        plt.subplot(2, 3, 5)
        if 'timestamp' in df.columns and not df['timestamp'].isna().all():
            # 按分钟统计越线频率
            df_sorted = df.sort_values('timestamp')
            df_sorted['time_diff'] = df_sorted['timestamp'].diff().dt.total_seconds() / 60  # 转换为分钟
            
            # 计算移动平均
            window_size = max(10, len(df_sorted) // 20)  # 动态窗口大小
            crossing_rate = 1 / (df_sorted['time_diff'].rolling(window=window_size).mean() + 1e-8)
            
            plt.plot(df_sorted['timestamp'], crossing_rate, linewidth=2)
            plt.xlabel('时间')
            plt.ylabel('越线频率 (次/分钟)')
            plt.title('越线频率趋势')
            plt.xticks(rotation=45)
        else:
            plt.text(0.5, 0.5, '无时间序列数据', ha='center', va='center')
            plt.title('频率趋势')
        
        # 子图6: 综合统计仪表板
        plt.subplot(2, 3, 6)
        self._draw_crossing_dashboard(df)
        
        plt.tight_layout()
        
        # 保存图片
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"crossing_heatmap_{timestamp}.png"
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"越线热力图已保存: {output_path}")
        return output_path
    
    def create_area_heatmap(self, csv_file: str, output_path: str = None) -> str:
        """
        创建区域计数热力图
        
        Args:
            csv_file: 区域计数CSV文件
            output_path: 输出图片路径
            
        Returns:
            str: 生成的图片路径
        """
        df = self.load_csv_data(csv_file)
        if df.empty:
            return ""
        
        plt.figure(figsize=(12, 10))
        
        # 子图1: 各区域计数统计
        plt.subplot(2, 2, 1)
        if 'area_id' in df.columns:
            area_counts = df['area_id'].value_counts()
            plt.bar(area_counts.index, area_counts.values)
            plt.xlabel('区域ID')
            plt.ylabel('计数次数')
            plt.title('各区域计数统计')
            plt.xticks(rotation=45)
        else:
            plt.text(0.5, 0.5, '无区域数据', ha='center', va='center')
            plt.title('区域统计')
        
        # 子图2: 区域类别分布
        plt.subplot(2, 2, 2)
        if 'class_name' in df.columns and 'area_id' in df.columns:
            # 创建交叉统计表
            cross_tab = pd.crosstab(df['area_id'], df['class_name'])
            if not cross_tab.empty:
                im = plt.imshow(cross_tab, cmap='Blues', aspect='auto')
                plt.colorbar(im)
                plt.xlabel('类别')
                plt.ylabel('区域')
                plt.title('区域-类别热力图')
                plt.xticks(range(len(cross_tab.columns)), cross_tab.columns, rotation=45)
                plt.yticks(range(len(cross_tab.index)), cross_tab.index)
            else:
                plt.text(0.5, 0.5, '无有效交叉数据', ha='center', va='center')
                plt.title('区域类别分布')
        else:
            plt.text(0.5, 0.5, '缺少必要字段', ha='center', va='center')
            plt.title('区域类别分布')
        
        # 子图3: 区域使用时间分析
        plt.subplot(2, 2, 3)
        if 'timestamp' in df.columns and not df['timestamp'].isna().all() and 'area_id' in df.columns:
            # 分析各区域的活跃时间段
            df['hour'] = df['timestamp'].dt.hour
            area_hourly = df.groupby(['area_id', 'hour']).size().unstack(fill_value=0)
            
            im = plt.imshow(area_hourly, cmap='Greens', aspect='auto')
            plt.colorbar(im)
            plt.xlabel('小时')
            plt.ylabel('区域')
            plt.title('区域小时活跃度热力图')
            plt.xticks(range(0, 24, 2))
        else:
            plt.text(0.5, 0.5, '缺少时间或区域数据', ha='center', va='center')
            plt.title('区域时间分析')
        
        # 子图4: 区域综合统计
        plt.subplot(2, 2, 4)
        self._draw_area_dashboard(df)
        
        plt.tight_layout()
        
        # 保存图片
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"area_heatmap_{timestamp}.png"
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"区域热力图已保存: {output_path}")
        return output_path
    
    def _draw_conceptual_heatmap(self, df: pd.DataFrame):
        """绘制概念性热力图"""
        # 创建一个示例热力图来表示交通密度概念
        data = np.random.rand(10, 10)  # 示例数据
        im = plt.imshow(data, cmap='hot', interpolation='nearest')
        plt.colorbar(im)
        plt.title('交通密度概念图')
        plt.xlabel('空间维度X')
        plt.ylabel('空间维度Y')
    
    def _draw_tracking_efficiency_map(self, df: pd.DataFrame):
        """绘制追踪效率概念图"""
        if 'active_objects' in df.columns and len(df) > 1:
            # 计算追踪连续性
            continuity = []
            for i in range(1, len(df)):
                if df.iloc[i-1]['active_objects'] > 0:
                    ratio = df.iloc[i]['active_objects'] / df.iloc[i-1]['active_objects']
                    continuity.append(min(ratio, 2.0))  # 限制在合理范围内
                else:
                    continuity.append(1.0)
            
            if continuity:
                plt.plot(continuity, marker='o', linewidth=2)
                plt.xlabel('时间步')
                plt.ylabel('连续性比率')
                plt.title('追踪连续性分析')
                plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.7)
            else:
                plt.text(0.5, 0.5, '数据不足', ha='center', va='center')
                plt.title('追踪效率')
        else:
            plt.text(0.5, 0.5, '无足够数据', ha='center', va='center')
            plt.title('追踪效率')
    
    def _draw_tracking_summary(self, df: pd.DataFrame):
        """绘制追踪综合统计"""
        stats_text = "追踪统计摘要:\n\n"
        
        if 'active_objects' in df.columns:
            avg_active = df['active_objects'].mean()
            max_active = df['active_objects'].max()
            stats_text += f"平均活跃对象: {avg_active:.1f}\n"
            stats_text += f"最大活跃对象: {max_active}\n"
        
        if 'total_tracked' in df.columns:
            final_tracked = df['total_tracked'].iloc[-1] if len(df) > 0 else 0
            stats_text += f"最终追踪总数: {final_tracked}\n"
        
        plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        plt.axis('off')
        plt.title('追踪综合统计')
    
    def _draw_crossing_dashboard(self, df: pd.DataFrame):
        """绘制越线综合仪表板"""
        dashboard_text = "越线统计仪表板:\n\n"
        
        total_crossings = len(df)
        dashboard_text += f"总越线次数: {total_crossings}\n"
        
        if 'line_id' in df.columns:
            unique_lines = df['line_id'].nunique()
            dashboard_text += f"涉及线条数: {unique_lines}\n"
        
        if 'class_name' in df.columns:
            unique_classes = df['class_name'].nunique()
            dashboard_text += f"涉及类别数: {unique_classes}\n"
        
        if 'direction' in df.columns:
            direction_counts = df['direction'].value_counts()
            main_direction = direction_counts.index[0] if not direction_counts.empty else "N/A"
            dashboard_text += f"主要方向: {main_direction}\n"
        
        plt.text(0.1, 0.9, dashboard_text, transform=plt.gca().transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        plt.axis('off')
        plt.title('越线综合仪表板')
    
    def _draw_area_dashboard(self, df: pd.DataFrame):
        """绘制区域综合仪表板"""
        dashboard_text = "区域统计仪表板:\n\n"
        
        if 'area_id' in df.columns:
            total_areas = df['area_id'].nunique()
            dashboard_text += f"区域总数: {total_areas}\n"
            
            area_counts = df['area_id'].value_counts()
            busiest_area = area_counts.index[0] if not area_counts.empty else "N/A"
            max_count = area_counts.iloc[0] if not area_counts.empty else 0
            dashboard_text += f"最繁忙区域: {busiest_area} ({max_count}次)\n"
        
        if 'class_name' in df.columns:
            total_objects = len(df)
            unique_classes = df['class_name'].nunique()
            dashboard_text += f"总检测对象: {total_objects}\n"
            dashboard_text += f"类别种类: {unique_classes}\n"
        
        plt.text(0.1, 0.9, dashboard_text, transform=plt.gca().transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
        plt.axis('off')
        plt.title('区域综合仪表板')
    
    def generate_comprehensive_report(self, csv_files: Dict[str, str], 
                                    output_dir: str = None) -> List[str]:
        """
        生成综合热力图报告
        
        Args:
            csv_files: CSV文件字典 {'type': 'filename'}
            output_dir: 输出目录
            
        Returns:
            List[str]: 生成的图片文件路径列表
        """
        if output_dir is None:
            output_dir = "heatmaps"
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        generated_files = []
        
        # 生成各类热力图
        if 'detection' in csv_files:
            detection_heatmap = self.create_detection_heatmap(
                csv_files['detection'], 
                output_path / f"detection_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            if detection_heatmap:
                generated_files.append(detection_heatmap)
        
        if 'tracking' in csv_files:
            tracking_heatmap = self.create_tracking_heatmap(
                csv_files['tracking'],
                output_path / f"tracking_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            if tracking_heatmap:
                generated_files.append(tracking_heatmap)
        
        if 'crossing' in csv_files:
            crossing_heatmap = self.create_crossing_heatmap(
                csv_files['crossing'],
                output_path / f"crossing_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            if crossing_heatmap:
                generated_files.append(crossing_heatmap)
        
        if 'area' in csv_files:
            area_heatmap = self.create_area_heatmap(
                csv_files['area'],
                output_path / f"area_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            if area_heatmap:
                generated_files.append(area_heatmap)
        
        print(f"热力图报告生成完成，共生成 {len(generated_files)} 个文件")
        return generated_files

# 使用示例
if __name__ == "__main__":
    # 创建热力图可视化器
    visualizer = HeatmapVisualizer()
    
    # 查找最新的CSV文件
    data_dir = Path("saved_data")
    if data_dir.exists():
        csv_files = {}
        for csv_file in data_dir.glob("*.csv"):
            if "检测数据" in csv_file.name:
                csv_files['detection'] = csv_file.name
            elif "追踪数据" in csv_file.name:
                csv_files['tracking'] = csv_file.name
            elif "越线数据" in csv_file.name:
                csv_files['crossing'] = csv_file.name
            elif "区域计数" in csv_file.name:
                csv_files['area'] = csv_file.name
        
        # 生成热力图报告
        if csv_files:
            generated_files = visualizer.generate_comprehensive_report(csv_files)
            print("生成的热力图文件:")
            for file in generated_files:
                print(f"  - {file}")
        else:
            print("未找到CSV数据文件")
    else:
        print("数据目录不存在")
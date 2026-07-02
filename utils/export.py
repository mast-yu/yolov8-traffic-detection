"""
数据导出模块
提供交通检测数据的导出功能
"""

import pandas as pd
import json
import csv
from typing import List, Dict, Any
from datetime import datetime
import os

class DataExporter:
    """数据导出器"""
    
    def __init__(self, output_dir: str = "exported_data"):
        """
        初始化数据导出器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def export_detections_to_csv(self, detections: List[Dict], filename: str = None) -> str:
        """
        导出检测数据到CSV文件
        
        Args:
            detections: 检测数据列表
            filename: 文件名，默认自动生成
            
        Returns:
            str: 导出文件路径
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detections_{timestamp}.csv"
        
        filepath = os.path.join(self.output_dir, filename)
        
        if detections:
            df = pd.DataFrame(detections)
            df.to_csv(filepath, index=False, encoding='utf-8-sig')
        
        return filepath
    
    def export_tracking_to_csv(self, tracking_data: List[Dict], filename: str = None) -> str:
        """
        导出追踪数据到CSV文件
        
        Args:
            tracking_data: 追踪数据列表
            filename: 文件名
            
        Returns:
            str: 导出文件路径
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"tracking_{timestamp}.csv"
        
        filepath = os.path.join(self.output_dir, filename)
        
        if tracking_data:
            df = pd.DataFrame(tracking_data)
            df.to_csv(filepath, index=False, encoding='utf-8-sig')
        
        return filepath
    
    def export_crossing_to_csv(self, crossing_data: List[Dict], filename: str = None) -> str:
        """
        导出越线数据到CSV文件
        
        Args:
            crossing_data: 越线数据列表
            filename: 文件名
            
        Returns:
            str: 导出文件路径
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"crossing_{timestamp}.csv"
        
        filepath = os.path.join(self.output_dir, filename)
        
        if crossing_data:
            df = pd.DataFrame(crossing_data)
            df.to_csv(filepath, index=False, encoding='utf-8-sig')
        
        return filepath
    
    def export_to_json(self, data: Dict, filename: str = None) -> str:
        """
        导出数据到JSON文件
        
        Args:
            data: 要导出的数据字典
            filename: 文件名
            
        Returns:
            str: 导出文件路径
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data_{timestamp}.json"
        
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return filepath
    
    def export_comprehensive_report(self, detections: List[Dict], 
                                  tracking_stats: Dict, 
                                  crossing_stats: Dict,
                                  format_type: str = 'csv') -> str:
        """
        导出综合报告
        
        Args:
            detections: 检测数据
            tracking_stats: 追踪统计
            crossing_stats: 越线统计
            format_type: 导出格式 ('csv', 'json')
            
        Returns:
            str: 导出文件路径
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if format_type.lower() == 'json':
            report_data = {
                'timestamp': timestamp,
                'detection_summary': {
                    'total_detections': len(detections),
                    'unique_classes': len(set(d.get('class_name', '') for d in detections))
                },
                'tracking_stats': tracking_stats,
                'crossing_stats': crossing_stats
            }
            return self.export_to_json(report_data, f"comprehensive_report_{timestamp}.json")
        else:
            # 默认导出CSV
            if detections:
                self.export_detections_to_csv(detections, f"detections_{timestamp}.csv")
            if tracking_stats:
                self.export_to_json({'tracking': tracking_stats}, f"tracking_stats_{timestamp}.json")
            if crossing_stats:
                self.export_to_json({'crossing': crossing_stats}, f"crossing_stats_{timestamp}.json")
            
            return os.path.join(self.output_dir, f"report_{timestamp}")
    
    def get_exported_files(self) -> List[str]:
        """
        获取所有导出的文件
        
        Returns:
            List[str]: 文件路径列表
        """
        files = []
        for filename in os.listdir(self.output_dir):
            filepath = os.path.join(self.output_dir, filename)
            if os.path.isfile(filepath):
                files.append(filepath)
        return sorted(files)

# 兼容性别名
ExportManager = DataExporter
"""
自动数据保存器
在检测开始时自动创建数据文件，检测过程中实时保存数据
"""

import os
import csv
import threading
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional


class AutoDataSaver:
    """自动数据保存器 - 实时保存检测数据到CSV文件，支持轨迹分析"""
    
    def __init__(self, output_dir: str = "saved_data"):
        """
        初始化自动数据保存器
        
        Args:
            output_dir: 数据保存目录
        """
        self.output_dir = output_dir
        self.session_id = None
        self.files = {}
        self.is_active = False
        self.lock = threading.Lock()
        
        # 轨迹数据存储
        self.object_trajectories = {}  # 存储每个对象的轨迹历史
        self.trajectory_buffer = {}    # 缓存轨迹数据用于批量写入
        
        # 流量分析数据存储
        self.flow_analysis_buffer = []  # 缓存流量分析数据
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
    
    def start_session(self) -> str:
        """
        开始新的数据保存会话，立即创建数据文件
        
        Returns:
            str: 会话ID
        """
        with self.lock:
            # 生成会话ID（基于时间戳）
            self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.is_active = True
            
            # 立即创建数据文件
            self._create_data_files()
            
            print(f"数据保存会话已开始，会话ID: {self.session_id}")
            print(f"数据文件已创建在: {self.output_dir}")
            
            return self.session_id
    
    def _create_data_files(self):
        """创建数据保存文件，包括轨迹数据文件"""
        self.files = {
            'detection': os.path.join(self.output_dir, f"检测数据_{self.session_id}.csv"),
            'tracking': os.path.join(self.output_dir, f"追踪数据_{self.session_id}.csv"),
            'crossing': os.path.join(self.output_dir, f"越线数据_{self.session_id}.csv"),
            'area': os.path.join(self.output_dir, f"区域计数_{self.session_id}.csv"),
            'trajectory': os.path.join(self.output_dir, f"轨迹数据_{self.session_id}.csv"),
            'flow_analysis': os.path.join(self.output_dir, f"流量分析_{self.session_id}.csv"),
        }
        
        # 创建检测数据文件并写入表头
        with open(self.files['detection'], 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间戳', '帧数', '类别', '置信度', 'X坐标', 'Y坐标', '宽度', '高度'])
        
        # 创建追踪数据文件并写入表头
        with open(self.files['tracking'], 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间戳', '帧数', '追踪ID', '类别', '置信度', 'X坐标', 'Y坐标', '宽度', '高度', '中心X', '中心Y'])
        
        # 创建越线数据文件并写入表头
        with open(self.files['crossing'], 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间戳', '帧数', '追踪ID', '类别', '线条ID', '越线方向', '越线次数'])
        
        # 创建区域计数文件并写入表头
        with open(self.files['area'], 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间戳', '帧数', '追踪ID', '类别', '区域ID', '事件类型', '区域内总数'])
        
        # 创建轨迹数据文件并写入表头
        with open(self.files['trajectory'], 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间戳', '帧数', '追踪ID', '类别', '中心X', '中心Y', '速度X', '速度Y', '方向', '累计距离'])
        
        # 创建流量分析文件并写入表头
        with open(self.files['flow_analysis'], 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间戳', '帧数', '区域ID', '进入数量', '离开数量', '净流量', '平均速度', '密度指数'])
    
    def add_detection_data(self, frame_count: int, detections: List[Dict]):
        """
        添加检测数据
        
        Args:
            frame_count: 帧数
            detections: 检测结果列表
        """
        if not self.is_active:
            return
        
        with self.lock:
            try:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                with open(self.files['detection'], 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    for det in detections:
                        writer.writerow([
                            timestamp,
                            frame_count,
                            det.get('class_name', ''),
                            f"{det.get('confidence', 0):.3f}",
                            int(det.get('bbox', [0, 0, 0, 0])[0]),
                            int(det.get('bbox', [0, 0, 0, 0])[1]),
                            int(det.get('bbox', [0, 0, 0, 0])[2]),
                            int(det.get('bbox', [0, 0, 0, 0])[3])
                        ])
            except Exception as e:
                print(f"保存检测数据时出错: {e}")
    
    def add_tracking_data(self, frame_count: int, tracked_objects: List[Dict]):
        """
        添加追踪数据和轨迹信息
        
        Args:
            frame_count: 帧数
            tracked_objects: 追踪对象列表
        """
        if not self.is_active:
            return
        
        print(f"保存追踪数据: 第{frame_count}帧，{len(tracked_objects)}个对象")
        
        with self.lock:
            try:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                # 保存追踪数据
                with open(self.files['tracking'], 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    for obj in tracked_objects:
                        bbox = obj.get('bbox', [0, 0, 0, 0])
                        center_x = int(bbox[0] + bbox[2] / 2)
                        center_y = int(bbox[1] + bbox[3] / 2)
                        
                        # 支持多种ID字段名
                        track_id = obj.get('track_id') or obj.get('id', '')
                        
                        writer.writerow([
                            timestamp,
                            frame_count,
                            track_id,
                            obj.get('class_name', ''),
                            f"{obj.get('confidence', 0):.3f}",
                            int(bbox[0]),
                            int(bbox[1]),
                            int(bbox[2]),
                            int(bbox[3]),
                            center_x,
                            center_y
                        ])
                
                # 更新轨迹数据
                self._update_trajectory_data(frame_count, timestamp, tracked_objects)
                
            except Exception as e:
                print(f"保存追踪数据时出错: {e}")
                import traceback
                traceback.print_exc()
    
    def add_crossing_event(self, frame_count: int, event_data: Dict):
        """
        添加越线事件数据
        
        Args:
            frame_count: 帧数
            event_data: 越线事件数据
        """
        if not self.is_active:
            return
        
        with self.lock:
            try:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                with open(self.files['crossing'], 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        timestamp,
                        frame_count,
                        event_data.get('track_id', ''),
                        event_data.get('class_name', ''),
                        event_data.get('line_id', ''),
                        event_data.get('direction', ''),
                        event_data.get('crossing_count', 0)
                    ])
            except Exception as e:
                print(f"保存越线数据时出错: {e}")
    
    def add_area_event(self, frame_count: int, event_data: Dict):
        """
        添加区域计数事件数据
        
        Args:
            frame_count: 帧数
            event_data: 区域事件数据
        """
        if not self.is_active:
            return
        
        with self.lock:
            try:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                with open(self.files['area'], 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        timestamp,
                        frame_count,
                        event_data.get('track_id', ''),
                        event_data.get('class_name', ''),
                        event_data.get('area_id', ''),
                        event_data.get('event_type', ''),
                        event_data.get('area_count', 0)
                    ])
            except Exception as e:
                print(f"保存区域数据时出错: {e}")
    
    def stop_session(self):
        """停止数据保存会话"""
        with self.lock:
            if self.is_active:
                # 刷新所有缓冲区
                self._flush_trajectory_buffer()
                self.is_active = False
                print(f"数据保存会话已停止，会话ID: {self.session_id}")
                print(f"数据已保存到: {self.output_dir}")
    
    def get_session_info(self) -> Dict[str, Any]:
        """
        获取当前会话信息
        
        Returns:
            Dict: 会话信息
        """
        return {
            'session_id': self.session_id,
            'is_active': self.is_active,
            'output_dir': self.output_dir,
            'files': self.files.copy() if self.files else {}
        }
    
    def add_flow_analysis_data(self, frame_count: int, area_id: str, enter_count: int, 
                             exit_count: int, avg_speed: float, density: float):
        """
        添加流量分析数据
        
        Args:
            frame_count: 帧数
            area_id: 区域ID
            enter_count: 进入数量
            exit_count: 离开数量
            avg_speed: 平均速度
            density: 密度指数
        """
        if not self.is_active:
            return
        
        with self.lock:
            try:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                net_flow = enter_count - exit_count
                
                # 直接写入文件
                with open(self.files['flow_analysis'], 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        timestamp,
                        frame_count,
                        area_id,
                        enter_count,
                        exit_count,
                        net_flow,
                        f"{avg_speed:.2f}",
                        f"{density:.4f}"
                    ])
            except Exception as e:
                print(f"保存流量分析数据时出错: {e}")
    
    def _update_trajectory_data(self, frame_count: int, timestamp: str, tracked_objects: List[Dict]):
        """
        更新轨迹数据
        
        Args:
            frame_count: 帧数
            timestamp: 时间戳
            tracked_objects: 追踪对象列表
        """
        try:
            print(f"更新轨迹数据: 处理 {len(tracked_objects)} 个追踪对象")
            
            # 处理每个追踪对象
            for obj in tracked_objects:
                # 支持多种ID字段名
                track_id = obj.get('track_id') or obj.get('id')
                if not track_id:
                    print(f"跳过无ID的对象: {obj}")
                    continue
                
                print(f"处理追踪对象: {track_id}")
                
                # 获取边界框信息
                bbox = obj.get('bbox', [0, 0, 0, 0])
                if len(bbox) >= 4:
                    center_x = int(bbox[0] + bbox[2] / 2)
                    center_y = int(bbox[1] + bbox[3] / 2)
                else:
                    center_x = 0
                    center_y = 0
                
                # 初始化轨迹历史
                if track_id not in self.object_trajectories:
                    self.object_trajectories[track_id] = {
                        'positions': [],
                        'timestamps': [],
                        'distances': [0.0],
                        'total_distance': 0.0
                    }
                
                # 更新轨迹历史
                trajectory = self.object_trajectories[track_id]
                trajectory['positions'].append((center_x, center_y))
                trajectory['timestamps'].append(timestamp)
                
                # 计算移动距离和速度
                velocity_x = 0.0
                velocity_y = 0.0
                direction = 0.0
                
                if len(trajectory['positions']) > 1:
                    prev_pos = trajectory['positions'][-2]
                    curr_pos = trajectory['positions'][-1]
                    
                    # 计算欧几里得距离
                    distance = ((curr_pos[0] - prev_pos[0])**2 + (curr_pos[1] - prev_pos[1])**2)**0.5
                    trajectory['distances'].append(distance)
                    trajectory['total_distance'] += distance
                    
                    # 计算速度向量
                    velocity_x = float(curr_pos[0] - prev_pos[0])
                    velocity_y = float(curr_pos[1] - prev_pos[1])
                    
                    # 计算方向（角度）
                    if velocity_x != 0 or velocity_y != 0:
                        direction = (np.arctan2(velocity_y, velocity_x) * 180 / np.pi) % 360
                
                # 缓存轨迹数据
                self.trajectory_buffer[track_id] = {
                    'timestamp': timestamp,
                    'frame_id': frame_count,
                    'track_id': str(track_id),
                    'class_name': str(obj.get('class_name', 'unknown')),
                    'center_x': center_x,
                    'center_y': center_y,
                    'velocity_x': velocity_x,
                    'velocity_y': velocity_y,
                    'direction': direction,
                    'distance_traveled': float(trajectory['total_distance'])
                }
                
                print(f"缓存轨迹数据: track_id={track_id}, pos=({center_x},{center_y}), vel=({velocity_x:.2f},{velocity_y:.2f})")
                
                # 每处理5个对象就刷新一次缓冲区
                if len(self.trajectory_buffer) >= 5:
                    self._flush_trajectory_buffer()
                    
        except Exception as e:
            print(f"更新轨迹数据时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def _flush_trajectory_buffer(self):
        """刷新轨迹数据缓冲区到文件"""
        if not self.trajectory_buffer or not self.is_active:
            return
        
        try:
            print(f"刷新轨迹缓冲区: 准备写入 {len(self.trajectory_buffer)} 条记录")
            
            with open(self.files['trajectory'], 'a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                records_written = 0
                
                for track_data in self.trajectory_buffer.values():
                    try:
                        writer.writerow([
                            track_data['timestamp'],
                            track_data['frame_id'],
                            track_data['track_id'],
                            track_data['class_name'],
                            track_data['center_x'],
                            track_data['center_y'],
                            f"{track_data['velocity_x']:.2f}",
                            f"{track_data['velocity_y']:.2f}",
                            f"{track_data['direction']:.1f}",
                            f"{track_data['distance_traveled']:.2f}"
                        ])
                        records_written += 1
                    except Exception as record_error:
                        print(f"写入单条轨迹记录时出错: {record_error}")
                        print(f"问题数据: {track_data}")
                        continue
                
                print(f"成功写入 {records_written} 条轨迹记录")
            
            # 清空缓冲区
            buffer_size = len(self.trajectory_buffer)
            self.trajectory_buffer.clear()
            print(f"轨迹缓冲区已清空，之前大小: {buffer_size}")
            
        except Exception as e:
            print(f"刷新轨迹缓冲区时出错: {e}")
            import traceback
            traceback.print_exc()
    
    def get_saved_files(self) -> List[str]:
        """
        获取已保存的文件列表
        
        Returns:
            List[str]: 文件路径列表
        """
        if not self.files:
            return []
        
        existing_files = []
        for file_path in self.files.values():
            if os.path.exists(file_path):
                existing_files.append(file_path)
        
        return existing_files
"""
生成真实的轨迹数据用于热力图测试
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_saver import AutoDataSaver
import numpy as np
import time
from datetime import datetime
import math

def generate_realistic_trajectory_data():
    """生成真实的轨迹数据"""
    print("开始生成真实的轨迹数据...")
    
    # 初始化数据保存器
    data_saver = AutoDataSaver("saved_data")
    
    try:
        # 开始会话
        session_id = data_saver.start_session()
        print(f"会话已开始: {session_id}")
        
        # 定义多个移动的车辆
        vehicles = [
            {
                'id': '1',
                'type': 'car',
                'start_pos': (100, 150),
                'velocity': (5, 2),  # x方向5像素/帧，y方向2像素/帧
                'amplitude': (20, 10),  # 振幅用于模拟自然运动
                'frequency': (0.1, 0.05)  # 频率
            },
            {
                'id': '2', 
                'type': 'truck',
                'start_pos': (50, 300),
                'velocity': (3, -1),
                'amplitude': (15, 8),
                'frequency': (0.08, 0.03)
            },
            {
                'id': '3',
                'type': 'bus',
                'start_pos': (800, 200),
                'velocity': (-4, 1),
                'amplitude': (25, 12),
                'frequency': (0.12, 0.07)
            },
            {
                'id': '4',
                'type': 'car',
                'start_pos': (300, 100),
                'velocity': (2, 4),
                'amplitude': (10, 15),
                'frequency': (0.05, 0.08)
            }
        ]
        
        # 模拟100帧的数据
        for frame_num in range(1, 101):
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            
            # 为每辆车生成当前位置
            current_detections = []
            current_tracks = []
            
            for vehicle in vehicles:
                # 计算基础位置（匀速运动）
                base_x = vehicle['start_pos'][0] + vehicle['velocity'][0] * frame_num
                base_y = vehicle['start_pos'][1] + vehicle['velocity'][1] * frame_num
                
                # 添加正弦波动模拟自然运动
                wave_x = vehicle['amplitude'][0] * math.sin(vehicle['frequency'][0] * frame_num)
                wave_y = vehicle['amplitude'][1] * math.cos(vehicle['frequency'][1] * frame_num)
                
                # 最终位置
                current_x = int(base_x + wave_x)
                current_y = int(base_y + wave_y)
                
                # 确保坐标在合理范围内
                current_x = max(0, min(1200, current_x))
                current_y = max(0, min(800, current_y))
                
                # 计算边界框（假设车辆大小）
                if vehicle['type'] == 'car':
                    width, height = 60, 40
                elif vehicle['type'] == 'truck':
                    width, height = 100, 60
                else:  # bus
                    width, height = 120, 80
                
                bbox = [current_x, current_y, width, height]
                
                # 计算速度（基于前后帧的位置差）
                if frame_num > 1:
                    prev_vehicle = next(v for v in vehicles if v['id'] == vehicle['id'])
                    prev_base_x = prev_vehicle['start_pos'][0] + prev_vehicle['velocity'][0] * (frame_num - 1)
                    prev_base_y = prev_vehicle['start_pos'][1] + prev_vehicle['velocity'][1] * (frame_num - 1)
                    velocity_x = current_x - int(prev_base_x)
                    velocity_y = current_y - int(prev_base_y)
                else:
                    velocity_x = vehicle['velocity'][0]
                    velocity_y = vehicle['velocity'][1]
                
                # 创建检测和追踪数据
                detection = {
                    'class_name': vehicle['type'],
                    'confidence': 0.85 + np.random.normal(0, 0.05),  # 添加噪声
                    'bbox': bbox
                }
                
                track = {
                    'track_id': vehicle['id'],
                    'class_name': vehicle['type'],
                    'confidence': detection['confidence'],
                    'bbox': bbox
                }
                
                current_detections.append(detection)
                current_tracks.append(track)
            
            # 添加数据
            data_saver.add_detection_data(frame_num, current_detections)
            data_saver.add_tracking_data(frame_num, current_tracks)
            
            # 每10帧添加一次流量分析数据
            if frame_num % 10 == 0:
                # 模拟不同区域的流量数据
                areas = ['area_1', 'area_2', 'area_3']
                for area_id in areas:
                    enter_count = np.random.randint(1, 5)
                    exit_count = np.random.randint(0, 3)
                    avg_speed = 30 + np.random.normal(10, 5)
                    density = np.random.uniform(0.3, 0.8)
                    
                    data_saver.add_flow_analysis_data(
                        frame_num, area_id, enter_count, exit_count, avg_speed, density
                    )
            
            # 每20帧添加一次越线事件
            if frame_num % 20 == 0:
                crossing_event = {
                    'track_id': vehicles[np.random.randint(0, len(vehicles))]['id'],
                    'class_name': 'car',
                    'line_id': f'line_{np.random.randint(1, 4)}',
                    'direction': 'north' if np.random.random() > 0.5 else 'south',
                    'crossing_count': 1
                }
                data_saver.add_crossing_event(frame_num, crossing_event)
            
            # 每15帧添加一次区域事件
            if frame_num % 15 == 0:
                area_event = {
                    'track_id': vehicles[np.random.randint(0, len(vehicles))]['id'],
                    'class_name': vehicles[np.random.randint(0, len(vehicles))]['type'],
                    'area_id': f'area_{np.random.randint(1, 4)}',
                    'event_type': 'enter' if np.random.random() > 0.5 else 'exit',
                    'area_count': np.random.randint(1, 10)
                }
                data_saver.add_area_event(frame_num, area_event)
            
            if frame_num % 20 == 0:
                print(f"已处理 {frame_num} 帧...")
            
            time.sleep(0.01)  # 模拟处理延迟
        
        # 停止会话
        data_saver.stop_session()
        print("真实轨迹数据生成完成!")
        
        # 显示生成的文件
        saved_files = data_saver.get_saved_files()
        print("\n生成的文件:")
        for file_path in saved_files:
            size = os.path.getsize(file_path)
            print(f"  - {os.path.basename(file_path)} ({size/1024:.1f}KB)")
        
        return session_id, saved_files
        
    except Exception as e:
        print(f"数据生成过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None, []

def main():
    """主函数"""
    print("=" * 60)
    print("YOLOv8 交通检测系统 - 真实轨迹数据生成器")
    print("=" * 60)
    
    session_id, saved_files = generate_realistic_trajectory_data()
    
    if session_id and saved_files:
        print(f"\n✅ 数据生成成功!")
        print(f"📁 会话ID: {session_id}")
        print(f"📊 生成文件数: {len(saved_files)}")
        print(f"\n现在可以使用这些数据生成有意义的热力图了!")
    else:
        print("\n❌ 数据生成失败!")

if __name__ == "__main__":
    main()
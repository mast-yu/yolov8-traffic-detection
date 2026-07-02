"""
PyQt5 YOLOv8 交通检测系统主界面
"""
import sys
sys.path.insert(0, r'F:\x64\python_packages')

import cv2
import numpy as np
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import time
import threading
from pathlib import Path
from collections import deque
import subprocess
import platform
import os

from config import Config
from utils import YOLODetector, MultiObjectTracker, LineCrossingCounter, AreaCounter, TrafficAnalyzer, DataExporter
from utils import AutoDataSaver
from utils.database import DatabaseManager
from login_window import LoginWindow
from user_management import UserManagementDialog


class FPSCalculator:
    """帧率计算器"""
    
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.last_time = None
        
    def update(self):
        """更新帧时间"""
        current_time = time.time()
        if self.last_time is not None:
            self.frame_times.append(current_time - self.last_time)
        self.last_time = current_time
        
    def get_fps(self):
        """获取当前FPS"""
        if len(self.frame_times) < 5:  # 至少需要5帧才能准确计算
            return 0
        
        avg_time_per_frame = sum(self.frame_times) / len(self.frame_times)
        if avg_time_per_frame > 0:
            return 1.0 / avg_time_per_frame
        return 0
    
    def reset(self):
        """重置计算器"""
        self.frame_times.clear()
        self.last_time = None


class VideoDisplayWidget(QLabel):
    """视频显示控件"""

    line_drawn = pyqtSignal(tuple, tuple)
    area_drawn = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(900, 675)
        self.setStyleSheet("border: 1px solid #000000; background-color: black; color: white;")
        self.setAlignment(Qt.AlignCenter)
        self.setText("请加载视频文件或开启摄像头")
        self.setScaledContents(True)

        self.aspect_ratio = 4.0 / 3.0
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.drawing_mode = None
        self.line_start = None
        self.line_end = None
        self.area_points = []
        self.temp_area_points = []
        self.drawing_line = False
        self.drawing_area = False

        self.rect_start = None
        self.rect_end = None
        self.drawing_rect = False

        self.video_frame_size = None
        self.display_rect = None

    def enable_drawing(self, mode: str = None):
        """启用或禁用绘制模式"""
        self.drawing_mode = mode  # 'line', 'area', 'rectangle', or None
        if mode:
            self.setCursor(Qt.CrossCursor)
            print(f"启用绘制模式: {mode}")
        else:
            self.setCursor(Qt.ArrowCursor)
            self.area_points.clear()
            self.temp_area_points.clear()
            self.drawing_line = False
            self.drawing_area = False
            self.drawing_rect = False
            print("禁用绘制模式")

    def enable_line_drawing(self, enabled=True):
        """启用或禁用线条绘制（保持向后兼容）"""
        if enabled:
            self.enable_drawing('line')
        else:
            self.enable_drawing(None)

    def enable_area_drawing(self, enabled=True):
        """启用或禁用区域绘制（点击模式）"""
        if enabled:
            self.enable_drawing('area')
        else:
            self.enable_drawing(None)

    def enable_rectangle_drawing(self, enabled=True):
        """启用或禁用矩形绘制（拖拽模式）"""
        if enabled:
            self.enable_drawing('rectangle')
        else:
            self.enable_drawing(None)

    def set_video_frame_info(self, frame_width: int, frame_height: int):
        """
        设置视频帧信息，用于坐标转换
        
        Args:
            frame_width: 视频帧宽度
            frame_height: 视频帧高度
        """
        self.video_frame_size = (frame_width, frame_height)
        self.update_display_rect()

    def update_display_rect(self):
        """
        更新显示区域信息（在控件中的实际显示位置和大小）
        """
        if not self.video_frame_size:
            return

        pixmap = self.pixmap()
        if not pixmap:
            return

        # 获取控件尺寸
        widget_size = self.size()
        widget_width = widget_size.width()
        widget_height = widget_size.height()

        # 获取显示图像尺寸
        pixmap_size = pixmap.size()
        pixmap_width = pixmap_size.width()
        pixmap_height = pixmap_size.height()

        # 计算居中显示的位置
        x_offset = (widget_width - pixmap_width) // 2
        y_offset = (widget_height - pixmap_height) // 2

        self.display_rect = QRect(x_offset, y_offset, pixmap_width, pixmap_height)

    def widget_to_frame_coordinates(self, widget_x: int, widget_y: int) -> tuple:
        """
        将控件坐标转换为视频帧坐标（优化版）
        
        Args:
            widget_x: 控件X坐标
            widget_y: 控件Y坐标
            
        Returns:
            tuple: (视频帧X坐标, 视频帧Y坐标)
        """
        if not self.video_frame_size or not self.display_rect:
            # 如果没有视频信息，直接返回原坐标
            return (widget_x, widget_y)

        # 转换为相对于显示区域的坐标
        relative_x = float(widget_x - self.display_rect.x())
        relative_y = float(widget_y - self.display_rect.y())

        # 严格检查边界
        if (relative_x < 0 or relative_x >= self.display_rect.width() or
                relative_y < 0 or relative_y >= self.display_rect.height()):
            # 如果在显示区域外，返回边界坐标
            relative_x = max(0, min(relative_x, self.display_rect.width() - 1))
            relative_y = max(0, min(relative_y, self.display_rect.height() - 1))

        # 使用浮点数计算缩放比例，提高精度
        display_width = float(self.display_rect.width())
        display_height = float(self.display_rect.height())
        frame_width, frame_height = float(self.video_frame_size[0]), float(self.video_frame_size[1])

        scale_x = frame_width / display_width
        scale_y = frame_height / display_height

        # 转换到视频帧坐标
        frame_x = int(round(relative_x * scale_x))
        frame_y = int(round(relative_y * scale_y))

        # 确保坐标在合理范围内
        frame_x = max(0, min(frame_x, int(frame_width) - 1))
        frame_y = max(0, min(frame_y, int(frame_height) - 1))

        return (frame_x, frame_y)

    def frame_to_widget_coordinates(self, frame_x: int, frame_y: int) -> tuple:
        """
        将视频帧坐标转换为控件坐标（优化版）
        
        Args:
            frame_x: 视频帧X坐标
            frame_y: 视频帧Y坐标
            
        Returns:
            tuple: (控件X坐标, 控件Y坐标)
        """
        if not self.video_frame_size or not self.display_rect:
            # 如果没有视频信息，直接返回原坐标
            return (frame_x, frame_y)

        # 使用浮点数计算缩放比例，提高精度
        display_width = float(self.display_rect.width())
        display_height = float(self.display_rect.height())
        frame_width, frame_height = float(self.video_frame_size[0]), float(self.video_frame_size[1])

        scale_x = display_width / frame_width
        scale_y = display_height / frame_height

        # 转换到显示区域坐标
        relative_x = int(round(float(frame_x) * scale_x))
        relative_y = int(round(float(frame_y) * scale_y))

        # 转换为控件坐标
        widget_x = relative_x + self.display_rect.x()
        widget_y = relative_y + self.display_rect.y()

        return (widget_x, widget_y)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.drawing_mode:
            # 获取控件坐标
            widget_pos = (event.x(), event.y())

            if self.drawing_mode == 'line':
                self.drawing_line = True
                self.line_start = widget_pos
            elif self.drawing_mode == 'area':
                self.area_points.append(widget_pos)
                self.temp_area_points = self.area_points.copy()
                self.drawing_area = True
                self.update()
            elif self.drawing_mode == 'rectangle':
                self.drawing_rect = True
                self.rect_start = widget_pos
                self.rect_end = widget_pos
        elif event.button() == Qt.RightButton and self.drawing_mode == 'area':
            # 右键完成区域绘制
            if len(self.area_points) >= 3:
                # 转换坐标后发送信号
                frame_points = [self.widget_to_frame_coordinates(x, y) for x, y in self.area_points]
                self.area_drawn.emit(frame_points)
                self.enable_drawing(None)
            else:
                print("区域至少需要3个点")

    def mouseMoveEvent(self, event):
        if self.drawing_mode == 'line' and self.drawing_line and self.line_start:
            self.update()
        elif self.drawing_mode == 'area' and self.drawing_area:
            # 更新临时区域点列表，显示预览
            if self.area_points:
                cursor_pos = (event.x(), event.y())
                self.temp_area_points = self.area_points.copy() + [cursor_pos]
                self.update()
        elif self.drawing_mode == 'rectangle' and self.drawing_rect:
            # 更新矩形终点
            self.rect_end = (event.x(), event.y())
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self.drawing_mode == 'line' and self.drawing_line:
                self.line_end = (event.x(), event.y())
                self.drawing_line = False

                # 转换坐标后发送线条绘制完成信号
                frame_start = self.widget_to_frame_coordinates(*self.line_start)
                frame_end = self.widget_to_frame_coordinates(*self.line_end)
                self.line_drawn.emit(frame_start, frame_end)

                # 禁用线条绘制模式
                self.enable_drawing(None)
            elif self.drawing_mode == 'rectangle' and self.drawing_rect:
                self.rect_end = (event.x(), event.y())
                self.drawing_rect = False

                # 将矩形转换为区域点列表（四个角点）
                x1, y1 = self.rect_start
                x2, y2 = self.rect_end

                # 确保矩形有一定大小
                if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                    # 创建矩形的四个角点（控件坐标）
                    rectangle_points = [
                        (min(x1, x2), min(y1, y2)),  # 左上
                        (max(x1, x2), min(y1, y2)),  # 右上
                        (max(x1, x2), max(y1, y2)),  # 右下
                        (min(x1, x2), max(y1, y2))  # 左下
                    ]

                    # 转换为视频帧坐标后发送区域绘制完成信号
                    frame_points = [self.widget_to_frame_coordinates(x, y) for x, y in rectangle_points]
                    self.area_drawn.emit(frame_points)

                # 禁用矩形绘制模式
                self.enable_drawing(None)

    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # 绘制临时线条
        if self.drawing_mode == 'line' and self.drawing_line and self.line_start:
            painter.setPen(QPen(Qt.green, 3, Qt.SolidLine))
            # 获取当前鼠标位置
            cursor_pos = self.mapFromGlobal(QCursor.pos())
            painter.drawLine(QPoint(*self.line_start), cursor_pos)

        # 绘制临时区域（点击模式）
        elif self.drawing_mode == 'area' and len(self.temp_area_points) >= 2:
            painter.setPen(QPen(Qt.blue, 3, Qt.SolidLine))

            # 绘制区域边界
            for i in range(len(self.temp_area_points)):
                start_point = QPoint(*self.temp_area_points[i])
                end_point = QPoint(*self.temp_area_points[(i + 1) % len(self.temp_area_points)])
                painter.drawLine(start_point, end_point)

            # 绘制顶点
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.setBrush(Qt.red)
            for point in self.temp_area_points:
                painter.drawEllipse(QPoint(*point), 4, 4)

        # 绘制临时矩形（拖拽模式）
        elif self.drawing_mode == 'rectangle' and self.drawing_rect and self.rect_start and self.rect_end:
            painter.setPen(QPen(Qt.cyan, 3, Qt.SolidLine))

            # 绘制矩形
            x1, y1 = self.rect_start
            x2, y2 = self.rect_end

            rect = QRect(
                min(x1, x2), min(y1, y2),
                abs(x2 - x1), abs(y2 - y1)
            )
            painter.drawRect(rect)

            # 绘制角点
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            painter.setBrush(Qt.red)
            painter.drawEllipse(QPoint(x1, y1), 4, 4)  # 起点
            painter.drawEllipse(QPoint(x2, y2), 4, 4)  # 终点

        painter.end()

    def setPixmap(self, pixmap):
        """重写setPixmap方法以自动更新显示信息"""
        super().setPixmap(pixmap)
        # 更新显示区域信息
        self.update_display_rect()

    def resizeEvent(self, event):
        """重写resize事件以保持固定宽高比"""
        super().resizeEvent(event)
        # 根据窗口大小调整视频显示区域的比例
        new_size = event.size()
        width = new_size.width()
        height = new_size.height()

        # 计算保持宽高比的新尺寸
        if width / height > self.aspect_ratio:
            # 窗口太宽，以高度为准
            new_width = int(height * self.aspect_ratio)
            new_height = height
        else:
            # 窗口太高，以宽度为准
            new_width = width
            new_height = int(width / self.aspect_ratio)

        # 应用新尺寸（通过stylesheet保持居中）
        self.setFixedSize(new_width, new_height)

        # 更新显示区域信息
        self.update_display_rect()

    def sizeHint(self):
        """返回推荐大小"""
        return QSize(900, 675)

    def minimumSizeHint(self):
        """返回最小大小"""
        return QSize(600, 450)


class ControlPanelWidget(QWidget):
    """控制面板控件"""

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(350)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        file_group = QGroupBox("文件控制")
        file_layout = QVBoxLayout()
        file_layout.setSpacing(8)

        self.load_video_btn = QPushButton("加载视频文件")
        self.load_camera_btn = QPushButton("开启摄像头")
        self.start_btn = QPushButton("开始检测")
        self.stop_btn = QPushButton("停止")
        
        file_layout.addWidget(self.load_video_btn)
        file_layout.addWidget(self.load_camera_btn)
        file_layout.addWidget(self.start_btn)
        file_layout.addWidget(self.stop_btn)
        file_group.setLayout(file_layout)

        self.start_btn.setEnabled(False)

        detection_group = QGroupBox("检测控制")
        detection_layout = QVBoxLayout()

        device_layout = QHBoxLayout()
        device_label = QLabel("设备:")
        device_layout.addWidget(device_label)
        self.device_combo = QComboBox()
        self.device_combo.addItems(['auto', 'cpu', 'cuda'])
        self.device_combo.setCurrentText('auto')
        device_layout.addWidget(self.device_combo)
        detection_layout.addLayout(device_layout)
        detection_layout.addSpacing(8)

        model_layout = QHBoxLayout()
        model_label = QLabel("模型:")
        model_layout.addWidget(model_label)
        self.model_combo = QComboBox()
        self.model_combo.addItems(['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'])
        self.model_combo.setCurrentText('yolov8s.pt')
        model_layout.addWidget(self.model_combo)
        detection_layout.addLayout(model_layout)
        detection_layout.addSpacing(8)

        conf_layout = QHBoxLayout()
        conf_label = QLabel("置信度:")
        conf_layout.addWidget(conf_label)
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_slider.setValue(50)
        self.conf_label = QLabel("0.50")
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_label)
        detection_layout.addLayout(conf_layout)
        detection_layout.addSpacing(8)

        iou_layout = QHBoxLayout()
        iou_label = QLabel("IoU阈值:")
        iou_layout.addWidget(iou_label)
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(10, 90)
        self.iou_slider.setValue(45)
        self.iou_label = QLabel("0.45")
        iou_layout.addWidget(self.iou_slider)
        iou_layout.addWidget(self.iou_label)
        detection_layout.addLayout(iou_layout)

        detection_group.setLayout(detection_layout)

        tracking_group = QGroupBox("追踪控制")
        tracking_layout = QVBoxLayout()
        tracking_layout.setSpacing(8)

        self.tracking_enabled = QCheckBox("启用多目标追踪")
        self.tracking_enabled.setChecked(True)
        
        self.show_ids = QCheckBox("显示ID")
        self.show_ids.setChecked(True)

        tracking_layout.addWidget(self.tracking_enabled)
        tracking_layout.addWidget(self.show_ids)
        tracking_group.setLayout(tracking_layout)

        crossing_group = QGroupBox("越线检测")
        crossing_layout = QVBoxLayout()
        crossing_layout.setSpacing(8)

        self.crossing_enabled = QCheckBox("启用越线检测")
        self.crossing_enabled.setChecked(True)
        
        self.add_line_btn = QPushButton("添加计数线")
        self.clear_lines_btn = QPushButton("清除所有线条")
        self.reset_counts_btn = QPushButton("重置计数")
        
        crossing_layout.addWidget(self.crossing_enabled)
        crossing_layout.addWidget(self.add_line_btn)
        crossing_layout.addWidget(self.clear_lines_btn)
        crossing_layout.addWidget(self.reset_counts_btn)
        crossing_group.setLayout(crossing_layout)

        area_group = QGroupBox("区域计数")
        area_layout = QVBoxLayout()
        area_layout.setSpacing(8)

        self.area_enabled = QCheckBox("启用区域计数")
        self.area_enabled.setChecked(True)

        mode_layout = QHBoxLayout()
        mode_label = QLabel("计数模式:")
        mode_layout.addWidget(mode_label)
        self.area_mode_combo = QComboBox()
        self.area_mode_combo.addItems(['进入计数', '离开计数', '双向计数'])
        self.area_mode_combo.setCurrentText('进入计数')
        mode_layout.addWidget(self.area_mode_combo)
        area_layout.addLayout(mode_layout)

        self.add_area_btn = QPushButton("添加计数区域")
        self.clear_areas_btn = QPushButton("清除所有区域")
        self.reset_area_counts_btn = QPushButton("重置区域计数")

        area_layout.addWidget(self.area_enabled)
        area_layout.addWidget(self.add_area_btn)
        area_layout.addWidget(self.clear_areas_btn)
        area_layout.addWidget(self.reset_area_counts_btn)
        area_group.setLayout(area_layout)

        save_group = QGroupBox("数据保存")
        save_layout = QVBoxLayout()

        self.save_status = QLabel("未开始检测")

        self.view_files_btn = QPushButton("查看保存的文件")
        self.view_files_btn.setEnabled(False)

        dir_layout = QHBoxLayout()
        dir_label = QLabel("保存目录:")
        dir_layout.addWidget(dir_label)
        self.save_dir_label = QLabel("saved_data")
        dir_layout.addWidget(self.save_dir_label)

        save_layout.addWidget(QLabel("保存状态:"))
        save_layout.addWidget(self.save_status)
        save_layout.addLayout(dir_layout)
        save_layout.addWidget(self.view_files_btn)
        save_group.setLayout(save_layout)

        layout.addWidget(file_group)
        layout.addWidget(detection_group)
        layout.addWidget(tracking_group)
        layout.addWidget(crossing_group)
        layout.addWidget(area_group)
        layout.addWidget(save_group)
        layout.addStretch()

        self.setLayout(layout)


class StatisticsWidget(QWidget):
    """统计信息控件"""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        title_label = QLabel("实时统计信息:")

        self.stats_text = QTextEdit()
        self.stats_text.setMinimumHeight(100)
        self.stats_text.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.stats_text.setReadOnly(True)

        layout.addWidget(title_label)
        layout.addWidget(self.stats_text)

        self.setLayout(layout)

    def update_statistics(self, stats_text):
        """更新统计信息"""
        formatted_text = stats_text.strip() if stats_text else ""
        
        if not formatted_text:
            formatted_text = "系统就绪\n等待开始检测..."
        else:
            from datetime import datetime
            timestamp = datetime.now().strftime("%H:%M:%S")
            formatted_text = f"[{timestamp}]\n{formatted_text}"
        
        self.stats_text.setPlainText(formatted_text)


class VideoProcessor(QObject):
    """视频处理器 - 在单独线程中运行"""

    # 定义信号用于线程间通信
    frame_ready = pyqtSignal(np.ndarray)  # 新帧准备好
    statistics_ready = pyqtSignal(str)  # 统计信息准备好
    processing_finished = pyqtSignal()  # 处理完成

    def __init__(self):
        super().__init__()
        self.detector = None
        self.tracker = None
        self.line_counter = None
        self.area_counter = None  # 新增区域计数器
        self.data_saver = None  # 新增数据保存器
        self.video_capture = None
        self.is_processing = False
        self.frame_count = 0
        self.control_settings = {}
        
        # 帧率计算相关
        self.fps_calculator = FPSCalculator()
        self.last_fps_update = time.time()

    def set_components(self, detector, tracker, line_counter, area_counter, data_saver):
        """设置处理组件"""
        self.detector = detector
        self.tracker = tracker
        self.line_counter = line_counter
        self.area_counter = area_counter
        self.data_saver = data_saver

    def set_video_source(self, video_capture):
        """设置视频源"""
        self.video_capture = video_capture

    def update_settings(self, settings):
        """更新控制设置"""
        self.control_settings = settings

    def start_processing(self):
        """开始处理"""
        self.is_processing = True
        # 开始数据保存会话
        if self.data_saver:
            self.data_saver.start_session()
        self.process_video()

    def stop_processing(self):
        """停止处理"""
        self.is_processing = False
        # 停止数据保存会话
        if self.data_saver:
            self.data_saver.stop_session()

    def process_video(self):
        """视频处理主循环"""
        while self.is_processing and self.video_capture:
            ret, frame = self.video_capture.read()
            if not ret:
                break

            self.frame_count += 1

            try:
                # 更新帧率计算器
                self.fps_calculator.update()
                
                # 执行检测
                detection_results = self.detector.detect(frame)

                if detection_results['success']:
                    detections = detection_results['detections']
                    annotated_frame = detection_results['annotated_image']

                    # 保存检测数据
                    if self.data_saver:
                        self.data_saver.add_detection_data(self.frame_count, detections)

                    # 执行追踪
                    if self.control_settings.get('tracking_enabled', True):
                        tracking_results = self.tracker.update(detections)

                        # 绘制追踪结果
                        if tracking_results['tracked_objects']:
                            annotated_frame = self.tracker.draw_tracks(
                                annotated_frame,
                                show_ids=self.control_settings.get('show_ids', True)
                            )

                            # 保存追踪数据和轨迹信息
                            if self.data_saver:
                                self.data_saver.add_tracking_data(self.frame_count, tracking_results['tracked_objects'])
                                                    
                                # 添加流量分析数据（每30帧更新一次）
                                if self.frame_count % 30 == 0 and self.area_counter:
                                    area_stats = self.area_counter.get_area_statistics()
                                    for area_id, area_info in area_stats.get('areas', {}).items():
                                        enter_count = area_info.get('enter_count', 0)
                                        exit_count = area_info.get('exit_count', 0)
                                        current_objects = area_info.get('current_objects', 0)
                                                            
                                        # 计算平均速度和密度
                                        avg_speed = 0.0
                                        density = 0.0
                                        if current_objects > 0 and self.tracker:
                                            # 简化的速度和密度计算
                                            avg_speed = 20.0  # 假设平均速度
                                            density = current_objects / 100.0  # 假设区域面积为100
                                                            
                                        self.data_saver.add_flow_analysis_data(
                                            self.frame_count, area_id, enter_count, 
                                            exit_count, avg_speed, density
                                        )

                            # 越线检测
                            if self.control_settings.get('crossing_enabled', True):
                                self.line_counter.update_tracking(tracking_results)

                            # 区域计数
                            if self.control_settings.get('area_enabled', True):
                                self.area_counter.update_tracking(tracking_results)

                    # 绘制计数线
                    if self.control_settings.get('crossing_enabled', True):
                        annotated_frame = self.line_counter.draw_lines(annotated_frame, show_counts=True)

                    # 绘制计数区域
                    if self.control_settings.get('area_enabled', True):
                        annotated_frame = self.area_counter.draw_areas(
                            annotated_frame,
                            show_counts=True,
                            enabled=True
                        )

                    # 发送帧信号
                    self.frame_ready.emit(annotated_frame)

                    # 准备极简的统计信息
                    current_time = time.strftime("%H:%M:%S")
                    current_fps = self.fps_calculator.get_fps()
                    
                    # 显示时间和FPS在同一行
                    stats_text = f"时间:{current_time} FPS:{current_fps:.1f}  "

                    # 核心追踪统计
                    if self.tracker:
                        try:
                            tracking_stats = self.tracker.get_statistics()
                            active_count = tracking_stats.get('active_objects', 0)
                            total_count = tracking_stats.get('total_tracked_ever', 0)
                            stats_text += f"追踪对象: {active_count}个活跃/{total_count}个总计\n"
                        except:
                            stats_text += "追踪对象: 暂无数据\n"

                    # 核心越线统计
                    if self.control_settings.get('crossing_enabled', True) and self.line_counter:
                        try:
                            crossing_stats = self.line_counter.get_line_statistics()
                            total_crossings = crossing_stats.get('total_crossings', 0)
                            stats_text += f"越线统计: {total_crossings}次总越线"
                            
                            # 显示主要线条统计
                            line_details = crossing_stats.get('lines', {})
                            if line_details:
                                main_line_count = next(iter(line_details.values())).get('total_count', 0) if line_details else 0
                                if len(line_details) > 1:
                                    stats_text += f" (主线{main_line_count}次)"
                            stats_text += "\n"
                        except:
                            stats_text += "越线统计: 暂无数据\n"

                    # 核心区域计数统计
                    if self.control_settings.get('area_enabled', True) and self.area_counter:
                        try:
                            area_stats = self.area_counter.get_area_statistics()
                            total_area_count = area_stats.get('total_all_count', 0)
                            stats_text += f"区域计数: {total_area_count}次总进入"
                            
                            # 显示主要区域统计
                            area_details = area_stats.get('areas', {})
                            if area_details:
                                main_area = next(iter(area_details.values())) if area_details else {}
                                current_objs = main_area.get('current_objects', 0)
                                if len(area_details) > 1 or current_objs > 0:
                                    stats_text += f" (当前{current_objs}个对象)"
                            stats_text += "\n"
                        except:
                            stats_text += "区域计数: 暂无数据\n"

                    # 系统状态
                    save_status = '启用' if self.data_saver and hasattr(self.data_saver, 'session_active') and self.data_saver.session_active else '未启用'
                    stats_text += f"保存: {save_status}"

                    # 发送统计信息信号
                    self.statistics_ready.emit(stats_text)

            except Exception as e:
                print(f"处理帧时出错: {e}")
                continue

            # 控制帧率
            time.sleep(0.03)  # 约30fps

        self.processing_finished.emit()


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self, user_info=None):
        super().__init__()
        self.user_info = user_info or {'role_name': 'user'}
        self.permissions = self._get_permissions()
        self.login_window = None
        self.init_system()
        self.init_ui()
        self.setup_connections()
        self.setup_video_processor()
        self.apply_permissions()

    def _get_permissions(self):
        """获取用户权限"""
        db = DatabaseManager()
        return db.get_user_permissions(self.user_info.get('role_name', 'user'))

    def apply_permissions(self):
        """根据权限控制UI元素"""
        role = self.user_info.get('role_name', 'user')
        username = self.user_info.get('username', 'Unknown')
        self.setWindowTitle(f"YOLOv8 交通检测系统 - {username} ({role})")

        if not self.permissions.get('can_load_video', True):
            self.control_panel.load_video_btn.setEnabled(False)

        if not self.permissions.get('can_draw_lines', True):
            self.control_panel.add_line_btn.setEnabled(False)
            self.control_panel.clear_lines_btn.setEnabled(False)

        if not self.permissions.get('can_draw_areas', True):
            self.control_panel.add_area_btn.setEnabled(False)
            self.control_panel.clear_areas_btn.setEnabled(False)

        if not self.permissions.get('can_export_data', True):
            self.control_panel.view_files_btn.setEnabled(False)

        if not self.permissions.get('can_generate_heatmaps', True):
            for action in self.menuBar().findChildren(QMenu):
                if action.title() == '数据分析':
                    for act in action.actions():
                        act.setEnabled(False)
                    break

        if not self.permissions.get('can_manage_users', True):
            for action in self.menuBar().findChildren(QMenu):
                if action.title() == '系统':
                    for act in action.actions():
                        if '用户' in act.text():
                            act.setEnabled(False)
                    break

        if not self.permissions.get('can_change_settings', True):
            self.control_panel.model_combo.setEnabled(False)
            self.control_panel.device_combo.setEnabled(False)

    def logout(self):
        """退出登录，返回登录界面"""
        reply = QMessageBox.question(self, "确认退出登录",
                                   "确定要退出登录吗？",
                                   QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.close()
            self.login_window = LoginWindow()
            self.login_window.show()

    def quit_application(self):
        """退出整个应用程序"""
        reply = QMessageBox.question(self, "确认退出",
                                     "确定要退出系统吗？",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            QApplication.quit()

    def closeEvent(self, event):
        """重写关闭事件，阻止直接退出"""
        event.ignore()
        self.hide()

    def init_system(self):
        """初始化系统组件"""
        self.detector = YOLODetector()
        self.tracker = MultiObjectTracker()
        self.line_counter = LineCrossingCounter()
        self.area_counter = AreaCounter()
        self.analyzer = TrafficAnalyzer()
        self.exporter = DataExporter()
        self.data_saver = AutoDataSaver()

        self.video_capture = None
        self.video_thread = None
        self.video_processor = None
        self.is_processing = False
        self.frame_count = 0

    def setup_video_processor(self):
        """设置视频处理器和线程"""
        # 创建视频处理器
        self.video_processor = VideoProcessor()
        self.video_processor.set_components(self.detector, self.tracker, self.line_counter, self.area_counter,
                                            self.data_saver)

        # 连接信号
        self.video_processor.frame_ready.connect(self.update_display_safe)
        self.video_processor.statistics_ready.connect(self.update_statistics_safe)
        self.video_processor.processing_finished.connect(self.on_processing_finished)

        # 创建线程
        self.video_thread = QThread()
        self.video_processor.moveToThread(self.video_thread)

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle("YOLOv8 交通检测系统")
        
        self.setGeometry(100, 100, 1400, 900)
        self.setMinimumSize(1200, 800)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_splitter = QSplitter(Qt.Horizontal)

        self.video_display = VideoDisplayWidget()
        self.video_display.line_drawn.connect(self.on_line_drawn)
        self.video_display.area_drawn.connect(self.on_area_drawn)

        self.statistics_widget = StatisticsWidget()

        left_layout = QVBoxLayout()
        left_layout.addWidget(self.video_display, 7)
        left_layout.addWidget(self.statistics_widget, 3)

        left_container = QWidget()
        left_container.setLayout(left_layout)

        self.control_panel = ControlPanelWidget()

        main_splitter.addWidget(left_container)
        main_splitter.addWidget(self.control_panel)

        main_splitter.setStretchFactor(0, 7)
        main_splitter.setStretchFactor(1, 3)

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(5, 5, 5, 5)
        main_layout.addWidget(main_splitter)

        central_widget.setLayout(main_layout)

        self.create_menu_bar()
        self.statusBar().showMessage("系统就绪")

    def resizeEvent(self, event):
        super().resizeEvent(event)

    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()

        file_menu = menubar.addMenu('文件')

        load_video_action = QAction('加载视频文件', self)
        load_video_action.triggered.connect(self.load_video)
        file_menu.addAction(load_video_action)

        load_camera_action = QAction('开启摄像头', self)
        load_camera_action.triggered.connect(self.start_camera)
        file_menu.addAction(load_camera_action)

        file_menu.addSeparator()

        export_action = QAction('导出数据', self)
        export_action.triggered.connect(self.export_data)
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        self.logout_action = QAction('退出登录', self)
        self.logout_action.triggered.connect(self.logout)
        file_menu.addAction(self.logout_action)

        exit_action = QAction('退出系统', self)
        exit_action.triggered.connect(self.quit_application)
        file_menu.addAction(exit_action)

        system_menu = menubar.addMenu('系统')

        user_mgmt_action = QAction('用户管理', self)
        user_mgmt_action.triggered.connect(self.show_user_management)
        system_menu.addAction(user_mgmt_action)

        help_menu = menubar.addMenu('帮助')
                
        about_action = QAction('关于', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
                
        analysis_menu = menubar.addMenu('数据分析')
                
        heatmap_action = QAction('生成基础热力图', self)
        heatmap_action.triggered.connect(self.generate_heatmaps)
        analysis_menu.addAction(heatmap_action)
        
        advanced_heatmap_action = QAction('生成高级热力图', self)
        advanced_heatmap_action.triggered.connect(self.generate_advanced_heatmaps)
        analysis_menu.addAction(advanced_heatmap_action)
                
        stats_action = QAction('数据统计报告', self)
        stats_action.triggered.connect(self.show_statistics)
        analysis_menu.addAction(stats_action)

    def show_user_management(self):
        """显示用户管理对话框"""
        if not self.permissions.get('can_manage_users', False):
            QMessageBox.warning(self, "权限不足", "您没有权限访问用户管理功能")
            return
        dialog = UserManagementDialog(self)
        dialog.exec_()

    def setup_connections(self):
        """设置信号连接"""
        # 控制按钮连接
        self.control_panel.load_video_btn.clicked.connect(self.load_video)
        self.control_panel.load_camera_btn.clicked.connect(self.start_camera)
        self.control_panel.start_btn.clicked.connect(self.start_detection)  # 新增开始按钮连接
        self.control_panel.stop_btn.clicked.connect(self.stop_processing)

        # 参数滑块连接
        self.control_panel.conf_slider.valueChanged.connect(self.update_confidence)
        self.control_panel.iou_slider.valueChanged.connect(self.update_iou)

        # 越线检测按钮连接
        self.control_panel.add_line_btn.clicked.connect(self.add_counting_line)
        self.control_panel.clear_lines_btn.clicked.connect(self.clear_counting_lines)
        self.control_panel.reset_counts_btn.clicked.connect(self.reset_counts)

        # 模型选择连接
        self.control_panel.model_combo.currentTextChanged.connect(self.change_model)
        self.control_panel.device_combo.currentTextChanged.connect(self.change_device)

        # 设置变更连接
        self.control_panel.tracking_enabled.stateChanged.connect(self.update_processor_settings)
        self.control_panel.show_ids.stateChanged.connect(self.update_processor_settings)
        self.control_panel.crossing_enabled.stateChanged.connect(self.update_processor_settings)
        self.control_panel.area_enabled.stateChanged.connect(self.update_processor_settings)

        # 区域计数按钮连接
        self.control_panel.add_area_btn.clicked.connect(self.add_rectangle_counting_area)
        self.control_panel.clear_areas_btn.clicked.connect(self.clear_counting_areas)
        self.control_panel.reset_area_counts_btn.clicked.connect(self.reset_area_counts)

        # 数据保存按钮连接
        self.control_panel.view_files_btn.clicked.connect(self.view_saved_files)

    def load_video(self):
        """加载视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm)"
        )

        if file_path:
            self.stop_processing()  # 停止当前处理

            # 加载视频文件
            self.video_capture = cv2.VideoCapture(file_path)
            if self.video_capture.isOpened():
                # 显示第一帧
                ret, frame = self.video_capture.read()
                if ret:
                    self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 重置到第一帧
                    # 显示静态帧
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb_frame.shape

                    # 设置视频帧信息用于坐标转换
                    self.video_display.set_video_frame_info(w, h)

                    bytes_per_line = ch * w
                    qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
                    scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
                        self.video_display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                    )
                    self.video_display.setPixmap(scaled_pixmap)

                # 启用开始按钮
                self.control_panel.start_btn.setEnabled(True)
                self.statusBar().showMessage(f"已加载视频: {Path(file_path).name}，点击'开始检测'按钮开始处理")
            else:
                QMessageBox.warning(self, "错误", "无法打开视频文件")

    def start_camera(self):
        """开启摄像头"""
        self.stop_processing()
        self.video_capture = cv2.VideoCapture(0)
        if self.video_capture.isOpened():
            # 显示第一帧
            ret, frame = self.video_capture.read()
            if ret:
                # 显示静态帧
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape

                # 设置视频帧信息用于坐标转换
                self.video_display.set_video_frame_info(w, h)

                bytes_per_line = ch * w
                qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
                scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
                    self.video_display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self.video_display.setPixmap(scaled_pixmap)

            # 启用开始按钮
            self.control_panel.start_btn.setEnabled(True)
            self.statusBar().showMessage("摄像头已开启，点击'开始检测'按钮开始处理")
        else:
            QMessageBox.warning(self, "错误", "无法打开摄像头")

    def start_detection(self):
        """开始检测处理"""
        if self.video_capture and self.video_capture.isOpened():
            self.start_processing()
            # 禁用开始按钮，启用停止按钮
            self.control_panel.start_btn.setEnabled(False)
            self.control_panel.stop_btn.setEnabled(True)
            self.statusBar().showMessage("正在进行检测处理...")
        else:
            QMessageBox.warning(self, "错误", "请先加载视频文件或开启摄像头")

    def start_processing(self):
        """开始视频处理"""
        if not self.is_processing and self.video_capture:
            self.is_processing = True

            # 开始数据保存会话
            if self.data_saver:
                session_id = self.data_saver.start_session()
                self.update_data_save_status(f"正在保存数据 (会话: {session_id})", True)

            # 设置视频源和设置
            self.video_processor.set_video_source(self.video_capture)
            self.update_processor_settings()

            # 启动线程
            if not self.video_thread.isRunning():
                self.video_thread.started.connect(self.video_processor.start_processing)
                self.video_thread.start()
            else:
                self.video_processor.start_processing()

    def stop_processing(self):
        """停止视频处理"""
        if self.is_processing:
            self.is_processing = False

            # 停止数据保存会话
            if self.data_saver:
                self.data_saver.stop_session()
                saved_files = self.data_saver.get_saved_files()
                file_count = len(saved_files)
                self.update_data_save_status(f"数据保存完成 (共{file_count}个文件)", True)

            # 停止处理器
            if self.video_processor:
                self.video_processor.stop_processing()

            # 停止线程
            if self.video_thread and self.video_thread.isRunning():
                self.video_thread.quit()
                self.video_thread.wait()

        # 重置按钮状态
        if hasattr(self, 'control_panel'):
            if self.video_capture and self.video_capture.isOpened():
                # 如果有视频源，启用开始按钮
                self.control_panel.start_btn.setEnabled(True)
            else:
                # 如果没有视频源，禁用开始按钮
                self.control_panel.start_btn.setEnabled(False)

                # 更新数据保存状态
                if hasattr(self, 'data_saver'):
                    self.update_data_save_status("未开始检测", False)

                # 释放视频源
                if self.video_capture:
                    self.video_capture.release()
                    self.video_capture = None

                # 清空显示
                self.video_display.clear()
                self.video_display.setText("请加载视频文件或开启摄像头")

        self.statusBar().showMessage("已停止处理")

    def update_processor_settings(self):
        """更新处理器设置"""
        if self.video_processor:
            settings = {
                'tracking_enabled': self.control_panel.tracking_enabled.isChecked(),
                'show_ids': self.control_panel.show_ids.isChecked(),
                'crossing_enabled': self.control_panel.crossing_enabled.isChecked(),
                'area_enabled': self.control_panel.area_enabled.isChecked()
            }
            self.video_processor.update_settings(settings)

    @pyqtSlot(np.ndarray)
    def update_display_safe(self, frame):
        """线程安全的显示更新"""
        if frame is not None:
            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                bytes_per_line = ch * w
                qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)

                # 设置视频帧信息用于坐标转换
                self.video_display.set_video_frame_info(w, h)

                # 创建QPixmap并进行缩放，保持宽高比
                pixmap = QPixmap.fromImage(qt_image)

                # 获取当前显示区域大小
                display_size = self.video_display.size()

                # 缩放图像以适应显示区域，保持宽高比
                scaled_pixmap = pixmap.scaled(
                    display_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )

                # 设置到显示控件
                self.video_display.setPixmap(scaled_pixmap)

            except Exception as e:
                print(f"显示更新错误: {e}")

    @pyqtSlot(str)
    def update_statistics_safe(self, stats_text):
        """线程安全的统计更新"""
        try:
            self.statistics_widget.update_statistics(stats_text)
        except Exception as e:
            print(f"统计更新错误: {e}")

    @pyqtSlot()
    def on_processing_finished(self):
        """处理完成回调"""
        self.is_processing = False

        # 更新按钮状态
        if self.video_capture and self.video_capture.isOpened():
            self.control_panel.start_btn.setEnabled(True)
        else:
            self.control_panel.start_btn.setEnabled(False)

        self.statusBar().showMessage("视频处理完成")

    def update_confidence(self, value):
        """更新置信度阈值"""
        confidence = value / 100.0
        self.control_panel.conf_label.setText(f"{confidence:.2f}")
        self.detector.set_parameters(confidence=confidence)

    def update_iou(self, value):
        """更新IoU阈值"""
        iou = value / 100.0
        self.control_panel.iou_label.setText(f"{iou:.2f}")
        self.detector.set_parameters(iou_threshold=iou)

    def change_model(self, model_name):
        """更换模型"""
        self.detector.model_path = model_name
        if self.detector.load_model():
            self.statusBar().showMessage(f"已切换到模型: {model_name}")
        else:
            QMessageBox.warning(self, "错误", f"无法加载模型: {model_name}")

    def change_device(self, device):
        """更换设备"""
        # 转换中文设备名称到英文
        device_map = {
            'auto': 'auto',
            'cpu': 'cpu',
            'cuda': 'cuda'
        }

        device_key = device_map.get(device, device)

        if self.detector.set_device(device_key):
            device_info = self.detector.get_device_info()
            self.statusBar().showMessage(f"设备已切换到: {device_info['current_device']}")
        else:
            QMessageBox.warning(self, "错误", f"无法切换到设备: {device}")

    def add_counting_line(self):
        """添加计数线"""
        # 启用线条绘制模式
        self.video_display.enable_line_drawing(True)
        self.statusBar().showMessage("请在视频画面上点击两个点来绘制计数线")
        QMessageBox.information(self, "提示", "请在视频画面上点击两个点来绘制计数线")

    @pyqtSlot(tuple, tuple)
    def on_line_drawn(self, start_point, end_point):
        """处理绘制的线条"""
        try:
            print(f"原始控件坐标 - 起点: {self.video_display.line_start}, 终点: {self.video_display.line_end}")
            print(f"转换后帧坐标 - 起点: {start_point}, 终点: {end_point}")
            
            # 计算线条ID
            line_id = f"line_{len(self.line_counter.counting_lines) + 1}"

            # 添加计数线
            success = self.line_counter.add_line(line_id, start_point, end_point)

            if success:
                self.statusBar().showMessage(f"已添加计数线: {line_id}")
                QMessageBox.information(self, "成功", f"已添加计数线: {line_id}")

                # 更新处理器设置
                self.update_processor_settings()
            else:
                self.statusBar().showMessage("添加计数线失败")
                QMessageBox.warning(self, "错误", "添加计数线失败")

        except Exception as e:
            error_msg = f"添加计数线时出错: {str(e)}"
            self.statusBar().showMessage(error_msg)
            QMessageBox.critical(self, "错误", error_msg)
            print(f"Line drawing error: {e}")

    def clear_counting_lines(self):
        """清除所有计数线"""
        try:
            self.line_counter.counting_lines.clear()
            self.statusBar().showMessage("已清除所有计数线")
            QMessageBox.information(self, "成功", "已清除所有计数线")
        except Exception as e:
            error_msg = f"清除计数线时出错: {str(e)}"
            self.statusBar().showMessage(error_msg)
            QMessageBox.warning(self, "错误", error_msg)

    def reset_counts(self):
        """重置计数"""
        try:
            self.line_counter.reset()
            self.statusBar().showMessage("已重置所有计数")
            QMessageBox.information(self, "成功", "已重置所有计数")
        except Exception as e:
            error_msg = f"重置计数时出错: {str(e)}"
            self.statusBar().showMessage(error_msg)
            QMessageBox.warning(self, "错误", error_msg)

    def add_rectangle_counting_area(self):
        """添加计数区域（画框模式）"""
        # 启用矩形绘制模式
        self.video_display.enable_rectangle_drawing(True)
        self.statusBar().showMessage("请在视频画面上拖拽绘制矩形计数区域")
        QMessageBox.information(self, "提示", "请在视频画面上拖拽绘制矩形计数区域")

    @pyqtSlot(list)
    def on_area_drawn(self, points):
        """处理绘制的区域"""
        try:
            print(f"原始控件坐标点: {self.video_display.area_points}")
            print(f"转换后帧坐标点: {points}")
            
            # 计算区域 ID
            area_id = f"area_{len(self.area_counter.counting_areas) + 1}"

            # 获取计数模式
            mode_map = {
                '进入计数': 'enter',
                '离开计数': 'exit',
                '双向计数': 'both'
            }
            mode_text = self.control_panel.area_mode_combo.currentText()
            count_mode = mode_map.get(mode_text, 'enter')

            # 添加计数区域
            success = self.area_counter.add_area(area_id, points, count_mode)

            if success:
                self.statusBar().showMessage(f"已添加计数区域: {area_id}")
                QMessageBox.information(self, "成功", f"已添加计数区域: {area_id}")

                # 更新处理器设置
                self.update_processor_settings()
            else:
                self.statusBar().showMessage("添加计数区域失败")
                QMessageBox.warning(self, "错误", "添加计数区域失败")

        except Exception as e:
            error_msg = f"添加计数区域时出错: {str(e)}"
            self.statusBar().showMessage(error_msg)
            QMessageBox.critical(self, "错误", error_msg)
            print(f"Area drawing error: {e}")

    def clear_counting_areas(self):
        """清除所有计数区域"""
        try:
            self.area_counter.counting_areas.clear()

            # 强制更新处理器设置以反映清除操作
            self.update_processor_settings()

            self.statusBar().showMessage("已清除所有计数区域")
            QMessageBox.information(self, "成功", "已清除所有计数区域")
        except Exception as e:
            error_msg = f"清除计数区域时出错: {str(e)}"
            self.statusBar().showMessage(error_msg)
            QMessageBox.warning(self, "错误", error_msg)

    def reset_area_counts(self):
        """重置区域计数"""
        try:
            self.area_counter.reset()
            self.statusBar().showMessage("已重置所有区域计数")
            QMessageBox.information(self, "成功", "已重置所有区域计数")
        except Exception as e:
            error_msg = f"重置区域计数时出错: {str(e)}"
            self.statusBar().showMessage(error_msg)
            QMessageBox.warning(self, "错误", error_msg)

    def export_data(self):
        """导出数据"""
        format_type = self.control_panel.export_format.currentText().lower()

        try:
            # 获取当前数据
            tracking_results = self.tracker.get_statistics() if self.tracker else {}
            crossing_results = self.line_counter.get_line_statistics() if self.line_counter else {}
            area_results = self.area_counter.get_area_statistics() if self.area_counter else {}

            # 合并所有结果
            combined_results = {
                'tracking': tracking_results,
                'line_crossing': crossing_results,
                'area_counting': area_results
            }

            # 导出综合报告
            filepath = self.exporter.export_comprehensive_report(
                [], tracking_results, combined_results, format_type
            )

            if filepath:
                QMessageBox.information(self, "导出成功", f"数据已导出到: {filepath}")
            else:
                QMessageBox.warning(self, "导出失败", "数据导出失败")

        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出过程中发生错误: {str(e)}")

    def view_saved_files(self):
        """查看保存的文件"""
        if self.data_saver:
            saved_files = self.data_saver.get_saved_files()
            if saved_files:
                file_list = "\n".join([os.path.basename(f) for f in saved_files])
                QMessageBox.information(self, "已保存的文件", f"保存的数据文件:\n\n{file_list}")

                # 询问是否打开保存目录
                reply = QMessageBox.question(self, "打开目录", "是否打开保存目录?",
                                             QMessageBox.Yes | QMessageBox.No)
                if reply == QMessageBox.Yes:
                    try:

                        save_dir = self.data_saver.output_dir

                        # 确保目录存在
                        if os.path.exists(save_dir):
                            if platform.system() == "Windows":
                                # 使用 Popen 非阻塞调用
                                subprocess.Popen(f'explorer "{save_dir}"', shell=True)
                            elif platform.system() == "Darwin":  # macOS
                                subprocess.Popen(['open', save_dir])
                            else:  # Linux
                                subprocess.Popen(['xdg-open', save_dir])
                        else:
                            QMessageBox.warning(self, "错误", f"保存目录不存在: {save_dir}")
                    except Exception as e:
                        QMessageBox.warning(self, "错误", f"无法打开保存目录: {str(e)}")
            else:
                QMessageBox.information(self, "提示", "当前没有保存的数据文件")
        else:
            QMessageBox.warning(self, "错误", "数据保存器未初始化")

    def update_data_save_status(self, status_text: str, enable_view_btn: bool = True):
        """更新数据保存状态显示"""
        if hasattr(self.control_panel, 'save_status'):
            self.control_panel.save_status.setText(status_text)
            if hasattr(self.control_panel, 'view_files_btn'):
                self.control_panel.view_files_btn.setEnabled(enable_view_btn)

    def show_about(self):
        """显示关于对话框"""
        QMessageBox.about(self, "关于",
                          "YOLOv8 交通检测系统\n\n"
                          "基于PyQt5和YOLOv8的智能交通分析系统\n"
                          "支持目标检测、多目标追踪、越线计数等功能\n\n"
                          "版本: 1.1.1")

    def show_statistics(self):
        """显示数据统计报告"""
        # 这里可以实现详细的统计报告功能
        QMessageBox.information(self, "数据统计", "此功能将在后续版本中实现")
    
    def generate_heatmaps(self):
        """生成热力图（基础版本）"""
        try:
            # 导入热力图可视化器
            from utils.heatmap_visualizer import HeatmapVisualizer
            
            # 创建热力图可视化器
            visualizer = HeatmapVisualizer()
            
            # 查找最新的CSV文件
            data_dir = Path("saved_data")
            if not data_dir.exists():
                QMessageBox.warning(self, "警告", "未找到数据目录 saved_data")
                return
            
            # 查找所有CSV文件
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
            
            if not csv_files:
                QMessageBox.warning(self, "警告", "未找到任何CSV数据文件")
                return
            
            # 询问用户选择要生成的热力图类型
            items = ["全部热力图"]
            if 'detection' in csv_files:
                items.append("检测数据热力图")
            if 'tracking' in csv_files:
                items.append("追踪数据热力图")
            if 'crossing' in csv_files:
                items.append("越线数据热力图")
            if 'area' in csv_files:
                items.append("区域计数热力图")
            
            item, ok = QInputDialog.getItem(self, "选择热力图类型", "请选择要生成的热力图类型:", items, 0, False)
            
            if ok and item:
                self.statusBar().showMessage("正在生成热力图，请稍候...")
                QApplication.processEvents()  # 更新界面
                
                generated_files = []
                
                try:
                    if item == "全部热力图":
                        # 生成所有类型的热力图
                        generated_files = visualizer.generate_comprehensive_report(csv_files)
                    elif item == "检测数据热力图" and 'detection' in csv_files:
                        file_path = visualizer.create_detection_heatmap(csv_files['detection'])
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "追踪数据热力图" and 'tracking' in csv_files:
                        file_path = visualizer.create_tracking_heatmap(csv_files['tracking'])
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "越线数据热力图" and 'crossing' in csv_files:
                        file_path = visualizer.create_crossing_heatmap(csv_files['crossing'])
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "区域计数热力图" and 'area' in csv_files:
                        file_path = visualizer.create_area_heatmap(csv_files['area'])
                        if file_path:
                            generated_files.append(file_path)
                    
                    if generated_files:
                        # 显示生成结果
                        file_list = "\n".join([f"• {Path(f).name}" for f in generated_files])
                        QMessageBox.information(
                            self, 
                            "热力图生成完成", 
                            f"已成功生成以下热力图文件:\n{file_list}\n\n文件保存在程序目录下"
                        )
                        self.statusBar().showMessage(f"热力图生成完成，共生成 {len(generated_files)} 个文件")
                    else:
                        QMessageBox.warning(self, "警告", "未能生成任何热力图文件")
                        self.statusBar().showMessage("热力图生成失败")
                        
                except Exception as e:
                    QMessageBox.critical(self, "错误", f"生成热力图时发生错误:\n{str(e)}")
                    self.statusBar().showMessage("热力图生成失败")
                    
        except ImportError as e:
            QMessageBox.critical(self, "错误", f"无法导入热力图模块:\n{str(e)}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"生成热力图时发生未知错误:\n{str(e)}")
    
    def generate_advanced_heatmaps(self):
        """生成高级热力图（包含轨迹分析和车流量热力）"""
        try:
            # 导入高级热力图可视化器
            from utils.advanced_heatmap import AdvancedHeatmapVisualizer
            
            # 创建高级热力图可视化器
            visualizer = AdvancedHeatmapVisualizer()
            
            # 查找所有CSV文件
            data_dir = Path("saved_data")
            if not data_dir.exists():
                QMessageBox.warning(self, "警告", "未找到数据目录 saved_data")
                return
            
            # 收集所有可用的文件
            trajectory_files = []
            flow_files = []
            
            for csv_file in data_dir.glob("*.csv"):
                if "轨迹数据" in csv_file.name:
                    trajectory_files.append(csv_file.name)
                elif "流量分析" in csv_file.name:
                    flow_files.append(csv_file.name)
            
            if not trajectory_files and not flow_files:
                QMessageBox.warning(self, "警告", "未找到轨迹数据或流量分析文件\n请先运行检测并积累足够的数据")
                return
            
            # 让用户选择文件
            selected_trajectory = None
            selected_flow = None
            
            # 选择轨迹文件
            if trajectory_files:
                trajectory_choice, ok1 = QInputDialog.getItem(
                    self, 
                    "选择轨迹数据文件", 
                    "请选择用于生成轨迹热力图的文件:", 
                    trajectory_files, 
                    0, 
                    False
                )
                if ok1 and trajectory_choice:
                    selected_trajectory = trajectory_choice
            
            # 选择流量分析文件
            if flow_files:
                flow_choice, ok2 = QInputDialog.getItem(
                    self, 
                    "选择流量分析文件", 
                    "请选择用于生成车流量热力图的文件:", 
                    flow_files, 
                    0, 
                    False
                )
                if ok2 and flow_choice:
                    selected_flow = flow_choice
            
            # 如果都没有选择，直接返回
            if not selected_trajectory and not selected_flow:
                QMessageBox.information(self, "提示", "未选择任何文件，取消生成操作")
                return
            
            # 询问用户选择要生成的高级热力图类型
            items = []
            if selected_trajectory:
                items.extend(["车辆轨迹热力图(标准版)", "车辆轨迹热力图(轻量版)"])
            if selected_flow:
                items.extend(["区域车流量热力图(标准版)", "区域车流量热力图(轻量版)"])
            if selected_trajectory and selected_flow:
                items.append("综合交通分析报告")
            
            if len(items) == 1:
                # 只有一种选择，直接使用
                item = items[0]
                ok = True
            else:
                item, ok = QInputDialog.getItem(
                    self, 
                    "选择高级热力图类型", 
                    "请选择要生成的高级热力图类型:", 
                    items, 
                    0, 
                    False
                )
            
            if ok and item:
                self.statusBar().showMessage("正在生成高级热力图，请稍候...")
                QApplication.processEvents()  # 更新界面
                
                generated_files = []
                
                try:
                    if item == "车辆轨迹热力图(标准版)" and selected_trajectory:
                        file_path = visualizer.create_trajectory_heatmap(selected_trajectory)
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "车辆轨迹热力图(轻量版)" and selected_trajectory:
                        # 使用轻量级生成器
                        from lightweight_heatmap import LightweightHeatmapGenerator
                        light_generator = LightweightHeatmapGenerator()
                        file_path = light_generator.generate_lightweight_trajectory_map(selected_trajectory)
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "区域车流量热力图(标准版)" and selected_flow:
                        file_path = visualizer.create_flow_heatmap(selected_flow)
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "区域车流量热力图(轻量版)" and selected_flow:
                        # 使用轻量级生成器
                        from lightweight_heatmap import LightweightHeatmapGenerator
                        light_generator = LightweightHeatmapGenerator()
                        file_path = light_generator.generate_lightweight_flow_map(selected_flow)
                        if file_path:
                            generated_files.append(file_path)
                    elif item == "综合交通分析报告" and selected_trajectory and selected_flow:
                        generated_files = visualizer.create_comprehensive_analysis(selected_trajectory, selected_flow)
                    
                    if generated_files:
                        # 显示生成结果
                        file_list = "\n".join([f"• {Path(f).name}" for f in generated_files])
                        QMessageBox.information(
                            self, 
                            "高级热力图生成完成", 
                            f"使用的源文件:\n轨迹文件: {selected_trajectory or '无'}\n流量文件: {selected_flow or '无'}\n\n已成功生成以下高级热力图文件:\n{file_list}\n\n文件保存在程序目录下"
                        )
                        self.statusBar().showMessage(f"高级热力图生成完成，共生成 {len(generated_files)} 个文件")
                    else:
                        QMessageBox.warning(self, "警告", "未能生成任何高级热力图文件\n请检查数据文件是否包含有效数据")
                        self.statusBar().showMessage("高级热力图生成失败")
                        
                except Exception as e:
                    QMessageBox.critical(self, "错误", f"生成高级热力图时发生错误:\n{str(e)}")
                    self.statusBar().showMessage("高级热力图生成失败")
                    
        except ImportError as e:
            QMessageBox.critical(self, "错误", f"无法导入高级热力图模块:\n{str(e)}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"生成高级热力图时发生未知错误:\n{str(e)}")


def main():
    """主函数"""
    app = QApplication(sys.argv)

    # 设置应用程序信息
    app.setApplicationName("YOLOv8交通检测系统")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("AI Vision Lab")

    font = QFont()
    font.setFamily("Microsoft YaHei")
    font.setPointSize(9)
    font.setWeight(QFont.Normal)
    app.setFont(font)

    app.setStyle("Fusion")

    login_window = LoginWindow()
    login_window.show()

    main_window = None

    def on_login_success(user_info):
        global main_window
        main_window = MainWindow(user_info)
        main_window.show()
        login_window.close()

    def on_main_window_closed():
        global main_window, login_window
        main_window = None
        login_window = LoginWindow()
        login_window.show()

    login_window.login_success.connect(on_login_success)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

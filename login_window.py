"""
登录界面模块
"""

from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import sys
import os

sys.path.insert(0, r'F:\x64\python_packages')

from utils.database import DatabaseManager


class LoginWindow(QWidget):
    login_success = pyqtSignal(dict)
    
    def __init__(self):
        super().__init__()
        self.db_manager = DatabaseManager()
        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("YOLOv8 交通检测系统 - 登录")
        self.setFixedSize(500, 400)
        self.setWindowFlags(Qt.Window | Qt.WindowCloseButtonHint)
        
        self.setStyleSheet("""
            QWidget {
                background-color: #f5f5f5;
                font-family: 'Microsoft YaHei', sans-serif;
            }
        """)
        
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        header_widget = QWidget()
        header_widget.setStyleSheet("background-color: #2c3e50;")
        header_layout = QVBoxLayout()
        header_layout.setContentsMargins(20, 30, 20, 30)
        
        title_label = QLabel("YOLOv8 智能交通检测系统")
        title_label.setStyleSheet("""
            color: white;
            font-size: 22px;
            font-weight: bold;
        """)
        title_label.setAlignment(Qt.AlignCenter)
        
        subtitle_label = QLabel("用户登录")
        subtitle_label.setStyleSheet("""
            color: #ecf0f1;
            font-size: 14px;
            margin-top: 5px;
        """)
        subtitle_label.setAlignment(Qt.AlignCenter)
        
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        header_widget.setLayout(header_layout)
        
        form_widget = QWidget()
        form_layout = QVBoxLayout()
        form_layout.setContentsMargins(40, 30, 40, 20)
        form_layout.setSpacing(15)
        
        username_layout = QHBoxLayout()
        username_label = QLabel("用户名:")
        username_label.setStyleSheet("font-size: 14px; min-width: 70px;")
        self.username_input = QLineEdit()
        self.username_input.setPlaceholderText("请输入用户名")
        self.username_input.setMinimumHeight(40)
        self.username_input.setStyleSheet("""
            QLineEdit {
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 14px;
            }
            QLineEdit:focus {
                border: 1px solid #3498db;
            }
        """)
        username_layout.addWidget(username_label)
        username_layout.addWidget(self.username_input)
        
        password_layout = QHBoxLayout()
        password_label = QLabel("密码:")
        password_label.setStyleSheet("font-size: 14px; min-width: 70px;")
        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("请输入密码")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setMinimumHeight(40)
        self.password_input.setStyleSheet("""
            QLineEdit {
                border: 1px solid #bdc3c7;
                border-radius: 4px;
                padding: 8px 12px;
                font-size: 14px;
            }
            QLineEdit:focus {
                border: 1px solid #3498db;
            }
        """)
        self.password_input.returnPressed.connect(self.do_login)
        password_layout.addWidget(password_label)
        password_layout.addWidget(self.password_input)
        
        self.remember_me = QCheckBox("记住用户名")
        self.remember_me.setStyleSheet("font-size: 13px;")
        
        self.login_btn = QPushButton("登 录")
        self.login_btn.setMinimumHeight(45)
        self.login_btn.setCursor(Qt.PointingHandCursor)
        self.login_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
        """)
        self.login_btn.clicked.connect(self.do_login)
        
        self.register_btn = QPushButton("注 册")
        self.register_btn.setMinimumHeight(40)
        self.register_btn.setCursor(Qt.PointingHandCursor)
        self.register_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        self.register_btn.clicked.connect(self.show_register_dialog)
        
        self.forgot_btn = QPushButton("忘记密码？联系管理员")
        self.forgot_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #7f8c8d;
                border: none;
                font-size: 12px;
            }
            QPushButton:hover {
                color: #3498db;
            }
        """)
        
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.login_btn)
        
        form_layout.addLayout(username_layout)
        form_layout.addLayout(password_layout)
        form_layout.addWidget(self.remember_me)
        form_layout.addLayout(button_layout)
        form_layout.addWidget(self.register_btn)
        form_layout.addWidget(self.forgot_btn, 0, Qt.AlignRight)
        
        form_widget.setLayout(form_layout)
        
        footer_widget = QWidget()
        footer_widget.setStyleSheet("background-color: #ecf0f1;")
        footer_layout = QVBoxLayout()
        footer_layout.setContentsMargins(20, 10, 20, 10)
        
        version_label = QLabel("版本 1.2.0 | © 2026 潍坊科技学院毕业设计")
        version_label.setStyleSheet("color: #7f8c8d; font-size: 19px;")
        version_label.setAlignment(Qt.AlignCenter)
        
        footer_layout.addWidget(version_label)
        footer_widget.setLayout(footer_layout)
        
        main_layout.addWidget(header_widget)
        main_layout.addWidget(form_widget)
        main_layout.addWidget(footer_widget)
        
        self.setLayout(main_layout)
        
        self._load_remembered_username()
    
    def _load_remembered_username(self):
        config_path = os.path.join(os.path.expanduser("~"), ".traffic_login")
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    username = f.read().strip()
                    if username:
                        self.username_input.setText(username)
                        self.remember_me.setChecked(True)
            except:
                pass
    
    def _save_username(self, username: str):
        config_path = os.path.join(os.path.expanduser("~"), ".traffic_login")
        try:
            if self.remember_me.isChecked():
                with open(config_path, 'w') as f:
                    f.write(username)
            else:
                if os.path.exists(config_path):
                    os.remove(config_path)
        except:
            pass
    
    def do_login(self):
        username = self.username_input.text().strip()
        password = self.password_input.text()

        if not username:
            self._show_message("请输入用户名", "warning")
            return

        if not password:
            self._show_message("请输入密码", "warning")
            return

        if not self.db_manager.is_available():
            self._show_message("数据库连接失败，请检查MySQL服务是否启动", "error")
            return

        self.login_btn.setEnabled(False)
        self.login_btn.setText("登录中...")

        try:
            result = self.db_manager.verify_user(username, password)
        except Exception as e:
            result = {'success': False, 'message': f'登录失败: {str(e)}'}

        self.login_btn.setEnabled(True)
        self.login_btn.setText("登 录")

        if result['success']:
            self._save_username(username)
            self.login_success.emit(result)
            self.close()
        else:
            self._show_message(result.get('message', '登录失败'), "error")
    
    def _show_message(self, message: str, msg_type: str = "info"):
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("提示")
        msg_box.setText(message)

        if msg_type == "error":
            msg_box.setIcon(QMessageBox.Warning)
        elif msg_type == "warning":
            msg_box.setIcon(QMessageBox.Warning)
        else:
            msg_box.setIcon(QMessageBox.Information)

        ok_btn = msg_box.addButton(QMessageBox.Ok)
        ok_btn.setText("确定")

        msg_box.exec_()
    
    def show_register_dialog(self):
        dialog = RegisterDialog(self)
        dialog.exec_()


class RegisterDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = DatabaseManager()
        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("用户注册")
        self.setFixedSize(400, 300)
        self.setWindowFlags(Qt.Dialog | Qt.WindowCloseButtonHint)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #f5f5f5;
                font-family: 'Microsoft YaHei', sans-serif;
            }
        """)
        
        layout = QVBoxLayout()
        layout.setContentsMargins(30, 30, 30, 20)
        layout.setSpacing(15)
        
        title = QLabel("新用户注册")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50;")
        title.setAlignment(Qt.AlignCenter)
        
        username_layout = QHBoxLayout()
        username_label = QLabel("用户名:")
        username_label.setStyleSheet("min-width: 80px;")
        self.username_input = QLineEdit()
        self.username_input.setPlaceholderText("设置用户名")
        self.username_input.setMinimumHeight(35)
        username_layout.addWidget(username_label)
        username_layout.addWidget(self.username_input)
        
        password_layout = QHBoxLayout()
        password_label = QLabel("密码:")
        password_label.setStyleSheet("min-width: 80px;")
        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("设置密码")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setMinimumHeight(35)
        password_layout.addWidget(password_label)
        password_layout.addWidget(self.password_input)
        
        confirm_layout = QHBoxLayout()
        confirm_label = QLabel("确认密码:")
        confirm_label.setStyleSheet("min-width: 80px;")
        self.confirm_input = QLineEdit()
        self.confirm_input.setPlaceholderText("确认密码")
        self.confirm_input.setEchoMode(QLineEdit.Password)
        self.confirm_input.setMinimumHeight(35)
        confirm_layout.addWidget(confirm_label)
        confirm_layout.addWidget(self.confirm_input)
        
        self.register_btn = QPushButton("注 册")
        self.register_btn.setMinimumHeight(40)
        self.register_btn.setCursor(Qt.PointingHandCursor)
        self.register_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 15px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #229954;
            }
        """)
        self.register_btn.clicked.connect(self.do_register)
        
        self.cancel_btn = QPushButton("取 消")
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 15px;
            }
            QPushButton:hover {
                background-color: #7f8c8d;
            }
        """)
        self.cancel_btn.clicked.connect(self.close)
        
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.register_btn)
        btn_layout.addWidget(self.cancel_btn)
        
        note_label = QLabel("注：普通用户注册后只能使用基本检测功能")
        note_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        note_label.setAlignment(Qt.AlignCenter)
        
        layout.addWidget(title)
        layout.addLayout(username_layout)
        layout.addLayout(password_layout)
        layout.addLayout(confirm_layout)
        layout.addLayout(btn_layout)
        layout.addWidget(note_label)
        
        self.setLayout(layout)
    
    def do_register(self):
        username = self.username_input.text().strip()
        password = self.password_input.text()
        confirm = self.confirm_input.text()

        if not username:
            self._show_message("请输入用户名")
            return

        if len(username) < 3:
            self._show_message("用户名至少3个字符")
            return

        if not password:
            self._show_message("请输入密码")
            return

        if len(password) < 6:
            self._show_message("密码至少6个字符")
            return

        if password != confirm:
            self._show_message("两次输入的密码不一致")
            return

        if not self.db_manager.is_available():
            self._show_message("数据库连接失败，请检查MySQL服务是否启动", "error")
            return

        try:
            result = self.db_manager.add_user(username, password, 'user')

            if result['success']:
                self._show_message("注册成功！", "success")
                self.close()
            else:
                self._show_message(result.get('message', '注册失败'))
        except Exception as e:
            self._show_message(f"注册失败: {str(e)}")
    
    def _show_message(self, message: str, msg_type: str = "error"):
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("提示")
        msg_box.setText(message)
        
        if msg_type == "success":
            msg_box.setIcon(QMessageBox.Information)
        else:
            msg_box.setIcon(QMessageBox.Warning)
        
        msg_box.button(QMessageBox.Ok).setText("确定")
        msg_box.exec_()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = LoginWindow()
    window.show()
    sys.exit(app.exec_())

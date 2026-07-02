"""
用户管理界面（管理员功能）
"""

from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import sys

sys.path.insert(0, r'F:\x64\python_packages')

from utils.database import DatabaseManager


class UserManagementDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = DatabaseManager()
        self.init_ui()
        self.load_users()
    
    def init_ui(self):
        self.setWindowTitle("用户管理 - 管理员")
        self.setFixedSize(700, 500)
        self.setWindowFlags(Qt.Dialog | Qt.WindowCloseButtonHint)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #f5f5f5;
                font-family: 'Microsoft YaHei', sans-serif;
            }
        """)
        
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 10)
        main_layout.setSpacing(10)
        
        title_label = QLabel("用户管理")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50;")
        
        toolbar_layout = QHBoxLayout()
        
        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setStyleSheet("""
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 6px 15px;
            }
            QPushButton:hover { background-color: #2980b9; }
        """)
        self.refresh_btn.clicked.connect(self.load_users)
        
        self.add_btn = QPushButton("添加用户")
        self.add_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 6px 15px;
            }
            QPushButton:hover { background-color: #229954; }
        """)
        self.add_btn.clicked.connect(self.show_add_user_dialog)
        
        self.delete_btn = QPushButton("删除用户")
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 6px 15px;
            }
            QPushButton:hover { background-color: #c0392b; }
        """)
        self.delete_btn.clicked.connect(self.delete_selected_user)
        
        toolbar_layout.addWidget(title_label)
        toolbar_layout.addStretch()
        toolbar_layout.addWidget(self.refresh_btn)
        toolbar_layout.addWidget(self.add_btn)
        toolbar_layout.addWidget(self.delete_btn)
        
        self.user_table = QTableWidget()
        self.user_table.setColumnCount(6)
        self.user_table.setHorizontalHeaderLabels(['用户ID', '用户名', '角色', '状态', '最后登录', '创建时间'])
        self.user_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.user_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.user_table.setStyleSheet("""
            QTableWidget {
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: white;
            }
            QHeaderView::section {
                background-color: #34495e;
                color: white;
                padding: 8px;
                border: none;
                font-weight: bold;
            }
        """)
        self.user_table.horizontalHeader().setStretchLastSection(True)
        
        self.close_btn = QPushButton("关闭")
        self.close_btn.setMinimumHeight(35)
        self.close_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 3px;
                padding: 6px 20px;
            }
            QPushButton:hover { background-color: #7f8c8d; }
        """)
        self.close_btn.clicked.connect(self.close)
        
        main_layout.addLayout(toolbar_layout)
        main_layout.addWidget(self.user_table)
        main_layout.addWidget(self.close_btn)
        
        self.setLayout(main_layout)
    
    def load_users(self):
        users = self.db_manager.get_all_users()
        self.user_table.setRowCount(len(users))
        
        for row, user in enumerate(users):
            self.user_table.setItem(row, 0, QTableWidgetItem(str(user['user_id'])))
            self.user_table.setItem(row, 1, QTableWidgetItem(user['username']))
            self.user_table.setItem(row, 2, QTableWidgetItem(user['role_name']))
            
            status = "启用" if user['is_active'] else "禁用"
            status_item = QTableWidgetItem(status)
            status_item.setForeground(QBrush(Qt.green if user['is_active'] else Qt.red))
            self.user_table.setItem(row, 3, status_item)
            
            last_login = user['last_login'] if user['last_login'] else "从未登录"
            self.user_table.setItem(row, 4, QTableWidgetItem(str(last_login)))
            self.user_table.setItem(row, 5, QTableWidgetItem(str(user['created_at'])))
    
    def show_add_user_dialog(self):
        dialog = AddUserDialog(self)
        dialog.user_added.connect(self.load_users)
        dialog.exec_()
    
    def delete_selected_user(self):
        current_row = self.user_table.currentRow()
        if current_row < 0:
            QMessageBox.warning(self, "提示", "请选择要删除的用户")
            return
        
        username = self.user_table.item(current_row, 1).text()
        
        reply = QMessageBox.question(
            self, "确认删除",
            f"确定要删除用户 '{username}' 吗？此操作不可恢复。",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            result = self.db_manager.delete_user(username)
            if result['success']:
                QMessageBox.information(self, "成功", result['message'])
                self.load_users()
            else:
                QMessageBox.warning(self, "错误", result['message'])


class AddUserDialog(QDialog):
    user_added = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_manager = DatabaseManager()
        self.init_ui()
    
    def init_ui(self):
        self.setWindowTitle("添加用户")
        self.setFixedSize(400, 280)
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
        
        title = QLabel("添加新用户")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        title.setAlignment(Qt.AlignCenter)
        
        username_layout = QHBoxLayout()
        username_label = QLabel("用户名:")
        username_label.setStyleSheet("min-width: 80px;")
        self.username_input = QLineEdit()
        self.username_input.setPlaceholderText("输入用户名")
        self.username_input.setMinimumHeight(35)
        username_layout.addWidget(username_label)
        username_layout.addWidget(self.username_input)
        
        password_layout = QHBoxLayout()
        password_label = QLabel("密码:")
        password_label.setStyleSheet("min-width: 80px;")
        self.password_input = QLineEdit()
        self.password_input.setPlaceholderText("输入密码")
        self.password_input.setEchoMode(QLineEdit.Password)
        self.password_input.setMinimumHeight(35)
        password_layout.addWidget(password_label)
        password_layout.addWidget(self.password_input)
        
        role_layout = QHBoxLayout()
        role_label = QLabel("用户角色:")
        role_label.setStyleSheet("min-width: 80px;")
        self.role_combo = QComboBox()
        self.role_combo.addItems(['user', 'admin'])
        self.role_combo.setMinimumHeight(35)
        role_layout.addWidget(role_label)
        role_layout.addWidget(self.role_combo)
        
        self.add_btn = QPushButton("添 加")
        self.add_btn.setMinimumHeight(40)
        self.add_btn.setCursor(Qt.PointingHandCursor)
        self.add_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #229954; }
        """)
        self.add_btn.clicked.connect(self.do_add)
        
        self.cancel_btn = QPushButton("取 消")
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.setStyleSheet("""
            QPushButton {
                background-color: #95a5a6;
                color: white;
                border: none;
                border-radius: 4px;
                font-size: 14px;
            }
            QPushButton:hover { background-color: #7f8c8d; }
        """)
        self.cancel_btn.clicked.connect(self.close)
        
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.add_btn)
        btn_layout.addWidget(self.cancel_btn)
        
        layout.addWidget(title)
        layout.addLayout(username_layout)
        layout.addLayout(password_layout)
        layout.addLayout(role_layout)
        layout.addLayout(btn_layout)
        
        self.setLayout(layout)
    
    def do_add(self):
        username = self.username_input.text().strip()
        password = self.password_input.text()
        role = self.role_combo.currentText()
        
        if not username or not password:
            QMessageBox.warning(self, "提示", "请填写完整信息")
            return
        
        result = self.db_manager.add_user(username, password, role)
        
        if result['success']:
            QMessageBox.information(self, "成功", "用户添加成功")
            self.user_added.emit()
            self.close()
        else:
            QMessageBox.warning(self, "错误", result.get('message', '添加失败'))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    dialog = UserManagementDialog()
    dialog.exec_()

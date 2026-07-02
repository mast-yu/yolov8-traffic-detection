"""
数据库管理模块
负责用户认证、权限管理的数据存储
使用MySQL数据库，密码为明文存储
"""

import pymysql
from datetime import datetime
from pathlib import Path


class DatabaseManager:
    _instance = None
    _init_failed = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
            cls._instance._db_available = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        if DatabaseManager._init_failed:
            return

        self._config = {
            'host': 'localhost',
            'port': 3306,
            'user': 'root',
            'password': '123456',
            'database': 'traffic_system',
            'charset': 'utf8mb4'
        }

        try:
            self._init_database()
            self._initialized = True
            self._db_available = True
        except Exception as e:
            DatabaseManager._init_failed = True
            self._db_available = False
            print(f"数据库初始化失败: {str(e)}")

    def is_available(self):
        return self._db_available

    def _get_connection(self):
        return pymysql.connect(**self._config)

    def _init_database(self):
        try:
            init_conn = pymysql.connect(
                host=self._config['host'],
                port=self._config['port'],
                user=self._config['user'],
                password=self._config['password'],
                charset='utf8mb4'
            )
            init_cursor = init_conn.cursor()

            init_cursor.execute("CREATE DATABASE IF NOT EXISTS traffic_system CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            init_conn.commit()
            init_cursor.close()
            init_conn.close()
        except Exception as e:
            print(f"警告: 无法创建数据库 ({str(e)})，如果数据库已存在则忽略此错误")
            pass

        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS roles (
                    role_id INT PRIMARY KEY AUTO_INCREMENT,
                    role_name VARCHAR(50) NOT NULL UNIQUE,
                    description TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    user_id INT PRIMARY KEY AUTO_INCREMENT,
                    username VARCHAR(50) NOT NULL UNIQUE,
                    password VARCHAR(100) NOT NULL,
                    role_id INT NOT NULL,
                    is_active INT DEFAULT 1,
                    last_login DATETIME,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (role_id) REFERENCES roles(role_id)
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS login_logs (
                    log_id INT PRIMARY KEY AUTO_INCREMENT,
                    user_id INT,
                    username VARCHAR(50),
                    login_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    login_status VARCHAR(20),
                    ip_address VARCHAR(50),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                )
            ''')

            cursor.execute("SELECT COUNT(*) FROM roles")
            existing_roles = cursor.fetchone()[0]
            if existing_roles == 0:
                cursor.execute("INSERT INTO roles (role_name, description) VALUES (%s, %s)",
                              ('admin', '系统管理员，拥有全部权限'))
                cursor.execute("INSERT INTO roles (role_name, description) VALUES (%s, %s)",
                              ('user', '普通用户，仅可使用基本检测功能'))

                self._create_default_admin(cursor)

            conn.commit()
            conn.close()
        except Exception as e:
            print(f"警告: 数据库初始化错误 ({str(e)})")
            pass

    def _create_default_admin(self, cursor):
        cursor.execute("SELECT role_id FROM roles WHERE role_name = %s", ('admin',))
        admin_role = cursor.fetchone()
        if admin_role:
            cursor.execute(
                "INSERT INTO users (username, password, role_id) VALUES (%s, %s, %s)",
                ('admin', 'admin123', admin_role[0])
            )

    def verify_user(self, username: str, password: str) -> dict:
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            cursor.execute('''
                SELECT u.user_id, u.username, u.password, u.role_id, u.is_active,
                       r.role_name, r.description
                FROM users u
                JOIN roles r ON u.role_id = r.role_id
                WHERE u.username = %s AND u.is_active = 1
            ''', (username,))

            user = cursor.fetchone()

            if user:
                stored_password = user[2]
                if password == stored_password:
                    cursor.execute(
                        "UPDATE users SET last_login = %s WHERE user_id = %s",
                        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), user[0])
                    )

                    self._log_login(conn, user[0], username, 'success')
                    conn.commit()

                    result = {
                        'success': True,
                        'user_id': user[0],
                        'username': user[1],
                        'role_id': user[3],
                        'role_name': user[5]
                    }
                else:
                    self._log_login(conn, user[0], username, 'failed')
                    conn.commit()
                    result = {'success': False, 'message': '密码错误'}
            else:
                self._log_login(conn, None, username, 'failed')
                conn.commit()
                result = {'success': False, 'message': '用户不存在或已被禁用'}

            conn.close()
            return result
        except Exception as e:
            return {'success': False, 'message': f'数据库错误: {str(e)}'}

    def _log_login(self, conn, user_id: int, username: str, status: str):
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO login_logs (user_id, username, login_status) VALUES (%s, %s, %s)",
            (user_id, username, status)
        )

    def get_user_permissions(self, role_name: str) -> dict:
        permissions = {
            'admin': {
                'can_load_video': True,
                'can_open_camera': True,
                'can_start_detection': True,
                'can_stop_detection': True,
                'can_draw_lines': True,
                'can_draw_areas': True,
                'can_export_data': True,
                'can_view_logs': True,
                'can_manage_users': True,
                'can_generate_heatmaps': True,
                'can_change_settings': True
            },
            'user': {
                'can_load_video': False,
                'can_open_camera': True,
                'can_start_detection': True,
                'can_stop_detection': True,
                'can_draw_lines': False,
                'can_draw_areas': False,
                'can_export_data': False,
                'can_view_logs': False,
                'can_manage_users': False,
                'can_generate_heatmaps': False,
                'can_change_settings': False
            }
        }
        return permissions.get(role_name, {})

    def add_user(self, username: str, password: str, role_name: str = 'user') -> dict:
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("SELECT role_id FROM roles WHERE role_name = %s", (role_name,))
            role = cursor.fetchone()
            if not role:
                conn.close()
                return {'success': False, 'message': '角色不存在'}

            cursor.execute(
                "INSERT INTO users (username, password, role_id) VALUES (%s, %s, %s)",
                (username, password, role[0])
            )
            conn.commit()
            result = {'success': True, 'message': '用户创建成功'}
        except pymysql.IntegrityError:
            result = {'success': False, 'message': '用户名已存在'}
        finally:
            conn.close()

        return result

    def delete_user(self, username: str) -> dict:
        if username == 'admin':
            return {'success': False, 'message': '不能删除管理员账户'}

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT user_id FROM users WHERE username = %s", (username,))
        user = cursor.fetchone()
        if not user:
            conn.close()
            return {'success': False, 'message': '用户不存在'}

        cursor.execute("DELETE FROM users WHERE username = %s", (username,))
        conn.commit()
        conn.close()

        return {'success': True, 'message': '用户已删除'}

    def get_all_users(self) -> list:
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT u.user_id, u.username, r.role_name, u.is_active, u.last_login, u.created_at
            FROM users u
            JOIN roles r ON u.role_id = r.role_id
            ORDER BY u.created_at DESC
        ''')

        users = cursor.fetchall()
        conn.close()

        return [
            {
                'user_id': u[0],
                'username': u[1],
                'role_name': u[2],
                'is_active': bool(u[3]),
                'last_login': u[4],
                'created_at': u[5]
            }
            for u in users
        ]

    def change_password(self, user_id: int, old_password: str, new_password: str) -> dict:
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT password FROM users WHERE user_id = %s", (user_id,))
        user = cursor.fetchone()

        if not user:
            conn.close()
            return {'success': False, 'message': '用户不存在'}

        if old_password != user[0]:
            conn.close()
            return {'success': False, 'message': '原密码错误'}

        cursor.execute(
            "UPDATE users SET password = %s WHERE user_id = %s",
            (new_password, user_id)
        )
        conn.commit()
        conn.close()

        return {'success': True, 'message': '密码修改成功'}

    def set_config(self, host: str, port: int, user: str, password: str, database: str):
        """设置数据库配置"""
        self._config = {
            'host': host,
            'port': port,
            'user': user,
            'password': password,
            'database': database,
            'charset': 'utf8mb4'
        }


if __name__ == '__main__':
    db = DatabaseManager()
    print("数据库初始化完成")

    result = db.verify_user('admin', 'admin123')
    print(f"管理员登录测试: {result}")

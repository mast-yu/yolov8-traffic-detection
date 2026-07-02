"""
数据库初始化脚本
用于创建和初始化MySQL用户认证数据库

使用方法:
    python init_database.py                    # 初始化数据库
    python init_database.py --reset           # 重置数据库
    python init_database.py --add-user <username> <password> [role]  # 添加用户
    python init_database.py --delete-user <username>  # 删除用户
    python init_database.py --list-users      # 列出所有用户
    python init_database.py --change-password <username>  # 修改密码
    python init_database.py --config <host> <port> <user> <password>  # 设置数据库配置
"""

import pymysql
import sys
from pathlib import Path
from datetime import datetime


DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'database': 'traffic_system',
    'charset': 'utf8mb4'
}


def get_db_connection():
    return pymysql.connect(**DB_CONFIG)


def create_database():
    """创建并初始化数据库"""
    init_conn = pymysql.connect(
        host=DB_CONFIG['host'],
        port=DB_CONFIG['port'],
        user=DB_CONFIG['user'],
        password=DB_CONFIG['password'],
        charset='utf8mb4'
    )
    init_cursor = init_conn.cursor()

    print("正在创建数据库...")
    init_cursor.execute("CREATE DATABASE IF NOT EXISTS traffic_system CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    init_conn.commit()
    init_cursor.close()
    init_conn.close()
    print("  ✓ 数据库创建成功")

    conn = get_db_connection()
    cursor = conn.cursor()

    print("正在创建数据表...")

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS roles (
            role_id INT PRIMARY KEY AUTO_INCREMENT,
            role_name VARCHAR(50) NOT NULL UNIQUE,
            description TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    print("  ✓ roles 表创建成功")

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
    print("  ✓ users 表创建成功")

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
    print("  ✓ login_logs 表创建成功")

    print("\n正在插入初始数据...")

    cursor.execute("SELECT COUNT(*) FROM roles")
    existing_roles = cursor.fetchone()[0]
    if existing_roles == 0:
        cursor.execute("INSERT INTO roles (role_name, description) VALUES (%s, %s)",
                       ('admin', '系统管理员，拥有全部权限'))
        print("  ✓ 角色 'admin' 创建成功")

        cursor.execute("INSERT INTO roles (role_name, description) VALUES (%s, %s)",
                       ('user', '普通用户，仅可使用基本检测功能'))
        print("  ✓ 角色 'user' 创建成功")

        cursor.execute("SELECT role_id FROM roles WHERE role_name = %s", ('admin',))
        admin_role = cursor.fetchone()
        if admin_role:
            cursor.execute(
                "INSERT INTO users (username, password, role_id) VALUES (%s, %s, %s)",
                ('admin', 'admin123', admin_role[0])
            )
            print("  ✓ 默认管理员账户创建成功")
            print("    用户名: admin")
            print("    密码: admin123")

    conn.commit()
    conn.close()

    print(f"\n数据库初始化完成！")
    print(f"数据库地址: {DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}")
    return True


def add_user(username: str, password: str, role: str = 'user'):
    """添加新用户"""
    if role not in ['admin', 'user']:
        print(f"错误: 角色必须是 'admin' 或 'user'")
        return False

    if not Path(__file__).parent.joinpath("traffic_system.db").exists():
        pass

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT role_id FROM roles WHERE role_name = %s", (role,))
    role_result = cursor.fetchone()
    if not role_result:
        print(f"错误: 角色 '{role}' 不存在")
        conn.close()
        return False

    try:
        cursor.execute(
            "INSERT INTO users (username, password, role_id) VALUES (%s, %s, %s)",
            (username, password, role_result[0])
        )
        conn.commit()
        print(f"用户 '{username}' 添加成功！")
        print(f"  角色: {role}")
        conn.close()
        return True
    except pymysql.IntegrityError:
        print(f"错误: 用户名 '{username}' 已存在")
        conn.close()
        return False


def delete_user(username: str):
    """删除用户"""
    if username == 'admin':
        print("错误: 不能删除管理员账户")
        return False

    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT user_id FROM users WHERE username = %s", (username,))
    user = cursor.fetchone()
    if not user:
        print(f"错误: 用户 '{username}' 不存在")
        conn.close()
        return False

    cursor.execute("DELETE FROM users WHERE username = %s", (username,))
    conn.commit()
    print(f"用户 '{username}' 已删除")
    conn.close()
    return True


def list_users():
    """列出所有用户"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute('''
        SELECT u.user_id, u.username, r.role_name, u.is_active, u.last_login, u.created_at
        FROM users u
        JOIN roles r ON u.role_id = r.role_id
        ORDER BY u.created_at DESC
    ''')

    users = cursor.fetchall()
    conn.close()

    if not users:
        print("没有找到任何用户")
        return

    print("\n" + "=" * 70)
    print(f"{'ID':<6} {'用户名':<15} {'角色':<10} {'状态':<8} {'最后登录':<20} {'创建时间'}")
    print("-" * 70)

    for user in users:
        status = "启用" if user[3] else "禁用"
        last_login = user[4] if user[4] else "从未登录"
        print(f"{user[0]:<6} {user[1]:<15} {user[2]:<10} {status:<8} {str(last_login):<20} {user[5]}")

    print("=" * 70)
    print(f"共 {len(users)} 个用户\n")


def change_password(username: str):
    """修改用户密码"""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT user_id FROM users WHERE username = %s", (username,))
    user = cursor.fetchone()
    if not user:
        print(f"错误: 用户 '{username}' 不存在")
        conn.close()
        return False

    new_password = input("请输入新密码: ")
    confirm_password = input("请再次输入新密码: ")

    if new_password != confirm_password:
        print("错误: 两次输入的密码不一致")
        conn.close()
        return False

    cursor.execute(
        "UPDATE users SET password = %s WHERE user_id = %s",
        (new_password, user[0])
    )
    conn.commit()
    conn.close()

    print(f"用户 '{username}' 的密码已修改")
    return True


def set_config(host: str, port: int, user: str, password: str, database: str = 'traffic_system'):
    """设置数据库配置"""
    global DB_CONFIG
    DB_CONFIG = {
        'host': host,
        'port': int(port),
        'user': user,
        'password': password,
        'database': database,
        'charset': 'utf8mb4'
    }
    print(f"数据库配置已更新:")
    print(f"  主机: {host}")
    print(f"  端口: {port}")
    print(f"  用户: {user}")
    print(f"  数据库: {database}")


def show_help():
    """显示帮助信息"""
    help_text = """
YOLOv8 交通检测系统 - 数据库管理脚本
=====================================

使用方法:
    python init_database.py                    # 初始化数据库
    python init_database.py --reset           # 重置数据库
    python init_database.py --add-user <用户名> <密码> [角色]  # 添加用户
    python init_database.py --delete-user <用户名>  # 删除用户
    python init_database.py --list-users      # 列出所有用户
    python init_database.py --change-password <用户名> # 修改密码
    python init_database.py --config <主机> <端口> <用户> <密码> [数据库]  # 设置配置
    python init_database.py --help           # 显示帮助

示例:
    # 初始化数据库（使用默认配置）
    python init_database.py

    # 设置数据库配置
    python init_database.py --config localhost 3306 root mypassword traffic_system

    # 添加普通用户
    python init_database.py --add-user testuser test123

    # 添加管理员用户
    python init_database.py --add-user superadmin admin123 admin

    # 删除用户
    python init_database.py --delete-user testuser

    # 列出所有用户
    python init_database.py --list-users

    # 修改用户密码
    python init_database.py --change-password admin

注意事项:
    - 默认配置: localhost:3306, root/root, database=traffic_system
    - 默认管理员账户: admin / admin123
    - 管理员账户无法删除
    - 需要先确保MySQL服务正在运行
    """
    print(help_text)


if __name__ == '__main__':
    if len(sys.argv) == 1:
        create_database()
    elif len(sys.argv) == 2:
        if sys.argv[1] == '--reset':
            create_database()
        elif sys.argv[1] == '--list-users':
            list_users()
        elif sys.argv[1] == '--help':
            show_help()
        else:
            print(f"未知参数: {sys.argv[1]}")
            show_help()
    elif len(sys.argv) >= 3:
        if sys.argv[1] == '--add-user':
            username = sys.argv[2]
            password = sys.argv[3] if len(sys.argv) > 3 else input("请输入密码: ")
            role = sys.argv[4] if len(sys.argv) > 4 else 'user'
            add_user(username, password, role)
        elif sys.argv[1] == '--delete-user':
            delete_user(sys.argv[2])
        elif sys.argv[1] == '--change-password':
            change_password(sys.argv[2])
        elif sys.argv[1] == '--config':
            host = sys.argv[2]
            port = sys.argv[3] if len(sys.argv) > 3 else '3306'
            user = sys.argv[4] if len(sys.argv) > 4 else 'root'
            password = sys.argv[5] if len(sys.argv) > 5 else input("请输入密码: ")
            database = sys.argv[6] if len(sys.argv) > 6 else 'traffic_system'
            set_config(host, port, user, password, database)
        else:
            print(f"未知参数: {sys.argv[1]}")
            show_help()
    else:
        show_help()

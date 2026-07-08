"""
认证与权限模块 — SQLite + SHA-256 + UUID Token

用法:
    from auth_service import AuthService

    auth = AuthService(db_path='auth.db')
    result = auth.login('admin', 'admin123')
    # → {'ok': True, 'token': 'uuid-xxx', 'role': 'admin', 'realname': '管理员'}

    user = auth.verify_token('uuid-xxx')
    # → {'username': 'admin', 'role': 'admin', 'realname': '管理员'} or None

    auth.logout('uuid-xxx')
"""

import hashlib
import os
import sqlite3
import time
import uuid

# ===== 默认账号配置 =====
DEFAULT_USERS = [
    {
        'username': 'admin',
        'password': 'admin123',
        'role': 'admin',
        'realname': '系统管理员',
    },
    {
        'username': 'guard01',
        'password': '123456',
        'role': 'guard',
        'realname': '安保员张三',
    },
    {
        'username': 'guard02',
        'password': '123456',
        'role': 'guard',
        'realname': '安保员李四',
    },
]

# Token 24 小时过期（持久化到数据库，服务重启后仍然有效）
TOKEN_TTL = 86400


class AuthService:
    """嵌入式 SQLite 认证服务，适合单机部署（会话持久化到数据库）"""

    def __init__(self, db_path='auth.db'):
        self._db_path = db_path
        self._init_db()

    # ==================================================================
    # 数据库初始化
    # ==================================================================

    def _init_db(self):
        conn = sqlite3.connect(self._db_path)
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                username  TEXT    UNIQUE NOT NULL,
                password  TEXT    NOT NULL,
                salt      TEXT    NOT NULL,
                role      TEXT    NOT NULL DEFAULT 'guard',
                realname  TEXT    NOT NULL DEFAULT '',
                created   TEXT    NOT NULL DEFAULT (datetime('now','localtime'))
            )
        ''')
        conn.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                token     TEXT    PRIMARY KEY,
                username  TEXT    NOT NULL,
                role      TEXT    NOT NULL,
                realname  TEXT    NOT NULL DEFAULT '',
                created   REAL    NOT NULL,
                expires   REAL    NOT NULL
            )
        ''')
        conn.commit()

        # 清理过期会话（启动时自动清理）
        now = time.time()
        conn.execute('DELETE FROM sessions WHERE expires < ?', (now,))
        conn.commit()

        # 检查是否需要插入默认用户
        count = conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]
        if count == 0:
            for u in DEFAULT_USERS:
                self._create_user(conn, u['username'], u['password'],
                                  u['role'], u['realname'])
            conn.commit()
        conn.close()

    @staticmethod
    def _create_user(conn, username, password, role, realname):
        salt = os.urandom(16).hex()
        pw_hash = AuthService._hash(password, salt)
        conn.execute(
            'INSERT INTO users (username, password, salt, role, realname) VALUES (?,?,?,?,?)',
            (username, pw_hash, salt, role, realname),
        )

    # ==================================================================
    # 密码哈希
    # ==================================================================

    @staticmethod
    def _hash(password, salt):
        """SHA-256(salt + password)"""
        return hashlib.sha256((salt + password).encode('utf-8')).hexdigest()

    @staticmethod
    def _verify(password, salt, stored_hash):
        return AuthService._hash(password, salt) == stored_hash

    # ==================================================================
    # 公开 API — 登录 / 验证 / 登出
    # ==================================================================

    def login(self, username, password):
        """验证用户凭证，成功返回 token 信息和角色，失败返回 None"""
        conn = sqlite3.connect(self._db_path)
        row = conn.execute(
            'SELECT username, password, salt, role, realname FROM users WHERE username=?',
            (username,),
        ).fetchone()
        if not row or not self._verify(password, row[2], row[1]):
            conn.close()
            return None

        tok = uuid.uuid4().hex
        now = time.time()
        expires = now + TOKEN_TTL
        username_db = row[0]
        role = row[3]
        realname = row[4]

        conn.execute(
            'INSERT OR REPLACE INTO sessions (token, username, role, realname, created, expires) VALUES (?,?,?,?,?,?)',
            (tok, username_db, role, realname, now, expires),
        )
        conn.commit()
        conn.close()

        return {
            'token': tok,
            'role': role,
            'realname': realname,
        }

    def verify_token(self, token):
        """校验 token，返回用户信息或 None（自动清理过期 token）"""
        if not token:
            return None
        conn = sqlite3.connect(self._db_path)
        row = conn.execute(
            'SELECT username, role, realname, expires FROM sessions WHERE token=?',
            (token,),
        ).fetchone()
        if not row:
            conn.close()
            return None
        expires = row[3]
        if time.time() > expires:
            conn.execute('DELETE FROM sessions WHERE token=?', (token,))
            conn.commit()
            conn.close()
            return None
        # 更新最后活动时间（延长 token 有效期，每次验证刷新一次）
        new_expires = time.time() + TOKEN_TTL
        conn.execute('UPDATE sessions SET expires=? WHERE token=?', (new_expires, token))
        conn.commit()
        conn.close()
        return {
            'username': row[0],
            'role': row[1],
            'realname': row[2],
        }

    def logout(self, token):
        """销毁会话（从数据库删除）"""
        if not token:
            return True
        conn = sqlite3.connect(self._db_path)
        conn.execute('DELETE FROM sessions WHERE token=?', (token,))
        conn.commit()
        conn.close()
        return True

    # ==================================================================
    # 用户管理（管理员功能）
    # ==================================================================

    def list_users(self):
        """列出所有用户"""
        conn = sqlite3.connect(self._db_path)
        rows = conn.execute(
            'SELECT id, username, role, realname, created FROM users ORDER BY id'
        ).fetchall()
        conn.close()
        return [
            {'id': r[0], 'username': r[1], 'role': r[2], 'realname': r[3], 'created': r[4]}
            for r in rows
        ]

    def add_user(self, username, password, role='guard', realname=''):
        """添加用户（管理员调用）"""
        conn = sqlite3.connect(self._db_path)
        existing = conn.execute(
            'SELECT id FROM users WHERE username=?', (username,)
        ).fetchone()
        if existing:
            conn.close()
            return False, '用户名已存在'
        self._create_user(conn, username, password, role, realname)
        conn.commit()
        conn.close()
        return True, '创建成功'

    def change_password(self, username, old_password, new_password):
        """修改密码"""
        conn = sqlite3.connect(self._db_path)
        row = conn.execute(
            'SELECT password, salt FROM users WHERE username=?', (username,)
        ).fetchone()
        if not row or not self._verify(old_password, row[1], row[0]):
            conn.close()
            return False, '原密码错误'
        salt = os.urandom(16).hex()
        pw_hash = self._hash(new_password, salt)
        conn.execute(
            'UPDATE users SET password=?, salt=? WHERE username=?',
            (pw_hash, salt, username),
        )
        conn.commit()
        conn.close()
        return True, '密码修改成功'

    def delete_user(self, username):
        """删除用户（不能删除最后一个管理员）"""
        conn = sqlite3.connect(self._db_path)
        admin_count = conn.execute(
            'SELECT COUNT(*) FROM users WHERE role="admin"'
        ).fetchone()[0]
        target = conn.execute(
            'SELECT role FROM users WHERE username=?', (username,)
        ).fetchone()
        if not target:
            conn.close()
            return False, '用户不存在'
        if target[0] == 'admin' and admin_count <= 1:
            conn.close()
            return False, '不能删除最后一个管理员账号'
        conn.execute('DELETE FROM users WHERE username=?', (username,))
        conn.commit()
        conn.close()
        return True, '删除成功'
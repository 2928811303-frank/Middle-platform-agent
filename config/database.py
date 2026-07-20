"""MySQL 数据库连接池（基于 PyMySQL + DBUtils）"""
import threading
import pymysql
from dbutils.pooled_db import PooledDB
from loguru import logger

from config.settings import get_settings

_pool: PooledDB = None
_pool_lock = threading.Lock()

_settings = get_settings()

DB_CONFIG = {
    "host": _settings.mysql_host,
    "port": _settings.mysql_port,
    "user": _settings.mysql_user,
    "password": _settings.mysql_password,
    "database": _settings.mysql_db,
    "charset": "utf8mb4",
    "cursorclass": pymysql.cursors.DictCursor,
    "autocommit": True,
}


def get_pool() -> PooledDB:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = PooledDB(
                    creator=pymysql,
                    maxconnections=20,
                    mincached=2,
                    maxcached=10,
                    blocking=True,
                    **DB_CONFIG,
                )
                logger.info(f"[DB] MySQL连接池初始化: {DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}")
    return _pool


def get_conn():
    """获取数据库连接（使用后需手动关闭）"""
    return get_pool().connection()


def query_one(sql: str, args=None) -> dict | None:
    """查询单行"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.fetchone()
    finally:
        conn.close()


def query_all(sql: str, args=None) -> list[dict]:
    """查询多行"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return list(cur.fetchall())
    finally:
        conn.close()


def execute(sql: str, args=None) -> int:
    """执行写操作，返回 affected rows"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.rowcount
    finally:
        conn.close()


def execute_lastid(sql: str, args=None) -> int:
    """执行INSERT，返回 lastrowid"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, args)
            return cur.lastrowid
    finally:
        conn.close()

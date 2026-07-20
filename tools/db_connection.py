"""数据库连接管理

独立管理数据库连接配置，与数据源解耦。
一个数据库连接可以被多个数据源查询引用。

支持 MySQL / PostgreSQL / SQLite 三种数据库。

持久化：MySQL 表 sys_db_connection，按 tenant_id 隔离。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger


# ─── 数据结构 ─────────────────────────────────────────────────

@dataclass
class DbConnectionConfig:
    """数据库连接配置（持久化）"""
    conn_id: str                        # 唯一 ID
    tenant_id: str                      # 租户 ID
    name: str                           # 展示名称，如"生产库-采购"
    description: str = ""
    db_type: str = "mysql"              # mysql / postgresql / sqlite
    host: str = ""
    port: int = 3306
    db_name: str = ""                   # 数据库名称（sqlite 填文件路径）
    user: str = ""
    password: str = ""                  # 存储时应加密，此处简化
    timeout: int = 30
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    @property
    def display_info(self) -> str:
        """可读的连接摘要，用于 UI 展示"""
        if self.db_type == "sqlite":
            return f"SQLite · {self.db_name}"
        db_label = {"mysql": "MySQL", "postgresql": "PostgreSQL"}.get(self.db_type, self.db_type.upper())
        return f"{db_label} · {self.host}:{self.port}/{self.db_name}"


# ─── 持久化工具（MySQL）──────────────────────────────────────

def _row_to_cfg(row: dict) -> DbConnectionConfig:
    return DbConnectionConfig(
        conn_id=row["conn_id"],
        tenant_id=row["tenant_id"],
        name=row["name"],
        description=row.get("description") or "",
        db_type=row["db_type"],
        host=row.get("host") or "",
        port=int(row.get("port") or 3306),
        db_name=row.get("db_name") or "",
        user=row.get("db_user") or "",
        password=row.get("db_password") or "",
        timeout=int(row.get("timeout") or 30),
        created_at=row["created_at"].isoformat() if hasattr(row.get("created_at"), "isoformat") else str(row.get("created_at", "")),
        updated_at=row["updated_at"].isoformat() if hasattr(row.get("updated_at"), "isoformat") else str(row.get("updated_at", "")),
    )


# ─── 连接工具函数（供外部调用）────────────────────────────────

def open_connection(cfg: DbConnectionConfig):
    """根据配置打开数据库连接，返回 connection 对象"""
    db_type = cfg.db_type.lower()
    if db_type == "sqlite":
        import sqlite3
        conn = sqlite3.connect(cfg.db_name)
        conn.row_factory = sqlite3.Row
        return conn
    elif db_type == "mysql":
        try:
            import pymysql
        except ImportError:
            raise RuntimeError("MySQL 支持需要安装 pymysql：pip install pymysql")
        return pymysql.connect(
            host=cfg.host,
            port=cfg.port or 3306,
            user=cfg.user,
            password=cfg.password,
            database=cfg.db_name,
            charset="utf8mb4",
            connect_timeout=cfg.timeout or 30,
            read_timeout=120,    # 单条 SQL 最长等待 120s，超时抛异常而非无限阻塞
            write_timeout=30,
            cursorclass=pymysql.cursors.DictCursor,
        )
    elif db_type in ("postgresql", "postgres"):
        try:
            import psycopg2
        except ImportError:
            raise RuntimeError("PostgreSQL 支持需要安装 psycopg2：pip install psycopg2-binary")
        return psycopg2.connect(
            host=cfg.host,
            port=cfg.port or 5432,
            user=cfg.user,
            password=cfg.password,
            dbname=cfg.db_name,
            connect_timeout=cfg.timeout or 30,
        )
    else:
        raise ValueError(f"不支持的数据库类型: {db_type}，请使用 mysql / postgresql / sqlite")


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """将数据库行中不可 JSON 序列化的类型转换为 Python 原生类型。
    - decimal.Decimal → float
    - datetime / date / time → ISO 字符串
    - bytes / bytearray → 十六进制字符串
    - 其他 → str
    """
    import decimal
    import datetime as dt
    result = {}
    for k, v in row.items():
        if v is None:
            result[k] = v
        elif isinstance(v, decimal.Decimal):
            result[k] = float(v)
        elif isinstance(v, (dt.datetime, dt.date, dt.time)):
            result[k] = v.isoformat()
        elif isinstance(v, (bytes, bytearray)):
            result[k] = v.hex()
        elif isinstance(v, (int, float, str, bool)):
            result[k] = v
        else:
            result[k] = str(v)
    return result


def execute_query(conn, sql: str, db_type: str, params: Optional[tuple] = None) -> List[Dict[str, Any]]:
    """执行 SQL 查询，返回字典列表（所有值均为 JSON 可序列化类型）"""
    if not sql:
        return []
    db_type = db_type.lower()
    if db_type == "sqlite":
        import sqlite3
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(sql, params or ())
        rows = [dict(r) for r in cur.fetchall()]
    elif db_type == "mysql":
        import pymysql.cursors as _pmc
        # 使用流式游标（SSCursor），逐批拉取，避免大结果集一次性载入内存导致连接超时
        with conn.cursor(_pmc.SSDictCursor) as cur:
            if params:
                cur.execute(sql, params)
            else:
                cur.execute(sql)
            rows = []
            _BATCH = 500
            while True:
                batch = cur.fetchmany(_BATCH)
                if not batch:
                    break
                rows.extend(batch)
    elif db_type in ("postgresql", "postgres"):
        import psycopg2.extras
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params or ())
            rows = [dict(r) for r in cur.fetchall()]
    else:
        rows = []
    return [_normalize_row(r) for r in rows]


def test_connection(cfg: DbConnectionConfig) -> Dict[str, Any]:
    """测试连接可用性，返回 {ok, latency_ms, error}"""
    import time
    t0 = time.time()
    conn = None
    try:
        conn = open_connection(cfg)
        # 执行最简单的查询来验证连接
        db_type = cfg.db_type.lower()
        if db_type == "sqlite":
            conn.execute("SELECT 1")
        elif db_type == "mysql":
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        elif db_type in ("postgresql", "postgres"):
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        latency = round((time.time() - t0) * 1000, 1)
        return {"ok": True, "latency_ms": latency}
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# ─── 管理器 ──────────────────────────────────────────────────

class DbConnectionManager:
    """数据库连接管理器（持久化到 MySQL sys_db_connection）"""

    def _db(self):
        from config import database as db
        return db

    def register(self, cfg: DbConnectionConfig) -> DbConnectionConfig:
        db = self._db()
        db.execute(
            """INSERT INTO sys_db_connection
               (conn_id, tenant_id, name, description, db_type, host, port,
                db_name, db_user, db_password, timeout)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON DUPLICATE KEY UPDATE
                 name=%s, description=%s, db_type=%s, host=%s, port=%s,
                 db_name=%s, db_user=%s, db_password=%s, timeout=%s,
                 updated_at=NOW()""",
            (
                cfg.conn_id, cfg.tenant_id, cfg.name, cfg.description,
                cfg.db_type, cfg.host, cfg.port, cfg.db_name,
                cfg.user, cfg.password, cfg.timeout,
                # ON DUPLICATE UPDATE
                cfg.name, cfg.description, cfg.db_type, cfg.host, cfg.port,
                cfg.db_name, cfg.user, cfg.password, cfg.timeout,
            )
        )
        logger.info(f"[DbConn] 注册连接: id={cfg.conn_id}, type={cfg.db_type}, name={cfg.name}")
        return cfg

    def update(self, cfg: DbConnectionConfig) -> DbConnectionConfig:
        cfg.updated_at = datetime.now().isoformat()
        return self.register(cfg)

    def get(self, conn_id: str) -> Optional[DbConnectionConfig]:
        row = self._db().query_one(
            "SELECT * FROM sys_db_connection WHERE conn_id=%s", (conn_id,)
        )
        if not row:
            return None
        return _row_to_cfg(row)

    def list_by_tenant(self, tenant_id: str) -> List[DbConnectionConfig]:
        rows = self._db().query_all(
            "SELECT * FROM sys_db_connection WHERE tenant_id=%s ORDER BY updated_at DESC",
            (tenant_id,)
        )
        return [_row_to_cfg(r) for r in rows]

    def delete(self, conn_id: str, tenant_id: str) -> bool:
        affected = self._db().execute(
            "DELETE FROM sys_db_connection WHERE conn_id=%s AND tenant_id=%s",
            (conn_id, tenant_id)
        )
        return affected > 0

    def open(self, conn_id: str):
        """打开指定连接并返回 connection 对象（调用方负责关闭）"""
        cfg = self.get(conn_id)
        if not cfg:
            raise ValueError(f"数据库连接不存在: {conn_id}")
        return open_connection(cfg), cfg.db_type


# ─── 全局单例 ─────────────────────────────────────────────────

_manager: Optional[DbConnectionManager] = None


def get_db_connection_manager() -> DbConnectionManager:
    global _manager
    if _manager is None:
        _manager = DbConnectionManager()
    return _manager

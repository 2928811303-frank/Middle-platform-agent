"""数据库连接管理 API

独立管理数据库连接配置，与数据源解耦。
一个连接可被多个数据源复用。

端点列表：
  POST   /dbconn/create          — 创建数据库连接
  PUT    /dbconn/{conn_id}       — 更新数据库连接
  GET    /dbconn/list            — 列出当前租户的所有连接
  GET    /dbconn/{conn_id}       — 获取连接详情
  DELETE /dbconn/{conn_id}       — 删除连接
  POST   /dbconn/{conn_id}/test  — 测试连通性
  GET    /dbconn/{conn_id}/tables — 列出数据库表名（辅助配置数据源）
  GET    /dbconn/{conn_id}/schema/{table} — 获取表字段结构
"""

import uuid
from datetime import datetime
from typing import Dict, Optional

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from loguru import logger

from api.auth import get_current_user
from api.tenant_routes import get_user_tenant_id
from tools.db_connection import (
    DbConnectionConfig,
    get_db_connection_manager,
    test_connection,
    open_connection,
    execute_query,
)

router = APIRouter(prefix="/dbconn", tags=["数据库连接管理"])


# ─── Pydantic 模型 ────────────────────────────────────────────

class DbConnRequest(BaseModel):
    """创建/更新数据库连接请求"""
    name: str = Field(..., description="连接名称，如：生产库-采购")
    description: str = Field(default="", description="描述（可选）")
    db_type: str = Field(..., description="数据库类型：mysql / postgresql / sqlite")
    host: str = Field(default="", description="主机地址（sqlite 不填）")
    port: int = Field(default=3306, description="端口（MySQL 默认 3306，PostgreSQL 默认 5432）")
    db_name: str = Field(..., description="数据库名（sqlite 填文件路径）")
    user: str = Field(default="", description="用户名（sqlite 不填）")
    password: str = Field(default="", description="密码（sqlite 不填）")
    timeout: int = Field(default=30, description="连接超时秒数")


# ─── 工具函数 ─────────────────────────────────────────────────

def _get_tenant_id(current_user: dict) -> str:
    return current_user.get("tenant_id") or get_user_tenant_id(current_user.get("sub", "")) or "default"


def _conn_to_dict(cfg: DbConnectionConfig) -> dict:
    return {
        "conn_id": cfg.conn_id,
        "tenant_id": cfg.tenant_id,
        "name": cfg.name,
        "description": cfg.description,
        "db_type": cfg.db_type,
        "host": cfg.host,
        "port": cfg.port,
        "db_name": cfg.db_name,
        "user": cfg.user,
        # 密码不返回明文，前端以 has_password 判断是否已配置
        "has_password": bool(cfg.password),
        "timeout": cfg.timeout,
        "display_info": cfg.display_info,
        "created_at": cfg.created_at,
        "updated_at": cfg.updated_at,
    }


# ─── 端点 ─────────────────────────────────────────────────────

@router.post("/create", summary="创建数据库连接")
async def create_connection(req: DbConnRequest, current_user: dict = Depends(get_current_user)):
    if req.db_type not in ("mysql", "postgresql", "postgres", "sqlite"):
        raise HTTPException(400, "db_type 必须是 mysql / postgresql / sqlite 之一")
    if req.db_type != "sqlite" and not req.host:
        raise HTTPException(400, "非 SQLite 数据库必须填写主机地址")
    if not req.db_name:
        raise HTTPException(400, "数据库名称不能为空")

    tenant_id = _get_tenant_id(current_user)
    conn_id = f"conn_{uuid.uuid4().hex[:12]}"

    cfg = DbConnectionConfig(
        conn_id=conn_id,
        tenant_id=tenant_id,
        name=req.name,
        description=req.description,
        db_type=req.db_type,
        host=req.host,
        port=req.port,
        db_name=req.db_name,
        user=req.user,
        password=req.password,
        timeout=req.timeout,
    )
    mgr = get_db_connection_manager()
    mgr.register(cfg)
    logger.info(f"[DbConnAPI] 创建连接: {conn_id}, tenant={tenant_id}")
    return {"status": "ok", "conn_id": conn_id, "connection": _conn_to_dict(cfg)}


@router.put("/{conn_id}", summary="更新数据库连接")
async def update_connection(conn_id: str, req: DbConnRequest, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    existing = mgr.get(conn_id)
    if not existing or existing.tenant_id != tenant_id:
        raise HTTPException(404, "连接不存在或无权操作")

    existing.name = req.name
    existing.description = req.description
    existing.db_type = req.db_type
    existing.host = req.host
    existing.port = req.port
    existing.db_name = req.db_name
    existing.user = req.user
    # 密码为空时保留旧密码
    if req.password:
        existing.password = req.password
    existing.timeout = req.timeout
    existing.updated_at = datetime.now().isoformat()

    mgr.register(existing)
    return {"status": "ok", "connection": _conn_to_dict(existing)}


@router.get("/list", summary="列出当前租户的所有数据库连接")
async def list_connections(current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    conns = mgr.list_by_tenant(tenant_id)
    return {
        "connections": [_conn_to_dict(c) for c in conns],
        "total": len(conns),
    }


@router.get("/{conn_id}", summary="获取数据库连接详情")
async def get_connection(conn_id: str, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    cfg = mgr.get(conn_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "连接不存在或无权访问")
    return {"connection": _conn_to_dict(cfg)}


@router.delete("/{conn_id}", summary="删除数据库连接")
async def delete_connection(conn_id: str, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    ok = mgr.delete(conn_id, tenant_id)
    if not ok:
        raise HTTPException(404, "连接不存在或无权操作")
    return {"status": "ok"}


@router.post("/{conn_id}/test", summary="测试数据库连通性")
async def test_db_connection(conn_id: str, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    cfg = mgr.get(conn_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "连接不存在或无权访问")
    result = test_connection(cfg)
    return {
        "conn_id": conn_id,
        "name": cfg.name,
        "display_info": cfg.display_info,
        **result,
    }


@router.get("/{conn_id}/tables", summary="列出数据库中的所有表名")
async def list_tables(conn_id: str, current_user: dict = Depends(get_current_user)):
    """辅助配置数据源：获取数据库中所有表名，方便用户选择数据表"""
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    cfg = mgr.get(conn_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "连接不存在或无权访问")

    conn = None
    try:
        conn = open_connection(cfg)
        db_type = cfg.db_type.lower()

        if db_type == "sqlite":
            rows = execute_query(conn, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", db_type)
            tables = [r["name"] for r in rows]
        elif db_type == "mysql":
            rows = execute_query(conn, "SHOW TABLES", db_type)
            tables = [list(r.values())[0] for r in rows]
        elif db_type in ("postgresql", "postgres"):
            rows = execute_query(
                conn,
                "SELECT table_name FROM information_schema.tables WHERE table_schema='public' ORDER BY table_name",
                db_type,
            )
            tables = [r["table_name"] for r in rows]
        else:
            tables = []

        return {"conn_id": conn_id, "tables": tables, "total": len(tables)}
    except Exception as e:
        raise HTTPException(500, f"获取表列表失败: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


@router.get("/{conn_id}/schema/{table}", summary="获取指定表的字段结构")
async def get_table_schema(conn_id: str, table: str, current_user: dict = Depends(get_current_user)):
    """辅助配置数据源：获取表的字段名、类型、注释，方便配置字段映射或生成 AI 描述"""
    tenant_id = _get_tenant_id(current_user)
    mgr = get_db_connection_manager()
    cfg = mgr.get(conn_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "连接不存在或无权访问")

    # 简单防注入：表名只允许字母数字下划线
    import re
    if not re.match(r'^[a-zA-Z0-9_\.]+$', table):
        raise HTTPException(400, "表名包含非法字符")

    conn = None
    try:
        conn = open_connection(cfg)
        db_type = cfg.db_type.lower()
        columns = []

        table_comment = ""  # 表级注释
        if db_type == "sqlite":
            rows = execute_query(conn, f"PRAGMA table_info({table})", db_type)
            columns = [{"name": r["name"], "type": r["type"], "nullable": not r["notnull"], "comment": ""} for r in rows]
        elif db_type == "mysql":
            # 读取字段信息
            rows = execute_query(
                conn,
                f"SELECT COLUMN_NAME, COLUMN_TYPE, IS_NULLABLE, COLUMN_COMMENT "
                f"FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='{table}' "
                f"ORDER BY ORDINAL_POSITION",
                db_type,
            )
            columns = [{"name": r["COLUMN_NAME"], "type": r["COLUMN_TYPE"],
                        "nullable": r["IS_NULLABLE"] == "YES", "comment": r["COLUMN_COMMENT"]} for r in rows]
            # 读取表注释（TABLE_COMMENT）
            try:
                tbl_rows = execute_query(
                    conn,
                    f"SELECT TABLE_COMMENT FROM information_schema.TABLES "
                    f"WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='{table}'",
                    db_type,
                )
                if tbl_rows:
                    table_comment = (tbl_rows[0].get("TABLE_COMMENT") or "").strip()
            except Exception:
                pass
        elif db_type in ("postgresql", "postgres"):
            rows = execute_query(
                conn,
                f"SELECT column_name, data_type, is_nullable, "
                f"col_description((table_schema||'.'||table_name)::regclass::oid, ordinal_position) as comment "
                f"FROM information_schema.columns "
                f"WHERE table_schema='public' AND table_name='{table}' ORDER BY ordinal_position",
                db_type,
            )
            columns = [{"name": r["column_name"], "type": r["data_type"],
                        "nullable": r["is_nullable"] == "YES", "comment": r.get("comment") or ""} for r in rows]
            # 读取 PostgreSQL 表注释
            try:
                tbl_rows = execute_query(
                    conn,
                    f"SELECT obj_description('{table}'::regclass) AS comment",
                    db_type,
                )
                if tbl_rows:
                    table_comment = (tbl_rows[0].get("comment") or "").strip()
            except Exception:
                pass

        # 生成 AI 可读的表结构描述
        # 第一行：表名（若有表注释则附在后面，便于 LLM 理解表的用途）
        table_header = f"表名：{table}"
        if table_comment:
            table_header += f"（{table_comment}）"
        ai_desc = table_header + "\n字段列表：\n" + "\n".join(
            f"  - {c['name']} ({c['type']}){' -- ' + c['comment'] if c['comment'] else ''}"
            for c in columns
        )

        return {
            "conn_id": conn_id,
            "table": table,
            "table_comment": table_comment,
            "columns": columns,
            "ai_description": ai_desc,
        }
    except Exception as e:
        raise HTTPException(500, f"获取表结构失败: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass

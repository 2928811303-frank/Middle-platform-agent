"""数据源管理 API

提供通用数据源的注册、切换、上传、预览功能，支持 ERP HTTP、CSV 文件、JSON 上传、数据库连接四种类型。

端点列表：
  POST   /datasource/register          — 注册/更新数据源配置
  GET    /datasource/list              — 列出当前租户的所有数据源
  GET    /datasource/{ds_id}           — 获取单个数据源详情
  DELETE /datasource/{ds_id}           — 删除数据源
  PUT    /datasource/{ds_id}/activate  — 切换活跃数据源
  POST   /datasource/upload/csv        — 上传 CSV 文件到 data/uploads/
  POST   /datasource/upload/json       — 直接上传 JSON 数据包
  GET    /datasource/active/preview    — 预览活跃数据源加载结果（前10行订单）
  POST   /datasource/{ds_id}/test      — 测试数据源连通性
"""

import os
import uuid
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Depends, Request
from pydantic import BaseModel, Field
from loguru import logger

from api.auth import get_current_user
from api.tenant_routes import get_user_tenant_id
from tools.purchase_data_source import (
    DataSourceConfig,
    get_datasource_manager,
)

router = APIRouter(prefix="/datasource", tags=["数据源管理"])

_UPLOADS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "uploads"
)
os.makedirs(_UPLOADS_DIR, exist_ok=True)


# ─── Pydantic 请求模型 ────────────────────────────────────────

class ErpHttpConfig(BaseModel):
    """ERP HTTP 数据源参数"""
    base_url: str = Field(..., description="ERP 基础 URL，如 http://erp.example.com/api")
    orders_path: str = Field(default="/purchase/orders", description="采购订单接口路径")
    stock_path: str = Field(default="/inventory/stock", description="库存接口路径（可选，留空跳过）")
    suppliers_path: str = Field(default="/suppliers/performance", description="供应商绩效接口路径（可选）")
    headers: Dict[str, str] = Field(default_factory=dict, description="请求头，如 Authorization: Bearer xxx")
    params: Dict[str, str] = Field(default_factory=dict, description="附加查询参数，如 year=2026&half=1")
    timeout: int = Field(default=30, description="请求超时秒数")


class CsvFileConfig(BaseModel):
    """CSV 文件数据源参数（文件需先通过 /upload/csv 上传）"""
    orders_file: str = Field(..., description="订单 CSV 文件名，如 orders_2026h1.csv")
    stock_file: str = Field(default="", description="库存 CSV 文件名（可选）")
    suppliers_file: str = Field(default="", description="供应商 CSV 文件名（可选）")


class DbQueryConfig(BaseModel):
    """数据库查询数据源参数（连接信息已独立管理，此处只配置查询规则）"""
    conn_id: str = Field(..., description="数据库连接 ID，在「数据库连接管理」中创建")
    query_mode: str = Field(default="table", description="查询模式：table（表名模式）/ sql（自定义SQL）/ ai（AI生成）")

    # ── table 模式：指定表名 + 字段映射 + 过滤条件 ──────────────
    orders_table: str = Field(default="", description="订单主表名，如 purchase_orders")
    orders_fields: str = Field(default="", description='字段映射 JSON，如 {"order_id":"id","sku_name":"product_name"}，空则 SELECT *')
    orders_where: str = Field(default="", description="WHERE 条件（不含 WHERE 关键字），如 YEAR(order_date)=2026")
    orders_limit: int = Field(default=10000, description="最大拉取行数")
    stock_table: str = Field(default="", description="库存表名（可选）")
    stock_fields: str = Field(default="")
    stock_where: str = Field(default="")
    suppliers_table: str = Field(default="", description="供应商表名（可选）")
    suppliers_fields: str = Field(default="")
    suppliers_where: str = Field(default="")

    # ── sql 模式：自定义 SQL，支持 :param_name 占位符 ───────────
    orders_sql: str = Field(default="", description="订单查询 SQL，支持 :year 等命名参数")
    stock_sql: str = Field(default="", description="库存查询 SQL（可选）")
    suppliers_sql: str = Field(default="", description="供应商查询 SQL（可选）")
    query_params: Dict[str, Any] = Field(default_factory=dict, description='运行时参数，如 {"year": 2026, "half": 1}')

    # ── ai 模式：提供表结构描述，由 Agent 自动生成 SQL ──────────
    table_schemas: str = Field(default="", description="表结构描述（自然语言或JSON），传给 Agent 用于生成 SQL")


class RegisterDataSourceRequest(BaseModel):
    """注册数据源请求"""
    name: str = Field(..., description="数据源展示名称，如：2026年上半年ERP采购数据")
    description: str = Field(default="", description="描述（可选）")
    ds_type: str = Field(..., description="数据源类型：json_upload / erp_http / csv_file / db_query")
    seasonal_index: Dict[str, float] = Field(
        default_factory=dict,
        description='各月季节指数（可选），如 {"7": 0.9, "10": 1.2, "11": 1.3, "12": 1.2}',
    )
    target_agents: List[str] = Field(
        default_factory=list,
        description="可使用此数据源的 Agent 列表（空列表=所有 Agent 均可使用）",
    )
    # erp_http 专属（ds_type=erp_http 时填写）
    erp: Optional[ErpHttpConfig] = None
    # csv_file 专属（ds_type=csv_file 时填写）
    csv: Optional[CsvFileConfig] = None
    # db_query 专属（ds_type=db_query 时填写）
    db: Optional[DbQueryConfig] = None
    # 可选：注册时直接设为活跃数据源
    set_active: bool = Field(default=True, description="是否注册后立即设为活跃数据源")


class UploadJsonRequest(BaseModel):
    """直接上传 JSON 数据包"""
    name: str = Field(..., description="数据源名称")
    description: str = Field(default="")
    orders: List[Dict[str, Any]] = Field(..., description="采购订单列表")
    current_stock: List[Dict[str, Any]] = Field(default_factory=list, description="库存列表（可选）")
    suppliers: List[Dict[str, Any]] = Field(default_factory=list, description="供应商列表（可选）")
    seasonal_index: Dict[str, float] = Field(default_factory=dict, description="季节指数（可选）")
    set_active: bool = Field(default=True, description="是否立即设为活跃数据源")


# ─── 工具函数 ─────────────────────────────────────────────────

def _get_tenant_id(current_user: dict) -> str:
    return current_user.get("tenant_id") or get_user_tenant_id(current_user.get("sub", "")) or "default"


def _config_to_dict(cfg: DataSourceConfig) -> dict:
    """将 DataSourceConfig 转为 API 响应格式（隐藏敏感 inline_data 大字段）"""
    return {
        "ds_id": cfg.ds_id,
        "tenant_id": cfg.tenant_id,
        "ds_type": cfg.ds_type,
        "name": cfg.name,
        "description": cfg.description,
        "is_active": cfg.is_active,
        "seasonal_index": cfg.seasonal_index,
        # erp_http
        "erp_base_url": cfg.erp_base_url,
        "erp_orders_path": cfg.erp_orders_path,
        "erp_stock_path": cfg.erp_stock_path,
        "erp_suppliers_path": cfg.erp_suppliers_path,
        "erp_params": cfg.erp_params,
        # csv_file
        "csv_orders_file": cfg.csv_orders_file,
        "csv_stock_file": cfg.csv_stock_file,
        "csv_suppliers_file": cfg.csv_suppliers_file,
        # db_query（连接信息通过 conn_id 引用，此处仅返回查询规则）
        "db_conn_id": cfg.db_conn_id,
        "db_query_mode": cfg.db_query_mode,
        "db_orders_table": cfg.db_orders_table,
        "db_orders_fields": cfg.db_orders_fields,
        "db_orders_where": cfg.db_orders_where,
        "db_orders_limit": cfg.db_orders_limit,
        "db_stock_table": cfg.db_stock_table,
        "db_suppliers_table": cfg.db_suppliers_table,
        "db_orders_sql": cfg.db_orders_sql,
        "db_stock_sql": cfg.db_stock_sql,
        "db_suppliers_sql": cfg.db_suppliers_sql,
        "db_query_params": cfg.db_query_params,
        "db_table_schemas": cfg.db_table_schemas,
        # json_upload 行数
        "inline_row_count": len((cfg.inline_data or {}).get("orders", [])) if cfg.ds_type == "json_upload" else 0,
        "target_agents": cfg.target_agents,
        "created_at": cfg.created_at,
        "updated_at": cfg.updated_at,
    }


# ─── 注册/更新数据源 ──────────────────────────────────────────

@router.post("/register", summary="注册数据源配置（ERP HTTP / CSV 文件 / 数据库）")
async def register_datasource(
    req: RegisterDataSourceRequest,
    current_user: dict = Depends(get_current_user),
):
    if req.ds_type not in ("json_upload", "erp_http", "csv_file", "db_query"):
        raise HTTPException(400, "ds_type 必须是 json_upload / erp_http / csv_file / db_query 之一")

    if req.ds_type == "erp_http" and not req.erp:
        raise HTTPException(400, "ds_type=erp_http 时必须提供 erp 配置")

    if req.ds_type == "csv_file" and not req.csv:
        raise HTTPException(400, "ds_type=csv_file 时必须提供 csv 配置")

    if req.ds_type == "db_query" and not req.db:
        raise HTTPException(400, "ds_type=db_query 时必须提供 db 配置")

    tenant_id = _get_tenant_id(current_user)
    ds_id = f"ds_{uuid.uuid4().hex[:12]}"

    cfg = DataSourceConfig(
        ds_id=ds_id,
        tenant_id=tenant_id,
        ds_type=req.ds_type,
        name=req.name,
        description=req.description,
        seasonal_index=req.seasonal_index,
        target_agents=req.target_agents,
    )

    if req.ds_type == "erp_http" and req.erp:
        cfg.erp_base_url = req.erp.base_url
        cfg.erp_orders_path = req.erp.orders_path
        cfg.erp_stock_path = req.erp.stock_path
        cfg.erp_suppliers_path = req.erp.suppliers_path
        cfg.erp_headers = req.erp.headers
        cfg.erp_params = req.erp.params
        cfg.erp_timeout = req.erp.timeout

    elif req.ds_type == "csv_file" and req.csv:
        cfg.csv_orders_file = req.csv.orders_file
        cfg.csv_stock_file = req.csv.stock_file
        cfg.csv_suppliers_file = req.csv.suppliers_file

    elif req.ds_type == "db_query" and req.db:
        cfg.db_conn_id = req.db.conn_id
        cfg.db_query_mode = req.db.query_mode
        # table 模式
        cfg.db_orders_table = req.db.orders_table
        cfg.db_orders_fields = req.db.orders_fields
        cfg.db_orders_where = req.db.orders_where
        cfg.db_orders_limit = req.db.orders_limit
        cfg.db_stock_table = req.db.stock_table
        cfg.db_stock_fields = req.db.stock_fields
        cfg.db_stock_where = req.db.stock_where
        cfg.db_suppliers_table = req.db.suppliers_table
        cfg.db_suppliers_fields = req.db.suppliers_fields
        cfg.db_suppliers_where = req.db.suppliers_where
        # sql 模式
        cfg.db_orders_sql = req.db.orders_sql
        cfg.db_stock_sql = req.db.stock_sql
        cfg.db_suppliers_sql = req.db.suppliers_sql
        cfg.db_query_params = req.db.query_params
        # ai 模式
        cfg.db_table_schemas = req.db.table_schemas

    manager = get_datasource_manager()
    manager.register(cfg)

    if req.set_active:
        manager.set_active(ds_id, tenant_id)

    return {"status": "ok", "ds_id": ds_id, "datasource": _config_to_dict(manager.get(ds_id))}


# ─── 上传 JSON 数据包 ─────────────────────────────────────────

@router.post("/upload/json", summary="直接上传 JSON 数据包作为数据源")
async def upload_json_datasource(
    req: UploadJsonRequest,
    current_user: dict = Depends(get_current_user),
):
    if not req.orders:
        raise HTTPException(400, "orders 不能为空")

    tenant_id = _get_tenant_id(current_user)
    ds_id = f"ds_{uuid.uuid4().hex[:12]}"

    cfg = DataSourceConfig(
        ds_id=ds_id,
        tenant_id=tenant_id,
        ds_type="json_upload",
        name=req.name,
        description=req.description,
        seasonal_index=req.seasonal_index,
        inline_data={
            "orders": req.orders,
            "current_stock": req.current_stock,
            "suppliers": req.suppliers,
        },
    )

    manager = get_datasource_manager()
    manager.register(cfg)

    if req.set_active:
        manager.set_active(ds_id, tenant_id)

    logger.info(f"[DataSource API] JSON上传数据源创建: id={ds_id}, orders={len(req.orders)}")
    return {
        "status": "ok",
        "ds_id": ds_id,
        "orders_count": len(req.orders),
        "stock_count": len(req.current_stock),
        "suppliers_count": len(req.suppliers),
        "datasource": _config_to_dict(manager.get(ds_id)),
    }


# ─── 上传 CSV 文件 ────────────────────────────────────────────

@router.post("/upload/csv", summary="上传 CSV 文件到服务器（用于 csv_file 类型数据源）")
async def upload_csv_file(
    file: UploadFile = File(..., description="CSV 文件（orders / stock / suppliers 之一）"),
    current_user: dict = Depends(get_current_user),
):
    """上传 CSV 到 data/uploads/ 目录。
    
    文件命名建议：orders_2026h1.csv / stock_2026h1.csv / suppliers_2026h1.csv
    上传成功后返回文件名，填入 /register 接口的 csv 参数中。
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "仅支持 .csv 文件")

    # 安全文件名（避免路径穿越）
    safe_name = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in file.filename)
    save_path = os.path.join(_UPLOADS_DIR, safe_name)

    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    # 预览行数
    try:
        text = content.decode("utf-8-sig")
        row_count = len(text.strip().splitlines()) - 1  # 减去 header 行
    except Exception:
        row_count = -1

    logger.info(f"[DataSource API] CSV 上传: {safe_name}, rows={row_count}")
    return {
        "status": "ok",
        "filename": safe_name,
        "row_count": row_count,
        "hint": f"请在 /register 接口的 csv.orders_file（或 stock_file/suppliers_file）中填写文件名: {safe_name}",
    }


# ─── 列表 / 详情 / 删除 ────────────────────────────────────────

@router.get("/list", summary="列出当前租户的所有数据源")
async def list_datasources(current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    sources = manager.list_by_tenant(tenant_id)
    return {
        "datasources": [_config_to_dict(s) for s in sources],
        "total": len(sources),
        "active_id": next((s.ds_id for s in sources if s.is_active), None),
    }


@router.get("/active/preview", summary="预览活跃数据源加载结果（前10行订单）")
async def preview_active(current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    active = manager.get_active(tenant_id)
    if not active:
        raise HTTPException(404, "当前租户尚未配置活跃数据源，请先调用 /register 或 /upload/json 注册数据源")

    try:
        dataset = await manager.load(active.ds_id)
    except Exception as e:
        raise HTTPException(500, f"数据源加载失败: {e}")

    return {
        "ds_id": active.ds_id,
        "name": active.name,
        "ds_type": active.ds_type,
        "loaded_at": dataset.loaded_at,
        "orders_count": len(dataset.orders),
        "stock_count": len(dataset.current_stock),
        "suppliers_count": len(dataset.suppliers),
        "seasonal_index": dataset.seasonal_index,
        "orders_preview": dataset.orders[:10],
        "stock_preview": dataset.current_stock[:5],
        "suppliers_preview": dataset.suppliers[:5],
    }


@router.get("/{ds_id}", summary="获取数据源详情")
async def get_datasource(ds_id: str, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    cfg = manager.get(ds_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "数据源不存在或无权访问")
    d = _config_to_dict(cfg)
    # 同时组装 db/erp 子对象，方便前端编辑回填
    d["db"] = {
        "conn_id": cfg.db_conn_id or "",
        "query_mode": cfg.db_query_mode or "table",
        "orders_table": cfg.db_orders_table or "",
        "orders_fields": cfg.db_orders_fields or "",
        "orders_where": cfg.db_orders_where or "",
        "orders_limit": cfg.db_orders_limit or 10000,
        "stock_table": cfg.db_stock_table or "",
        "stock_fields": getattr(cfg, "db_stock_fields", "") or "",
        "stock_where": getattr(cfg, "db_stock_where", "") or "",
        "suppliers_table": cfg.db_suppliers_table or "",
        "suppliers_fields": getattr(cfg, "db_suppliers_fields", "") or "",
        "suppliers_where": getattr(cfg, "db_suppliers_where", "") or "",
        "orders_sql": cfg.db_orders_sql or "",
        "stock_sql": cfg.db_stock_sql or "",
        "suppliers_sql": cfg.db_suppliers_sql or "",
        "query_params": cfg.db_query_params or {},
        "table_schemas": cfg.db_table_schemas or "",
    } if cfg.ds_type == "db_query" else None
    d["erp"] = {
        "base_url": cfg.erp_base_url or "",
        "orders_path": cfg.erp_orders_path or "/purchase/orders",
        "stock_path": cfg.erp_stock_path or "",
        "suppliers_path": cfg.erp_suppliers_path or "",
        "headers": getattr(cfg, "erp_headers", {}) or {},
        "params": cfg.erp_params or {},
        "timeout": getattr(cfg, "erp_timeout", 30) or 30,
    } if cfg.ds_type == "erp_http" else None
    d["inline_data"] = cfg.inline_data if cfg.ds_type == "json_upload" else None
    return d


@router.put("/{ds_id}", summary="更新数据源配置")
async def update_datasource(
    ds_id: str,
    req: RegisterDataSourceRequest,
    current_user: dict = Depends(get_current_user),
):
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    cfg = manager.get(ds_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "数据源不存在或无权操作")

    # 更新基础字段
    cfg.name = req.name
    cfg.description = req.description
    cfg.ds_type = req.ds_type
    cfg.seasonal_index = req.seasonal_index
    cfg.updated_at = datetime.now().isoformat()

    if req.ds_type == "erp_http" and req.erp:
        cfg.erp_base_url = req.erp.base_url
        cfg.erp_orders_path = req.erp.orders_path
        cfg.erp_stock_path = req.erp.stock_path
        cfg.erp_suppliers_path = req.erp.suppliers_path
        cfg.erp_headers = req.erp.headers
        cfg.erp_params = req.erp.params
        cfg.erp_timeout = req.erp.timeout

    elif req.ds_type == "csv_file" and req.csv:
        cfg.csv_orders_file = req.csv.orders_file
        cfg.csv_stock_file = req.csv.stock_file
        cfg.csv_suppliers_file = req.csv.suppliers_file

    elif req.ds_type == "db_query" and req.db:
        cfg.db_conn_id = req.db.conn_id
        cfg.db_query_mode = req.db.query_mode
        cfg.db_orders_table = req.db.orders_table
        cfg.db_orders_fields = req.db.orders_fields
        cfg.db_orders_where = req.db.orders_where
        cfg.db_orders_limit = req.db.orders_limit
        cfg.db_stock_table = req.db.stock_table
        cfg.db_stock_fields = req.db.stock_fields
        cfg.db_stock_where = req.db.stock_where
        cfg.db_suppliers_table = req.db.suppliers_table
        cfg.db_suppliers_fields = req.db.suppliers_fields
        cfg.db_suppliers_where = req.db.suppliers_where
        cfg.db_orders_sql = req.db.orders_sql
        cfg.db_stock_sql = req.db.stock_sql
        cfg.db_suppliers_sql = req.db.suppliers_sql
        cfg.db_query_params = req.db.query_params
        cfg.db_table_schemas = req.db.table_schemas

    manager.register(cfg)  # 覆盖写入

    if req.set_active:
        manager.set_active(ds_id, tenant_id)

    return {"status": "ok", "ds_id": ds_id, "datasource": _config_to_dict(manager.get(ds_id))}


@router.put("/{ds_id}/activate", summary="切换活跃数据源")
async def activate_datasource(ds_id: str, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    ok = manager.set_active(ds_id, tenant_id)
    if not ok:
        raise HTTPException(404, "数据源不存在或无权操作")
    return {"status": "ok", "active_ds_id": ds_id}


@router.delete("/{ds_id}", summary="删除数据源")
async def delete_datasource(ds_id: str, current_user: dict = Depends(get_current_user)):
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    ok = manager.delete(ds_id, tenant_id)
    if not ok:
        raise HTTPException(404, "数据源不存在或无权操作")
    return {"status": "ok"}


@router.post("/{ds_id}/test", summary="测试数据源连通性（db_query / erp_http）")
async def test_datasource(ds_id: str, current_user: dict = Depends(get_current_user)):
    """快速测试数据源是否可达，返回加载的记录数量（不存储结果）"""
    tenant_id = _get_tenant_id(current_user)
    manager = get_datasource_manager()
    cfg = manager.get(ds_id)
    if not cfg or cfg.tenant_id != tenant_id:
        raise HTTPException(404, "数据源不存在或无权访问")
    try:
        dataset = await manager.load(ds_id)
        return {
            "status": "ok",
            "ds_id": ds_id,
            "ds_type": cfg.ds_type,
            "orders_count": len(dataset.orders),
            "stock_count": len(dataset.current_stock),
            "suppliers_count": len(dataset.suppliers),
            "loaded_at": dataset.loaded_at,
        }
    except Exception as e:
        return {"status": "error", "ds_id": ds_id, "error": str(e)}

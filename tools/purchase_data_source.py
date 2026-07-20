"""数据源适配层

支持四种动态数据来源：
  1. json_upload  — 前端直接上传 JSON 数据（orders / stock / suppliers）
  2. erp_http     — 调用外部 ERP/采购系统 REST API 拉取数据
  3. csv_file     — 读取服务器本地 CSV 文件（已上传到 data/uploads/）
  4. db_query     — 连接数据库执行 SQL 查询（MySQL / PostgreSQL / SQLite）

使用流程：
  1. 调用方通过 API（/datasource/register）注册一个数据源配置
  2. Agent 在运行前调用 PurchaseDataSourceManager.load() 加载数据
  3. 加载结果统一返回 PurchaseDataSet(orders, current_stock, suppliers)

数据源配置持久化在 MySQL 表 sys_datasource，按 tenant_id 隔离。
"""

from __future__ import annotations

import csv
import io
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
from loguru import logger

_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
_UPLOADS_DIR = os.path.join(_DATA_DIR, "uploads")
os.makedirs(_UPLOADS_DIR, exist_ok=True)


# ─── 数据结构 ──────────────────────────────────────────────────

@dataclass
class PurchaseDataSet:
    """从数据源加载后的标准化数据集"""
    orders: List[Dict[str, Any]] = field(default_factory=list)
    current_stock: List[Dict[str, Any]] = field(default_factory=list)
    suppliers: List[Dict[str, Any]] = field(default_factory=list)
    seasonal_index: Dict[str, float] = field(default_factory=dict)
    source_type: str = ""          # json_upload / erp_http / csv_file / db_query
    source_name: str = ""          # 用户自定义名称
    loaded_at: str = ""            # 加载时间 ISO8601
    row_count: int = 0             # 订单行数

    # db_query ai 模式专用：表结构由 LLM 生成 SQL 后再执行
    ai_mode: bool = False          # 是否为 ai 模式
    ai_table_schemas: str = ""     # 表结构描述（传给 LLM）
    ai_conn_id: str = ""           # 数据库连接 ID（LLM 生成 SQL 后由 Agent 执行）
    ai_db_type: str = ""           # 数据库类型（mysql/postgresql/sqlite）

    def is_empty(self) -> bool:
        """ai 模式下不视为空（由 Agent 自行生成 SQL 执行）"""
        if self.ai_mode:
            return False
        return len(self.orders) == 0


@dataclass
class DataSourceConfig:
    """数据源配置（持久化）"""
    ds_id: str                          # 唯一ID
    tenant_id: str                      # 租户ID
    ds_type: str                        # json_upload / erp_http / csv_file / db_query
    name: str                           # 展示名称
    description: str = ""

    # json_upload：内联存储上传的数据（订单量不大时）
    inline_data: Optional[Dict[str, Any]] = None

    # erp_http：外部 REST API 参数
    erp_base_url: str = ""             # 如 http://erp.example.com/api
    erp_orders_path: str = "/purchase/orders"
    erp_stock_path: str = "/inventory/stock"
    erp_suppliers_path: str = "/suppliers/performance"
    erp_headers: Dict[str, str] = field(default_factory=dict)
    erp_params: Dict[str, str] = field(default_factory=dict)  # 附加查询参数（如 year=2026&half=1）
    erp_timeout: int = 30

    # csv_file：本地 CSV 文件名（已上传到 data/uploads/）
    csv_orders_file: str = ""
    csv_stock_file: str = ""
    csv_suppliers_file: str = ""

    # db_query：引用独立管理的数据库连接 + 查询规则
    # 连接配置在 tools/db_connection.py 中单独维护，多个数据源可复用同一连接
    db_conn_id: str = ""               # 关联的 DbConnectionConfig.conn_id

    # 查询规则（三选一：table_mode 或 sql_mode 或 ai_mode）
    # table_mode：指定表名 + 字段映射，系统自动生成 SQL
    db_query_mode: str = "table"       # table / sql / ai
    # table 模式：
    db_orders_table: str = ""          # 订单主表名，如 purchase_orders
    db_orders_fields: str = ""         # 字段映射 JSON，如 {"order_id":"id","sku_name":"product_name"}，空则 SELECT *
    db_orders_where: str = ""          # WHERE 条件（不含 WHERE 关键字），如 YEAR(order_date)=2026
    db_orders_limit: int = 10000       # 最大拉取行数
    db_stock_table: str = ""           # 库存表名（可选）
    db_stock_fields: str = ""
    db_stock_where: str = ""
    db_suppliers_table: str = ""       # 供应商表名（可选）
    db_suppliers_fields: str = ""
    db_suppliers_where: str = ""
    # sql 模式：自定义 SQL（支持 :param 命名参数占位符）
    db_orders_sql: str = ""
    db_stock_sql: str = ""
    db_suppliers_sql: str = ""
    # sql 模式参数：运行时注入，如 {"year": 2026, "half": 1}
    db_query_params: Dict[str, Any] = field(default_factory=dict)
    # ai 模式：只提供表名和 DDL/字段描述，让 Agent 自行生成 SQL（不在此处执行）
    db_table_schemas: str = ""         # 表结构描述，JSON 或自然语言，传给 Agent

    # 季节指数（各来源通用）
    seasonal_index: Dict[str, float] = field(default_factory=dict)

    # 目标 Agent 列表：哪些 Agent 可以使用此数据源（空列表 = 所有 Agent 均可访问）
    # 示例：["采购Agent"] 表示仅采购Agent使用；["采购Agent","数据分析Agent"] 表示多个Agent共享
    target_agents: List[str] = field(default_factory=list)

    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    is_active: bool = True


# ─── MySQL 持久化工具 ─────────────────────────────────────────

def _db():
    from config import database as db
    return db


def _cfg_to_row(cfg: DataSourceConfig) -> dict:
    """将 DataSourceConfig 转为 MySQL 写入字典"""
    return {
        "ds_id": cfg.ds_id,
        "tenant_id": cfg.tenant_id,
        "ds_type": cfg.ds_type,
        "name": cfg.name,
        "description": cfg.description or "",
        "is_active": 1 if cfg.is_active else 0,
        "seasonal_index": json.dumps(cfg.seasonal_index or {}, ensure_ascii=False),
        "target_agents": json.dumps(cfg.target_agents or [], ensure_ascii=False),
        "inline_data": json.dumps(cfg.inline_data, ensure_ascii=False) if cfg.inline_data else None,
        "erp_base_url": cfg.erp_base_url or "",
        "erp_orders_path": cfg.erp_orders_path or "/purchase/orders",
        "erp_stock_path": cfg.erp_stock_path or "",
        "erp_suppliers_path": cfg.erp_suppliers_path or "",
        "erp_headers": json.dumps(cfg.erp_headers or {}, ensure_ascii=False),
        "erp_params": json.dumps(cfg.erp_params or {}, ensure_ascii=False),
        "erp_timeout": cfg.erp_timeout or 30,
        "csv_orders_file": cfg.csv_orders_file or "",
        "csv_stock_file": cfg.csv_stock_file or "",
        "csv_suppliers_file": cfg.csv_suppliers_file or "",
        "db_conn_id": cfg.db_conn_id or "",
        "db_query_mode": cfg.db_query_mode or "table",
        "db_orders_table": cfg.db_orders_table or "",
        "db_orders_fields": cfg.db_orders_fields or "",
        "db_orders_where": cfg.db_orders_where or "",
        "db_orders_limit": cfg.db_orders_limit or 10000,
        "db_stock_table": cfg.db_stock_table or "",
        "db_stock_fields": cfg.db_stock_fields or "",
        "db_stock_where": cfg.db_stock_where or "",
        "db_suppliers_table": cfg.db_suppliers_table or "",
        "db_suppliers_fields": cfg.db_suppliers_fields or "",
        "db_suppliers_where": cfg.db_suppliers_where or "",
        "db_orders_sql": cfg.db_orders_sql or "",
        "db_stock_sql": cfg.db_stock_sql or "",
        "db_suppliers_sql": cfg.db_suppliers_sql or "",
        "db_query_params": json.dumps(cfg.db_query_params or {}, ensure_ascii=False),
        "db_table_schemas": cfg.db_table_schemas or "",
    }


def _row_to_cfg(row: dict) -> DataSourceConfig:
    """将 MySQL 行转为 DataSourceConfig"""
    def _json(v, default):
        if v is None:
            return default
        if isinstance(v, (dict, list)):
            return v
        try:
            return json.loads(v)
        except Exception:
            return default

    def _str(v):
        return v.isoformat() if hasattr(v, "isoformat") else str(v or "")

    return DataSourceConfig(
        ds_id=row["ds_id"],
        tenant_id=row["tenant_id"],
        ds_type=row["ds_type"],
        name=row["name"],
        description=row.get("description") or "",
        is_active=bool(row.get("is_active", 1)),
        seasonal_index=_json(row.get("seasonal_index"), {}),
        target_agents=_json(row.get("target_agents"), []),
        inline_data=_json(row.get("inline_data"), None),
        erp_base_url=row.get("erp_base_url") or "",
        erp_orders_path=row.get("erp_orders_path") or "/purchase/orders",
        erp_stock_path=row.get("erp_stock_path") or "",
        erp_suppliers_path=row.get("erp_suppliers_path") or "",
        erp_headers=_json(row.get("erp_headers"), {}),
        erp_params=_json(row.get("erp_params"), {}),
        erp_timeout=int(row.get("erp_timeout") or 30),
        csv_orders_file=row.get("csv_orders_file") or "",
        csv_stock_file=row.get("csv_stock_file") or "",
        csv_suppliers_file=row.get("csv_suppliers_file") or "",
        db_conn_id=row.get("db_conn_id") or "",
        db_query_mode=row.get("db_query_mode") or "table",
        db_orders_table=row.get("db_orders_table") or "",
        db_orders_fields=row.get("db_orders_fields") or "",
        db_orders_where=row.get("db_orders_where") or "",
        db_orders_limit=int(row.get("db_orders_limit") or 10000),
        db_stock_table=row.get("db_stock_table") or "",
        db_stock_fields=row.get("db_stock_fields") or "",
        db_stock_where=row.get("db_stock_where") or "",
        db_suppliers_table=row.get("db_suppliers_table") or "",
        db_suppliers_fields=row.get("db_suppliers_fields") or "",
        db_suppliers_where=row.get("db_suppliers_where") or "",
        db_orders_sql=row.get("db_orders_sql") or "",
        db_stock_sql=row.get("db_stock_sql") or "",
        db_suppliers_sql=row.get("db_suppliers_sql") or "",
        db_query_params=_json(row.get("db_query_params"), {}),
        db_table_schemas=row.get("db_table_schemas") or "",
        created_at=_str(row.get("created_at")),
        updated_at=_str(row.get("updated_at")),
    )


# ─── CSV 解析工具 ─────────────────────────────────────────────

def _parse_csv_orders(filepath: str) -> List[Dict[str, Any]]:
    """解析订单 CSV，期望列：
    order_id, sku_id, sku_name, category, supplier_id, supplier_name,
    quantity, unit_price, order_date, is_urgent
    """
    rows = []
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "order_id": row.get("order_id", ""),
                "sku_id": row.get("sku_id", ""),
                "sku_name": row.get("sku_name", ""),
                "category": row.get("category", ""),
                "supplier_id": row.get("supplier_id", ""),
                "supplier_name": row.get("supplier_name", ""),
                "quantity": float(row.get("quantity", 0) or 0),
                "unit_price": float(row.get("unit_price", 0) or 0),
                "order_date": row.get("order_date", ""),
                "is_urgent": str(row.get("is_urgent", "false")).lower() in ("true", "1", "yes"),
            })
    return rows


def _parse_csv_stock(filepath: str) -> List[Dict[str, Any]]:
    """解析库存 CSV，期望列：sku_id, sku_name, stock_qty, unit_cost, lead_time_days"""
    rows = []
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "sku_id": row.get("sku_id", ""),
                "sku_name": row.get("sku_name", ""),
                "stock_qty": float(row.get("stock_qty", 0) or 0),
                "unit_cost": float(row.get("unit_cost", 0) or 0),
                "lead_time_days": int(row.get("lead_time_days", 14) or 14),
            })
    return rows


def _parse_csv_suppliers(filepath: str) -> List[Dict[str, Any]]:
    """解析供应商 CSV，期望列：
    supplier_id, supplier_name, delivery_rate, quality_rate,
    price_deviation, complaint_count, order_count
    """
    rows = []
    with open(filepath, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "supplier_id": row.get("supplier_id", ""),
                "supplier_name": row.get("supplier_name", ""),
                "delivery_rate": float(row.get("delivery_rate", 0.9) or 0.9),
                "quality_rate": float(row.get("quality_rate", 0.95) or 0.95),
                "price_deviation": float(row.get("price_deviation", 0) or 0),
                "complaint_count": int(row.get("complaint_count", 0) or 0),
                "order_count": int(row.get("order_count", 1) or 1),
            })
    return rows


# ─── 主类 ─────────────────────────────────────────────────────

class PurchaseDataSourceManager:
    """采购数据源管理器（持久化到 MySQL sys_datasource）

    职责：
    - 注册/更新/删除数据源配置
    - 按 tenant_id 隔离
    - 提供 load(ds_id) 方法，统一加载并返回 PurchaseDataSet
    """

    def register(self, config: DataSourceConfig) -> DataSourceConfig:
        """注册或更新数据源配置"""
        r = _cfg_to_row(config)
        _db().execute(
            """INSERT INTO sys_datasource
               (ds_id, tenant_id, ds_type, name, description, is_active,
                seasonal_index, target_agents, inline_data,
                erp_base_url, erp_orders_path, erp_stock_path, erp_suppliers_path,
                erp_headers, erp_params, erp_timeout,
                csv_orders_file, csv_stock_file, csv_suppliers_file,
                db_conn_id, db_query_mode,
                db_orders_table, db_orders_fields, db_orders_where, db_orders_limit,
                db_stock_table, db_stock_fields, db_stock_where,
                db_suppliers_table, db_suppliers_fields, db_suppliers_where,
                db_orders_sql, db_stock_sql, db_suppliers_sql,
                db_query_params, db_table_schemas)
               VALUES (%(ds_id)s,%(tenant_id)s,%(ds_type)s,%(name)s,%(description)s,%(is_active)s,
                %(seasonal_index)s,%(target_agents)s,%(inline_data)s,
                %(erp_base_url)s,%(erp_orders_path)s,%(erp_stock_path)s,%(erp_suppliers_path)s,
                %(erp_headers)s,%(erp_params)s,%(erp_timeout)s,
                %(csv_orders_file)s,%(csv_stock_file)s,%(csv_suppliers_file)s,
                %(db_conn_id)s,%(db_query_mode)s,
                %(db_orders_table)s,%(db_orders_fields)s,%(db_orders_where)s,%(db_orders_limit)s,
                %(db_stock_table)s,%(db_stock_fields)s,%(db_stock_where)s,
                %(db_suppliers_table)s,%(db_suppliers_fields)s,%(db_suppliers_where)s,
                %(db_orders_sql)s,%(db_stock_sql)s,%(db_suppliers_sql)s,
                %(db_query_params)s,%(db_table_schemas)s)
               ON DUPLICATE KEY UPDATE
                 ds_type=VALUES(ds_type), name=VALUES(name), description=VALUES(description),
                 is_active=VALUES(is_active), seasonal_index=VALUES(seasonal_index),
                 target_agents=VALUES(target_agents), inline_data=VALUES(inline_data),
                 erp_base_url=VALUES(erp_base_url), erp_orders_path=VALUES(erp_orders_path),
                 erp_stock_path=VALUES(erp_stock_path), erp_suppliers_path=VALUES(erp_suppliers_path),
                 erp_headers=VALUES(erp_headers), erp_params=VALUES(erp_params),
                 erp_timeout=VALUES(erp_timeout),
                 csv_orders_file=VALUES(csv_orders_file), csv_stock_file=VALUES(csv_stock_file),
                 csv_suppliers_file=VALUES(csv_suppliers_file),
                 db_conn_id=VALUES(db_conn_id), db_query_mode=VALUES(db_query_mode),
                 db_orders_table=VALUES(db_orders_table), db_orders_fields=VALUES(db_orders_fields),
                 db_orders_where=VALUES(db_orders_where), db_orders_limit=VALUES(db_orders_limit),
                 db_stock_table=VALUES(db_stock_table), db_stock_fields=VALUES(db_stock_fields),
                 db_stock_where=VALUES(db_stock_where),
                 db_suppliers_table=VALUES(db_suppliers_table), db_suppliers_fields=VALUES(db_suppliers_fields),
                 db_suppliers_where=VALUES(db_suppliers_where),
                 db_orders_sql=VALUES(db_orders_sql), db_stock_sql=VALUES(db_stock_sql),
                 db_suppliers_sql=VALUES(db_suppliers_sql),
                 db_query_params=VALUES(db_query_params), db_table_schemas=VALUES(db_table_schemas),
                 updated_at=NOW()""",
            r
        )
        logger.info(f"[DataSource] 注册数据源: id={config.ds_id}, type={config.ds_type}, tenant={config.tenant_id}")
        return config

    def get(self, ds_id: str) -> Optional[DataSourceConfig]:
        row = _db().query_one("SELECT * FROM sys_datasource WHERE ds_id=%s", (ds_id,))
        if not row:
            return None
        return _row_to_cfg(row)

    def list_by_tenant(self, tenant_id: str) -> List[DataSourceConfig]:
        rows = _db().query_all(
            "SELECT * FROM sys_datasource WHERE tenant_id=%s ORDER BY updated_at DESC",
            (tenant_id,)
        )
        return [_row_to_cfg(r) for r in rows]

    def delete(self, ds_id: str, tenant_id: str) -> bool:
        affected = _db().execute(
            "DELETE FROM sys_datasource WHERE ds_id=%s AND tenant_id=%s",
            (ds_id, tenant_id)
        )
        return affected > 0

    # agent 中文名 → agent_key 的映射（前端下拉存 key，Agent 运行时传中文名）
    _AGENT_KEY_MAP: Dict[str, str] = {
        "采购Agent": "purchase",
        "数据分析Agent": "purchase_analysis",
        "仓储Agent": "warehouse",
        "质控Agent": "quality",
        "文档Agent": "document",
        "物流Agent": "logistics",
        "合规Agent": "compliance",
        "风控Agent": "risk_control",
        "操作Agent": "operation",
        "销售Agent": "sales",
        "财务Agent": "finance",
    }

    def _agent_identifiers(self, agent_name: str) -> set:
        """返回 agent_name 对应的所有可能标识符（中文名 + key），用于宽松匹配"""
        identifiers = {agent_name}
        key = self._AGENT_KEY_MAP.get(agent_name)
        if key:
            identifiers.add(key)
        # 反向：如果传入的是 key，也能找到中文名
        for cn, k in self._AGENT_KEY_MAP.items():
            if k == agent_name:
                identifiers.add(cn)
        return identifiers

    def get_active(
        self, tenant_id: str, agent_name: Optional[str] = None
    ) -> Optional[DataSourceConfig]:
        """获取当前租户的活跃数据源。

        匹配优先级：
        1. is_active=True 且 target_agents 包含 agent_name（支持中文名/key 双向匹配）
        2. is_active=True 且 target_agents 为空（通用数据源，所有 Agent 均可用）
        3. agent_name 为 None 时，直接返回第一个 is_active=True 的数据源
        """
        sources = self.list_by_tenant(tenant_id)
        if not agent_name:
            for s in sources:
                if s.is_active:
                    return s
            return None

        # 构建当前 agent 的所有可能标识符（中文名 + key）
        identifiers = self._agent_identifiers(agent_name)

        # 优先：target_agents 与任意标识符交集匹配
        for s in sources:
            if s.is_active and s.target_agents:
                if identifiers & set(s.target_agents):
                    return s
        # 降级：target_agents 为空（通用数据源）
        for s in sources:
            if s.is_active and not s.target_agents:
                return s
        return None

    def set_active(self, ds_id: str, tenant_id: str) -> bool:
        """将指定数据源设为活跃，同时将同租户其他数据源设为非活跃"""
        # 检查目标记录存在
        row = _db().query_one(
            "SELECT ds_id FROM sys_datasource WHERE ds_id=%s AND tenant_id=%s",
            (ds_id, tenant_id)
        )
        if not row:
            return False
        # 全部置为非活跃
        _db().execute(
            "UPDATE sys_datasource SET is_active=0 WHERE tenant_id=%s",
            (tenant_id,)
        )
        # 目标置为活跃
        _db().execute(
            "UPDATE sys_datasource SET is_active=1, updated_at=NOW() WHERE ds_id=%s AND tenant_id=%s",
            (ds_id, tenant_id)
        )
        return True

    async def load(self, ds_id: str) -> PurchaseDataSet:
        """加载数据源，返回标准化 PurchaseDataSet"""
        cfg = self.get(ds_id)
        if not cfg:
            raise ValueError(f"数据源不存在: {ds_id}")

        if cfg.ds_type == "json_upload":
            return self._load_json_upload(cfg)
        elif cfg.ds_type == "erp_http":
            return await self._load_erp_http(cfg)
        elif cfg.ds_type == "csv_file":
            return self._load_csv_file(cfg)
        elif cfg.ds_type == "db_query":
            return self._load_db_query(cfg)
        else:
            raise ValueError(f"不支持的数据源类型: {cfg.ds_type}")

    async def load_active(
        self, tenant_id: str, agent_name: Optional[str] = None
    ) -> PurchaseDataSet:
        """加载当前租户的活跃数据源，支持按 Agent 名称精准匹配。

        Args:
            tenant_id: 租户ID
            agent_name: 调用方 Agent 名称，用于精准匹配 target_agents 字段
        """
        cfg = self.get_active(tenant_id, agent_name=agent_name)
        if not cfg:
            logger.warning(
                f"[DataSource] 租户 {tenant_id} 没有可用数据源"
                f"（agent={agent_name}）"
            )
            return PurchaseDataSet(source_type="none", source_name="无数据源")
        logger.info(
            f"[DataSource] 加载数据源: ds_id={cfg.ds_id}, name={cfg.name}"
            f", agent={agent_name}, tenant={tenant_id}"
        )
        return await self.load(cfg.ds_id)

    # ── 各类型加载实现 ────────────────────────────────────────

    def _load_json_upload(self, cfg: DataSourceConfig) -> PurchaseDataSet:
        data = cfg.inline_data or {}
        orders = data.get("orders", [])
        stock = data.get("current_stock", [])
        suppliers = data.get("suppliers", [])
        logger.info(f"[DataSource] json_upload 加载: orders={len(orders)}, stock={len(stock)}, suppliers={len(suppliers)}")
        return PurchaseDataSet(
            orders=orders,
            current_stock=stock,
            suppliers=suppliers,
            seasonal_index=cfg.seasonal_index or {},
            source_type="json_upload",
            source_name=cfg.name,
            loaded_at=datetime.now().isoformat(),
            row_count=len(orders),
        )

    async def _load_erp_http(self, cfg: DataSourceConfig) -> PurchaseDataSet:
        """通过 HTTP 从 ERP 系统拉取采购数据"""
        base = cfg.erp_base_url.rstrip("/")
        headers = cfg.erp_headers or {}
        params = cfg.erp_params or {}
        timeout = cfg.erp_timeout or 30

        async with httpx.AsyncClient(timeout=timeout) as client:
            orders, stock, suppliers = [], [], []

            # 拉取采购订单
            if cfg.erp_orders_path:
                url = base + cfg.erp_orders_path
                try:
                    resp = await client.get(url, headers=headers, params=params)
                    resp.raise_for_status()
                    body = resp.json()
                    # 兼容 {"data": [...]} 或直接 [...]
                    orders = body.get("data", body) if isinstance(body, dict) else body
                    logger.info(f"[DataSource] ERP 订单拉取成功: {len(orders)} 条")
                except Exception as e:
                    logger.error(f"[DataSource] ERP 订单拉取失败: {e}")
                    raise RuntimeError(f"ERP 采购订单接口请求失败: {e}")

            # 拉取库存（可选）
            if cfg.erp_stock_path:
                url = base + cfg.erp_stock_path
                try:
                    resp = await client.get(url, headers=headers, params=params)
                    resp.raise_for_status()
                    body = resp.json()
                    stock = body.get("data", body) if isinstance(body, dict) else body
                    logger.info(f"[DataSource] ERP 库存拉取成功: {len(stock)} 条")
                except Exception as e:
                    logger.warning(f"[DataSource] ERP 库存拉取失败（忽略）: {e}")

            # 拉取供应商绩效（可选）
            if cfg.erp_suppliers_path:
                url = base + cfg.erp_suppliers_path
                try:
                    resp = await client.get(url, headers=headers, params=params)
                    resp.raise_for_status()
                    body = resp.json()
                    suppliers = body.get("data", body) if isinstance(body, dict) else body
                    logger.info(f"[DataSource] ERP 供应商拉取成功: {len(suppliers)} 条")
                except Exception as e:
                    logger.warning(f"[DataSource] ERP 供应商拉取失败（忽略）: {e}")

        return PurchaseDataSet(
            orders=orders,
            current_stock=stock,
            suppliers=suppliers,
            seasonal_index=cfg.seasonal_index or {},
            source_type="erp_http",
            source_name=cfg.name,
            loaded_at=datetime.now().isoformat(),
            row_count=len(orders),
        )

    def _load_csv_file(self, cfg: DataSourceConfig) -> PurchaseDataSet:
        """从本地 CSV 文件读取采购数据"""
        orders, stock, suppliers = [], [], []

        if cfg.csv_orders_file:
            fpath = os.path.join(_UPLOADS_DIR, cfg.csv_orders_file)
            if os.path.exists(fpath):
                orders = _parse_csv_orders(fpath)
                logger.info(f"[DataSource] CSV 订单读取: {len(orders)} 条")
            else:
                raise FileNotFoundError(f"订单 CSV 文件不存在: {cfg.csv_orders_file}")

        if cfg.csv_stock_file:
            fpath = os.path.join(_UPLOADS_DIR, cfg.csv_stock_file)
            if os.path.exists(fpath):
                stock = _parse_csv_stock(fpath)
                logger.info(f"[DataSource] CSV 库存读取: {len(stock)} 条")
            else:
                logger.warning(f"[DataSource] CSV 库存文件不存在: {cfg.csv_stock_file}")

        if cfg.csv_suppliers_file:
            fpath = os.path.join(_UPLOADS_DIR, cfg.csv_suppliers_file)
            if os.path.exists(fpath):
                suppliers = _parse_csv_suppliers(fpath)
                logger.info(f"[DataSource] CSV 供应商读取: {len(suppliers)} 条")
            else:
                logger.warning(f"[DataSource] CSV 供应商文件不存在: {cfg.csv_suppliers_file}")

        return PurchaseDataSet(
            orders=orders,
            current_stock=stock,
            suppliers=suppliers,
            seasonal_index=cfg.seasonal_index or {},
            source_type="csv_file",
            source_name=cfg.name,
            loaded_at=datetime.now().isoformat(),
            row_count=len(orders),
        )

    def _load_db_query(self, cfg: DataSourceConfig) -> PurchaseDataSet:
        """通过数据库连接执行查询，支持三种模式：
        
        - table 模式：指定表名 + 字段映射 + WHERE 条件，系统自动生成 SQL
        - sql   模式：自定义 SQL，支持 :param 命名参数占位符
        - ai    模式：仅提供表结构描述，由 Agent 生成 SQL（此处不执行，返回空集）
        
        连接配置通过 db_conn_id 引用独立的 DbConnectionConfig，
        详见 tools/db_connection.py。
        """
        from tools.db_connection import get_db_connection_manager, execute_query

        if not cfg.db_conn_id:
            raise ValueError("db_query 数据源未关联数据库连接，请先在数据库连接管理中创建连接")

        conn_mgr = get_db_connection_manager()
        conn_cfg = conn_mgr.get(cfg.db_conn_id)
        if not conn_cfg:
            raise ValueError(f"关联的数据库连接不存在: {cfg.db_conn_id}，请检查数据库连接管理")

        mode = cfg.db_query_mode or "table"

        # ai 模式：不在此处执行 SQL，由 Agent 调用 LLM 生成 SQL 后再执行
        if mode == "ai":
            logger.info(f"[DataSource] db_query ai 模式，携带表结构传给 Agent 生成 SQL")
            return PurchaseDataSet(
                source_type="db_query",
                source_name=cfg.name,
                loaded_at=datetime.now().isoformat(),
                row_count=0,
                ai_mode=True,
                ai_table_schemas=cfg.db_table_schemas or "",
                ai_conn_id=cfg.db_conn_id,
                ai_db_type=conn_cfg.db_type,
            )

        orders, stock, suppliers = [], [], []
        conn = None

        try:
            conn = get_db_connection_manager().open(cfg.db_conn_id)[0]
            db_type = conn_cfg.db_type

            if mode == "table":
                orders = self._query_table(conn, db_type, cfg.db_orders_table, cfg.db_orders_fields, cfg.db_orders_where, cfg.db_orders_limit or 10000)
                logger.info(f"[DataSource] DB table 订单查询: {len(orders)} 条")
                if cfg.db_stock_table:
                    try:
                        stock = self._query_table(conn, db_type, cfg.db_stock_table, cfg.db_stock_fields, cfg.db_stock_where)
                        logger.info(f"[DataSource] DB table 库存查询: {len(stock)} 条")
                    except Exception as e:
                        logger.warning(f"[DataSource] DB table 库存查询失败（忽略）: {e}")
                if cfg.db_suppliers_table:
                    try:
                        suppliers = self._query_table(conn, db_type, cfg.db_suppliers_table, cfg.db_suppliers_fields, cfg.db_suppliers_where)
                        logger.info(f"[DataSource] DB table 供应商查询: {len(suppliers)} 条")
                    except Exception as e:
                        logger.warning(f"[DataSource] DB table 供应商查询失败（忽略）: {e}")

            elif mode == "sql":
                params = cfg.db_query_params or {}
                if cfg.db_orders_sql:
                    sql, bind = _build_sql_with_params(cfg.db_orders_sql, params, db_type)
                    orders = execute_query(conn, sql, db_type, bind)
                    logger.info(f"[DataSource] DB sql 订单查询: {len(orders)} 条")
                if cfg.db_stock_sql:
                    try:
                        sql, bind = _build_sql_with_params(cfg.db_stock_sql, params, db_type)
                        stock = execute_query(conn, sql, db_type, bind)
                        logger.info(f"[DataSource] DB sql 库存查询: {len(stock)} 条")
                    except Exception as e:
                        logger.warning(f"[DataSource] DB sql 库存查询失败（忽略）: {e}")
                if cfg.db_suppliers_sql:
                    try:
                        sql, bind = _build_sql_with_params(cfg.db_suppliers_sql, params, db_type)
                        suppliers = execute_query(conn, sql, db_type, bind)
                        logger.info(f"[DataSource] DB sql 供应商查询: {len(suppliers)} 条")
                    except Exception as e:
                        logger.warning(f"[DataSource] DB sql 供应商查询失败（忽略）: {e}")
            else:
                raise ValueError(f"不支持的查询模式: {mode}，请使用 table / sql / ai")

        except Exception as e:
            logger.error(f"[DataSource] 数据库查询失败: {e}")
            raise RuntimeError(f"数据库数据源加载失败: {e}")
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

        return PurchaseDataSet(
            orders=orders,
            current_stock=stock,
            suppliers=suppliers,
            seasonal_index=cfg.seasonal_index or {},
            source_type="db_query",
            source_name=cfg.name,
            loaded_at=datetime.now().isoformat(),
            row_count=len(orders),
        )

    def _query_table(
        self, conn, db_type: str, table: str, fields_json: str, where: str, limit: int = 10000
    ) -> List[Dict[str, Any]]:
        """table 模式：根据表名 + 字段映射 + WHERE 自动生成并执行 SQL"""
        from tools.db_connection import execute_query
        if not table:
            return []
        # 解析字段映射 {"目标字段": "源字段"} 或 {"源字段": "别名"}
        select_clause = "*"
        if fields_json:
            try:
                field_map: Dict[str, str] = json.loads(fields_json)
                # 支持两种格式：{"source_col": "alias"} → source_col AS alias
                parts = [f"`{src}` AS `{alias}`" if db_type == "mysql" else f'"{src}" AS "{alias}"'
                         for src, alias in field_map.items()]
                select_clause = ", ".join(parts) if parts else "*"
            except Exception:
                select_clause = "*"
        sql = f"SELECT {select_clause} FROM {table}"
        if where:
            sql += f" WHERE {where}"
        sql += f" LIMIT {limit}"
        return execute_query(conn, sql, db_type)


# ─── SQL 参数化工具 ───────────────────────────────────────────

def _build_sql_with_params(sql: str, params: Dict[str, Any], db_type: str):
    """将 :param_name 风格的命名参数转换为对应数据库的绑定格式。
    
    - MySQL / SQLite: 转为 %s / ? 位置参数，返回 (sql, tuple)
    - PostgreSQL:     转为 %(name)s 命名参数（psycopg2 原生支持），返回 (sql, dict)
    
    若 SQL 中无 :param 占位符，直接返回原 SQL 和空参数。
    """
    import re
    if not params:
        return sql, None

    db_type = db_type.lower()
    pattern = re.compile(r':([a-zA-Z_][a-zA-Z0-9_]*)')
    found_keys = pattern.findall(sql)
    if not found_keys:
        return sql, None

    if db_type in ("postgresql", "postgres"):
        # psycopg2 支持 %(name)s 格式
        new_sql = pattern.sub(lambda m: f"%({m.group(1)})s", sql)
        bind = {k: params.get(k) for k in found_keys}
        return new_sql, bind
    elif db_type == "mysql":
        values = []
        def replace(m):
            values.append(params.get(m.group(1)))
            return "%s"
        new_sql = pattern.sub(replace, sql)
        return new_sql, tuple(values)
    else:  # sqlite
        values = []
        def replace(m):
            values.append(params.get(m.group(1)))
            return "?"
        new_sql = pattern.sub(replace, sql)
        return new_sql, tuple(values)


# ─── 全局单例 ─────────────────────────────────────────────────

_manager: Optional[PurchaseDataSourceManager] = None


def get_datasource_manager() -> PurchaseDataSourceManager:
    global _manager
    if _manager is None:
        _manager = PurchaseDataSourceManager()
    return _manager

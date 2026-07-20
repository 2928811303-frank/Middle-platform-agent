"""租户（公司）管理路由 - /tenants

多租户隔离设计 v2.0：
- 每个租户对应一家公司，有独立的 tenant_id
- 支持行业标识(industry)，用于驱动智能体路由和提示词选择
- 支持用户角色扩展（admin/user/sales/purchase/finance/operation/logistics）
- 用户归属于某个租户，访问数据时自动隔离
"""

import os
import json
import uuid
import secrets
import hashlib
import logging
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel

logger = logging.getLogger(__name__)

from api.auth import get_current_user

router = APIRouter(prefix="/tenants", tags=["租户管理"])

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TENANTS_FILE = os.path.join(_DATA_DIR, "tenants.json")

# 所有可用智能体列表（按供应链链路排序）
ALL_AGENTS = [
    # 医药供应链核心智能体
    "采购Agent",      # 采购决策、供应商管理、补货
    "数据分析Agent",  # 全品类经营分析、需求预测、报表
    "仓储Agent",      # 库位管理、温湿度监控、盘点
    "质管Agent",      # 首营审核、入库验收、不合格品处置
    "物流Agent",      # 配送路线、冷链监控、签收管理
    "合规Agent",      # GSP合规、追溯、资质
    "风控Agent",      # 价格/回款/供应商风险预警
    "文档Agent",      # OCR、随货同行单、GSP台账
    "操作Agent",      # FSM+RPA 业务操作执行
    # 通用行业智能体
    "销售Agent",
    "财务Agent",
]

# 支持的行业列表
ALL_INDUSTRIES = ["医药", "电商", "制造", "零售", "物流", "金融", "通用"]

# 支持的用户角色
ALL_ROLES = ["admin", "user", "sales", "purchase", "finance", "operation", "logistics", "compliance"]

# 默认权限
DEFAULT_AGENT_PERMISSIONS = ["采购Agent", "物流Agent"]

# 行业默认智能体权限映射
INDUSTRY_DEFAULT_AGENTS = {
    "医药": [
        "采购Agent", "数据分析Agent", "仓储Agent", "质管Agent",
        "物流Agent", "合规Agent", "风控Agent", "文档Agent", "操作Agent",
    ],
    "电商": ["销售Agent", "物流Agent", "财务Agent"],
    "制造": ["采购Agent", "数据分析Agent", "物流Agent", "财务Agent"],
    "零售": ["销售Agent", "财务Agent"],
    "物流": ["物流Agent", "财务Agent", "风控Agent"],
    "金融": ["财务Agent", "风控Agent", "合规Agent"],
    "通用": ALL_AGENTS,
}


# ─── 数据操作 ─────────────────────────────────────────────────

def _load_tenants() -> dict:
    if os.path.exists(TENANTS_FILE):
        with open(TENANTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    default_tenants = {
        "default": {
            "tenant_id": "default",
            "name": "默认公司",
            "description": "系统默认租户",
            "industry": "通用",
            "enabled": True,
            "allowed_agents": ALL_AGENTS,
            "allowed_features": ["chat", "rag", "rpa", "agent", "model_config", "skills", "prompts"],
            "allowed_roles": ALL_ROLES,
            "created_at": datetime.utcnow().isoformat(),
            "config": {}
        }
    }
    _save_tenants(default_tenants)
    return default_tenants


def _save_tenants(tenants: dict):
    os.makedirs(_DATA_DIR, exist_ok=True)
    with open(TENANTS_FILE, "w", encoding="utf-8") as f:
        json.dump(tenants, f, ensure_ascii=False, indent=2)


def get_tenant(tenant_id: str) -> Optional[dict]:
    tenants = _load_tenants()
    return tenants.get(tenant_id)


def get_user_tenant_id(username: str) -> str:
    """从用户信息中获取 tenant_id，默认返回 'default'"""
    from api.auth_routes import _load_users_json
    users = _load_users_json()
    user = users.get(username, {})
    return user.get("tenant_id", "default")


# ─── 请求模型 ─────────────────────────────────────────────────

class CreateTenantRequest(BaseModel):
    name: str
    description: Optional[str] = ""
    industry: str = "通用"
    allowed_agents: Optional[List[str]] = None
    allowed_features: Optional[List[str]] = None
    allowed_roles: Optional[List[str]] = None
    config: Optional[dict] = {}


class UpdateTenantRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    industry: Optional[str] = None
    enabled: Optional[bool] = None
    allowed_agents: Optional[List[str]] = None
    allowed_features: Optional[List[str]] = None
    allowed_roles: Optional[List[str]] = None
    config: Optional[dict] = None


# ─── 接口 ─────────────────────────────────────────────────────

@router.get("", summary="获取租户列表")
async def list_tenants(current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    tenants = _load_tenants()
    result = []
    for tid, info in tenants.items():
        result.append({
            "tenant_id": tid,
            "name": info.get("name", tid),
            "description": info.get("description", ""),
            "industry": info.get("industry", "通用"),
            "enabled": info.get("enabled", True),
            "allowed_agents": info.get("allowed_agents", DEFAULT_AGENT_PERMISSIONS),
            "allowed_features": info.get("allowed_features", []),
            "allowed_roles": info.get("allowed_roles", ["admin", "user"]),
            "created_at": info.get("created_at", ""),
        })
    return {"tenants": result, "total": len(result)}


@router.post("", summary="创建租户")
async def create_tenant(req: CreateTenantRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    tenants = _load_tenants()
    tenant_id = str(uuid.uuid4())[:8]
    while tenant_id in tenants:
        tenant_id = str(uuid.uuid4())[:8]

    # 按行业自动设置默认智能体权限
    industry = req.industry or "通用"
    default_agents = INDUSTRY_DEFAULT_AGENTS.get(industry, DEFAULT_AGENT_PERMISSIONS)

    tenants[tenant_id] = {
        "tenant_id": tenant_id,
        "name": req.name,
        "description": req.description or "",
        "industry": industry,
        "enabled": True,
        "allowed_agents": req.allowed_agents or default_agents,
        "allowed_features": req.allowed_features or ["chat", "agent", "skills", "prompts"],
        "allowed_roles": req.allowed_roles or ["admin", "user"],
        "created_at": datetime.utcnow().isoformat(),
        "config": req.config or {}
    }
    _save_tenants(tenants)

    # 创建租户时自动生成初始 open_api_key（永不过期）
    raw_key, _ = _create_open_key_record(tenant_id, label="初始Key（创建租户时自动生成）", expires_days=None)

    return {
        "status": "success",
        "tenant_id": tenant_id,
        "message": f"租户 {req.name} 创建成功",
        "open_api_key": raw_key,       # ⚠️ 仅此一次，请立即保存
        "open_api_key_tip": "此 Key 只展示一次，请立即保存，后续可在 /tenants/{tenant_id}/open-api-key 重置",
    }


@router.get("/{tenant_id}", summary="获取租户详情")
async def get_tenant_detail(tenant_id: str, current_user: dict = Depends(get_current_user)):
    tenants = _load_tenants()
    if tenant_id not in tenants:
        raise HTTPException(status_code=404, detail="租户不存在")
    # 普通用户只能查看自己所属租户
    if current_user.get("role") != "admin":
        my_tenant = get_user_tenant_id(current_user.get("sub", ""))
        if my_tenant != tenant_id:
            raise HTTPException(status_code=403, detail="无权访问该租户信息")
    return tenants[tenant_id]


@router.put("/{tenant_id}", summary="更新租户信息")
async def update_tenant(tenant_id: str, req: UpdateTenantRequest, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    tenants = _load_tenants()
    if tenant_id not in tenants:
        raise HTTPException(status_code=404, detail="租户不存在")
    t = tenants[tenant_id]
    if req.name is not None:
        t["name"] = req.name
    if req.description is not None:
        t["description"] = req.description
    if req.industry is not None:
        t["industry"] = req.industry
    if req.enabled is not None:
        t["enabled"] = req.enabled
    if req.allowed_agents is not None:
        t["allowed_agents"] = req.allowed_agents
    if req.allowed_features is not None:
        t["allowed_features"] = req.allowed_features
    if req.allowed_roles is not None:
        t["allowed_roles"] = req.allowed_roles
    if req.config is not None:
        t["config"] = req.config
    t["updated_at"] = datetime.utcnow().isoformat()
    _save_tenants(tenants)
    return {"status": "success", "message": f"租户 {tenant_id} 已更新"}


@router.delete("/{tenant_id}", summary="删除租户")
async def delete_tenant(tenant_id: str, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    if tenant_id == "default":
        raise HTTPException(status_code=400, detail="默认租户不可删除")
    tenants = _load_tenants()
    if tenant_id not in tenants:
        raise HTTPException(status_code=404, detail="租户不存在")
    del tenants[tenant_id]
    _save_tenants(tenants)
    return {"status": "success", "message": f"租户 {tenant_id} 已删除"}


# ─── 元数据接口（必须放在 /{tenant_id} 之前，避免被路径参数匹配）──────

@router.get("/meta/industries", summary="获取支持的行业列表")
async def get_industries(current_user: dict = Depends(get_current_user)):
    return {"industries": ALL_INDUSTRIES, "industry_agents": INDUSTRY_DEFAULT_AGENTS}


@router.get("/meta/roles", summary="获取支持的用户角色列表")
async def get_roles(current_user: dict = Depends(get_current_user)):
    return {"roles": ALL_ROLES}


# ─── 租户详情接口 ──────────────────────────────────────────────

@router.get("/{tenant_id}/agents", summary="获取租户可用智能体")
async def get_tenant_agents(tenant_id: str, current_user: dict = Depends(get_current_user)):
    tenants = _load_tenants()
    tenant = tenants.get(tenant_id)
    if not tenant:
        raise HTTPException(status_code=404, detail="租户不存在")
    return {
        "tenant_id": tenant_id,
        "industry": tenant.get("industry", "通用"),
        "allowed_agents": tenant.get("allowed_agents", DEFAULT_AGENT_PERMISSIONS),
        "all_agents": ALL_AGENTS,
    }


@router.get("/{tenant_id}/users", summary="获取租户下的用户列表")
async def get_tenant_users(tenant_id: str, current_user: dict = Depends(get_current_user)):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    tenants = _load_tenants()
    if tenant_id not in tenants:
        raise HTTPException(status_code=404, detail="租户不存在")
    from api.auth_routes import _load_users
    users = _load_users()
    result = [
        {
            "username": uname,
            "display_name": info.get("display_name", uname),
            "role": info.get("role", "user"),
            "role_ext": info.get("role_ext", info.get("role", "user")),
            "enabled": info.get("enabled", True),
            "created_at": info.get("created_at", ""),
        }
        for uname, info in users.items()
        if info.get("tenant_id", "default") == tenant_id
    ]
    return {"tenant_id": tenant_id, "users": result, "total": len(result)}


@router.post("/{tenant_id}/users/{username}", summary="将用户加入租户（修改用户所属租户）")
async def assign_user_to_tenant(
    tenant_id: str,
    username: str,
    current_user: dict = Depends(get_current_user)
):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    tenants = _load_tenants()
    if tenant_id not in tenants:
        raise HTTPException(status_code=404, detail="租户不存在")
    from api.auth_routes import _load_users, _save_users
    users = _load_users()
    if username not in users:
        raise HTTPException(status_code=404, detail="用户不存在")
    users[username]["tenant_id"] = tenant_id
    _save_users(users)
    return {"status": "success", "message": f"用户 {username} 已分配到租户 {tenants[tenant_id]['name']}"}


@router.delete("/{tenant_id}/users/{username}", summary="将用户从租户移出（重置为默认租户）")
async def remove_user_from_tenant(
    tenant_id: str,
    username: str,
    current_user: dict = Depends(get_current_user)
):
    if current_user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    from api.auth_routes import _load_users, _save_users
    users = _load_users()
    if username not in users:
        raise HTTPException(status_code=404, detail="用户不存在")
    if users[username].get("tenant_id") != tenant_id:
        raise HTTPException(status_code=400, detail="该用户不属于此租户")
    users[username]["tenant_id"] = "default"
    _save_users(users)
    return {"status": "success", "message": f"用户 {username} 已移出租户，已重置为默认租户"}




# ─── 租户外网 API Key 管理 ──────────────────────────────────────

def _create_open_key_record(tenant_id: str, label: str = "", expires_days: Optional[int] = None):
    """生成一条新的 open_api_key 记录，写入 MySQL sys_tenant_open_key。

    Returns:
        (raw_key, key_id)  raw_key 只此一次，调用方负责返回给用户
    """
    raw_key = "oak_" + secrets.token_hex(24)   # 前缀 oak_ + 48字符 hex = 52字符
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    key_prefix = raw_key[:12]                   # "oak_" + 前8位，日志识别用
    expires_at = None
    if expires_days:
        from datetime import timedelta
        expires_at = datetime.utcnow() + timedelta(days=expires_days)

    from config import database as db
    # 先把该租户旧的 active key 全部撤销（保持同一时间只有一个 active key）
    db.execute(
        "UPDATE sys_tenant_open_key SET status='revoked', updated_at=NOW() "
        "WHERE tenant_id=%s AND status='active'",
        (tenant_id,)
    )
    key_id = db.execute_lastid(
        "INSERT INTO sys_tenant_open_key "
        "(tenant_id, key_hash, key_prefix, label, status, expires_at) "
        "VALUES (%s,%s,%s,%s,'active',%s)",
        (tenant_id, key_hash, key_prefix, label or "", expires_at)
    )
    logger.info(f"[OpenKey] 为租户 {tenant_id} 生成新 Key，id={key_id}，prefix={key_prefix}")
    return raw_key, key_id


class GenerateOpenApiKeyRequest(BaseModel):
    label: str = ""
    expires_days: Optional[int] = None   # None=永不过期，数字=N天后过期


@router.post(
    "/{tenant_id}/open-api-key",
    summary="生成/重置租户外网 API Key",
    description=(
        "为租户生成新的外网 API Key，同时撤销旧 Key。\n\n"
        "**⚠️ Key 原始值只在本次响应中返回一次，请立即保存！**\n\n"
        "- `expires_days`：不传或传 `null` 表示永不过期；传正整数表示 N 天后自动失效\n"
        "- 新 Key 生成后，旧 Key 立即失效（同一租户同时只有一个有效 Key）"
    ),
    tags=["租户管理"],
)
async def generate_tenant_open_api_key(
    tenant_id: str,
    req: GenerateOpenApiKeyRequest = GenerateOpenApiKeyRequest(),
    current_user: dict = Depends(get_current_user),
):
    if current_user.get("role") not in ("admin", "platform_admin"):
        raise HTTPException(status_code=403, detail="需要管理员权限")
    from config import database as db
    if not db.query_one("SELECT 1 FROM sys_tenant WHERE tenant_id=%s", (tenant_id,)):
        raise HTTPException(status_code=404, detail="租户不存在")

    raw_key, key_id = _create_open_key_record(
        tenant_id,
        label=req.label or "手动生成",
        expires_days=req.expires_days,
    )

    expires_info = f"{req.expires_days} 天后过期" if req.expires_days else "永不过期"
    return {
        "tenant_id": tenant_id,
        "open_api_key": raw_key,
        "key_prefix": raw_key[:12],
        "expires": expires_info,
        "message": "Key 已生成，请妥善保存，系统不保存明文，之后无法再查看",
    }


@router.delete(
    "/{tenant_id}/open-api-key",
    summary="撤销租户所有外网 API Key",
    tags=["租户管理"],
)
async def revoke_tenant_open_api_key(
    tenant_id: str,
    current_user: dict = Depends(get_current_user),
):
    if current_user.get("role") not in ("admin", "platform_admin"):
        raise HTTPException(status_code=403, detail="需要管理员权限")
    from config import database as db
    if not db.query_one("SELECT 1 FROM sys_tenant WHERE tenant_id=%s", (tenant_id,)):
        raise HTTPException(status_code=404, detail="租户不存在")

    revoked_count = db.execute(
        "UPDATE sys_tenant_open_key SET status='revoked', updated_at=NOW() "
        "WHERE tenant_id=%s AND status='active'",
        (tenant_id,)
    )
    return {
        "status": "success",
        "revoked_count": revoked_count or 0,
        "message": f"租户 {tenant_id} 的外网 API Key 已全部撤销",
    }


@router.get(
    "/{tenant_id}/open-api-key/status",
    summary="查看租户外网 API Key 状态列表",
    tags=["租户管理"],
)
async def get_tenant_open_api_key_status(
    tenant_id: str,
    current_user: dict = Depends(get_current_user),
):
    if current_user.get("role") not in ("admin", "platform_admin"):
        raise HTTPException(status_code=403, detail="需要管理员权限")
    from config import database as db
    if not db.query_one("SELECT 1 FROM sys_tenant WHERE tenant_id=%s", (tenant_id,)):
        raise HTTPException(status_code=404, detail="租户不存在")

    rows = db.query_all(
        "SELECT id, key_prefix, label, status, expires_at, last_used_at, created_at "
        "FROM sys_tenant_open_key WHERE tenant_id=%s ORDER BY created_at DESC",
        (tenant_id,)
    )
    keys = []
    for r in rows:
        is_expired = r["expires_at"] and r["expires_at"] < datetime.utcnow()
        keys.append({
            "id": r["id"],
            "key_prefix": r["key_prefix"],
            "label": r["label"],
            "status": "expired" if (is_expired and r["status"] == "active") else r["status"],
            "expires_at": r["expires_at"].isoformat() if r["expires_at"] else None,
            "last_used_at": r["last_used_at"].isoformat() if r["last_used_at"] else None,
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        })
    return {"tenant_id": tenant_id, "keys": keys}


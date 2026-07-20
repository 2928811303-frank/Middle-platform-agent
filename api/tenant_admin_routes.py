"""租户管理 API - tenant_admin 可访问（本租户范围内）

职责：
  - 查看平台已上架的 Agent 目录，勾选订阅/取消
  - 查看平台已上架的 Skill 目录，勾选订阅/取消
  - 自定义技能（增删改）
  - 本租户用户管理（增删改角色）
  - 本租户配置覆盖（RPA地址、Java API地址等 tenant_override=1 的项）
  - 覆盖 Agent 个性化配置（补充提示词、模型偏好）
"""
import hashlib
import uuid
from typing import Optional, List

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel

from api.auth import get_current_user
from config import database as db

router = APIRouter(prefix="/tenant-admin", tags=["租户管理"])


# ─── 权限校验 ──────────────────────────────────────────────────

def require_tenant_admin(current_user: dict = Depends(get_current_user)):
    if not current_user:
        raise HTTPException(status_code=401, detail="未登录")
    role = current_user.get("role", "")
    if role not in ("platform_admin", "admin"):
        raise HTTPException(status_code=403, detail="需要租户管理员权限")
    return current_user


def get_tenant_id(current_user: dict) -> str:
    """平台管理员可以操作任意租户（通过 query param），租户管理员只能操作自己的租户"""
    return current_user.get("tenant_id") or "default"


# ═══════════════════════════════════════════════════════════════
# 1. Agent 订阅管理
# ═══════════════════════════════════════════════════════════════

class AgentSubscribeReq(BaseModel):
    agent_key: str
    subscribed: bool = True
    rag_categories: Optional[str] = None
    custom_prompt: Optional[str] = None
    default_model: Optional[str] = None


@router.get("/agents", summary="获取可用Agent目录（含订阅状态）")
async def list_tenant_agents(tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    rows = db.query_all("""
        SELECT
            a.agent_key, a.agent_name, a.icon, a.color, a.description,
            a.rag_categories AS default_rag_categories, a.default_model AS platform_default_model,
            a.enabled AS platform_enabled, a.sort_order,
            COALESCE(ta.subscribed, 0) AS subscribed,
            ta.rag_categories AS tenant_rag_categories,
            ta.custom_prompt,
            ta.default_model AS tenant_default_model
        FROM sys_agent a
        LEFT JOIN sys_tenant_agent ta ON ta.agent_key=a.agent_key AND ta.tenant_id=%s
        WHERE a.enabled=1
        ORDER BY a.sort_order
    """, (tid,))
    for r in rows:
        r["platform_enabled"] = bool(r["platform_enabled"])
        r["subscribed"] = bool(r["subscribed"])
    return {"agents": rows, "total": len(rows), "tenant_id": tid}


@router.post("/agents/subscribe", summary="订阅/取消订阅 Agent")
async def subscribe_agent(req: AgentSubscribeReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 检查 Agent 是否已上架
    agent = db.query_one("SELECT 1 FROM sys_agent WHERE agent_key=%s AND enabled=1", (req.agent_key,))
    if not agent:
        raise HTTPException(400, f"Agent {req.agent_key} 未上架或不存在")

    exist = db.query_one("SELECT id FROM sys_tenant_agent WHERE tenant_id=%s AND agent_key=%s", (tid, req.agent_key))
    if exist:
        sets, vals = ["subscribed=%s"], [1 if req.subscribed else 0]
        if req.rag_categories is not None:
            sets.append("rag_categories=%s"); vals.append(req.rag_categories)
        if req.custom_prompt is not None:
            sets.append("custom_prompt=%s"); vals.append(req.custom_prompt)
        if req.default_model is not None:
            sets.append("default_model=%s"); vals.append(req.default_model)
        vals.extend([tid, req.agent_key])
        db.execute(f"UPDATE sys_tenant_agent SET {','.join(sets)} WHERE tenant_id=%s AND agent_key=%s", vals)
    else:
        db.execute(
            "INSERT INTO sys_tenant_agent(tenant_id,agent_key,subscribed,rag_categories,custom_prompt,default_model) VALUES(%s,%s,%s,%s,%s,%s)",
            (tid, req.agent_key, 1 if req.subscribed else 0, req.rag_categories, req.custom_prompt, req.default_model)
        )
    action = "已订阅" if req.subscribed else "已取消订阅"
    return {"status": "success", "message": f"Agent {req.agent_key} {action}"}


@router.put("/agents/{agent_key}/config", summary="覆盖Agent个性化配置")
async def update_agent_config(agent_key: str, req: AgentSubscribeReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    req.agent_key = agent_key
    return await subscribe_agent(req, tenant_id, current_user)


# ═══════════════════════════════════════════════════════════════
# 2. Skill 订阅管理
# ═══════════════════════════════════════════════════════════════

class SkillSubscribeReq(BaseModel):
    skill_id: str
    subscribed: bool = True


class CreateCustomSkillReq(BaseModel):
    skill_id: Optional[str] = None
    name: str
    description: Optional[str] = ""
    industry: str = "通用"
    tags: Optional[str] = ""
    requires_rpa: bool = False
    requires_http: bool = False
    allowed_roles: str = "admin,user"


@router.get("/skills", summary="获取可用Skill目录（含订阅状态）")
async def list_tenant_skills(tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 内置技能（平台上架的）
    builtin = db.query_all("""
        SELECT
            s.skill_id, s.name, s.description, s.industry, s.tags,
            s.requires_rpa, s.requires_http, s.allowed_roles,
            s.enabled AS platform_enabled, 1 AS is_builtin,
            COALESCE(ts.subscribed, 0) AS subscribed
        FROM sys_skill s
        LEFT JOIN sys_tenant_skill ts ON ts.skill_id=s.skill_id AND ts.tenant_id=%s
        WHERE s.is_builtin=1 AND s.enabled=1
        ORDER BY s.industry, s.skill_id
    """, (tid,))
    # 租户私有自定义技能
    custom = db.query_all(
        "SELECT skill_id,name,description,industry,tags,requires_rpa,requires_http,allowed_roles,enabled,0 AS is_builtin,1 AS subscribed FROM sys_skill WHERE is_builtin=0 AND tenant_id=%s AND enabled=1 ORDER BY skill_id",
        (tid,)
    )
    for r in builtin + custom:
        r["platform_enabled"] = bool(r.get("platform_enabled", 1))
        r["subscribed"] = bool(r["subscribed"])
        r["is_builtin"] = bool(r["is_builtin"])
        r["requires_rpa"] = bool(r["requires_rpa"])
        r["requires_http"] = bool(r["requires_http"])
    return {"builtin_skills": builtin, "custom_skills": custom, "tenant_id": tid}


@router.post("/skills/subscribe", summary="订阅/取消订阅内置Skill")
async def subscribe_skill(req: SkillSubscribeReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    skill = db.query_one("SELECT 1 FROM sys_skill WHERE skill_id=%s AND is_builtin=1 AND enabled=1", (req.skill_id,))
    if not skill:
        raise HTTPException(400, f"内置Skill {req.skill_id} 不存在或未上架")
    db.execute(
        "INSERT INTO sys_tenant_skill(tenant_id,skill_id,subscribed) VALUES(%s,%s,%s) ON DUPLICATE KEY UPDATE subscribed=%s",
        (tid, req.skill_id, 1 if req.subscribed else 0, 1 if req.subscribed else 0)
    )
    action = "已订阅" if req.subscribed else "已取消订阅"
    return {"status": "success", "message": f"Skill {req.skill_id} {action}"}


@router.post("/skills/custom", summary="创建租户自定义技能")
async def create_custom_skill(req: CreateCustomSkillReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    skill_id = req.skill_id or f"{tid}_{req.name.replace(' ', '_')[:20]}"
    exist = db.query_one("SELECT 1 FROM sys_skill WHERE skill_id=%s", (skill_id,))
    if exist:
        raise HTTPException(400, f"技能ID {skill_id} 已存在")
    db.execute(
        "INSERT INTO sys_skill(skill_id,tenant_id,name,description,industry,tags,requires_rpa,requires_http,allowed_roles,enabled,is_builtin) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,1,0)",
        (skill_id, tid, req.name, req.description, req.industry, req.tags, 1 if req.requires_rpa else 0, 1 if req.requires_http else 0, req.allowed_roles)
    )
    return {"status": "success", "skill_id": skill_id, "message": f"自定义技能 {req.name} 创建成功"}


@router.delete("/skills/custom/{skill_id}", summary="删除租户自定义技能")
async def delete_custom_skill(skill_id: str, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    exist = db.query_one("SELECT 1 FROM sys_skill WHERE skill_id=%s AND tenant_id=%s AND is_builtin=0", (skill_id, tid))
    if not exist:
        raise HTTPException(404, "自定义技能不存在或无权删除")
    db.execute("DELETE FROM sys_skill WHERE skill_id=%s AND tenant_id=%s AND is_builtin=0", (skill_id, tid))
    return {"status": "success", "message": f"自定义技能 {skill_id} 已删除"}


# ═══════════════════════════════════════════════════════════════
# 3. 本租户用户管理
# ═══════════════════════════════════════════════════════════════

BUILTIN_ROLES = ["admin", "user", "sales", "purchase", "finance", "operation", "logistics", "compliance"]


def _get_all_roles(tid: str) -> list:
    """获取租户可用角色列表（内置 + 自定义）"""
    custom = db.query_all(
        "SELECT role_key, role_name FROM sys_tenant_role WHERE tenant_id=%s AND enabled=1 ORDER BY sort_order",
        (tid,)
    )
    custom_keys = [r["role_key"] for r in custom]
    # 内置角色不在自定义里才追加（防止重复）
    builtin = [r for r in BUILTIN_ROLES if r not in custom_keys]
    return custom_keys + builtin


class CreateTenantUserReq(BaseModel):
    username: str
    password: str
    display_name: Optional[str] = None
    role: str = "user"
    default_agent: Optional[str] = None


class UpdateTenantUserReq(BaseModel):
    password: Optional[str] = None
    display_name: Optional[str] = None
    role: Optional[str] = None
    enabled: Optional[bool] = None
    default_agent: Optional[str] = None


@router.get("/users", summary="获取本租户用户列表")
async def list_tenant_users(tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    rows = db.query_all(
        "SELECT user_id,username,display_name,role,enabled,created_at,default_agent FROM sys_user WHERE tenant_id=%s ORDER BY created_at",
        (tid,)
    )
    for r in rows:
        r["enabled"] = bool(r["enabled"])
        r["default_agent"] = r.get("default_agent") or ""
    # 获取角色列表（内置 + 自定义）
    custom_roles = db.query_all(
        "SELECT role_key, role_name, color FROM sys_tenant_role WHERE tenant_id=%s AND enabled=1 ORDER BY sort_order",
        (tid,)
    )
    return {"users": rows, "total": len(rows), "roles": BUILTIN_ROLES, "custom_roles": custom_roles}


@router.post("/users", summary="在本租户创建用户")
async def create_tenant_user(req: CreateTenantUserReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    all_roles = _get_all_roles(tid)
    if req.role not in all_roles:
        raise HTTPException(400, f"不支持的角色: {req.role}")
    exist = db.query_one("SELECT 1 FROM sys_user WHERE username=%s", (req.username,))
    if exist:
        raise HTTPException(400, "用户名已存在")
    uid = str(uuid.uuid4())
    pwd = hashlib.sha256(req.password.encode()).hexdigest()
    db.execute(
        "INSERT INTO sys_user(user_id,username,password,display_name,role,tenant_id,enabled,default_agent) VALUES(%s,%s,%s,%s,%s,%s,1,%s)",
        (uid, req.username, pwd, req.display_name or req.username, req.role, tid, req.default_agent or None)
    )
    return {"status": "success", "message": f"用户 {req.username} 创建成功"}


@router.put("/users/{username}", summary="更新租户用户信息")
async def update_tenant_user(username: str, req: UpdateTenantUserReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    exist = db.query_one("SELECT user_id FROM sys_user WHERE username=%s AND tenant_id=%s", (username, tid))
    if not exist:
        raise HTTPException(404, "用户不存在或不属于该租户")
    sets, vals = [], []
    if req.password:
        sets.append("password=%s"); vals.append(hashlib.sha256(req.password.encode()).hexdigest())
    if req.display_name:
        sets.append("display_name=%s"); vals.append(req.display_name)
    if req.role:
        all_roles = _get_all_roles(tid)
        if req.role not in all_roles:
            raise HTTPException(400, f"不支持的角色: {req.role}")
        sets.append("role=%s"); vals.append(req.role)
    if req.enabled is not None:
        sets.append("enabled=%s"); vals.append(1 if req.enabled else 0)
    if req.default_agent is not None:
        sets.append("default_agent=%s"); vals.append(req.default_agent or None)
    if sets:
        vals.extend([username, tid])
        db.execute(f"UPDATE sys_user SET {','.join(sets)} WHERE username=%s AND tenant_id=%s", vals)
    return {"status": "success", "message": f"用户 {username} 已更新"}


@router.delete("/users/{username}", summary="删除租户用户")
async def delete_tenant_user(username: str, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    if username == current_user.get("sub"):
        raise HTTPException(400, "不能删除自身账号")
    db.execute("DELETE FROM sys_user WHERE username=%s AND tenant_id=%s", (username, tid))
    return {"status": "success", "message": f"用户 {username} 已删除"}


# ═══════════════════════════════════════════════════════════════
# 3b. 角色管理（自定义角色）
# ═══════════════════════════════════════════════════════════════

BUILTIN_ROLE_LABELS = {
    "admin": "管理员", "user": "普通用户", "sales": "销售",
    "purchase": "采购", "finance": "财务", "operation": "运营",
    "logistics": "物流", "compliance": "合规",
}
BUILTIN_ROLE_COLORS = {
    "admin": "#7c3aed", "user": "#64748b", "sales": "#2563eb",
    "purchase": "#0e7490", "finance": "#d97706", "operation": "#059669",
    "logistics": "#2563eb", "compliance": "#dc2626",
}


class CreateRoleReq(BaseModel):
    role_key: str
    role_name: str
    description: Optional[str] = ""
    color: Optional[str] = "#0ea5e9"
    sort_order: int = 99


class UpdateRoleReq(BaseModel):
    role_name: Optional[str] = None
    description: Optional[str] = None
    color: Optional[str] = None
    sort_order: Optional[int] = None
    enabled: Optional[bool] = None


@router.get("/roles", summary="获取租户角色列表（内置+自定义）")
async def list_tenant_roles(tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 内置角色
    builtin = [
        {
            "role_key": k, "role_name": v, "description": "",
            "color": BUILTIN_ROLE_COLORS.get(k, "#64748b"),
            "is_builtin": True, "enabled": True, "sort_order": i,
            "user_count": 0,
        }
        for i, (k, v) in enumerate(BUILTIN_ROLE_LABELS.items())
    ]
    # 统计各角色人数
    counts = db.query_all(
        "SELECT role, COUNT(*) AS cnt FROM sys_user WHERE tenant_id=%s GROUP BY role", (tid,)
    )
    count_map = {r["role"]: r["cnt"] for r in counts}
    for r in builtin:
        r["user_count"] = count_map.get(r["role_key"], 0)
    # 自定义角色
    custom = db.query_all(
        "SELECT role_key,role_name,description,color,sort_order,enabled,created_at FROM sys_tenant_role WHERE tenant_id=%s ORDER BY sort_order",
        (tid,)
    )
    for r in custom:
        r["is_builtin"] = False
        r["enabled"] = bool(r["enabled"])
        r["user_count"] = count_map.get(r["role_key"], 0)
    return {"builtin": builtin, "custom": custom, "tenant_id": tid}


@router.post("/roles", summary="创建自定义角色")
async def create_tenant_role(req: CreateRoleReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 不能与内置角色重名
    if req.role_key in BUILTIN_ROLES:
        raise HTTPException(400, f"角色 key '{req.role_key}' 与内置角色冲突")
    exist = db.query_one("SELECT 1 FROM sys_tenant_role WHERE tenant_id=%s AND role_key=%s", (tid, req.role_key))
    if exist:
        raise HTTPException(400, f"角色 key '{req.role_key}' 已存在")
    db.execute(
        "INSERT INTO sys_tenant_role(tenant_id,role_key,role_name,description,color,sort_order,enabled) VALUES(%s,%s,%s,%s,%s,%s,1)",
        (tid, req.role_key, req.role_name, req.description or "", req.color or "#0ea5e9", req.sort_order)
    )
    return {"status": "success", "message": f"角色 {req.role_name} 创建成功"}


@router.put("/roles/{role_key}", summary="更新自定义角色")
async def update_tenant_role(role_key: str, req: UpdateRoleReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    exist = db.query_one("SELECT 1 FROM sys_tenant_role WHERE tenant_id=%s AND role_key=%s", (tid, role_key))
    if not exist:
        raise HTTPException(404, "角色不存在或无权修改")
    sets, vals = [], []
    if req.role_name is not None:
        sets.append("role_name=%s"); vals.append(req.role_name)
    if req.description is not None:
        sets.append("description=%s"); vals.append(req.description)
    if req.color is not None:
        sets.append("color=%s"); vals.append(req.color)
    if req.sort_order is not None:
        sets.append("sort_order=%s"); vals.append(req.sort_order)
    if req.enabled is not None:
        sets.append("enabled=%s"); vals.append(1 if req.enabled else 0)
    if sets:
        vals.extend([tid, role_key])
        db.execute(f"UPDATE sys_tenant_role SET {','.join(sets)} WHERE tenant_id=%s AND role_key=%s", vals)
    return {"status": "success", "message": f"角色 {role_key} 已更新"}


@router.delete("/roles/{role_key}", summary="删除自定义角色")
async def delete_tenant_role(role_key: str, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    if role_key in BUILTIN_ROLES:
        raise HTTPException(400, "不能删除内置角色")
    # 检查是否有用户使用该角色
    in_use = db.query_one("SELECT COUNT(*) AS cnt FROM sys_user WHERE tenant_id=%s AND role=%s", (tid, role_key))
    if in_use and in_use["cnt"] > 0:
        raise HTTPException(400, f"角色正在被 {in_use['cnt']} 个用户使用，请先修改这些用户的角色")
    db.execute("DELETE FROM sys_tenant_role WHERE tenant_id=%s AND role_key=%s", (tid, role_key))
    return {"status": "success", "message": f"角色 {role_key} 已删除"}


# ═══════════════════════════════════════════════════════════════
# 4. 租户配置覆盖（只允许覆盖 tenant_override=1 的项）
# ═══════════════════════════════════════════════════════════════

class SetConfigReq(BaseModel):
    config_key: str
    config_value: str


@router.get("/config", summary="获取可覆盖的配置项（含租户当前值）")
async def list_tenant_config(tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 获取所有允许租户覆盖的全局配置
    overridable = db.query_all(
        "SELECT config_key,config_value,config_group,description FROM sys_config WHERE tenant_id IS NULL AND tenant_override=1",
        ()
    )
    # 获取该租户已设置的覆盖值
    tenant_configs = db.query_all(
        "SELECT config_key,config_value FROM sys_config WHERE tenant_id=%s", (tid,)
    )
    tenant_map = {r["config_key"]: r["config_value"] for r in tenant_configs}
    result = []
    for row in overridable:
        result.append({
            "config_key": row["config_key"],
            "platform_value": row["config_value"],
            "tenant_value": tenant_map.get(row["config_key"]),
            "effective_value": tenant_map.get(row["config_key"]) or row["config_value"],
            "config_group": row["config_group"],
            "description": row["description"],
            "overridden": row["config_key"] in tenant_map,
        })
    return {"configs": result, "tenant_id": tid}


@router.post("/config", summary="设置租户配置覆盖值")
async def set_tenant_config(req: SetConfigReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 检查是否允许覆盖
    allowed = db.query_one(
        "SELECT 1 FROM sys_config WHERE config_key=%s AND tenant_id IS NULL AND tenant_override=1", (req.config_key,)
    )
    if not allowed:
        raise HTTPException(400, f"配置项 {req.config_key} 不允许租户覆盖")
    db.execute(
        "INSERT INTO sys_config(tenant_id,config_key,config_value,config_group,tenant_override) "
        "SELECT %s,config_key,config_value,config_group,tenant_override FROM sys_config WHERE config_key=%s AND tenant_id IS NULL "
        "ON DUPLICATE KEY UPDATE config_value=%s",
        (tid, req.config_key, req.config_value)
    )
    # 实际更新值
    db.execute(
        "UPDATE sys_config SET config_value=%s WHERE tenant_id=%s AND config_key=%s",
        (req.config_value, tid, req.config_key)
    )
    return {"status": "success", "message": f"配置 {req.config_key} 已覆盖为: {req.config_value}"}


@router.delete("/config/{config_key}", summary="删除租户配置覆盖（恢复平台默认值）")
async def reset_tenant_config(config_key: str, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    db.execute("DELETE FROM sys_config WHERE config_key=%s AND tenant_id=%s", (config_key, tid))
    return {"status": "success", "message": f"配置 {config_key} 已恢复为平台默认值"}


# ═══════════════════════════════════════════════════════════════
# 5. 租户信息查看
# ═══════════════════════════════════════════════════════════════

@router.get("/info", summary="获取当前租户信息")
async def get_tenant_info(current_user: dict = Depends(require_tenant_admin)):
    tid = get_tenant_id(current_user)
    row = db.query_one("SELECT * FROM sys_tenant WHERE tenant_id=%s", (tid,))
    if not row:
        return {"tenant_id": tid, "tenant_name": "默认租户", "industry": "通用", "enabled": True}
    row["enabled"] = bool(row["enabled"])
    return row


# ═══════════════════════════════════════════════════════════════
# 6. 租户模型 API Key 管理
# ═══════════════════════════════════════════════════════════════

class SetModelKeyReq(BaseModel):
    model_key: str
    api_key: str


@router.get("/models", summary="获取平台可用模型列表")
async def list_tenant_models(current_user: dict = Depends(require_tenant_admin)):
    """租户端查看平台已上架模型列表（只读，供配置 API Key 使用）"""
    rows = db.query_all(
        "SELECT model_key, label, model_name, api_base, max_tokens, temperature, enabled FROM sys_model WHERE enabled=1 ORDER BY sort_order",
        ()
    )
    for r in rows:
        r["enabled"] = bool(r["enabled"])
        r["temperature"] = float(r["temperature"])
    return {"models": rows, "total": len(rows)}


@router.get("/model-keys", summary="获取本租户已配置的模型 API Key（脱敏）")
async def get_model_keys(tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    rows = db.query_all(
        "SELECT model_key, api_key FROM sys_tenant_model WHERE tenant_id=%s",
        (tid,)
    )
    keys = {r["model_key"]: r["api_key"] or "" for r in rows}
    return {"keys": keys, "tenant_id": tid}


@router.post("/model-keys", summary="保存租户模型 API Key")
async def save_model_key(req: SetModelKeyReq, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    # 检查模型是否存在
    model = db.query_one("SELECT 1 FROM sys_model WHERE model_key=%s AND enabled=1", (req.model_key,))
    if not model:
        raise HTTPException(400, f"模型 {req.model_key} 不存在或未启用")
    if not req.api_key.strip():
        raise HTTPException(400, "API Key 不能为空")
    db.execute(
        "INSERT INTO sys_tenant_model(tenant_id, model_key, api_key) VALUES(%s, %s, %s) "
        "ON DUPLICATE KEY UPDATE api_key=%s, updated_at=NOW()",
        (tid, req.model_key, req.api_key.strip(), req.api_key.strip())
    )
    return {"status": "success", "message": f"模型 {req.model_key} 的 API Key 已保存"}


@router.delete("/model-keys/{model_key}", summary="删除租户模型 API Key（回退到平台默认Key）")
async def delete_model_key(model_key: str, tenant_id: Optional[str] = None, current_user: dict = Depends(require_tenant_admin)):
    tid = tenant_id if (current_user.get("role") == "platform_admin" and tenant_id) else get_tenant_id(current_user)
    db.execute(
        "DELETE FROM sys_tenant_model WHERE tenant_id=%s AND model_key=%s",
        (tid, model_key)
    )
    return {"status": "success", "message": f"已清除 {model_key} 的租户 API Key，将使用平台默认密钥"}

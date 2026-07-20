"""平台管理 API - 仅 platform_admin 可访问（含租户 API Key 管理）

职责：
  - 租户 CRUD（创建租户时自动初始化订阅）
  - Agent 目录管理（上架/下架/编辑）
  - Skill 目录管理（上架/下架/编辑）
  - 模型池管理
  - 行业配置管理
  - 平台用户（platform_admin）管理
  - 平台统计概览
"""
import base64
import hashlib
import logging
import os
import secrets
import uuid
from datetime import datetime, timedelta
from typing import Optional, List

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel

logger = logging.getLogger(__name__)

from api.auth import get_current_user
from config import database as db

router = APIRouter(prefix="/platform", tags=["平台管理"])


# ─── 权限校验 ──────────────────────────────────────────────────

def require_platform_admin(current_user: dict = Depends(get_current_user)):
    if not current_user or current_user.get("role") != "platform_admin":
        raise HTTPException(status_code=403, detail="需要平台超级管理员权限")
    return current_user


# ═══════════════════════════════════════════════════════════════
# 1. 租户管理
# ═══════════════════════════════════════════════════════════════

class CreateTenantReq(BaseModel):
    tenant_id: Optional[str] = None     # 不传则自动生成
    tenant_name: str
    industry: str = "通用"
    remark: Optional[str] = ""


class UpdateTenantReq(BaseModel):
    tenant_name: Optional[str] = None
    industry: Optional[str] = None
    enabled: Optional[bool] = None
    remark: Optional[str] = None


@router.get("/tenants", summary="获取所有租户列表")
async def list_tenants(_u=Depends(require_platform_admin)):
    rows = db.query_all(
        "SELECT tenant_id, tenant_name, industry, enabled, created_at, remark FROM sys_tenant ORDER BY created_at"
    )
    # 补充每个租户的用户数和订阅Agent数
    for r in rows:
        tid = r["tenant_id"]
        uc = db.query_one("SELECT COUNT(*) AS cnt FROM sys_user WHERE tenant_id=%s", (tid,))
        ac = db.query_one("SELECT COUNT(*) AS cnt FROM sys_tenant_agent WHERE tenant_id=%s AND subscribed=1", (tid,))
        sc = db.query_one("SELECT COUNT(*) AS cnt FROM sys_tenant_skill WHERE tenant_id=%s AND subscribed=1", (tid,))
        r["user_count"] = uc["cnt"] if uc else 0
        r["agent_count"] = ac["cnt"] if ac else 0
        r["skill_count"] = sc["cnt"] if sc else 0
        r["enabled"] = bool(r["enabled"])
    return {"tenants": rows, "total": len(rows)}


@router.post("/tenants", summary="创建租户（自动按行业初始化订阅）")
async def create_tenant(req: CreateTenantReq, _u=Depends(require_platform_admin)):
    tenant_id = req.tenant_id or str(uuid.uuid4())[:8]
    exist = db.query_one("SELECT 1 FROM sys_tenant WHERE tenant_id=%s", (tenant_id,))
    if exist:
        raise HTTPException(400, f"租户ID {tenant_id} 已存在")

    db.execute(
        "INSERT INTO sys_tenant(tenant_id,tenant_name,industry,enabled,remark) VALUES(%s,%s,%s,1,%s)",
        (tenant_id, req.tenant_name, req.industry, req.remark or "")
    )

    # 按行业自动初始化 Agent 订阅
    industry_row = db.query_one("SELECT default_agents, default_skills FROM sys_industry WHERE industry_key=%s", (req.industry,))
    if not industry_row:
        industry_row = db.query_one("SELECT default_agents, default_skills FROM sys_industry WHERE industry_key='通用'", ())

    if industry_row and industry_row.get("default_agents"):
        agent_keys = [k.strip() for k in industry_row["default_agents"].split(",") if k.strip()]
        for ak in agent_keys:
            db.execute(
                "INSERT IGNORE INTO sys_tenant_agent(tenant_id,agent_key,subscribed) VALUES(%s,%s,1)",
                (tenant_id, ak)
            )

    if industry_row and industry_row.get("default_skills"):
        skill_ids = [k.strip() for k in industry_row["default_skills"].split(",") if k.strip()]
        for sid in skill_ids:
            db.execute(
                "INSERT IGNORE INTO sys_tenant_skill(tenant_id,skill_id,subscribed) VALUES(%s,%s,1)",
                (tenant_id, sid)
            )

    # 创建租户管理员账号（随机生成初始密码，仅在响应中一次性返回，后续不可恢复）
    import secrets
    import string
    _alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
    raw_admin_pwd = "".join(secrets.choice(_alphabet) for _ in range(16))
    admin_pwd = hashlib.sha256(raw_admin_pwd.encode()).hexdigest()
    admin_uid = str(uuid.uuid4())
    admin_uname = f"{tenant_id}_admin"
    db.execute(
        "INSERT IGNORE INTO sys_user(user_id,username,password,display_name,role,tenant_id,enabled) VALUES(%s,%s,%s,%s,'admin',%s,1)",
        (admin_uid, admin_uname, admin_pwd, f"{req.tenant_name}管理员", tenant_id)
    )

    return {
        "status": "success",
        "tenant_id": tenant_id,
        "admin_username": admin_uname,
        "admin_password": raw_admin_pwd,   # 初始密码仅此一次返回，请立即记录
        "message": f"租户 {req.tenant_name} 创建成功，已按 [{req.industry}] 行业初始化订阅。初始密码仅本次返回，请立即保存。"
    }


@router.put("/tenants/{tenant_id}", summary="更新租户信息")
async def update_tenant(tenant_id: str, req: UpdateTenantReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_tenant WHERE tenant_id=%s", (tenant_id,))
    if not exist:
        raise HTTPException(404, "租户不存在")
    sets, vals = [], []
    if req.tenant_name is not None:
        sets.append("tenant_name=%s"); vals.append(req.tenant_name)
    if req.industry is not None:
        sets.append("industry=%s"); vals.append(req.industry)
    if req.enabled is not None:
        sets.append("enabled=%s"); vals.append(1 if req.enabled else 0)
    if req.remark is not None:
        sets.append("remark=%s"); vals.append(req.remark)
    if sets:
        vals.append(tenant_id)
        db.execute(f"UPDATE sys_tenant SET {','.join(sets)} WHERE tenant_id=%s", vals)
    return {"status": "success", "message": "租户信息已更新"}


@router.delete("/tenants/{tenant_id}", summary="删除租户")
async def delete_tenant(tenant_id: str, _u=Depends(require_platform_admin)):
    if tenant_id == "default":
        raise HTTPException(400, "默认租户不可删除")
    db.execute("DELETE FROM sys_tenant_agent WHERE tenant_id=%s", (tenant_id,))
    db.execute("DELETE FROM sys_tenant_skill WHERE tenant_id=%s", (tenant_id,))
    db.execute("UPDATE sys_user SET enabled=0 WHERE tenant_id=%s", (tenant_id,))
    db.execute("DELETE FROM sys_tenant WHERE tenant_id=%s", (tenant_id,))
    return {"status": "success", "message": f"租户 {tenant_id} 已删除"}


# ═══════════════════════════════════════════════════════════════
# 2. Agent 目录管理
# ═══════════════════════════════════════════════════════════════

class CreateAgentReq(BaseModel):
    agent_key: str
    agent_name: str
    icon: str = "🤖"
    color: str = "#f0f0f0"
    description: Optional[str] = ""
    prompt_file: Optional[str] = None
    rag_categories: Optional[str] = None
    default_model: Optional[str] = None
    sort_order: int = 99


class UpdateAgentReq(BaseModel):
    agent_name: Optional[str] = None
    icon: Optional[str] = None
    color: Optional[str] = None
    description: Optional[str] = None
    prompt_file: Optional[str] = None
    rag_categories: Optional[str] = None
    default_model: Optional[str] = None
    enabled: Optional[bool] = None
    sort_order: Optional[int] = None


@router.get("/agents", summary="获取Agent目录列表")
async def list_agents(_u=Depends(require_platform_admin)):
    rows = db.query_all("SELECT * FROM sys_agent ORDER BY sort_order, agent_key")
    for r in rows:
        r["enabled"] = bool(r["enabled"])
        # 统计订阅该 Agent 的租户数
        cnt = db.query_one("SELECT COUNT(DISTINCT tenant_id) AS cnt FROM sys_tenant_agent WHERE agent_key=%s AND subscribed=1", (r["agent_key"],))
        r["subscribed_tenants"] = cnt["cnt"] if cnt else 0
    return {"agents": rows, "total": len(rows)}


@router.post("/agents", summary="新增Agent到目录")
async def create_agent(req: CreateAgentReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_agent WHERE agent_key=%s", (req.agent_key,))
    if exist:
        raise HTTPException(400, f"Agent {req.agent_key} 已存在")
    db.execute(
        "INSERT INTO sys_agent(agent_key,agent_name,icon,color,description,prompt_file,rag_categories,default_model,enabled,sort_order) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,1,%s)",
        (req.agent_key, req.agent_name, req.icon, req.color, req.description, req.prompt_file, req.rag_categories, req.default_model, req.sort_order)
    )
    return {"status": "success", "message": f"Agent {req.agent_name} 已添加到目录"}


@router.put("/agents/{agent_key}", summary="更新Agent定义")
async def update_agent(agent_key: str, req: UpdateAgentReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_agent WHERE agent_key=%s", (agent_key,))
    if not exist:
        raise HTTPException(404, "Agent不存在")
    sets, vals = [], []
    for field in ["agent_name","icon","color","description","prompt_file","rag_categories","default_model","sort_order"]:
        v = getattr(req, field, None)
        if v is not None:
            sets.append(f"{field}=%s"); vals.append(v)
    if req.enabled is not None:
        sets.append("enabled=%s"); vals.append(1 if req.enabled else 0)
    if sets:
        vals.append(agent_key)
        db.execute(f"UPDATE sys_agent SET {','.join(sets)} WHERE agent_key=%s", vals)
    return {"status": "success", "message": "Agent定义已更新"}


@router.delete("/agents/{agent_key}", summary="下架并删除Agent")
async def delete_agent(agent_key: str, _u=Depends(require_platform_admin)):
    db.execute("DELETE FROM sys_tenant_agent WHERE agent_key=%s", (agent_key,))
    db.execute("DELETE FROM sys_agent WHERE agent_key=%s", (agent_key,))
    return {"status": "success", "message": f"Agent {agent_key} 已删除"}


# ═══════════════════════════════════════════════════════════════
# 3. Skill 目录管理（内置技能）
# ═══════════════════════════════════════════════════════════════

class CreateSkillReq(BaseModel):
    skill_id: str
    name: str
    description: Optional[str] = ""
    industry: str = "通用"
    tags: Optional[str] = ""
    requires_rpa: bool = False
    requires_http: bool = False
    allowed_roles: str = "admin,user"


class UpdateSkillReq(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    industry: Optional[str] = None
    tags: Optional[str] = None
    requires_rpa: Optional[bool] = None
    requires_http: Optional[bool] = None
    allowed_roles: Optional[str] = None
    enabled: Optional[bool] = None


@router.get("/skills", summary="获取内置Skill目录")
async def list_skills(_u=Depends(require_platform_admin)):
    rows = db.query_all("SELECT * FROM sys_skill WHERE is_builtin=1 ORDER BY industry, skill_id")
    for r in rows:
        r["enabled"] = bool(r["enabled"])
        r["is_builtin"] = bool(r["is_builtin"])
        r["requires_rpa"] = bool(r["requires_rpa"])
        r["requires_http"] = bool(r["requires_http"])
        cnt = db.query_one("SELECT COUNT(DISTINCT tenant_id) AS cnt FROM sys_tenant_skill WHERE skill_id=%s AND subscribed=1", (r["skill_id"],))
        r["subscribed_tenants"] = cnt["cnt"] if cnt else 0
    return {"skills": rows, "total": len(rows)}


@router.post("/skills", summary="新增内置Skill到目录")
async def create_skill(req: CreateSkillReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_skill WHERE skill_id=%s", (req.skill_id,))
    if exist:
        raise HTTPException(400, f"Skill {req.skill_id} 已存在")
    db.execute(
        "INSERT INTO sys_skill(skill_id,tenant_id,name,description,industry,tags,requires_rpa,requires_http,allowed_roles,enabled,is_builtin) VALUES(%s,NULL,%s,%s,%s,%s,%s,%s,%s,1,1)",
        (req.skill_id, req.name, req.description, req.industry, req.tags, 1 if req.requires_rpa else 0, 1 if req.requires_http else 0, req.allowed_roles)
    )
    return {"status": "success", "message": f"Skill {req.name} 已添加"}


@router.put("/skills/{skill_id}", summary="更新内置Skill定义")
async def update_skill(skill_id: str, req: UpdateSkillReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_skill WHERE skill_id=%s AND is_builtin=1", (skill_id,))
    if not exist:
        raise HTTPException(404, "内置Skill不存在")
    sets, vals = [], []
    for field in ["name","description","industry","tags","allowed_roles"]:
        v = getattr(req, field, None)
        if v is not None:
            sets.append(f"{field}=%s"); vals.append(v)
    if req.requires_rpa is not None:
        sets.append("requires_rpa=%s"); vals.append(1 if req.requires_rpa else 0)
    if req.requires_http is not None:
        sets.append("requires_http=%s"); vals.append(1 if req.requires_http else 0)
    if req.enabled is not None:
        sets.append("enabled=%s"); vals.append(1 if req.enabled else 0)
    if sets:
        vals.append(skill_id)
        db.execute(f"UPDATE sys_skill SET {','.join(sets)} WHERE skill_id=%s AND is_builtin=1", vals)
    return {"status": "success", "message": "Skill已更新"}


@router.delete("/skills/{skill_id}", summary="删除内置Skill")
async def delete_skill(skill_id: str, _u=Depends(require_platform_admin)):
    db.execute("DELETE FROM sys_tenant_skill WHERE skill_id=%s", (skill_id,))
    db.execute("DELETE FROM sys_skill WHERE skill_id=%s AND is_builtin=1", (skill_id,))
    return {"status": "success", "message": f"Skill {skill_id} 已删除"}


# ═══════════════════════════════════════════════════════════════
# 4. 模型管理
# ═══════════════════════════════════════════════════════════════

class CreateModelReq(BaseModel):
    model_key: str
    label: Optional[str] = None
    model_name: str
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.7
    lb_weight: int = 1
    sort_order: int = 0


class UpdateModelReq(BaseModel):
    label: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    model_name: Optional[str] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    lb_weight: Optional[int] = None
    enabled: Optional[bool] = None
    sort_order: Optional[int] = None


@router.post("/models", summary="新增模型配置")
async def create_model(req: CreateModelReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_model WHERE model_key=%s", (req.model_key,))
    if exist:
        raise HTTPException(400, f"模型 Key '{req.model_key}' 已存在")
    db.execute(
        "INSERT INTO sys_model(model_key,label,model_name,api_base,api_key,max_tokens,temperature,lb_weight,enabled,sort_order) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,1,%s)",
        (req.model_key, req.label or req.model_name, req.model_name, req.api_base, req.api_key,
         req.max_tokens, req.temperature, req.lb_weight, req.sort_order)
    )
    return {"status": "success", "message": f"模型 {req.model_key} 已创建"}


@router.delete("/models/{model_key}", summary="删除模型配置")
async def delete_model(model_key: str, _u=Depends(require_platform_admin)):
    db.execute("DELETE FROM sys_model WHERE model_key=%s", (model_key,))
    return {"status": "success", "message": f"模型 {model_key} 已删除"}


@router.get("/models", summary="获取模型池列表")
async def list_models(_u=Depends(require_platform_admin)):
    rows = db.query_all("SELECT * FROM sys_model ORDER BY sort_order")
    for r in rows:
        r["enabled"] = bool(r["enabled"])
        r["temperature"] = float(r["temperature"])
    return {"models": rows, "total": len(rows)}


@router.put("/models/{model_key}", summary="更新模型配置")
async def update_model(model_key: str, req: UpdateModelReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_model WHERE model_key=%s", (model_key,))
    if not exist:
        raise HTTPException(404, "模型不存在")
    sets, vals = [], []
    for field in ["label","api_base","model_name","max_tokens","sort_order"]:
        v = getattr(req, field, None)
        if v is not None:
            sets.append(f"{field}=%s"); vals.append(v)
    if req.temperature is not None:
        sets.append("temperature=%s"); vals.append(req.temperature)
    if req.lb_weight is not None:
        sets.append("lb_weight=%s"); vals.append(req.lb_weight)
    if req.enabled is not None:
        sets.append("enabled=%s"); vals.append(1 if req.enabled else 0)
    if sets:
        vals.append(model_key)
        db.execute(f"UPDATE sys_model SET {','.join(sets)} WHERE model_key=%s", vals)
    return {"status": "success", "message": f"模型 {model_key} 已更新"}


# ═══════════════════════════════════════════════════════════════
# 5. 行业配置管理
# ═══════════════════════════════════════════════════════════════

@router.get("/industries", summary="获取行业配置列表")
async def list_industries(_u=Depends(require_platform_admin)):
    rows = db.query_all("SELECT * FROM sys_industry ORDER BY sort_order")
    return {"industries": rows, "total": len(rows)}


# ═══════════════════════════════════════════════════════════════
# 6. 平台管理员账号管理
# ═══════════════════════════════════════════════════════════════

class CreatePlatformUserReq(BaseModel):
    username: str
    password: str
    display_name: Optional[str] = None


@router.get("/users", summary="获取平台管理员列表")
async def list_platform_users(_u=Depends(require_platform_admin)):
    rows = db.query_all(
        "SELECT user_id,username,display_name,role,enabled,created_at FROM sys_user WHERE tenant_id IS NULL ORDER BY created_at"
    )
    for r in rows:
        r["enabled"] = bool(r["enabled"])
    return {"users": rows, "total": len(rows)}


@router.post("/users", summary="创建平台管理员")
async def create_platform_user(req: CreatePlatformUserReq, _u=Depends(require_platform_admin)):
    exist = db.query_one("SELECT 1 FROM sys_user WHERE username=%s", (req.username,))
    if exist:
        raise HTTPException(400, "用户名已存在")
    uid = str(uuid.uuid4())
    pwd = hashlib.sha256(req.password.encode()).hexdigest()
    db.execute(
        "INSERT INTO sys_user(user_id,username,password,display_name,role,tenant_id,enabled) VALUES(%s,%s,%s,%s,'platform_admin',NULL,1)",
        (uid, req.username, pwd, req.display_name or req.username)
    )
    return {"status": "success", "message": f"平台管理员 {req.username} 创建成功"}


# ═══════════════════════════════════════════════════════════════
# 7. 平台统计概览
# ═══════════════════════════════════════════════════════════════

@router.get("/stats", summary="平台统计概览")
async def platform_stats(_u=Depends(require_platform_admin)):
    tenant_cnt = db.query_one("SELECT COUNT(*) AS cnt FROM sys_tenant", ())
    agent_cnt = db.query_one("SELECT COUNT(*) AS cnt FROM sys_agent WHERE enabled=1", ())
    skill_cnt = db.query_one("SELECT COUNT(*) AS cnt FROM sys_skill WHERE is_builtin=1 AND enabled=1", ())
    user_cnt = db.query_one("SELECT COUNT(*) AS cnt FROM sys_user WHERE enabled=1", ())
    session_cnt = db.query_one("SELECT COUNT(*) AS cnt FROM chat_session", ())
    msg_cnt = db.query_one("SELECT COUNT(*) AS cnt FROM chat_message", ())
    return {
        "tenant_count": tenant_cnt["cnt"] if tenant_cnt else 0,
        "agent_count": agent_cnt["cnt"] if agent_cnt else 0,
        "skill_count": skill_cnt["cnt"] if skill_cnt else 0,
        "user_count": user_cnt["cnt"] if user_cnt else 0,
        "session_count": session_cnt["cnt"] if session_cnt else 0,
        "message_count": msg_cnt["cnt"] if msg_cnt else 0,
    }


# ═══════════════════════════════════════════════════════════════
# 8. 租户下的用户管理（平台端视角）
# ═══════════════════════════════════════════════════════════════

@router.get("/tenants/{tenant_id}/users", summary="获取租户用户列表")
async def get_tenant_users(tenant_id: str, _u=Depends(require_platform_admin)):
    rows = db.query_all(
        "SELECT user_id,username,display_name,role,enabled,created_at FROM sys_user WHERE tenant_id=%s ORDER BY created_at",
        (tenant_id,)
    )
    for r in rows:
        r["enabled"] = bool(r["enabled"])
    return {"users": rows, "total": len(rows)}


# ═══════════════════════════════════════════════════════════════
# 9. 租户外网 API Key 管理（平台端）
# ═══════════════════════════════════════════════════════════════

class GenerateOpenApiKeyReq(BaseModel):
    label: str = ""
    expires_days: Optional[int] = None   # None=永不过期，正整数=N天后过期


def _require_tenant(tenant_id: str):
    """校验租户存在（查 MySQL sys_tenant），不存在则 404。"""
    row = db.query_one("SELECT 1 FROM sys_tenant WHERE tenant_id=%s", (tenant_id,))
    if not row:
        raise HTTPException(status_code=404, detail="租户不存在")


def _get_aes_key() -> bytes:
    """从 api_secret_key 派生 32 字节 AES-256 密钥"""
    from config.settings import get_settings
    secret = get_settings().api_secret_key
    return hashlib.sha256(secret.encode()).digest()  # 32 bytes


def _aes_encrypt(plaintext: str) -> str:
    """AES-256-CBC 加密，返回 base64(iv + ciphertext)"""
    key = _get_aes_key()
    iv = os.urandom(16)
    # PKCS7 padding
    data = plaintext.encode()
    pad_len = 16 - len(data) % 16
    data += bytes([pad_len] * pad_len)
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    enc = cipher.encryptor()
    ciphertext = enc.update(data) + enc.finalize()
    return base64.b64encode(iv + ciphertext).decode()


def _aes_decrypt(encrypted_b64: str) -> str:
    """AES-256-CBC 解密"""
    key = _get_aes_key()
    raw = base64.b64decode(encrypted_b64)
    iv, ciphertext = raw[:16], raw[16:]
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    dec = cipher.decryptor()
    data = dec.update(ciphertext) + dec.finalize()
    pad_len = data[-1]
    return data[:-pad_len].decode()


def _platform_create_key(tenant_id: str, label: str = "", expires_days: Optional[int] = None):
    """生成新 open_api_key，撤销旧 key，写入 sys_tenant_open_key（含加密密文）。"""
    raw_key = "oak_" + secrets.token_hex(24)
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    key_prefix = raw_key[:12]
    key_encrypted = _aes_encrypt(raw_key)
    expires_at = datetime.utcnow() + timedelta(days=expires_days) if expires_days else None

    db.execute(
        "UPDATE sys_tenant_open_key SET status='revoked', updated_at=NOW() "
        "WHERE tenant_id=%s AND status='active'",
        (tenant_id,)
    )
    db.execute(
        "INSERT INTO sys_tenant_open_key(tenant_id,key_hash,key_prefix,key_encrypted,label,status,expires_at) "
        "VALUES(%s,%s,%s,%s,%s,'active',%s)",
        (tenant_id, key_hash, key_prefix, key_encrypted, label or "手动生成", expires_at)
    )
    logger.info(f"[OpenKey] 平台端为租户 {tenant_id} 生成新 Key prefix={key_prefix}")
    return raw_key


@router.post("/tenants/{tenant_id}/open-api-key", summary="生成/重置租户外网 API Key")
async def platform_generate_open_key(
    tenant_id: str,
    req: GenerateOpenApiKeyReq = GenerateOpenApiKeyReq(),
    _u=Depends(require_platform_admin),
):
    _require_tenant(tenant_id)
    raw_key = _platform_create_key(tenant_id, label=req.label, expires_days=req.expires_days)
    expires_info = f"{req.expires_days} 天后过期" if req.expires_days else "永不过期"
    return {
        "tenant_id": tenant_id,
        "open_api_key": raw_key,
        "key_prefix": raw_key[:12],
        "expires": expires_info,
        "message": "Key 已生成，请妥善保存，系统不保存明文，之后无法再查看",
    }


@router.get("/tenants/{tenant_id}/open-api-key/{key_id}/reveal", summary="获取指定 Key 的完整明文（平台管理员专用）")
async def platform_reveal_open_key(tenant_id: str, key_id: int, _u=Depends(require_platform_admin)):
    """解密并返回完整 Key 明文，仅 platform_admin 可调用。"""
    _require_tenant(tenant_id)
    row = db.query_one(
        "SELECT id, key_encrypted, status FROM sys_tenant_open_key WHERE id=%s AND tenant_id=%s",
        (key_id, tenant_id)
    )
    if not row:
        raise HTTPException(status_code=404, detail="Key 记录不存在")
    if not row.get("key_encrypted"):
        raise HTTPException(status_code=410, detail="该 Key 创建于旧版本，未存储密文，请重新生成")
    try:
        raw_key = _aes_decrypt(row["key_encrypted"])
    except Exception as e:
        logger.error(f"[OpenKey] 解密失败 id={key_id}: {e}")
        raise HTTPException(status_code=500, detail="Key 解密失败，请重新生成")
    return {"id": key_id, "tenant_id": tenant_id, "open_api_key": raw_key, "status": row["status"]}


@router.delete("/tenants/{tenant_id}/open-api-key", summary="撤销租户所有外网 API Key")
async def platform_revoke_open_key(tenant_id: str, _u=Depends(require_platform_admin)):
    _require_tenant(tenant_id)
    db.execute(
        "UPDATE sys_tenant_open_key SET status='revoked', updated_at=NOW() "
        "WHERE tenant_id=%s AND status='active'",
        (tenant_id,)
    )
    return {"status": "success", "revoked_count": 1, "message": f"租户 {tenant_id} 的外网 Key 已全部撤销"}


@router.get("/tenants/{tenant_id}/open-api-key/status", summary="查看租户外网 API Key 状态列表")
async def platform_open_key_status(tenant_id: str, _u=Depends(require_platform_admin)):
    _require_tenant(tenant_id)
    rows = db.query_all(
        "SELECT id,key_prefix,label,status,expires_at,last_used_at,created_at "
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

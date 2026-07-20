"""认证路由 - 登录/获取 Token / 用户管理

用户优先从 MySQL sys_user 表读取；MySQL 不可用时回退到 data/users.json。
"""

import os
import json
import hashlib
import hmac
import secrets
import threading
from datetime import datetime, timedelta
from typing import Optional
from fastapi import APIRouter, HTTPException, status, Depends, Query, Header
from pydantic import BaseModel
from jose import jwt
from loguru import logger
from config.settings import get_settings
from api.auth import get_current_user

router = APIRouter(prefix="/auth", tags=["认证"])
settings = get_settings()

USERS_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "users.json")


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


# ─── JSON 兜底（旧版兼容）────────────────────────────────────
def _load_users_json() -> dict:
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    default_users = {
        "admin": {
            "password": _hash_password("admin123"),
            "role": "admin",
            "display_name": "系统管理员",
            "created_at": datetime.utcnow().isoformat(),
            "enabled": True,
        }
    }
    _save_users_json(default_users)
    return default_users


def _save_users_json(users: dict):
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


# ─── Agent 名称查询 ──────────────────────────────────────────
def _get_agent_name(agent_key: str) -> str:
    """根据 agent_key 从 sys_agent 表查询 agent_name，查不到则返回 agent_key 本身"""
    if not agent_key:
        return ""
    try:
        from config import database as db
        row = db.query_one(
            "SELECT agent_name FROM sys_agent WHERE agent_key=%s LIMIT 1",
            (agent_key,)
        )
        if row and row.get("agent_name"):
            return row["agent_name"]
    except Exception:
        pass
    return agent_key


# ─── MySQL 用户查询 ──────────────────────────────────────────
def _find_user_mysql(username: str) -> Optional[dict]:
    """从 MySQL 查询用户，失败时返回 None"""
    try:
        from config import database as db
        row = db.query_one(
            "SELECT username, password, role, display_name, tenant_id, enabled, default_agent FROM sys_user WHERE username=%s",
            (username,)
        )
        if row:
            return {
                "password": row["password"],
                "role": row["role"],
                "display_name": row.get("display_name", username),
                "tenant_id": row.get("tenant_id") or "default",
                "enabled": bool(row.get("enabled", 1)),
                "role_ext": row.get("role", "user"),
                "default_agent": row.get("default_agent") or "",
                "_source": "mysql",
            }
    except Exception as e:
        logger.warning(f"[Auth] MySQL用户查询失败，回退JSON: {e}")
    return None


# ─── Token 生成 ──────────────────────────────────────────────
def _make_token(username: str, role: str, tenant_id: str = "default", role_ext: str = "", default_agent: str = "", default_agent_name: str = "") -> dict:
    expire_seconds = 86400
    payload = {
        "sub": username,
        "role": role,
        "role_ext": role_ext or role,
        "tenant_id": tenant_id,
        "exp": datetime.utcnow() + timedelta(seconds=expire_seconds),
        "iat": datetime.utcnow(),
    }
    token = jwt.encode(payload, settings.api_secret_key, algorithm="HS256")
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expire_seconds,
        "username": username,
        "tenant_id": tenant_id,
        "role": role,
        "default_agent": default_agent,
        "default_agent_name": default_agent_name or default_agent,
    }


# ─── 数据模型 ────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    username: str
    tenant_id: str = "default"
    role: str = "user"
    default_agent: str = ""
    default_agent_name: str = ""


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str = "user"
    role_ext: str = ""
    display_name: Optional[str] = None
    tenant_id: str = "default"
    default_agent: Optional[str] = None


class UpdateUserRequest(BaseModel):
    password: Optional[str] = None
    role: Optional[str] = None
    role_ext: Optional[str] = None
    display_name: Optional[str] = None
    enabled: Optional[bool] = None
    tenant_id: Optional[str] = None
    default_agent: Optional[str] = None


# ─── 认证接口 ────────────────────────────────────────────────

@router.post("/login", response_model=TokenResponse, summary="登录获取 Token")
async def login(req: LoginRequest):
    username = req.username.strip()
    hashed = _hash_password(req.password)

    # 优先查 MySQL
    user = _find_user_mysql(username)
    if user is None:
        # 回退 JSON
        users_json = _load_users_json()
        raw = users_json.get(username)
        if raw:
            user = raw
            user["_source"] = "json"

    if not user or not user.get("enabled", True):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")
    if user["password"] != hashed:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误")

    tenant_id = user.get("tenant_id") or "default"
    role = user.get("role", "user")
    role_ext = user.get("role_ext", role)
    default_agent = user.get("default_agent") or ""
    default_agent_name = _get_agent_name(default_agent)
    return _make_token(username, role, tenant_id, role_ext, default_agent, default_agent_name)


@router.post("/token", summary="同 /login，兼容 OAuth2 表单格式")
async def token(req: LoginRequest):
    return await login(req)


# ─── 用户管理接口（需要 admin 或 platform_admin 权限）────────────────

def _require_admin(current_user: dict):
    role = current_user.get("role", "")
    if role not in ("admin", "platform_admin"):
        raise HTTPException(status_code=403, detail="需要管理员权限")


@router.get("/users", summary="获取用户列表（JSON管理的用户）")
async def list_users(current_user: dict = Depends(get_current_user)):
    _require_admin(current_user)
    users = _load_users_json()
    result = []
    for uname, info in users.items():
        result.append({
            "username": uname,
            "role": info.get("role", "user"),
            "role_ext": info.get("role_ext", info.get("role", "user")),
            "display_name": info.get("display_name", uname),
            "tenant_id": info.get("tenant_id", "default"),
            "created_at": info.get("created_at", ""),
            "enabled": info.get("enabled", True),
            "default_agent": info.get("default_agent", ""),
        })
    return {"users": result}


@router.post("/users", summary="创建新用户（写入JSON）")
async def create_user(req: CreateUserRequest, current_user: dict = Depends(get_current_user)):
    _require_admin(current_user)
    users = _load_users_json()
    if req.username in users:
        raise HTTPException(status_code=400, detail="用户名已存在")
    if req.role not in ("admin", "user"):
        raise HTTPException(status_code=400, detail="role 只能为 admin 或 user")
    users[req.username] = {
        "password": _hash_password(req.password),
        "role": req.role,
        "role_ext": req.role_ext or req.role,
        "display_name": req.display_name or req.username,
        "tenant_id": req.tenant_id or "default",
        "created_at": datetime.utcnow().isoformat(),
        "enabled": True,
        "default_agent": req.default_agent or "",
    }
    _save_users_json(users)
    return {"status": "success", "message": f"用户 {req.username} 创建成功"}


@router.put("/users/{username}", summary="更新用户信息（JSON）")
async def update_user(username: str, req: UpdateUserRequest, current_user: dict = Depends(get_current_user)):
    _require_admin(current_user)
    users = _load_users_json()
    if username not in users:
        raise HTTPException(status_code=404, detail="用户不存在")
    user = users[username]
    if req.password is not None:
        user["password"] = _hash_password(req.password)
    if req.role is not None:
        if req.role not in ("admin", "user"):
            raise HTTPException(status_code=400, detail="role 只能为 admin 或 user")
        user["role"] = req.role
    if req.role_ext is not None:
        user["role_ext"] = req.role_ext
    if req.display_name is not None:
        user["display_name"] = req.display_name
    if req.tenant_id is not None:
        user["tenant_id"] = req.tenant_id
    if req.enabled is not None:
        if username == current_user.get("sub") and not req.enabled:
            raise HTTPException(status_code=400, detail="不能禁用当前登录账号")
        user["enabled"] = req.enabled
    if req.default_agent is not None:
        user["default_agent"] = req.default_agent
    _save_users_json(users)
    return {"status": "success", "message": f"用户 {username} 已更新"}


@router.delete("/users/{username}", summary="删除用户（JSON）")
async def delete_user(username: str, current_user: dict = Depends(get_current_user)):
    _require_admin(current_user)
    if username == current_user.get("sub"):
        raise HTTPException(status_code=400, detail="不能删除当前登录账号")
    users = _load_users_json()
    if username not in users:
        raise HTTPException(status_code=404, detail="用户不存在")
    del users[username]
    _save_users_json(users)
    return {"status": "success", "message": f"用户 {username} 已删除"}


# ─── 外网开放接口：按租户 ID 查询用户列表 ────────────────────────

def _verify_tenant_open_api_key(x_api_key: str, tenant_id: str):
    """验证外网调用凭据，查 MySQL sys_tenant_open_key。

    校验逻辑：
    1. key_hash 必须匹配
    2. status 必须为 active
    3. expires_at 未到期（NULL = 永不过期）
    4. tenant_id 与请求参数必须一致（防越权）
    """
    if not x_api_key:
        logger.warning(f"[OpenAPI] 拒绝：缺少 X-Api-Key 请求头, tenant_id={tenant_id}")
        raise HTTPException(status_code=401, detail="缺少 X-Api-Key 请求头")

    submitted_hash = hashlib.sha256(x_api_key.encode()).hexdigest()
    key_prefix = x_api_key[:6] + "***"  # 只记录前6位，避免泄露完整 Key
    logger.info(f"[OpenAPI] 验证 X-Api-Key: prefix={key_prefix} hash={submitted_hash[:12]}... tenant_id={tenant_id}")

    from config import database as db
    row = db.query_one(
        "SELECT id, tenant_id, status, expires_at "
        "FROM sys_tenant_open_key "
        "WHERE key_hash=%s AND status='active' LIMIT 1",
        (submitted_hash,)
    )
    if row:
        logger.info(f"[OpenAPI] 数据库命中记录: id={row['id']} tenant_id={row['tenant_id']} status={row['status']} expires_at={row['expires_at']}")
        if str(row["tenant_id"]) != str(tenant_id):
            logger.warning(f"[OpenAPI] 拒绝：Key 归属租户={row['tenant_id']} 与请求 tenant_id={tenant_id} 不匹配")
            raise HTTPException(status_code=403, detail=f"X-Api-Key 与 tenant_id={tenant_id} 不匹配")
        if row["expires_at"] and row["expires_at"] < datetime.utcnow():
            logger.warning(f"[OpenAPI] 拒绝：Key id={row['id']} 已过期 expires_at={row['expires_at']}")
            db.execute("UPDATE sys_tenant_open_key SET status='expired' WHERE id=%s", (row["id"],))
            raise HTTPException(status_code=403, detail="X-Api-Key 已过期，请联系管理员重新生成")
        # 更新最后使用时间
        try:
            db.execute("UPDATE sys_tenant_open_key SET last_used_at=NOW() WHERE id=%s", (row["id"],))
        except Exception:
            pass
        logger.info(f"[OpenAPI] ✅ 验证通过: key_id={row['id']} tenant_id={tenant_id}")
        return  # ✅ 验证通过

    # 查是否存在已撤销/过期的记录，给出更明确的提示
    any_row = db.query_one(
        "SELECT id, status FROM sys_tenant_open_key WHERE key_hash=%s LIMIT 1",
        (submitted_hash,)
    )
    if any_row:
        logger.warning(f"[OpenAPI] 拒绝：Key id={any_row['id']} 状态为 {any_row['status']}（非 active）, tenant_id={tenant_id}")
        raise HTTPException(status_code=403, detail=f"X-Api-Key 已{any_row['status']}，请联系管理员重新生成")

    logger.warning(f"[OpenAPI] 拒绝：hash={submitted_hash[:12]}... 在数据库中无匹配记录, tenant_id={tenant_id}")
    raise HTTPException(status_code=403, detail="X-Api-Key 无效或该租户尚未配置外网访问 Key（请联系管理员生成）")


@router.get(
    "/open/users",
    summary="[外网] 按租户 ID 查询用户列表（含角色）",
    description=(
        "供 Java 等外部系统调用，无需 Bearer Token。\n\n"
        "**鉴权方式**：请求头 `X-Api-Key: <租户的 open_api_key>`\n\n"
        "每个租户有独立的 Key，管理员可在 `POST /tenants/{tenant_id}/open-api-key` 生成。\n\n"
        "调用方只能查询与 Key 对应租户的用户，不能跨租户访问。"
    ),
    tags=["外网开放接口"],
)
async def open_list_users_by_tenant(
    tenant_id: str = Query(..., description="租户 ID，例如 default / company_001"),
    include_disabled: bool = Query(False, description="是否包含已禁用的用户，默认 false"),
    x_api_key: str = Header(..., alias="X-Api-Key", description="租户外网 API Key"),
):
    """按租户 ID 查询用户列表（查 MySQL sys_user）"""
    _verify_tenant_open_api_key(x_api_key, tenant_id)

    from config import database as db
    sql = "SELECT user_id, username, role, display_name, tenant_id, enabled, default_agent FROM sys_user WHERE tenant_id=%s"
    if not include_disabled:
        sql += " AND enabled=1"
    sql += " ORDER BY username"
    rows = db.query_all(sql, (tenant_id,))

    users = [{
        "user_id": r["user_id"],
        "username": r["username"],
        "role": r.get("role", "user"),
        "display_name": r.get("display_name") or r["username"],
        "tenant_id": r.get("tenant_id", tenant_id),
        "enabled": bool(r.get("enabled", 1)),
        "default_agent": r.get("default_agent") or "",
    } for r in rows]

    return {"tenant_id": tenant_id, "total": len(users), "users": users}


@router.get("/me", summary="获取当前用户信息")
async def get_me(current_user: dict = Depends(get_current_user)):
    username = current_user.get("sub")
    role = current_user.get("role", "user")

    # 尝试 MySQL 获取详情
    user_detail = _find_user_mysql(username)
    if user_detail is None:
        users_json = _load_users_json()
        user_detail = users_json.get(username, {})

    return {
        "username": username,
        "role": role,
        "role_ext": current_user.get("role_ext", role),
        "tenant_id": current_user.get("tenant_id", user_detail.get("tenant_id", "default")),
        "display_name": user_detail.get("display_name", username),
        "default_agent": user_detail.get("default_agent", ""),
        "default_agent_name": _get_agent_name(user_detail.get("default_agent", "")),
    }


# ─── SSO 单点登录（外部系统免密跳转 chat.html）────────────────────────
#
# 流程：
#   1. 外部系统后端：POST /auth/sso/ticket  (Header: X-Api-Key)
#      → 响应 { "ticket": "sso_xxx...", "redirect_url": "/static/chat.html?ticket=xxx" }
#   2. 外部系统让浏览器跳转 redirect_url
#   3. chat.html 检测 URL ticket 参数 → GET /auth/sso/exchange?ticket=xxx
#      → 响应标准 TokenResponse（与 /auth/login 相同）
#   4. chat.html 存 token 到 sessionStorage，完成自动登录
#
# 安全特性：
#   - ticket 60 秒有效，一次性使用（兑换后立即删除）
#   - 用 X-Api-Key 鉴权（租户级），防止未授权生成 ticket
#   - ticket 绑定 username，由 X-Api-Key 对应的租户内用户确认
#   - 内存存储，服务重启自动失效

_sso_tickets: dict = {}          # { ticket: { username, tenant_id, role, ... , expires_at } }
_sso_lock = threading.Lock()


def _sso_cleanup():
    """清理已过期的 ticket"""
    now = datetime.utcnow()
    with _sso_lock:
        expired = [k for k, v in _sso_tickets.items() if v["expires_at"] < now]
        for k in expired:
            del _sso_tickets[k]


class SsoTicketRequest(BaseModel):
    user_id: str = ""           # 指定登录用户ID（留空则取租户第一个启用用户）
    target_url: str = "/static/chat.html"   # 跳转目标页面（默认 chat.html）


@router.post(
    "/sso/ticket",
    summary="[外网] 生成 SSO 单点登录票据",
    description=(
        "外部系统后端调用，用租户 `X-Api-Key` 换取一个 60 秒有效的一次性 ticket，"
        "然后让浏览器跳转 `redirect_url` 即可免密登录 chat.html。\n\n"
        "**鉴权**：请求头 `X-Api-Key: <租户 open_api_key>`\n\n"
        "**Body**：`user_id`（`sys_user.user_id`，留空则取租户第一个启用用户）\n\n"
        "**注意**：ticket 仅可使用一次，兑换后立即失效。"
    ),
    tags=["外网开放接口"],
)
async def sso_create_ticket(
    req: SsoTicketRequest = SsoTicketRequest(),
    x_api_key: str = Header(..., alias="X-Api-Key"),
    tenant_id: str = Query(..., description="租户 ID"),
):
    # 1. 验证 X-Api-Key
    _verify_tenant_open_api_key(x_api_key, tenant_id)

    # 2. 确定登录用户
    user_id = req.user_id.strip()
    from config import database as db_mod

    if user_id:
        # 优先按 user_id（UUID 主键）查，找不到再按 username 查，兼容两种调用方式
        row = db_mod.query_one(
            "SELECT user_id, username, role, display_name, default_agent FROM sys_user "
            "WHERE user_id=%s AND tenant_id=%s AND enabled=1",
            (user_id, tenant_id)
        )
        if not row:
            row = db_mod.query_one(
                "SELECT user_id, username, role, display_name, default_agent FROM sys_user "
                "WHERE username=%s AND tenant_id=%s AND enabled=1",
                (user_id, tenant_id)
            )
        if not row:
            raise HTTPException(status_code=404, detail=f"user_id/username={user_id} 对应用户不存在、未启用或不属于租户 {tenant_id}")
        user_row = row
    else:
        # 取租户下第一个启用用户（按 created_at 排序更稳定）
        row = db_mod.query_one(
            "SELECT user_id, username, role, display_name, default_agent FROM sys_user "
            "WHERE tenant_id=%s AND enabled=1 ORDER BY created_at, user_id LIMIT 1",
            (tenant_id,)
        )
        if not row:
            raise HTTPException(status_code=404, detail=f"租户 {tenant_id} 下没有可用用户，请先创建用户")
        user_row = row

    # 3. 生成 ticket
    _sso_cleanup()
    ticket = "sso_" + secrets.token_hex(24)
    default_agent = user_row.get("default_agent") or ""
    with _sso_lock:
        _sso_tickets[ticket] = {
            "username": user_row["username"],
            "role": user_row.get("role", "user"),
            "tenant_id": tenant_id,
            "display_name": user_row.get("display_name") or user_row["username"],
            "default_agent": default_agent,
            "expires_at": datetime.utcnow() + timedelta(seconds=60),
        }

    # 4. 拼接跳转 URL
    target = req.target_url.rstrip("?&")
    sep = "&" if "?" in target else "?"
    redirect_url = f"{target}{sep}ticket={ticket}"

    logger.info(f"[SSO] 为租户 {tenant_id} 用户 {user_row['username']} 生成 ticket={ticket[:16]}...")
    return {
        "ticket": ticket,
        "redirect_url": redirect_url,
        "username": user_row["username"],
        "expires_in": 60,
        "tip": "请在 60 秒内让浏览器跳转 redirect_url，ticket 一次性有效",
    }


@router.get(
    "/sso/exchange",
    summary="[内部] 用 ticket 换取 JWT Token（由 chat.html 调用）",
    tags=["外网开放接口"],
)
async def sso_exchange_ticket(ticket: str = Query(..., description="sso_create_ticket 返回的 ticket")):
    """浏览器端 chat.html 调用此接口，将 ticket 换成 JWT token，完成自动登录。"""
    _sso_cleanup()
    with _sso_lock:
        info = _sso_tickets.pop(ticket, None)   # 取出并删除，一次性

    if not info:
        raise HTTPException(status_code=403, detail="ticket 无效或已过期（有效期60秒，且只能使用一次）")
    if info["expires_at"] < datetime.utcnow():
        raise HTTPException(status_code=403, detail="ticket 已过期，请重新获取")

    default_agent = info.get("default_agent") or ""
    default_agent_name = _get_agent_name(default_agent)
    token_resp = _make_token(
        username=info["username"],
        role=info["role"],
        tenant_id=info["tenant_id"],
        role_ext=info["role"],
        default_agent=default_agent,
        default_agent_name=default_agent_name,
    )
    token_resp["display_name"] = info.get("display_name", info["username"])
    logger.info(f"[SSO] ticket 兑换成功: user={info['username']} tenant={info['tenant_id']}")
    return token_resp

"""JWT 鉴权模块

与 Java 业务中台统一鉴权：
- Java 中台颁发 JWT Token（HS256 签名，共享 API_SECRET_KEY）
- AI 层验证 Token 有效性，提取用户身份信息
- 白名单路由（/、/health、/docs、/openapi.json）无需鉴权
"""

from typing import Optional
from datetime import datetime

from fastapi import Request, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from loguru import logger

from config.settings import get_settings

settings = get_settings()

# 不需要鉴权的路径白名单
AUTH_WHITELIST = {
    "/",
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
    "/admin",
    "/auth/login",
    "/auth/token",
    "/auth/open/users",   # 外网用户列表接口，由自身的 X-Api-Key 鉴权
    "/auth/sso/ticket",   # SSO 票据生成，由 X-Api-Key 鉴权
    "/auth/sso/exchange", # SSO ticket 兑换 token，浏览器端调用
    "/mcp/info",    # MCP 信息端点允许公开访问
    "/mcp/sse",     # MCP SSE 端点（需 Token 也可，这里先放行方便调试）
    "/favicon.ico", # 浏览器自动请求，无需鉴权
}

security = HTTPBearer(auto_error=False)


def verify_token(token: str) -> dict:
    """验证 JWT Token，返回 payload

    Args:
        token: JWT Token 字符串

    Returns:
        解码后的 payload 字典

    Raises:
        HTTPException: Token 无效或已过期
    """
    try:
        payload = jwt.decode(
            token,
            settings.api_secret_key,
            algorithms=["HS256"],
        )
        # 检查过期时间（标准 JWT exp 字段）
        exp = payload.get("exp")
        if exp and datetime.utcnow().timestamp() > exp:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token 已过期",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return payload
    except JWTError as e:
        logger.warning(f"[鉴权] Token 验证失败: {e}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )


class JWTAuthMiddleware:
    """JWT 鉴权中间件

    以 ASGI 中间件形式挂载，对所有请求统一鉴权（白名单除外）。
    Token 来源：HTTP Header  Authorization: Bearer <token>
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope, receive)
        path = request.url.path

        # CORS 预检请求直接放行（OPTIONS 由 CORSMiddleware 处理，无需鉴权）
        if request.method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        # 白名单路径直接放行
        if (path in AUTH_WHITELIST
                or path.startswith("/docs")
                or path.startswith("/redoc")
                or path.startswith("/static/")):
            await self.app(scope, receive, send)
            return

        # 提取 Authorization 头
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            response = _unauthorized_response("缺少 Authorization Header，格式：Bearer <token>")
            await response(scope, receive, send)
            return

        token = auth_header[len("Bearer "):]
        try:
            payload = verify_token(token)
            # 将用户信息注入 scope，供路由层使用
            scope["user"] = payload
            logger.debug(f"[鉴权] 通过: user={payload.get('sub', 'unknown')}, path={path}")
        except HTTPException as e:
            response = _unauthorized_response(e.detail)
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def _unauthorized_response(detail: str):
    """构建 401 响应"""
    import json
    from starlette.responses import Response

    body = json.dumps({"detail": detail}, ensure_ascii=False).encode("utf-8")
    return Response(
        content=body,
        status_code=status.HTTP_401_UNAUTHORIZED,
        media_type="application/json",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(request: Request) -> Optional[dict]:
    """从 request scope 中获取当前登录用户信息（路由层使用）"""
    return request.scope.get("user")

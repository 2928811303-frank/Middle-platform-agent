"""FastAPI 主入口 - top-ai 多租户多行业AI智能体平台 v2.0"""

import warnings
warnings.filterwarnings("ignore", category=Warning, module="requests")

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from loguru import logger

from config.settings import get_settings
from config.logging_config import setup_logging
from api.agent_routes import router as agent_router
from api.rag_routes import router as rag_router
from api.rpa_routes import router as rpa_router
from api.model_routes import router as model_router
from api.config_routes import router as config_router
from api.auth_routes import router as auth_router
from api.chat_routes import router as chat_router
from api.model_config_routes import router as model_config_router
from api.agent_config_routes import router as agent_config_router
from api.tenant_routes import router as tenant_router
from api.skills_routes import router as skills_router
from api.prompt_routes import router as prompt_router
from api.purchase_data_routes import router as purchase_data_router
from api.db_connection_routes import router as db_conn_router
from agents.mcp_server import router as mcp_router
from api.auth import JWTAuthMiddleware
from api.platform_routes import router as platform_router
from api.tenant_admin_routes import router as tenant_admin_router


settings = get_settings()

# 初始化日志（在 FastAPI 实例化之前）
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("=" * 60)
    logger.info("top-ai 多租户多行业AI智能体平台 v2.0 启动中...")
    logger.info("=" * 60)
    logger.info(f"API 服务地址:  http://{settings.api_host}:{settings.api_port}")
    logger.info(f"Swagger 文档:  http://{settings.api_host}:{settings.api_port}/docs")
    logger.info(f"MCP 服务:      http://{settings.api_host}:{settings.api_port}/mcp")
    logger.info(f"RPA 引擎:      {settings.rpa_engine}")
    logger.info(f"MiniMax 模型:  {settings.minimax_model}")
    logger.info(f"通义千问模型:  {settings.qwen_model}")
    logger.info(f"本地模型:      {settings.local_model_name}")
    logger.info(f"ChromaDB 目录: {settings.chroma_persist_dir}")
    logger.info("=" * 60)

    # 安全检查：JWT 密钥弱默认值警告
    _weak_keys = {"pharma-ai-secret", "your_secret_key", "secret", "changeme", ""}
    if settings.api_secret_key in _weak_keys or len(settings.api_secret_key) < 32:
        logger.warning(
            "[安全警告] api_secret_key 使用了弱默认值或长度不足32位，"
            "生产环境请在 .env 中设置强随机密钥（建议 64 位以上）！"
        )

    # 预热：初始化技能库和提示词库
    from agents.skills_manager import get_skill_registry
    from agents.prompt_library import get_prompt_library
    _ = get_skill_registry()
    _ = get_prompt_library()
    logger.info("[启动] 技能库和提示词库初始化完成")

    yield

    logger.info("top-ai 平台已关闭")


app = FastAPI(
    title="top-ai 多租户多行业AI智能体平台",
    description=(
        "基于多智能体协同 + Skills技能库 + 提示词库 + MCP协议 + RPA自动化 + RAG知识库的一体化解决方案。\n\n"
        "**核心能力：**\n"
        "- **多租户隔离**：不同公司独立配置智能体权限、行业路由、提示词\n"
        "- **智能意图识别**：关键词快速路由 + LLM语义理解双引擎\n"
        "- **技能库(Skills)**：通用+行业专属技能，支持动态注册与执行\n"
        "- **提示词库**：统一管理系统提示词，支持版本控制和租户隔离\n"
        "- **MCP协议支持**：标准化工具/资源/提示词对外暴露，兼容主流AI客户端\n"
        "- **多智能体协同**：单Agent / 串行链 / 并行三种协作模式\n"
        "- **多模型路由**：MiniMax / 通义千问 / 本地模型，场景自适应\n"
        "- **RPA调度**：跨系统自动化执行，支持优先级队列和重试\n"
        "- **RAG知识库**：多分类向量检索，支持文档实时更新"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# CORS 中间件（注意：中间件按注册顺序逆序执行，CORS 需在 JWT 之前注册）
_cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# JWT 鉴权中间件（对所有路由生效，白名单除外）
app.add_middleware(JWTAuthMiddleware)

# 注册路由
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(agent_router)
app.include_router(agent_config_router)
app.include_router(rag_router)
app.include_router(rpa_router)
app.include_router(model_router)
app.include_router(model_config_router)
app.include_router(config_router)
app.include_router(tenant_router)
# v2.0 新增路由
app.include_router(skills_router)
app.include_router(prompt_router)
app.include_router(mcp_router)
app.include_router(purchase_data_router)
app.include_router(db_conn_router)
# v3.0 平台管理 & 租户管理
app.include_router(platform_router)
app.include_router(tenant_admin_router)

# 挂载静态文件（配置页面 / 知识库管理页面）
import os
_static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(_static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/", tags=["系统"])
async def root():
    """平台首页"""
    return RedirectResponse(url="/static/login.html")


@app.get("/admin", tags=["系统"])
async def admin():
    """管理后台"""
    return RedirectResponse(url="/static/index.html")


@app.get("/health", tags=["系统"])
async def health():
    """健康检查"""
    from models.model_manager import get_model_manager
    from rpa.scheduler import get_rpa_scheduler
    from agents.skills_manager import get_skill_registry
    from agents.prompt_library import get_prompt_library

    model_stats = get_model_manager().get_stats()
    rpa_stats = get_rpa_scheduler().get_stats()
    skill_registry = get_skill_registry()
    prompt_lib = get_prompt_library()

    return {
        "status": "healthy",
        "version": "2.0.0",
        "model_stats": model_stats,
        "rpa_stats": rpa_stats,
        "skills_count": len(skill_registry.list_skills()),
        "prompts_count": len(prompt_lib.list_prompts()),
        "mcp_endpoint": "/mcp",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info",
    )

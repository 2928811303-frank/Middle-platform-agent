"""API 路由 - 智能体交互接口 v2.0

新增：
- 请求中携带租户上下文（tenant_id/user_role/prompt_variables）
- 自动从 JWT Token 中提取租户信息
- 租户智能体权限校验
"""

from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from loguru import logger

from agents.coordinator import get_coordinator
from api.auth import get_current_user
from api.tenant_routes import get_tenant, get_user_tenant_id

router = APIRouter(prefix="/agents", tags=["智能体"])


class AgentChatRequest(BaseModel):
    """智能体对话请求"""
    message: str = Field(..., description="用户输入/业务需求")
    task_type: Optional[str] = Field(None, description="任务类型（可选，为空则自动识别）")
    target_agent: Optional[str] = Field(None, description="指定目标智能体（可选）")
    session_id: str = Field(default="default", description="会话ID")
    prompt_variables: Optional[Dict[str, Any]] = Field(None, description="提示词变量（公司名等）")


class AgentExceptionRequest(BaseModel):
    """异常协同请求"""
    exception_type: str = Field(..., description="异常类型")
    exception_data: dict = Field(default={}, description="异常详情数据")
    session_id: str = Field(default="default")


class ParallelRequest(BaseModel):
    """并行执行请求"""
    message: str
    agent_names: List[str]
    session_id: str = "default"
    prompt_variables: Optional[Dict[str, Any]] = None


def _get_tenant_context(current_user: dict) -> dict:
    """从当前用户JWT中提取租户上下文"""
    tenant_id = current_user.get("tenant_id", "default")
    user_role = current_user.get("role_ext") or current_user.get("role", "user")
    tenant = get_tenant(tenant_id)
    allowed_agents = tenant.get("allowed_agents") if tenant else None
    tenant_industry = tenant.get("industry", "通用") if tenant else "通用"
    tenant_name = tenant.get("name", "") if tenant else ""
    return {
        "tenant_id": tenant_id,
        "user_role": user_role,
        "allowed_agents": allowed_agents,
        "tenant_industry": tenant_industry,
        "tenant_name": tenant_name,
    }


@router.get("/list", summary="获取可用智能体列表")
async def list_agents(current_user: dict = Depends(get_current_user)):
    """获取当前租户可用的智能体列表"""
    coordinator = get_coordinator()
    ctx = _get_tenant_context(current_user)
    all_agents = coordinator.list_agents(tenant_id=ctx["tenant_id"])
    # 按租户权限过滤
    if ctx["allowed_agents"]:
        all_agents = [a for a in all_agents if a["name"] in ctx["allowed_agents"]]
    return {"agents": all_agents, "tenant_id": ctx["tenant_id"], "industry": ctx["tenant_industry"]}


@router.post("/chat", summary="智能体对话/任务分派")
async def agent_chat(
    request: AgentChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """智能体对话/任务分派

    支持三种模式：
    1. 自动路由：LLM意图识别 + 关键词双引擎自动分配
    2. 指定任务类型：手动指定 task_type
    3. 指定智能体：直接与某个智能体交互
    """
    coordinator = get_coordinator()
    ctx = _get_tenant_context(current_user)

    # 合并 prompt_variables（自动注入公司名）
    variables = request.prompt_variables or {}
    if "company_name" not in variables and ctx["tenant_name"]:
        variables["company_name"] = ctx["tenant_name"]
    if "user_name" not in variables:
        variables["user_name"] = current_user.get("sub", "")

    try:
        result = await coordinator.dispatch(
            user_input=request.message,
            task_type=request.task_type,
            session_id=request.session_id,
            target_agent=request.target_agent,
            tenant_id=ctx["tenant_id"],
            user_role=ctx["user_role"],
            allowed_agents=ctx["allowed_agents"],
            tenant_industry=ctx["tenant_industry"],
            prompt_variables=variables,
        )
        return result
    except Exception as e:
        logger.error(f"智能体处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/parallel", summary="多智能体并行执行")
async def parallel_execute(
    request: ParallelRequest,
    current_user: dict = Depends(get_current_user),
):
    coordinator = get_coordinator()
    ctx = _get_tenant_context(current_user)

    # 校验请求的 agent_names 是否在租户权限内
    if ctx["allowed_agents"]:
        unauthorized = [n for n in request.agent_names if n not in ctx["allowed_agents"]]
        if unauthorized:
            raise HTTPException(status_code=403, detail=f"无权访问智能体: {unauthorized}")

    variables = request.prompt_variables or {}
    if "company_name" not in variables and ctx["tenant_name"]:
        variables["company_name"] = ctx["tenant_name"]

    try:
        result = await coordinator.parallel_execute(
            user_input=request.message,
            agent_names=request.agent_names,
            session_id=request.session_id,
            tenant_id=ctx["tenant_id"],
            user_role=ctx["user_role"],
            prompt_variables=variables,
        )
        return result
    except Exception as e:
        logger.error(f"并行执行失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/exception", summary="异常协同处理")
async def handle_exception(
    request: AgentExceptionRequest,
    current_user: dict = Depends(get_current_user),
):
    coordinator = get_coordinator()
    ctx = _get_tenant_context(current_user)

    try:
        result = await coordinator.handle_exception(
            exception_type=request.exception_type,
            exception_data=request.exception_data,
            session_id=request.session_id,
            tenant_id=ctx["tenant_id"],
            user_role=ctx["user_role"],
        )
        return result
    except Exception as e:
        logger.error(f"异常处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

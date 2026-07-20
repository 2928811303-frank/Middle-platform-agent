"""API 路由 - 模型管理接口"""

import warnings
warnings.filterwarnings("ignore", category=Warning, module="requests")

from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Optional, List

from models.model_manager import get_model_manager
from models.schemas import ChatRequest, ChatMessage, SceneType, ModelProvider

router = APIRouter(prefix="/models", tags=["模型管理"])


class SimpleChatRequest(BaseModel):
    """简化的对话请求"""
    message: str = Field(..., description="用户消息")
    scene: str = Field(default="simple_qa", description="场景类型")
    provider: Optional[str] = Field(None, description="指定模型提供商")
    system_prompt: Optional[str] = Field(None, description="系统提示词")


@router.post("/chat")
async def model_chat(request: SimpleChatRequest):
    """直接调用大模型对话（绕过智能体）"""
    manager = get_model_manager()

    messages = []
    if request.system_prompt:
        messages.append(ChatMessage(role="system", content=request.system_prompt))
    messages.append(ChatMessage(role="user", content=request.message))

    scene = SceneType(request.scene) if request.scene else SceneType.SIMPLE_QA
    provider = ModelProvider(request.provider) if request.provider else None

    chat_request = ChatRequest(messages=messages, scene=scene, provider=provider)
    response = await manager.chat(chat_request)

    return {
        "content": response.content,
        "model": response.model_name,
        "provider": response.provider.value,
        "response_time_ms": response.response_time_ms,
    }


@router.get("/stats")
async def model_stats():
    """获取模型调用统计"""
    manager = get_model_manager()
    return manager.get_stats()


@router.get("/providers")
async def list_providers():
    """列出可用模型提供商"""
    return {
        "providers": [
            {
                "id": "minimax",
                "name": "MiniMax-M2.7",
                "description": "核心推理模型：复杂逻辑推理、多Agent协同调度决策、长文本解析、差异分析",
                "scenes": ["complex_reasoning", "document_analysis", "diff_analysis", "agent_coordination", "compliance_check", "risk_assessment"],
            },
            {
                "id": "qwen",
                "name": "通义千问",
                "description": "轻量问答模型：短文本问答、业务咨询、简单指令解析",
                "scenes": ["simple_qa"],
            },
            {
                "id": "local",
                "name": "本地模型",
                "description": "隐私保护场景：本地数据处理、敏感信息脱敏、离线推理",
                "scenes": ["privacy_sensitive"],
            },
        ]
    }


@router.get("/scenes")
async def list_scenes():
    """列出所有场景类型"""
    return {
        "scenes": [
            {"value": s.value, "name": s.name} for s in SceneType
        ]
    }

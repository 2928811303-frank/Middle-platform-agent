"""多模型管理模块 - 数据模型定义"""

from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field
from datetime import datetime


class ModelProvider(str, Enum):
    """模型提供商"""
    MINIMAX = "minimax"
    QWEN = "qwen"
    LOCAL = "local"


class SceneType(str, Enum):
    """业务场景类型 - 用于模型路由"""
    COMPLEX_REASONING = "complex_reasoning"      # 复杂推理（合规审核、风险研判）
    SIMPLE_QA = "simple_qa"                      # 简单问答
    PRIVACY_SENSITIVE = "privacy_sensitive"       # 隐私敏感场景
    DOCUMENT_ANALYSIS = "document_analysis"       # 长文本解析
    DIFF_ANALYSIS = "diff_analysis"              # 差异分析（对账）
    AGENT_COORDINATION = "agent_coordination"     # 智能体协调调度
    COMPLIANCE_CHECK = "compliance_check"         # 合规校验
    RISK_ASSESSMENT = "risk_assessment"           # 风险评估
    TOOL_EXECUTION = "tool_execution"             # 工具执行（轻量推理）
    SQL_GENERATION = "sql_generation"             # SQL 生成（需要纯文本输出，不走推理模型）


# 场景到模型的默认路由映射
SCENE_MODEL_ROUTING: Dict[SceneType, List[ModelProvider]] = {
    SceneType.COMPLEX_REASONING: [ModelProvider.MINIMAX, ModelProvider.QWEN],
    SceneType.SIMPLE_QA: [ModelProvider.QWEN, ModelProvider.MINIMAX],
    SceneType.PRIVACY_SENSITIVE: [ModelProvider.LOCAL, ModelProvider.MINIMAX],
    SceneType.DOCUMENT_ANALYSIS: [ModelProvider.MINIMAX, ModelProvider.QWEN],
    SceneType.DIFF_ANALYSIS: [ModelProvider.MINIMAX, ModelProvider.QWEN],
    SceneType.AGENT_COORDINATION: [ModelProvider.MINIMAX, ModelProvider.QWEN],
    SceneType.COMPLIANCE_CHECK: [ModelProvider.MINIMAX, ModelProvider.QWEN],
    SceneType.RISK_ASSESSMENT: [ModelProvider.MINIMAX, ModelProvider.QWEN],
    SceneType.TOOL_EXECUTION: [ModelProvider.QWEN, ModelProvider.MINIMAX],
    SceneType.SQL_GENERATION: [ModelProvider.MINIMAX, ModelProvider.LOCAL, ModelProvider.QWEN],  # QWEN 作兜底（已有 <think> 过滤保护）
}


class ModelConfig(BaseModel):
    """单个模型配置"""
    provider: ModelProvider
    model_name: str
    api_base: str
    api_key: str = ""
    max_tokens: int = 4096
    temperature: float = 0.3
    enabled: bool = True
    weight: int = 1  # 负载均衡权重


class ModelCallRecord(BaseModel):
    """模型调用记录（用于监控）"""
    provider: ModelProvider
    scene: SceneType
    request_time: datetime = Field(default_factory=datetime.now)
    response_time_ms: float = 0
    success: bool = True
    error_message: str = ""
    tokens_used: int = 0


class ChatMessage(BaseModel):
    """对话消息"""
    role: str  # system / user / assistant / tool
    content: str
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class ChatRequest(BaseModel):
    """对话请求"""
    messages: List[ChatMessage]
    scene: SceneType = SceneType.SIMPLE_QA
    provider: Optional[ModelProvider] = None  # 手动指定模型，为空则自动路由
    tools: Optional[List[Dict[str, Any]]] = None  # 函数调用工具定义
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False


class ChatResponse(BaseModel):
    """对话响应"""
    content: str
    provider: ModelProvider
    model_name: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    usage: Dict[str, Any] = {}   # Any：兼容各模型返回嵌套 dict 的 token_details
    response_time_ms: float = 0


# ─── 工具调用结构化类型 ──────────────────────────────────────────

class ToolCallResult(BaseModel):
    """单次工具调用结果"""
    tool: str                          # 工具名称
    args: Dict[str, Any] = {}         # 调用参数
    result: Any = None                 # 执行结果
    success: bool = True               # 是否成功
    error: str = ""                    # 错误信息（失败时）
    elapsed_ms: float = 0              # 执行耗时


class AgentResult(BaseModel):
    """智能体执行结果（标准化）"""
    agent: str                                      # 智能体名称
    agent_type: str = "pharma"                      # 类型：pharma / universal
    response: str                                   # 最终回复内容
    model_used: str = ""                            # 使用的模型
    tool_results: List[ToolCallResult] = []         # 工具调用结果列表
    response_time_ms: float = 0                     # 总耗时
    success: bool = True                            # 是否成功
    error: str = ""                                 # 错误信息

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent": self.agent,
            "agent_type": self.agent_type,
            "response": self.response,
            "model_used": self.model_used,
            "tool_results": [t.model_dump() for t in self.tool_results],
            "response_time_ms": self.response_time_ms,
            "success": self.success,
            "error": self.error,
        }


class CoordinatorResult(BaseModel):
    """协调器执行结果"""
    task_type: str
    mode: str                          # single / chain / parallel / fallback
    agent_chain: List[str] = []
    results: List[AgentResult] = []
    summary: str = ""
    total_time_ms: float = 0
    success: bool = True
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_type": self.task_type,
            "mode": self.mode,
            "agent_chain": self.agent_chain,
            "results": [r.to_dict() for r in self.results],
            "summary": self.summary,
            "total_time_ms": self.total_time_ms,
            "success": self.success,
            "error": self.error,
        }

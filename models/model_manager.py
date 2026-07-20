"""多模型管理模块 - 模型路由、负载均衡、熔断器、调用、监控"""

import time
import random
import asyncio
from typing import Optional, List, Dict, Any, AsyncGenerator
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from config.settings import get_settings
from models.schemas import (
    ModelProvider, SceneType, ModelConfig, ModelCallRecord,
    ChatRequest, ChatResponse, ChatMessage, SCENE_MODEL_ROUTING,
)

settings = get_settings()

# 熔断器阈值：连续失败N次后熔断该模型
CIRCUIT_BREAKER_THRESHOLD = 5
# 熔断恢复等待时间（秒）
CIRCUIT_BREAKER_RESET_SECONDS = 120


class CircuitBreaker:
    """简单熔断器

    状态：CLOSED（正常） -> OPEN（熔断） -> HALF_OPEN（探测）
    """

    def __init__(self, threshold: int = CIRCUIT_BREAKER_THRESHOLD,
                 reset_seconds: float = CIRCUIT_BREAKER_RESET_SECONDS):
        self.threshold = threshold
        self.reset_seconds = reset_seconds
        self.failure_count = 0
        self.last_failure_time: Optional[float] = None
        self.state = "CLOSED"  # CLOSED / OPEN / HALF_OPEN

    def record_success(self):
        self.failure_count = 0
        self.state = "CLOSED"

    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.threshold:
            self.state = "OPEN"
            logger.warning(f"[熔断器] 触发熔断！连续失败 {self.failure_count} 次")

    def is_available(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            # 尝试恢复：超过等待时间后进入 HALF_OPEN
            if self.last_failure_time and (time.time() - self.last_failure_time) > self.reset_seconds:
                self.state = "HALF_OPEN"
                logger.info("[熔断器] 进入 HALF_OPEN 状态，尝试探测恢复")
                return True
            return False
        # HALF_OPEN：允许一次探测
        return True

    def reset(self):
        self.failure_count = 0
        self.state = "CLOSED"
        self.last_failure_time = None


class ModelManager:
    """多模型管理器

    核心功能：
    1. 模型路由：根据场景自动选择最优模型
    2. 负载均衡：加权随机策略，避免单模型瓶颈
    3. 函数调用：支持模型触发工具/RPA调用
    4. 熔断器：连续失败自动熔断，超时后自动恢复
    5. 故障转移：模型熔断后自动切换备用模型（不允许同一模型重试）
    6. 调用监控：记录调用状态、响应时间、成功率
    7. 配置热更新：无需重启即可切换模型/API Key
    """

    def __init__(self):
        self._models: Dict[ModelProvider, ModelConfig] = {}
        self._clients: Dict[ModelProvider, ChatOpenAI] = {}
        self._call_records: List[ModelCallRecord] = []
        self._circuit_breakers: Dict[ModelProvider, CircuitBreaker] = {
            p: CircuitBreaker() for p in ModelProvider
        }
        self._init_models()

    # ─── 配置加载 ──────────────────────────────────────────────

    def _load_settings(self) -> dict:
        """从 .env 文件实时加载最新配置（绕过 lru_cache）"""
        import os
        env_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
        )
        env_data = {}
        if os.path.exists(env_file):
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, _, v = line.partition("=")
                        env_data[k.strip()] = v.strip()
        # 环境变量优先级更高
        for key in list(env_data.keys()):
            env_val = os.environ.get(key)
            if env_val:
                env_data[key] = env_val
        return env_data

    def _init_models(self):
        """初始化所有模型配置"""
        cfg_data = self._load_settings()

        def get(key: str, default: str = "") -> str:
            return cfg_data.get(key, "") or getattr(settings, key.lower(), default) or default

        model_configs = [
            ModelConfig(
                provider=ModelProvider.MINIMAX,
                model_name=get("MINIMAX_MODEL", settings.minimax_model),
                api_base=get("MINIMAX_API_BASE", settings.minimax_api_base),
                api_key=get("MINIMAX_API_KEY", settings.minimax_api_key),
                max_tokens=4096,
                temperature=0.3,
                weight=3,
            ),
            ModelConfig(
                provider=ModelProvider.QWEN,
                model_name=get("QWEN_MODEL", settings.qwen_model),
                api_base=get("QWEN_API_BASE", settings.qwen_api_base),
                api_key=get("QWEN_API_KEY", settings.qwen_api_key),
                max_tokens=2048,
                temperature=0.1,
                weight=2,
            ),
            ModelConfig(
                provider=ModelProvider.LOCAL,
                model_name=get("LOCAL_MODEL_NAME", settings.local_model_name),
                api_base=get("LOCAL_MODEL_API_BASE", settings.local_model_api_base),
                api_key="not-needed",
                max_tokens=2048,
                temperature=0.3,
                weight=1,
            ),
        ]

        self._models = {}
        self._clients = {}
        for cfg in model_configs:
            self._models[cfg.provider] = cfg
            if cfg.enabled and cfg.api_key and not cfg.api_key.startswith("your_"):
                self._clients[cfg.provider] = ChatOpenAI(
                    model=cfg.model_name,
                    openai_api_base=cfg.api_base,
                    openai_api_key=cfg.api_key,
                    max_tokens=cfg.max_tokens,
                    temperature=cfg.temperature,
                )

        logger.info(f"[ModelManager] 初始化完成，可用模型: {list(self._clients.keys())}")

    def reload(self):
        """热更新：重新加载 .env 配置，重建模型客户端"""
        logger.info("[ModelManager] 热更新中...")
        self._init_models()
        # 重置所有熔断器
        for cb in self._circuit_breakers.values():
            cb.reset()
        logger.info(f"[ModelManager] 热更新完成，可用模型: {list(self._clients.keys())}")

    # ─── 模型路由 ──────────────────────────────────────────────

    def route_model(
        self,
        scene: SceneType,
        preferred: Optional[ModelProvider] = None,
        exclude: Optional[ModelProvider] = None,
    ) -> ModelProvider:
        """模型路由：场景 + 熔断状态 + 加权随机

        路由策略：
        1. 若手动指定且未熔断 -> 使用指定模型
        2. 根据场景获取候选列表
        3. 过滤掉熔断中 / 客户端未就绪 / exclude 的模型
        4. 加权随机选择（负载均衡）
        5. 全部不可用时重置熔断器后重试
        """
        if preferred and preferred in self._clients and preferred != exclude:
            if self._circuit_breakers[preferred].is_available():
                return preferred

        candidates = SCENE_MODEL_ROUTING.get(scene, [ModelProvider.MINIMAX, ModelProvider.QWEN])

        available = [
            p for p in candidates
            if p in self._clients
            and p != exclude
            and self._circuit_breakers[p].is_available()
        ]

        if not available:
            # 全部熔断：重置所有熔断器后重新筛选
            logger.warning("[ModelManager] 所有模型熔断，尝试重置熔断器")
            for p in candidates:
                self._circuit_breakers[p].reset()
            available = [p for p in candidates if p in self._clients and p != exclude]

        if not available:
            # 最终兜底：使用任意可用客户端
            available = [p for p in self._clients if p != exclude]

        if not available:
            raise RuntimeError("无可用模型，请检查模型配置和 API Key")

        # 加权随机选择
        weights = [self._models[p].weight for p in available]
        total = sum(weights)
        r = random.uniform(0, total)
        cumulative = 0
        for provider, weight in zip(available, weights):
            cumulative += weight
            if r <= cumulative:
                return provider
        return available[0]

    # ─── 消息格式转换 ──────────────────────────────────────────

    def _convert_messages(self, messages: List[ChatMessage]):
        """ChatMessage -> LangChain 消息格式"""
        lc_messages = []
        for msg in messages:
            if msg.role == "system":
                lc_messages.append(SystemMessage(content=msg.content))
            elif msg.role == "user":
                lc_messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                lc_messages.append(AIMessage(content=msg.content))
            # tool role 暂不转换（由上层处理）
        return lc_messages

    # ─── 单模型调用（带重试） ──────────────────────────────────

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=1, max=5))
    async def _call_model(self, provider: ModelProvider, request: ChatRequest) -> ChatResponse:
        """调用单个模型（带重试，最多2次）"""
        client = self._clients.get(provider)
        if not client:
            raise RuntimeError(f"模型 {provider.value} 客户端未初始化")
        config = self._models[provider]

        # 动态参数设置（避免修改共享客户端状态，使用 bind 代替直接赋值）
        invoke_kwargs: Dict[str, Any] = {}
        if request.temperature is not None:
            invoke_kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            invoke_kwargs["max_tokens"] = request.max_tokens

        lc_messages = self._convert_messages(request.messages)

        start_time = time.time()
        try:
            if request.tools:
                client_with_tools = client.bind_tools(request.tools)
                if invoke_kwargs:
                    client_with_tools = client_with_tools.bind(**invoke_kwargs)
                response = await client_with_tools.ainvoke(lc_messages)
            else:
                if invoke_kwargs:
                    response = await client.bind(**invoke_kwargs).ainvoke(lc_messages)
                else:
                    response = await client.ainvoke(lc_messages)

            elapsed_ms = (time.time() - start_time) * 1000
            self._circuit_breakers[provider].record_success()

            usage_meta = response.usage_metadata if hasattr(response, "usage_metadata") and response.usage_metadata else {}
            total_tokens = usage_meta.get("total_tokens", 0)
            if not isinstance(total_tokens, int):
                total_tokens = 0
            self._call_records.append(ModelCallRecord(
                provider=provider,
                scene=request.scene,
                response_time_ms=elapsed_ms,
                success=True,
                tokens_used=total_tokens,
            ))
            # 调用记录 FIFO 上限，防止内存无界增长
            if len(self._call_records) > 2000:
                self._call_records = self._call_records[-2000:]

            tool_calls = None
            if hasattr(response, "tool_calls") and response.tool_calls:
                tool_calls = [
                    {"name": tc["name"], "args": tc["args"], "id": tc.get("id", "")}
                    for tc in response.tool_calls
                ]

            return ChatResponse(
                content=response.content or "",
                provider=provider,
                model_name=config.model_name,
                tool_calls=tool_calls,
                usage=(
                    response.usage_metadata
                    if hasattr(response, "usage_metadata") and response.usage_metadata
                    else {}
                ),
                response_time_ms=elapsed_ms,
            )

        except Exception as e:
            elapsed_ms = (time.time() - start_time) * 1000
            self._circuit_breakers[provider].record_failure()
            self._call_records.append(ModelCallRecord(
                provider=provider,
                scene=request.scene,
                response_time_ms=elapsed_ms,
                success=False,
                error_message=str(e),
            ))
            if len(self._call_records) > 2000:
                self._call_records = self._call_records[-2000:]
            logger.error(
                f"[ModelManager] {provider.value} 调用失败 "
                f"(熔断计数: {self._circuit_breakers[provider].failure_count}): {e}"
            )
            raise

    # ─── 对话接口 ──────────────────────────────────────────────

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """对话接口：自动路由 + 故障转移（不会在同一模型重试）"""
        provider = self.route_model(request.scene, request.provider)
        logger.info(f"[ModelManager] scene={request.scene.value} -> 路由至: {provider.value}")

        try:
            return await self._call_model(provider, request)
        except Exception as e:
            logger.warning(f"[ModelManager] {provider.value} 失败，故障转移...")
            # 故障转移：排除刚失败的模型，重新路由
            fallback = self.route_model(request.scene, exclude=provider)
            if fallback != provider and fallback in self._clients:
                logger.info(f"[ModelManager] 故障转移至: {fallback.value}")
                return await self._call_model(fallback, request)
            raise RuntimeError(f"所有模型调用失败: {e}") from e

    async def chat_stream(self, request: ChatRequest) -> AsyncGenerator[str, None]:
        """流式对话接口"""
        provider = self.route_model(request.scene, request.provider)
        client = self._clients.get(provider)
        if not client:
            raise RuntimeError(f"模型 {provider.value} 客户端未初始化")
        lc_messages = self._convert_messages(request.messages)
        logger.info(f"[ModelManager] 流式输出: scene={request.scene.value} -> {provider.value}")
        async for chunk in client.astream(lc_messages):
            if chunk.content:
                yield chunk.content

    # ─── 统计接口 ──────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """模型调用统计"""
        stats = {}
        for provider in ModelProvider:
            records = [r for r in self._call_records if r.provider == provider]
            if records:
                success_records = [r for r in records if r.success]
                avg_ms = (
                    sum(r.response_time_ms for r in success_records) / len(success_records)
                    if success_records else 0
                )
                stats[provider.value] = {
                    "total_calls": len(records),
                    "success_count": len(success_records),
                    "success_rate": round(len(success_records) / len(records) * 100, 1),
                    "avg_response_ms": round(avg_ms, 1),
                    "circuit_state": self._circuit_breakers[provider].state,
                    "failure_count": self._circuit_breakers[provider].failure_count,
                }
        return stats

    def get_circuit_states(self) -> Dict[str, str]:
        """获取所有熔断器状态"""
        return {p.value: cb.state for p, cb in self._circuit_breakers.items()}


# ─── 全局单例 ────────────────────────────────────────────────────

import threading as _threading

_model_manager: Optional[ModelManager] = None
_model_manager_lock = _threading.Lock()


def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        with _model_manager_lock:
            if _model_manager is None:
                _model_manager = ModelManager()
    return _model_manager

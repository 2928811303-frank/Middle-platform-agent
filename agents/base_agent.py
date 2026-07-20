"""智能体基类 - 所有业务智能体的公共抽象"""

import re
import os
import time
import asyncio
import json
from typing import Optional, List, Dict, Any
from abc import ABC, abstractmethod
from loguru import logger

from models.schemas import (
    ChatMessage, ChatRequest, ChatResponse, SceneType, ModelProvider,
    AgentResult, ToolCallResult,
)
from models.model_manager import get_model_manager
from rag.knowledge_base import get_rag_kb
from memory.memory_manager import get_memory_manager
from tools.pharma_tools import get_toolkit
from agents.skills_manager import get_skill_registry
from agents.prompt_library import get_prompt_library

# Agent 配置文件路径
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_AGENT_CONFIG_FILE = os.path.join(_DATA_DIR, "agent_configs.json")

# 简单 TTL 缓存（30s），避免每次请求都读文件
_config_cache: Dict[str, Any] = {}
_config_cache_ts: float = 0.0
_CONFIG_CACHE_TTL = 30.0  # 秒


def _load_agent_runtime_config(agent_name: str) -> Dict[str, Any]:
    """从 agent_configs.json 加载指定 Agent 的运行时配置（带 30s TTL 缓存，不抛异常）"""
    global _config_cache, _config_cache_ts
    now = time.time()
    if now - _config_cache_ts > _CONFIG_CACHE_TTL:
        try:
            if os.path.exists(_AGENT_CONFIG_FILE):
                with open(_AGENT_CONFIG_FILE, "r", encoding="utf-8") as f:
                    _config_cache = json.load(f)
                _config_cache_ts = now
        except Exception as e:
            logger.warning(f"[BaseAgent] 读取 agent_configs.json 失败: {e}")
    return _config_cache.get(agent_name, {})

# 单次工具调用超时（秒）
TOOL_CALL_TIMEOUT = 10
# 模型调用超时（秒）
LLM_CALL_TIMEOUT = 60
# 最大并行工具数
MAX_PARALLEL_TOOLS = 5


class BaseAgent(ABC):
    """智能体基类

    每个智能体具备：
    - 独立职责（system_prompt）
    - 专属技能（依托大模型 + 工具）
    - 多轮对话能力（记忆管理）
    - RAG 知识检索
    - 并行工具调用（多工具同时执行）
    - 超时保护 + 结构化错误处理
    """

    def __init__(self):
        self.model_manager = get_model_manager()
        self.rag_kb = get_rag_kb()
        self.memory_manager = get_memory_manager()
        self.toolkit = get_toolkit()
        self._skill_registry = get_skill_registry()
        self._prompt_library = get_prompt_library()

    # ─── 抽象属性（子类必须实现） ──────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """智能体名称"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """智能体职责描述"""
        ...

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """系统提示词"""
        ...

    # ─── 可覆盖属性 ────────────────────────────────────────────

    @property
    def default_scene(self) -> SceneType:
        """默认业务场景类型"""
        return SceneType.COMPLEX_REASONING

    @property
    def rag_categories(self) -> List[str]:
        """RAG 检索分类"""
        return []

    @property
    def available_tools(self) -> List[Dict[str, Any]]:
        """可用工具列表（子类自定义工具）"""
        return []

    @property
    def skill_industry(self) -> str:
        """技能库行业标签（单值，向后兼容）。多行业请使用 skill_industries。"""
        return ""

    @property
    def skill_industries(self) -> List[str]:
        """技能库行业标签列表（多选）。
        优先级：agent_configs.json 中配置的值 > 子类默认值（空列表）。
        空列表表示不加载任何技能库工具。
        """
        cfg = _load_agent_runtime_config(self.name)
        # 优先读 skill_industries（多选列表）
        if "skill_industries" in cfg:
            val = cfg["skill_industries"]
            if isinstance(val, list):
                return [v for v in val if v]
        # 兼容旧字段 skill_industry（单值）
        if "skill_industry" in cfg:
            si = cfg["skill_industry"]
            return [si] if si else []
        # 降级到子类默认值
        si = self.skill_industry
        return [si] if si else []

    @property
    def mcp_sources(self) -> List[str]:
        """当前 Agent 关联的 MCP 数据源 ID 列表（从 agent_configs.json 读取）。
        返回 datasource.json 中的 ds_id 列表，供子类数据加载逻辑使用。
        空列表表示未配置，由各子类自行决定降级行为。
        """
        cfg = _load_agent_runtime_config(self.name)
        val = cfg.get("mcp_sources", [])
        return val if isinstance(val, list) else []

    @property
    def preferred_provider(self) -> Optional[ModelProvider]:
        """Agent 绑定的首选模型 Provider（从 agent_configs.json 读取）。
        子类 / 方法内调用 model_manager.chat 时应将此值传入 ChatRequest.provider，
        从而优先使用 Agent 自己绑定的模型，而非全局 SceneType 路由。
        返回 None 表示未绑定，走全局路由。
        """
        cfg = _load_agent_runtime_config(self.name)
        model_str = cfg.get("model", "auto") or "auto"
        if model_str == "auto":
            return None
        # agent_configs.json 中 model 字段存的是 provider value（如 "minimax"/"qwen"/"local"）
        try:
            return ModelProvider(model_str)
        except ValueError:
            logger.warning(f"[BaseAgent] {self.name} 绑定模型 '{model_str}' 无效，走自动路由")
            return None

    @property
    def skill_role(self) -> str:
        """调用技能库时的角色（决定可见技能范围）"""
        return "user"

    # Agent name → prompt_agent_type 自动映射表
    _NAME_TO_AGENT_TYPE: Dict[str, str] = {
        "采购Agent":    "采购",
        "销售Agent":    "销售",
        "财务Agent":    "财务",
        "库存Agent":    "库存",
        "合规Agent":    "合规",
        "风控Agent":    "风控",
        "运营Agent":    "运营",
        "物流Agent":    "物流",
        "数据分析Agent": "数据分析",
        "对账Agent":    "财务",   # 对账复用财务提示词
    }

    @property
    def prompt_agent_type(self) -> str:
        """提示词库中的智能体类型标签。

        优先级：
        1. agent_configs.json 中配置的 prompt_agent_type（非空）
        2. 根据 self.name 自动映射（_NAME_TO_AGENT_TYPE）
        3. 空字符串（降级到子类静态 system_prompt）
        """
        cfg = _load_agent_runtime_config(self.name)
        cfg_val = cfg.get("prompt_agent_type", "")
        if cfg_val:
            return cfg_val
        # 根据 Agent 名称自动推断
        return self._NAME_TO_AGENT_TYPE.get(self.name, "")

    def get_dynamic_system_prompt(
        self,
        tenant_id: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
    ) -> str:
        """从提示词库动态加载 system_prompt。

        优先级：
        1. 提示词库中该租户的自定义提示词
        2. 提示词库中全局内置提示词
        3. 子类的静态 system_prompt 属性（兜底）

        Args:
            tenant_id:  租户ID，用于加载租户自定义提示词
            variables:  模板变量（如 company_name、user_name 等）
        """
        if self.prompt_agent_type:
            try:
                rendered = self._prompt_library.get_agent_system_prompt(
                    agent_type=self.prompt_agent_type,
                    variables=variables,
                    tenant_id=tenant_id,
                )
                if rendered:
                    return rendered
            except Exception as e:
                logger.warning(f"[{self.name}] 提示词库加载失败，使用静态提示词: {e}")
        return self.system_prompt

    def _get_all_tools(self) -> List[Dict[str, Any]]:
        """合并子类定义的工具 + 技能库动态工具（支持多行业）

        优先级：available_tools（业务工具）在前，技能库工具追加在后，
        同名工具以前者为准（技能库不会覆盖业务工具）。
        """
        base_tools = list(self.available_tools)
        industries = self.skill_industries  # List[str]
        if not industries:
            return base_tools

        try:
            existing_names = {
                t.get("function", {}).get("name", "")
                for t in base_tools
                if isinstance(t, dict)
            }
            total_skill_count = 0
            for industry in industries:
                if not industry:
                    continue
                skill_tools = self._skill_registry.get_skills_for_agent(
                    industry=industry, role=self.skill_role
                )
                for st in skill_tools:
                    fn_name = st.get("function", {}).get("name", "")
                    if fn_name and fn_name not in existing_names:
                        base_tools.append(st)
                        existing_names.add(fn_name)
                        total_skill_count += 1
            logger.debug(
                f"[{self.name}] 工具合并完成: 业务工具={len(self.available_tools)}"
                f", 技能库工具={total_skill_count}（行业={industries}）, 合计={len(base_tools)}"
            )
        except Exception as e:
            logger.warning(f"[{self.name}] 加载技能库工具失败: {e}")
        return base_tools

    # ─── 推理内容过滤 ──────────────────────────────────────────

    @staticmethod
    def _strip_thinking(content: str) -> str:
        """过滤模型输出中的推理思维链内容（不展示给用户）

        兼容格式：
        - <think>...</think>（DeepSeek / minimax reasoning 模式）
        - 未被标签包裹但位于正文前的推理段落（纯文本思维链）
        """
        if not content:
            return content
        # 去除 <think>...</think> 块（支持多行、跨段落）
        cleaned = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
        # 去除 <thinking>...</thinking> 块
        cleaned = re.sub(r'<thinking>.*?</thinking>', '', cleaned, flags=re.DOTALL)
        return cleaned.strip()

    # ─── RAG 检索 ──────────────────────────────────────────────

    async def _retrieve_knowledge(
        self, query: str, tenant_id: Optional[str] = None
    ) -> str:
        """并行检索多个 RAG 分类"""
        if not self.rag_categories:
            return ""

        async def _fetch(category: str) -> str:
            try:
                text = await asyncio.wait_for(
                    self.rag_kb.search_for_agent(
                        query, category=category, top_k=2, tenant_id=tenant_id
                    ),
                    timeout=5.0,
                )
                return text if text and text != "未检索到相关知识。" else ""
            except asyncio.TimeoutError:
                logger.warning(f"[{self.name}] RAG检索超时: category={category}")
                return ""
            except Exception as e:
                logger.warning(f"[{self.name}] RAG检索失败: category={category}, err={e}")
                return ""

        results = await asyncio.gather(*[_fetch(c) for c in self.rag_categories])
        return "\n\n".join(r for r in results if r)

    # ─── 消息构建 ──────────────────────────────────────────────

    def _build_messages(
        self,
        user_input: str,
        session_id: str,
        knowledge_context: str = "",
        shared_context: str = "",
        tenant_id: Optional[str] = None,
        prompt_variables: Optional[Dict[str, Any]] = None,
    ) -> List[ChatMessage]:
        """构建完整的消息列表"""
        # 动态加载提示词（优先提示词库，降级到静态属性）
        full_system = self.get_dynamic_system_prompt(
            tenant_id=tenant_id, variables=prompt_variables
        )
        if knowledge_context:
            full_system += f"\n\n## 相关知识参考\n{knowledge_context}"
        if shared_context:
            full_system += f"\n\n## 跨智能体共享信息\n{shared_context}"

        messages: List[ChatMessage] = [ChatMessage(role="system", content=full_system)]

        # 历史对话
        memory = self.memory_manager.get_or_create(session_id, self.name)
        messages.extend(memory.get_messages())

        # 当前用户输入
        messages.append(ChatMessage(role="user", content=user_input))
        return messages

    # ─── 并行工具调用 ──────────────────────────────────────────

    async def _execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> ToolCallResult:
        """执行单个工具，带超时和错误捕获。

        路由规则：
        - 工具名以 "skill_" 开头 → 路由到技能库执行器
        - 其余 → 路由到业务工具包 (toolkit)
        """
        start = time.time()
        try:
            if tool_name.startswith("skill_"):
                # 技能库工具：去掉 "skill_" 前缀得到 skill_id
                skill_id = tool_name[len("skill_"):]
                result = await asyncio.wait_for(
                    self._skill_registry.execute(skill_id, tool_args),
                    timeout=TOOL_CALL_TIMEOUT,
                )
            else:
                result = await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(
                        None, self.toolkit.execute_tool, tool_name, tool_args
                    ),
                    timeout=TOOL_CALL_TIMEOUT,
                )
            return ToolCallResult(
                tool=tool_name,
                args=tool_args,
                result=result,
                success=True,
                elapsed_ms=(time.time() - start) * 1000,
            )
        except asyncio.TimeoutError:
            logger.error(f"[{self.name}] 工具超时: {tool_name}")
            return ToolCallResult(
                tool=tool_name, args=tool_args,
                success=False, error=f"工具 {tool_name} 执行超时（>{TOOL_CALL_TIMEOUT}s）",
                elapsed_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            logger.error(f"[{self.name}] 工具异常: {tool_name}, err={e}")
            return ToolCallResult(
                tool=tool_name, args=tool_args,
                success=False, error=str(e),
                elapsed_ms=(time.time() - start) * 1000,
            )

    async def _execute_tools_parallel(
        self, tool_calls: List[Dict[str, Any]]
    ) -> List[ToolCallResult]:
        """并行执行多个工具调用（最多 MAX_PARALLEL_TOOLS 个）"""
        capped = tool_calls[:MAX_PARALLEL_TOOLS]
        tasks = [
            self._execute_tool(tc["name"], tc.get("args", {}))
            for tc in capped
        ]
        return await asyncio.gather(*tasks)

    # ─── 主执行流程 ────────────────────────────────────────────

    async def run(
        self,
        user_input: str,
        session_id: str = "default",
        scene: Optional[SceneType] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """执行智能体任务

        流程：
        1. 并行：RAG检索 + 获取共享记忆
        2. 构建消息
        3. 调用大模型（LLM Planning）
        4. 并行执行所有工具调用
        5. 将工具结果反馈给 LLM 生成最终回复
        6. 更新记忆
        7. 返回结构化结果
        """
        start_time = time.time()
        scene = scene or self.default_scene
        logger.info(f"[{self.name}] 开始处理: {user_input[:80]}...")

        try:
            # 提取 tenant_id 和 prompt_variables（用于共享记忆池隔离 + 提示词渲染）
            tenant_id: Optional[str] = (extra_context or {}).get("tenant_id")
            prompt_variables: Optional[Dict[str, Any]] = (extra_context or {}).get("prompt_variables")

            # 1. 并行: RAG检索 + 共享记忆（互不依赖，同时执行）
            knowledge_context, shared_context = await asyncio.gather(
                self._retrieve_knowledge(user_input, tenant_id=tenant_id),
                asyncio.get_event_loop().run_in_executor(
                    None,
                    self.memory_manager.get_agent_context_summary,
                    self.name,
                    tenant_id,
                ),
            )

            # 2. 构建消息
            messages = self._build_messages(
                user_input, session_id, knowledge_context, shared_context,
                tenant_id=tenant_id, prompt_variables=prompt_variables,
            )

            # 3. 调用大模型（Planning阶段）
            all_tools = self._get_all_tools()
            request = ChatRequest(
                messages=messages,
                scene=scene,
                provider=self.preferred_provider,  # 优先使用 Agent 绑定的模型
                tools=all_tools if all_tools else None,
            )
            try:
                response = await asyncio.wait_for(
                    self.model_manager.chat(request), timeout=LLM_CALL_TIMEOUT
                )
            except asyncio.TimeoutError:
                raise RuntimeError(f"LLM调用超时（>{LLM_CALL_TIMEOUT}s）")

            # 4. 并行执行工具调用
            tool_results: List[ToolCallResult] = []
            if response.tool_calls:
                logger.info(f"[{self.name}] 并行执行 {len(response.tool_calls)} 个工具")
                tool_results = await self._execute_tools_parallel(response.tool_calls)

                # 5. 工具结果反馈给 LLM（二次推理）
                success_results = [tr for tr in tool_results if tr.success]
                if success_results:
                    tool_feedback = "\n".join(
                        f"工具 {tr.tool} 执行结果:\n"
                        f"{json.dumps(tr.result, ensure_ascii=False, indent=2)}"
                        for tr in success_results
                    )
                    failed_results = [tr for tr in tool_results if not tr.success]
                    if failed_results:
                        tool_feedback += "\n\n以下工具执行失败：\n" + "\n".join(
                            f"- {tr.tool}: {tr.error}" for tr in failed_results
                        )
                    messages.append(ChatMessage(role="assistant", content=self._strip_thinking(response.content)))
                    messages.append(ChatMessage(
                        role="user",
                        content=f"工具调用结果如下，请据此给出最终分析和建议：\n{tool_feedback}",
                    ))
                    follow_up = ChatRequest(messages=messages, scene=scene, provider=self.preferred_provider)
                    try:
                        response = await asyncio.wait_for(
                            self.model_manager.chat(follow_up), timeout=LLM_CALL_TIMEOUT
                        )
                    except asyncio.TimeoutError:
                        logger.warning(f"[{self.name}] 二次推理超时，使用首次回复")

            # 6. 更新记忆
            final_content = self._strip_thinking(response.content)
            memory = self.memory_manager.get_or_create(session_id, self.name)
            memory.add_message("user", user_input)
            memory.add_message("assistant", final_content)
            if extra_context:
                for k, v in extra_context.items():
                    memory.set_context(k, v)

            elapsed = (time.time() - start_time) * 1000
            logger.info(f"[{self.name}] 处理完成, 模型: {response.provider.value}, 耗时: {elapsed:.0f}ms")

            # 7. 返回结构化结果
            agent_result = AgentResult(
                agent=self.name,
                agent_type="pharma",
                response=final_content,
                model_used=response.provider.value,
                tool_results=tool_results,
                response_time_ms=elapsed,
                success=True,
            )
            return agent_result.to_dict()

        except Exception as e:
            elapsed = (time.time() - start_time) * 1000
            logger.error(f"[{self.name}] 执行失败: {e}")
            agent_result = AgentResult(
                agent=self.name,
                agent_type="pharma",
                response=f"处理失败：{str(e)}",
                response_time_ms=elapsed,
                success=False,
                error=str(e),
            )
            return agent_result.to_dict()

    async def share_to_agents(
        self,
        key: str,
        value: Any,
        description: str = "",
        tenant_id: Optional[str] = None,
        structured_data: Optional[Dict[str, Any]] = None,
    ):
        """共享信息给其他智能体。

        Args:
            key:             共享键名
            value:           文本摘要（自然语言，供 LLM 感知）
            description:     描述
            tenant_id:       租户ID（隔离不同租户的共享池）
            structured_data: 结构化业务数据（供后续 Agent 程序化读取）
                             示例：{"low_stock_items": [{"sku_id":"S001","qty":5}]}
        """
        self.memory_manager.share_info(
            self.name, key, value, description,
            tenant_id=tenant_id,
            structured_data=structured_data,
        )

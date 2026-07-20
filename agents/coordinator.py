"""智能体协调器 v3 - 统一调度多智能体协同工作

升级要点（v3）：
1. 结构化返回：全面使用 CoordinatorResult / AgentResult
2. 并行调度：parallel_execute 增加超时保护
3. 链式执行：增加执行耗时统计，失败不中断
4. 汇总摘要：链式/并行结果通过 LLM 生成高质量摘要
5. 意图识别：JSON解析更健壮（支持 markdown 代码块多种格式）
6. 降级兜底：通用 UniversalAgent 作为最终兜底
7. 异常协同：并行执行 + 超时保护
"""

import asyncio
import json
import re
import time
from typing import Dict, Any, List, Optional
from loguru import logger

from models.schemas import (
    SceneType, ChatMessage, ChatRequest, AgentResult, CoordinatorResult,
)
from models.model_manager import get_model_manager
from memory.memory_manager import get_memory_manager
from agents.base_agent import BaseAgent
from agents.universal_agent import UniversalAgent
from agents.purchase_agent import PurchaseAgent
from agents.purchase_analysis_agent import PurchaseAnalysisAgent
from agents.warehouse_agent import WarehouseAgent
from agents.quality_agent import QualityAgent
from agents.document_agent import DocumentAgent
from agents.logistics_agent import LogisticsAgent
from agents.compliance_agent import ComplianceAgent
from agents.risk_control_agent import RiskControlAgent
from agents.prompt_library import get_prompt_library
from agents.operation_agent import OperationAgent

# 单个 Agent 执行超时（秒）
AGENT_TIMEOUT = 300
# 并行执行超时（秒）
PARALLEL_TIMEOUT = 120


# ─── 任务路由规则 ────────────────────────────────────────────────

PHARMA_TASK_ROUTING = {
    # ── 采购链路 ──
    "purchase":            ["采购Agent"],
    "replenish":           ["采购Agent"],
    "supplier_select":     ["采购Agent"],
    "supplier_evaluate":   ["采购Agent", "合规Agent"],
    "stock_alert":         ["仓储Agent", "采购Agent"],
    "purchase_analysis":   ["数据分析Agent"],
    "purchase_order_full": ["采购Agent", "合规Agent"],
    # ── 仓储链路 ──
    "warehouse_in":        ["仓储Agent", "质管Agent"],
    "warehouse_out":       ["仓储Agent", "合规Agent"],
    "inventory_check":     ["仓储Agent"],
    "inventory_move":      ["仓储Agent"],
    "stocktake":           ["仓储Agent"],
    "cold_chain_alert":    ["仓储Agent", "合规Agent"],
    "expiry_warning":      ["仓储Agent", "质管Agent"],
    # ── 质管链路 ──
    "quality_inspect":     ["质管Agent"],
    "qualification_verify":["质管Agent", "合规Agent"],
    "defect_disposal":     ["质管Agent", "仓储Agent"],
    "recall":              ["质管Agent", "合规Agent", "风控Agent"],
    "goods_return":        ["质管Agent"],
    # ── 物流链路 ──
    "logistics":           ["物流Agent"],
    "shipment":            ["物流Agent", "合规Agent"],
    "logistics_exception": ["物流Agent", "风控Agent"],
    # ── 合规链路 ──
    "compliance_check":    ["合规Agent"],
    "traceability":        ["合规Agent"],
    "gsp_audit":           ["合规Agent"],
    # ── 文档链路 ──
    "doc_ocr":             ["文档Agent"],
    "doc_contract":        ["文档Agent", "采购Agent"],
    "doc_gsp_record":      ["文档Agent", "合规Agent"],
    "doc_invoice":         ["文档Agent", "财务Agent"],
    # ── 风控链路 ──
    "risk_assessment":     ["风控Agent"],
    "price_risk":          ["风控Agent", "采购Agent"],
    "reconciliation":      ["财务Agent"],
    "reconciliation_full": ["财务Agent"],
    # ── 操作类（FSM + RPA）──
    "operation_purchase":       ["操作Agent"],
    "operation_warehouse_in":   ["操作Agent"],
    "operation_traceability":   ["操作Agent"],
}

UNIVERSAL_TASK_ROUTING = {
    "sales_order": ["销售Agent"],
    "customer_query": ["销售Agent"],
    "sales_analysis": ["销售Agent"],
    "finance_recon": ["财务Agent"],
    "invoice_query": ["财务Agent"],
    "finance_analysis": ["财务Agent", "风控Agent"],
    "logistics_track": ["物流Agent"],
    "delivery_schedule": ["物流Agent"],
}

ALL_TASK_ROUTING = {**PHARMA_TASK_ROUTING, **UNIVERSAL_TASK_ROUTING}

# 关键词 -> 任务类型
KEYWORD_ROUTING = {
    # 采购分析（长词优先）
    "采购分析": "purchase_analysis", "采购报告": "purchase_analysis",
    "采购汇总": "purchase_analysis", "采购趋势": "purchase_analysis",
    # 采购核心
    "采购": "purchase", "补货": "replenish", "订货": "replenish",
    "供应商选择": "supplier_select", "供应商评估": "supplier_evaluate",
    "供应商": "supplier_select",
    # 仓储
    "入库": "warehouse_in", "收货入库": "warehouse_in", "验收入库": "warehouse_in",
    "出库": "warehouse_out",
    "盘点": "stocktake", "移库": "inventory_move",
    "库存": "inventory_check", "库存告警": "stock_alert",
    "温湿度": "cold_chain_alert", "冷链": "cold_chain_alert", "冷链告警": "cold_chain_alert",
    "效期": "expiry_warning", "过期": "expiry_warning", "近效期": "expiry_warning",
    # 质管
    "质检": "quality_inspect", "验收": "quality_inspect",
    "不合格品": "defect_disposal", "隔离": "defect_disposal",
    "召回": "recall", "退货": "goods_return",
    "首营": "qualification_verify", "资质": "qualification_verify",
    # 物流
    "物流异常": "logistics_exception", "发货": "shipment",
    "物流": "logistics", "配送": "logistics",
    "物流追踪": "logistics_track", "运单": "logistics_track",
    # 合规
    "合规": "compliance_check", "GSP": "compliance_check", "gsp": "compliance_check",
    "追溯": "traceability", "GSP审计": "gsp_audit", "飞检": "gsp_audit",
    # 文档
    "随货同行单": "doc_ocr", "OCR": "doc_ocr", "证件识别": "doc_ocr",
    "合同": "doc_contract", "台账": "doc_gsp_record", "GSP台账": "doc_gsp_record",
    "发票核验": "doc_invoice",
    # 风控/财务
    "价格异常": "price_risk",
    "对账": "reconciliation", "全量对账": "reconciliation_full",
    "财务对账": "reconciliation_full",
    "风险": "risk_assessment", "回款": "risk_assessment",
    # 销售/财务（通用）
    "销售订单": "sales_order", "下单": "sales_order",
    "客户信息": "customer_query", "销售分析": "sales_analysis",
    "销售数据": "sales_analysis", "发票": "invoice_query",
    "财务分析": "finance_analysis",
    # 操作类意图关键词 → 操作Agent（最长词优先，放后面无需额外排序）
    # 采购执行动作（语义：我要/帮我/需要/想要 + 采购/补货/进货/订货）
    "我要采购": "operation_purchase", "我想采购": "operation_purchase",
    "帮我采购": "operation_purchase", "需要采购": "operation_purchase",
    "我需要采购": "operation_purchase", "我要进货": "operation_purchase",
    "帮我进货": "operation_purchase", "需要进货": "operation_purchase",
    "下采购单": "operation_purchase", "发起采购": "operation_purchase",
    "采购下单": "operation_purchase", "下单采购": "operation_purchase",
    "采购订单": "operation_purchase", "采购商品": "operation_purchase",
    "采购药品": "operation_purchase", "采购品种": "operation_purchase",
    "采购货物": "operation_purchase", "采购一批": "operation_purchase",
    # 补货执行动作
    "我要补货": "operation_purchase", "我想补货": "operation_purchase",
    "帮我补货": "operation_purchase", "需要补货": "operation_purchase",
    "我需要补货": "operation_purchase", "立即补货": "operation_purchase",
    "马上补货": "operation_purchase", "安排补货": "operation_purchase",
    "执行补货": "operation_purchase", "触发补货": "operation_purchase",
    # 订货执行动作
    "我要订货": "operation_purchase", "我想订货": "operation_purchase",
    "帮我订货": "operation_purchase", "需要订货": "operation_purchase",
    "立即订货": "operation_purchase", "安排订货": "operation_purchase",
    # 入库执行动作
    "录入入库": "operation_warehouse_in", "录入入库单": "operation_warehouse_in",
    # 追溯执行动作
    "上报追溯": "operation_traceability", "追溯上报": "operation_traceability",
}

UNIVERSAL_AGENT_TYPES = {
    "销售Agent": {"agent_type": "销售", "industry": "销售",
                  "scene": "complex_reasoning", "rag_categories": ["business"]},
    "财务Agent": {"agent_type": "财务", "industry": "财务",
                  "scene": "diff_analysis",    "rag_categories": ["business"]},
}

DOMAIN_TO_TASK = {
    "销售": "sales_order", "采购": "purchase", "财务": "finance_recon",
    "物流": "logistics_track", "合规": "compliance_check",
    "风控": "risk_assessment", "对账": "reconciliation",
    "仓储": "inventory_check", "质管": "quality_inspect",
    "文档": "doc_ocr",
}

INDUSTRY_FALLBACK = {
    "医药": "采购Agent", "销售": "销售Agent", "财务": "财务Agent",
    "物流": "物流Agent", "仓储": "仓储Agent",
}


class AgentCoordinator:
    """智能体协调器 v3"""

    def __init__(self):
        self.memory_manager = get_memory_manager()
        self.model_manager = get_model_manager()
        self.prompt_library = get_prompt_library()
        self._pharma_agents: Dict[str, BaseAgent] = {}
        self._init_pharma_agents()

    def _init_pharma_agents(self):
        instances = [
            PurchaseAgent(), PurchaseAnalysisAgent(),
            WarehouseAgent(), QualityAgent(), DocumentAgent(),
            LogisticsAgent(), ComplianceAgent(), RiskControlAgent(),
            OperationAgent(),
        ]
        for agent in instances:
            self._pharma_agents[agent.name] = agent
        logger.info(f"[协调器] 医药智能体就绪: {list(self._pharma_agents.keys())}")

    def _build_universal_agent(
        self,
        agent_name: str,
        tenant_id: Optional[str] = None,
        user_role: str = "user",
        prompt_variables: Optional[Dict] = None,
    ) -> Optional[UniversalAgent]:
        config = UNIVERSAL_AGENT_TYPES.get(agent_name)
        if not config:
            return None
        return UniversalAgent({
            "name": agent_name,
            "description": f"{agent_name} - {config['agent_type']}AI助理",
            **config,
            "tenant_id": tenant_id,
            "user_role": user_role,
            "prompt_variables": prompt_variables or {},
        })

    def get_agent(self, name: str) -> Optional[Any]:
        return self._pharma_agents.get(name)

    def resolve_agent_name(self, name_or_key: str) -> Optional[str]:
        """根据 Agent 中文名 或 agent_key 解析出实际 Agent 名称（中文名）。
        例如：'purchase' → '采购Agent'，'采购Agent' → '采购Agent'
        """
        if not name_or_key:
            return None
        # 直接按中文名匹配（最常见路径）
        if name_or_key in self._pharma_agents:
            return name_or_key
        # 通用 Agent 按名称匹配
        if name_or_key in UNIVERSAL_AGENT_TYPES:
            return name_or_key
        # 尝试从数据库按 agent_key 查 agent_name
        try:
            from config import database as db
            row = db.query_one(
                "SELECT agent_name FROM sys_agent WHERE agent_key=%s AND enabled=1 LIMIT 1",
                (name_or_key,)
            )
            if row and row.get("agent_name"):
                agent_name = row["agent_name"]
                # 验证该 agent_name 确实存在于当前已注册的 agents 中
                if agent_name in self._pharma_agents:
                    return agent_name
                # 降级：直接返回数据库中的名称（可能是 UniversalAgent）
                return agent_name
        except Exception:
            pass
        return None

    def list_agents(self, tenant_id: Optional[str] = None) -> List[Dict[str, str]]:
        agents = [
            {"name": a.name, "description": a.description, "type": "pharma"}
            for a in self._pharma_agents.values()
        ]
        for name, cfg in UNIVERSAL_AGENT_TYPES.items():
            agents.append({
                "name": name, "description": f"{cfg['agent_type']}AI助理",
                "type": "universal", "industry": cfg["industry"],
            })
        return agents

    # ─── 意图识别 ──────────────────────────────────────────────

    def _identify_task_type_by_keyword(self, user_input: str) -> str:
        """关键词快速路由（优先匹配最长关键词，避免短词提前命中）"""
        matched = [
            (keyword, task_type)
            for keyword, task_type in KEYWORD_ROUTING.items()
            if keyword in user_input
        ]
        if not matched:
            return ""
        # 按关键词长度降序，取最长匹配（更精确）
        matched.sort(key=lambda x: len(x[0]), reverse=True)
        return matched[0][1]

    def _check_operation_config_keywords(self, user_input: str) -> tuple:
        """检查 operation_config.json 中的 trigger_keywords，返回 (is_match, op_task_type)"""
        try:
            import os, json as _json
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "data", "operation_config.json",
            )
            with open(config_path, "r", encoding="utf-8") as f:
                config = _json.load(f)
            text = user_input.lower()
            # 收集所有匹配，取最长关键词的那个
            best_kw, best_op = "", ""
            for op_key, op_def in config.get("operations", {}).items():
                for kw in op_def.get("trigger_keywords", []):
                    if kw.lower() in text and len(kw) > len(best_kw):
                        best_kw = kw
                        best_op = op_key
            if best_op:
                # 映射 op_key → coordinator task_type
                task_map = {
                    "create_purchase_order": "operation_purchase",
                    "input_warehouse_in":    "operation_warehouse_in",
                    "report_traceability":   "operation_traceability",
                }
                return True, task_map.get(best_op, "operation_purchase")
        except Exception as e:
            logger.warning(f"[协调器] operation_config 关键词检查失败: {e}")
        return False, ""



    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """从 LLM 输出中提取 JSON（兼容 markdown 代码块）"""
        text = text.strip()
        # 去除 ```json ... ``` 或 ``` ... ```
        match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
        if match:
            text = match.group(1)
        # 提取第一个 {...}
        brace_match = re.search(r"\{[\s\S]+\}", text)
        if brace_match:
            text = brace_match.group(0)
        return json.loads(text)

    async def _identify_intent_by_llm(
        self,
        user_input: str,
        tenant_industry: str = "通用",
        user_role: str = "user",
    ) -> Dict[str, Any]:
        """LLM 语义意图识别"""
        prompt_text = self.prompt_library.render(
            "task_intent_analysis",
            variables={"industry": tenant_industry, "role": user_role, "user_message": user_input},
        )
        if not prompt_text:
            prompt_text = (
                f"分析用户意图，行业={tenant_industry}，角色={user_role}，消息：{user_input}\n"
                "以JSON输出：intent、business_domain、action、urgency、confidence"
            )
        try:
            request = ChatRequest(
                messages=[
                    ChatMessage(role="system", content="你是意图识别引擎，严格按JSON格式输出，不要输出其他内容。"),
                    ChatMessage(role="user", content=prompt_text),
                ],
                scene=SceneType.SIMPLE_QA,
            )
            response = await asyncio.wait_for(
                self.model_manager.chat(request), timeout=15.0
            )
            intent_data = self._extract_json(response.content)
            logger.info(f"[协调器] LLM意图识别: {intent_data}")
            return intent_data
        except asyncio.TimeoutError:
            logger.warning("[协调器] LLM意图识别超时")
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"[协调器] LLM意图识别失败: {e}")
        return {"intent": "查询", "business_domain": "通用", "action": "", "confidence": 0.3}

    # ─── 租户权限过滤 ──────────────────────────────────────────

    def _filter_by_tenant(
        self, agent_chain: List[str], allowed_agents: Optional[List[str]]
    ) -> List[str]:
        if not allowed_agents:
            return agent_chain
        filtered = [a for a in agent_chain if a in allowed_agents]
        if not filtered and agent_chain:
            logger.warning(f"[协调器] 租户无权访问 {agent_chain}，已全部过滤")
        return filtered

    # ─── Agent 获取 ────────────────────────────────────────────

    async def _get_agent(
        self,
        agent_name: str,
        tenant_id: Optional[str],
        user_role: str,
        prompt_variables: Optional[Dict],
    ) -> Optional[Any]:
        if agent_name in self._pharma_agents:
            return self._pharma_agents[agent_name]
        return self._build_universal_agent(agent_name, tenant_id, user_role, prompt_variables)

    # ─── 主调度入口 ────────────────────────────────────────────

    # 内部子任务调用的 session_id 后缀，不触发操作意图拦截
    _INTERNAL_SESSION_SUFFIXES = (
        "_risk_check", "_compliance_check", "_inv_check",
        "_budget_check", "_traceability_check",
    )

    async def dispatch(
        self,
        user_input: str,
        task_type: Optional[str] = None,
        session_id: str = "default",
        target_agent: Optional[str] = None,
        tenant_id: Optional[str] = None,
        user_role: str = "user",
        allowed_agents: Optional[List[str]] = None,
        tenant_industry: str = "通用",
        prompt_variables: Optional[Dict] = None,
        extra_context: Optional[Dict] = None,
        is_internal: bool = False,
    ) -> Dict[str, Any]:
        """任务分派主入口，返回标准化字典。
        is_internal=True 表示 Agent 内部子任务调用，跳过操作意图拦截。
        """
        total_start = time.time()
        logger.info(f"[协调器] 分派: tenant={tenant_id}, role={user_role}, input={user_input[:60]}...")

        # 判断是否为内部调用（参数显式标注 或 session_id 带内部后缀）
        _is_internal = is_internal or any(
            session_id.endswith(sfx) for sfx in self._INTERNAL_SESSION_SUFFIXES
        )

        # 1. 直接指定 Agent —— 但先检查是否有操作意图需要拦截
        if target_agent:
            # 内部子任务调用直接跳过操作意图拦截，避免子 Agent 的请求被误转给 OperationAgent
            if not _is_internal:
                # 操作意图拦截：如果用户在任何 Agent 会话里发出操作类消息（如"我要采购"），
                # 优先交给 OperationAgent 处理，而不是继续走当前 Agent 的分析逻辑。
                is_operation_intent = False
                op_task_type = ""

                # 方式1：检查 coordinator 关键词路由（"我要采购"→ operation_purchase）
                kw_task = self._identify_task_type_by_keyword(user_input)
                if kw_task.startswith("operation_"):
                    is_operation_intent = True
                    op_task_type = kw_task

                # 方式2：检查 OperationAgent 的 operation_config.json 里的 trigger_keywords
                if not is_operation_intent:
                    is_operation_intent, op_task_type = self._check_operation_config_keywords(user_input)

                # 方式3：检查 OperationAgent 是否有进行中的会话状态（多轮对话续接）
                if not is_operation_intent:
                    try:
                        op_mem = self.memory_manager.get_or_create(session_id, "操作Agent")
                        op_state = op_mem.get_context("_op_state") or {}
                        if op_state and op_state.get("step") not in (None, "idle", "done", "blocked"):
                            is_operation_intent = True
                            op_task_type = "operation_ongoing"
                    except Exception:
                        pass

                if is_operation_intent and target_agent != "操作Agent":
                    logger.info(f"[协调器] 操作意图拦截: '{target_agent}' → '操作Agent' (task={op_task_type})")
                    result = await self._run_single_agent(
                        user_input, "操作Agent", session_id, op_task_type or "operation_purchase",
                        tenant_id, user_role, prompt_variables, allowed_agents,
                        extra_context=extra_context,
                    )
                    result.total_time_ms = (time.time() - total_start) * 1000
                    return result.to_dict()

            result = await self._run_single_agent(
                user_input, target_agent, session_id, task_type or "direct",
                tenant_id, user_role, prompt_variables, allowed_agents,
                extra_context=extra_context,
            )
            result.total_time_ms = (time.time() - total_start) * 1000
            return result.to_dict()

        # 2. 确定任务类型（关键词 -> LLM）
        if not task_type:
            task_type = self._identify_task_type_by_keyword(user_input)

        # 【操作意图前置拦截 A】关键词直接命中 operation_* → 直接路由到操作Agent
        if not _is_internal and task_type and task_type.startswith("operation_"):
            logger.info(f"[协调器] 操作意图前置拦截: task={task_type}")
            result = await self._run_single_agent(
                user_input, "操作Agent", session_id, task_type,
                tenant_id, user_role, prompt_variables, allowed_agents,
                extra_context=extra_context,
            )
            result.total_time_ms = (time.time() - total_start) * 1000
            return result.to_dict()

        # 【操作意图前置拦截 B】OperationAgent 有进行中的会话状态（多轮对话续接）
        # 必须在 LLM 意图识别之前检查，避免用户回复（如编号、数量）被误路由到其他 Agent
        if not _is_internal and not task_type:
            try:
                op_mem = self.memory_manager.get_or_create(session_id, "操作Agent")
                op_state = op_mem.get_context("_op_state") or {}
                if op_state and op_state.get("step") not in (None, "idle", "done", "blocked"):
                    logger.info(f"[协调器] 操作Agent多轮续接拦截: step={op_state.get('step')}, input={user_input[:30]}...")
                    result = await self._run_single_agent(
                        user_input, "操作Agent", session_id, "operation_ongoing",
                        tenant_id, user_role, prompt_variables, allowed_agents,
                        extra_context=extra_context,
                    )
                    result.total_time_ms = (time.time() - total_start) * 1000
                    return result.to_dict()
            except Exception:
                pass

        intent_data = {}
        if not task_type:
            intent_data = await self._identify_intent_by_llm(user_input, tenant_industry, user_role)
            # 操作意图二次检查：LLM识别出执行类action时，路由到操作Agent
            if not _is_internal:
                _action = intent_data.get("action", "")
                _intent = intent_data.get("intent", "")
                _EXEC_ACTION_WORDS = {
                    "补货", "进货", "订货", "下单", "采购", "执行", "发起", "录入", "创建",
                    "下采购单", "发起采购", "采购下单",
                }
                _is_exec = any(w in _action or w in _intent for w in _EXEC_ACTION_WORDS)
                _domain = intent_data.get("business_domain", "")
                if _is_exec and _domain in ("采购", "仓储", "库存"):
                    logger.info(f"[协调器] LLM意图识别为操作执行: action={_action}, domain={_domain}")
                    result = await self._run_single_agent(
                        user_input, "操作Agent", session_id, "operation_purchase",
                        tenant_id, user_role, prompt_variables, allowed_agents,
                        extra_context=extra_context,
                    )
                    result.total_time_ms = (time.time() - total_start) * 1000
                    return result.to_dict()
            task_type = DOMAIN_TO_TASK.get(intent_data.get("business_domain", ""), "")
        if not task_type:
            task_type = "general"

        logger.info(f"[协调器] 任务类型: {task_type}")

        # 3. 获取智能体链 + 权限过滤
        agent_chain = ALL_TASK_ROUTING.get(task_type, [])
        if allowed_agents:
            agent_chain = self._filter_by_tenant(agent_chain, allowed_agents)

        # 3.5 GSP-Guardian 合规前置拦截（出库/发货/采购下单类操作）
        if not _is_internal and task_type in self._GSP_GUARD_TASKS:
            block_reason = await self._gsp_guard_check(
                user_input, task_type, session_id,
                tenant_id, user_role, prompt_variables,
            )
            if block_reason:
                blocked = CoordinatorResult(
                    task_type=task_type, mode="gsp_blocked",
                    summary=f"【GSP合规拦截】操作被合规Agent拦截：{block_reason}",
                    success=False, error="gsp_compliance_blocked",
                )
                blocked.total_time_ms = (time.time() - total_start) * 1000
                return blocked.to_dict()

        # 4. 降级处理
        if not agent_chain:
            result = await self._fallback_dispatch(
                user_input, session_id, task_type, tenant_industry,
                tenant_id, user_role, prompt_variables, allowed_agents,
            )
            result.total_time_ms = (time.time() - total_start) * 1000
            return result.to_dict()

        # 5. 选择调度模式
        if len(agent_chain) == 1:
            result = await self._run_single_agent(
                user_input, agent_chain[0], session_id, task_type,
                tenant_id, user_role, prompt_variables, allowed_agents,
                extra_context=extra_context,
            )
        else:
            result = await self._chain_execute(
                user_input, agent_chain, session_id, task_type,
                tenant_id, user_role, prompt_variables,
                extra_context=extra_context,
            )

        result.total_time_ms = (time.time() - total_start) * 1000
        return result.to_dict()

    # ─── GSP 合规拦截中间件 ─────────────────────────────────────

    # 这些 task_type 在执行前必须经过合规Agent校验（出库/发货/采购下单）
    _GSP_GUARD_TASKS = frozenset({
        "warehouse_out", "shipment", "operation_purchase",
        "operation_warehouse_in", "purchase_order_full",
    })

    async def _gsp_guard_check(
        self,
        user_input: str,
        task_type: str,
        session_id: str,
        tenant_id: Optional[str],
        user_role: str,
        prompt_variables: Optional[Dict],
    ) -> Optional[str]:
        """
        GSP-Guardian 前置合规校验。
        返回 None = 校验通过，继续业务流程；
        返回 str  = 合规拦截，字符串为拦截原因。
        仅在 task_type 属于 _GSP_GUARD_TASKS 且非内部调用时触发。
        """
        if task_type not in self._GSP_GUARD_TASKS:
            return None
        compliance_agent = self._pharma_agents.get("合规Agent")
        if not compliance_agent:
            return None
        try:
            guard_input = (
                f"【GSP合规前置校验】\n"
                f"业务操作类型：{task_type}\n"
                f"用户请求：{user_input[:300]}\n\n"
                "请快速判断该操作是否存在明确的GSP合规风险，"
                "若存在拦截级别（🔴）以上风险，请输出'拦截:'前缀+原因；"
                "若合规或仅预警，输出'通过'。"
            )
            raw = await asyncio.wait_for(
                compliance_agent.run(
                    guard_input,
                    f"{session_id}_gsp_guard",
                ),
                timeout=15.0,
            )
            response = raw.get("response", "通过")
            if response.strip().startswith("拦截:") or response.strip().startswith("拦截："):
                reason = response.strip().lstrip("拦截:").lstrip("拦截：").strip()
                logger.warning(f"[GSP-Guardian] 合规拦截: task={task_type}, reason={reason[:80]}")
                return reason
        except asyncio.TimeoutError:
            logger.warning("[GSP-Guardian] 合规校验超时，默认放行")
        except Exception as e:
            logger.warning(f"[GSP-Guardian] 合规校验异常: {e}，默认放行")
        return None

    # ─── 单 Agent 执行 ─────────────────────────────────────────

    # 支持数据源预加载的 Agent 名称集合
    _DATASOURCE_AGENTS = frozenset({
        "采购Agent", "数据分析Agent", "仓储Agent", "操作Agent",
    })

    async def _prefetch_datasource(
        self, agent_name: str, tenant_id: Optional[str]
    ) -> Optional[Any]:
        """在 Agent 执行前预加载数据源，减少 Agent 内部等待时间。
        返回 PurchaseDataSet 或 None（失败/不需要时）。
        """
        if agent_name not in self._DATASOURCE_AGENTS or not tenant_id:
            return None
        try:
            from tools.purchase_data_source import get_datasource_manager
            ds_manager = get_datasource_manager()
            cfg = ds_manager.get_active(tenant_id, agent_name=agent_name)
            if not cfg:
                logger.debug(f"[协调器] 预加载数据源: 租户 {tenant_id} 无可用数据源（agent={agent_name}）")
                return None
            dataset = await asyncio.wait_for(ds_manager.load(cfg.ds_id), timeout=30.0)
            logger.info(f"[协调器] 数据源预加载完成: {cfg.name}，订单 {dataset.row_count} 条")
            return dataset
        except asyncio.TimeoutError:
            logger.warning(f"[协调器] 数据源预加载超时（agent={agent_name}）")
        except Exception as e:
            logger.warning(f"[协调器] 数据源预加载失败: {e}")
        return None

    async def _run_single_agent(
        self,
        user_input: str,
        agent_name: str,
        session_id: str,
        task_type: str,
        tenant_id: Optional[str],
        user_role: str,
        prompt_variables: Optional[Dict],
        allowed_agents: Optional[List[str]],
        extra_context: Optional[Dict] = None,
    ) -> CoordinatorResult:
        if allowed_agents and agent_name not in allowed_agents:
            return await self._fallback_dispatch(
                user_input, session_id, task_type, "通用",
                tenant_id, user_role, prompt_variables, allowed_agents,
            )
        agent = await self._get_agent(agent_name, tenant_id, user_role, prompt_variables)
        if not agent:
            return CoordinatorResult(
                task_type=task_type, mode="error",
                summary=f"智能体 {agent_name} 不存在", success=False,
                error=f"agent_not_found:{agent_name}",
            )
        # 对支持数据源的 Agent，提前预加载数据源，注入 extra_context 减少 Agent 内部等待
        if agent_name in self._DATASOURCE_AGENTS and tenant_id:
            prefetched = await self._prefetch_datasource(agent_name, tenant_id)
            if prefetched is not None:
                extra_context = dict(extra_context or {})
                extra_context["_prefetched_dataset"] = prefetched
        raw = await self._run_with_timeout(agent, user_input, session_id, extra_context=extra_context)
        return CoordinatorResult(
            task_type=task_type, mode="single",
            agent_chain=[agent_name],
            results=[AgentResult(**self._normalize_result(raw))],
            summary=raw.get("response", ""),
            success=raw.get("success", True),
        )

    # ─── 串行链式执行 ──────────────────────────────────────────

    async def _chain_execute(
        self,
        user_input: str,
        agent_names: List[str],
        session_id: str,
        task_type: str,
        tenant_id: Optional[str],
        user_role: str,
        prompt_variables: Optional[Dict],
        extra_context: Optional[Dict] = None,
    ) -> CoordinatorResult:
        results: List[AgentResult] = []
        accumulated_context = user_input
        executed_names: List[str] = []

        for i, agent_name in enumerate(agent_names):
            agent = await self._get_agent(agent_name, tenant_id, user_role, prompt_variables)
            if not agent:
                logger.warning(f"[协调器] 串行: 智能体不存在，跳过: {agent_name}")
                continue

            logger.info(f"[协调器] 串行 ({i+1}/{len(agent_names)}): {agent_name}")
            raw = await self._run_with_timeout(agent, accumulated_context, session_id, extra_context=extra_context)
            agent_result = AgentResult(**self._normalize_result(raw))
            results.append(agent_result)
            executed_names.append(agent_name)

            # 共享给后续 Agent（含 tenant_id 隔离 + 结构化工具结果）
            if agent_result.success:
                # 提取工具调用的结构化结果，供后续 Agent 程序化读取
                structured: Dict[str, Any] = {}
                if agent_result.tool_results:
                    for tr in agent_result.tool_results:
                        if tr.success and tr.result:
                            structured[tr.tool] = tr.result

                await agent.share_to_agents(
                    key=f"{task_type}_{agent_name}_result",
                    value=agent_result.response[:500],
                    description=f"{agent_name}的处理结果",
                    tenant_id=tenant_id,
                    structured_data=structured if structured else None,
                )
                accumulated_context = (
                    f"原始需求: {user_input}\n\n"
                    f"{agent_name}的分析结果:\n{agent_result.response}\n\n"
                    "请基于以上信息，从你的职责角度继续处理。"
                )

        summary = await self._generate_summary(user_input, results)
        return CoordinatorResult(
            task_type=task_type, mode="chain",
            agent_chain=executed_names,
            results=results,
            summary=summary,
            success=any(r.success for r in results),
        )

    # ─── 并行执行 ──────────────────────────────────────────────

    async def parallel_execute(
        self,
        user_input: str,
        agent_names: List[str],
        session_id: str = "default",
        tenant_id: Optional[str] = None,
        user_role: str = "user",
        prompt_variables: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        total_start = time.time()

        async def _run_one(agent_name: str):
            agent = await self._get_agent(agent_name, tenant_id, user_role, prompt_variables)
            if not agent:
                return AgentResult(
                    agent=agent_name, response=f"智能体 {agent_name} 不存在",
                    success=False, error="agent_not_found",
                )
            raw = await self._run_with_timeout(agent, user_input, session_id)
            return AgentResult(**self._normalize_result(raw))

        tasks = [_run_one(name) for name in agent_names]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results: List[AgentResult] = []
        for name, r in zip(agent_names, raw_results):
            if isinstance(r, Exception):
                logger.error(f"[协调器] 并行: {name} 异常: {r}")
                valid_results.append(AgentResult(
                    agent=name, response=f"执行异常: {r}",
                    success=False, error=str(r),
                ))
            else:
                valid_results.append(r)

        summary = await self._generate_summary(user_input, valid_results)
        return CoordinatorResult(
            task_type="parallel", mode="parallel",
            agent_chain=agent_names,
            results=valid_results,
            summary=summary,
            total_time_ms=(time.time() - total_start) * 1000,
            success=any(r.success for r in valid_results),
        ).to_dict()

    # ─── 降级兜底 ──────────────────────────────────────────────

    async def _fallback_dispatch(
        self,
        user_input: str,
        session_id: str,
        task_type: str,
        tenant_industry: str,
        tenant_id: Optional[str],
        user_role: str,
        prompt_variables: Optional[Dict],
        allowed_agents: Optional[List[str]],
    ) -> CoordinatorResult:
        fallback_name = INDUSTRY_FALLBACK.get(tenant_industry, "采购Agent")
        if allowed_agents and fallback_name not in allowed_agents:
            fallback_name = allowed_agents[0] if allowed_agents else None

        if not fallback_name:
            return CoordinatorResult(
                task_type=task_type, mode="no_agent",
                summary="暂无可用智能体，请联系管理员配置。",
                success=False, error="no_available_agent",
            )

        logger.warning(f"[协调器] 降级到: {fallback_name}")
        agent = await self._get_agent(fallback_name, tenant_id, user_role, prompt_variables)
        if not agent:
            return CoordinatorResult(
                task_type=task_type, mode="fallback_failed",
                summary="智能体调度失败，请稍后重试。",
                success=False, error="fallback_agent_not_found",
            )
        raw = await self._run_with_timeout(agent, user_input, session_id)
        return CoordinatorResult(
            task_type=task_type, mode="fallback",
            agent_chain=[fallback_name],
            results=[AgentResult(**self._normalize_result(raw))],
            summary=raw.get("response", ""),
            success=raw.get("success", True),
        )

    # ─── 异常协同 ──────────────────────────────────────────────

    async def handle_exception(
        self,
        exception_type: str,
        exception_data: Dict[str, Any],
        session_id: str = "default",
        tenant_id: Optional[str] = None,
        user_role: str = "user",
    ) -> Dict[str, Any]:
        exception_agents_map = {
            "logistics_delay":       ["物流Agent", "风控Agent"],
            "quality_issue":         ["质管Agent", "合规Agent", "采购Agent"],
            "supplier_risk":         ["风控Agent", "采购Agent", "合规Agent"],
            "payment_overdue":       ["风控Agent"],
            "expiry_critical":       ["仓储Agent", "质管Agent", "合规Agent"],
            "compliance_violation":  ["合规Agent", "风控Agent"],
            "sales_exception":       ["销售Agent", "风控Agent"],
            "finance_exception":     ["财务Agent", "风控Agent"],
            "warehouse_alarm":       ["仓储Agent", "合规Agent"],
            "recall_event":          ["质管Agent", "合规Agent", "风控Agent"],
        }
        agents_to_notify = exception_agents_map.get(
            exception_type, ["合规Agent", "风控Agent"]
        )
        exception_prompt = (
            f"【异常通报】\n异常类型: {exception_type}\n"
            f"异常详情: {json.dumps(exception_data, ensure_ascii=False)}\n\n"
            "请从你的职责角度分析该异常，给出处理建议。"
        )
        logger.warning(f"[协调器] 异常协同: type={exception_type}, agents={agents_to_notify}")
        return await self.parallel_execute(
            exception_prompt, agents_to_notify, session_id,
            tenant_id=tenant_id, user_role=user_role,
        )

    # ─── 内部工具方法 ──────────────────────────────────────────

    async def _run_with_timeout(
        self, agent: Any, user_input: str, session_id: str,
        extra_context: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """执行 Agent，带超时保护"""
        try:
            return await asyncio.wait_for(
                agent.run(user_input, session_id, extra_context=extra_context),
                timeout=AGENT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            name = getattr(agent, "name", "unknown")
            logger.error(f"[协调器] Agent 超时: {name} (>{AGENT_TIMEOUT}s)")
            return {
                "agent": name, "response": f"{name} 处理超时，请稍后重试。",
                "success": False, "error": "timeout", "response_time_ms": AGENT_TIMEOUT * 1000,
            }
        except Exception as e:
            name = getattr(agent, "name", "unknown")
            logger.error(f"[协调器] Agent 异常: {name}, err={e}")
            return {
                "agent": name, "response": f"处理失败：{e}",
                "success": False, "error": str(e), "response_time_ms": 0,
            }

    @staticmethod
    def _normalize_result(raw: Dict[str, Any]) -> Dict[str, Any]:
        """将 agent.run() 返回值规范化为 AgentResult 的字段"""
        # 兼容旧版（tool_results 可能是 list[dict]）
        tool_results = raw.get("tool_results", [])
        from models.schemas import ToolCallResult
        normalized_tools = []
        for tr in tool_results:
            if isinstance(tr, dict) and "tool" in tr:
                normalized_tools.append(ToolCallResult(**tr))
        return {
            "agent": raw.get("agent", "unknown"),
            "agent_type": raw.get("agent_type", "pharma"),
            "response": raw.get("response", ""),
            "model_used": raw.get("model_used", ""),
            "tool_results": normalized_tools,
            "response_time_ms": raw.get("response_time_ms", 0),
            "success": raw.get("success", True),
            "error": raw.get("error", ""),
        }

    async def _generate_summary(
        self, user_input: str, results: List[AgentResult]
    ) -> str:
        """使用 LLM 生成多 Agent 结果的高质量汇总摘要"""
        if not results:
            return "无可用结果。"
        if len(results) == 1:
            return results[0].response

        # 拼装各 Agent 结果
        agent_outputs = "\n\n".join(
            f"【{r.agent}】\n{r.response[:800]}"
            for r in results if r.success
        )
        if not agent_outputs:
            # 全部失败
            return "所有智能体处理失败，请检查系统状态。"

        prompt_text = self.prompt_library.render(
            "agent_task_summary",
            variables={"user_request": user_input, "agent_results": agent_outputs},
        )
        if not prompt_text:
            prompt_text = (
                f"用户需求：{user_input}\n\n"
                f"各智能体分析结果：\n{agent_outputs}\n\n"
                "请整合以上结果，给出一份简洁、结构清晰的综合分析报告（500字以内）。"
            )

        try:
            request = ChatRequest(
                messages=[
                    ChatMessage(role="system", content="你是专业的多智能体结果整合助理，负责综合多个专业智能体的分析，给出高质量的最终报告。"),
                    ChatMessage(role="user", content=prompt_text),
                ],
                scene=SceneType.AGENT_COORDINATION,
            )
            response = await asyncio.wait_for(
                self.model_manager.chat(request), timeout=30.0
            )
            return response.content
        except Exception as e:
            logger.warning(f"[协调器] LLM汇总生成失败: {e}，使用拼接模式")
            return "\n\n---\n\n".join(
                f"**{r.agent}**：{r.response[:400]}" for r in results if r.success
            )


# ─── 全局单例 ────────────────────────────────────────────────────

_coordinator: Optional[AgentCoordinator] = None


def get_coordinator() -> AgentCoordinator:
    global _coordinator
    if _coordinator is None:
        _coordinator = AgentCoordinator()
    return _coordinator

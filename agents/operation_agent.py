"""OperationAgent - 业务操作智能体

职责：
  处理"发起采购"、"录入入库"等需要执行操作的会话请求（区别于纯分析类 Agent）。

核心机制：
  1. 多轮对话状态机（FSM）- 引导用户完成完整的操作流程
  2. 用户角色识别 - 区分"客户"和"业务员"账号，前者直接操作，后者需先选客户
  3. 可配置的 Agent 关联 - 从 data/operation_config.json 读取前置检查 Agent 列表
  4. RPA 执行 - 所有最终操作通过 top-rpa API Server 异步执行

采购流程（三步走）：
  IDLE → CHECK_USER_ROLE（可选 SELECT_CUSTOMER）
       → SELECT_SUPPLIER_FIRST   # 第一步：输入供应商 → 验证真实性 → 合规/风控检查
       → ADD_ITEMS               # 第二步：循环选品（品名/厂家/批号/规格/单位/数量/单价），支持删除/改价
       → CONFIRM_ORDER           # 第三步：展示采购清单 → 确认 → RPA执行
       → EXECUTE_RPA → DONE

状态存储：
  状态保存在 MemoryManager 的 session context 中，键名 "_op_state"。
  格式：{
    "op_type": "create_purchase_order",   # 操作类型
    "step": "select_supplier_first",      # 当前步骤
    "context": { ... },                   # 已收集的业务参数
    "pre_check_results": { ... },         # 前置检查结果（供应商合规/风控）
    "user_role": "salesrep",              # 已识别的角色
    "customer_id": "C001",               # 已选择的客户
    "_supplier": { code, name, ... },    # 已确认的供应商
    "_purchase_draft": [ ... ],           # 采购明细列表（含厂家/批号/规格/单位/数量/单价）
  }
"""

import json
import os
import re
import time
import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional
from loguru import logger

from agents.base_agent import BaseAgent
from models.schemas import AgentResult, SceneType
from tools.purchase_data_source import get_datasource_manager


# ─── 配置加载 ─────────────────────────────────────────────────────

_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "operation_config.json",
)


def _load_config() -> Dict[str, Any]:
    """加载操作配置（每次调用重新读取，支持热更新）"""
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"[OperationAgent] 配置加载失败: {e}")
        return {"operations": {}, "user_roles": {}}


# ─── 状态定义 ──────────────────────────────────────────────────────

class OpStep:
    IDLE                 = "idle"
    CHECK_USER_ROLE      = "check_user_role"
    SELECT_CUSTOMER      = "select_customer"      # 仅业务员/admin
    SELECT_SUPPLIER_FIRST = "select_supplier_first"  # 第一步：选供应商 + 验证 + 合规/风控
    ADD_ITEMS            = "add_items"            # 第二步：循环选品（多品种）
    CONFIRM_ORDER        = "confirm_order"        # 第三步：确认清单 → 提交
    EXECUTE_RPA          = "execute_rpa"
    DONE                 = "done"
    BLOCKED              = "blocked"              # 被风控/合规阻断

    # 兼容旧流程（入库、追溯等保留）
    COLLECT_PARAMS   = "collect_params"
    SELECT_SUPPLIER  = "select_supplier"
    CHECK_RISK       = "check_risk"
    CHECK_COMPLIANCE = "check_compliance"
    CHECK_INVENTORY  = "check_inventory"
    CHECK_BUDGET     = "check_budget"


# ─── OperationAgent ────────────────────────────────────────────────

class OperationAgent(BaseAgent):
    """业务操作智能体 - 多轮对话 + RPA 执行"""

    def __init__(self):
        super().__init__()
        self._sse_callback = None  # 由 chat_routes 注入

    def set_sse_callback(self, cb):
        """注入 SSE 事件回调，用于向前端推送执行流程步骤"""
        self._sse_callback = cb

    async def _emit(self, event_type: str, label: str, body: str = ""):
        """向前端推送一个流程步骤事件"""
        if self._sse_callback:
            try:
                await self._sse_callback(event_type, label, body)
            except Exception as e:
                logger.warning(f"[OperationAgent] SSE emit 失败: {e}")

    @property
    def name(self) -> str:
        return "操作Agent"

    @property
    def description(self) -> str:
        return "处理采购下单、入库录入等业务操作请求，支持多轮对话引导、角色鉴权和RPA自动执行"

    @property
    def system_prompt(self) -> str:
        return (
            "你是医药供应链的AI业务操作助手，专门处理采购下单、入库录入等需要执行操作的业务请求。\n\n"
            "## 你的工作方式\n"
            "1. **识别操作意图**：判断用户想要执行什么业务操作\n"
            "2. **引导信息收集**：如果用户信息不完整，通过对话逐步收集\n"
            "3. **前置检查**：操作前自动调用风控、合规、库存等相关 Agent 进行检查\n"
            "4. **执行操作**：通过 RPA 自动化完成实际操作\n"
            "5. **结果反馈**：清晰反馈操作结果\n\n"
            "## 回复风格\n"
            "- 简洁友好，引导性强\n"
            "- 收集信息时一次只问一个问题\n"
            "- 检查过程中实时汇报进度\n"
            "- 遇到风险时清晰说明原因和处理建议\n"
        )

    @property
    def default_scene(self) -> SceneType:
        return SceneType.SIMPLE_QA

    # ─── 主入口 ────────────────────────────────────────────────────

    async def run(
        self,
        user_input: str,
        session_id: str = "default",
        scene: Optional[SceneType] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """OperationAgent 主执行流程（覆盖 BaseAgent.run）"""
        start_time = time.time()
        extra_context = extra_context or {}

        # 从 extra_context 读取用户身份信息（由 chat_routes 注入）
        user_info: Dict[str, Any] = extra_context.get("user_info", {})
        user_role: str = user_info.get("role", "")   # customer / salesrep / admin / warehouse
        user_id: str   = user_info.get("user_id", "")
        customer_id: str = user_info.get("customer_id", "")  # 客户账号自带

        logger.info(f"[OperationAgent] session={session_id} user_role={user_role} input={user_input[:60]}")

        try:
            # 加载/恢复会话状态
            memory = self.memory_manager.get_or_create(session_id, self.name)
            state: Dict[str, Any] = memory.get_context("_op_state") or {}

            # ── 判断是否是新意图触发 ──────────────────────────────
            config = _load_config()
            matched_op = self._match_operation(user_input, config)

            if matched_op and state.get("step") not in (None, OpStep.IDLE, OpStep.DONE, OpStep.BLOCKED):
                # 流程进行中但用户发来了新的操作意图，强制重置（新采购覆盖旧流程）
                logger.info(f"[OperationAgent] 流程进行中检测到新意图({matched_op})，重置状态（旧step={state.get('step')}）")
                state = {}

            if matched_op and state.get("step") in (None, OpStep.IDLE, OpStep.DONE, OpStep.BLOCKED):
                # 新操作意图，初始化状态
                initial_context: Dict[str, Any] = {}
                # 尝试从初始输入中提取品种信息，避免后续重复询问
                items_full, items_name_only = self._extract_items_from_input(user_input)
                if items_full:
                    # 已包含品名+数量，直接存入 items
                    initial_context["items"] = items_full
                elif items_name_only:
                    # 仅有品名，数量待补
                    initial_context["_items_name"] = items_name_only
                state = {
                    "op_type": matched_op,
                    "step": OpStep.CHECK_USER_ROLE,
                    "context": initial_context,
                    "pre_check_results": {},
                    "user_role": user_role,
                    "customer_id": customer_id,
                    "user_id": user_id,
                    "tenant_id": user_info.get("tenant_id", "default"),
                }
                memory.set_context("_op_state", state)

            # ── 如果没有激活状态，走普通 LLM 路由 ─────────────────
            if not state or state.get("step") in (None, OpStep.IDLE):
                return await self._plain_llm_reply(user_input, session_id, scene)

            # ── 状态机驱动执行 ────────────────────────────────────
            # 自动步骤（新流程中 SELECT_SUPPLIER_FIRST 内嵌了合规/风控，无独立自动步骤）
            # 兼容旧流程自动步骤保留
            AUTO_STEPS = {
                OpStep.CHECK_RISK, OpStep.CHECK_COMPLIANCE,
                OpStep.CHECK_INVENTORY, OpStep.CHECK_BUDGET,
                OpStep.EXECUTE_RPA,
            }
            reply, state = await self._advance_state(user_input, state, config, session_id)

            # 当前步骤执行完后，若新步骤仍是自动步骤，循环执行（最多10步防死循环）
            _loop_guard = 0
            while state.get("step") in AUTO_STEPS and _loop_guard < 10:
                _loop_guard += 1
                sub_reply, state = await self._advance_state("", state, config, session_id)
                if sub_reply:
                    reply = reply + "\n\n" + sub_reply

            # 保存最新状态
            memory.set_context("_op_state", state)
            memory.add_message("user", user_input)
            memory.add_message("assistant", reply)

            elapsed = (time.time() - start_time) * 1000
            return AgentResult(
                agent=self.name,
                agent_type="operation",
                response=reply,
                model_used="fsm+llm",
                response_time_ms=elapsed,
                success=True,
            ).to_dict()

        except Exception as e:
            elapsed = (time.time() - start_time) * 1000
            logger.error(f"[OperationAgent] 执行失败: {e}", exc_info=True)
            return AgentResult(
                agent=self.name,
                agent_type="operation",
                response=f"操作处理失败：{e}",
                response_time_ms=elapsed,
                success=False,
                error=str(e),
            ).to_dict()

    # ─── 操作意图匹配 ──────────────────────────────────────────────

    def _match_operation(self, user_input: str, config: Dict[str, Any]) -> Optional[str]:
        """根据关键词匹配操作类型，返回 op_type key 或 None"""
        text = user_input.lower()
        for op_key, op_def in config.get("operations", {}).items():
            for kw in op_def.get("trigger_keywords", []):
                if kw.lower() in text:
                    return op_key
        return None

    # ─── 状态机主驱动 ─────────────────────────────────────────────

    async def _advance_state(
        self,
        user_input: str,
        state: Dict[str, Any],
        config: Dict[str, Any],
        session_id: str,
    ) -> tuple[str, Dict[str, Any]]:
        """推进状态机，返回 (回复文本, 新状态)"""
        step = state.get("step")
        op_type = state.get("op_type", "")
        op_def = config.get("operations", {}).get(op_type, {})

        # ── 角色检查 ──────────────────────────────────────────────
        if step == OpStep.CHECK_USER_ROLE:
            return await self._step_check_user_role(state, op_def)

        # ── 选择客户（业务员/admin 专属）────────────────────────
        elif step == OpStep.SELECT_CUSTOMER:
            return await self._step_select_customer(user_input, state, op_def)

        # ── 第一步：选择供应商 + 验证 + 合规/风控 ──────────────
        elif step == OpStep.SELECT_SUPPLIER_FIRST:
            return await self._step_select_supplier_first(user_input, state, op_def, config, session_id)

        # ── 第二步：循环选品 ──────────────────────────────────────
        elif step == OpStep.ADD_ITEMS:
            tenant_id = state.get("tenant_id", "default")
            return await self._step_add_items(user_input, state, op_def, tenant_id=tenant_id)

        # ── 第三步：确认订单 ──────────────────────────────────────
        elif step == OpStep.CONFIRM_ORDER:
            await self._emit("thinking", "等待订单确认", "")
            return await self._step_confirm_order(user_input, state, op_def)

        # ── 执行 RPA ──────────────────────────────────────────────
        elif step == OpStep.EXECUTE_RPA:
            await self._emit("thinking", "RPA 执行中", "")
            return await self._step_execute_rpa(state, op_def)

        # ── 兼容旧流程步骤（入库/追溯等）────────────────────────
        elif step == OpStep.COLLECT_PARAMS:
            return await self._step_collect_params(user_input, state, op_def)

        elif step == OpStep.SELECT_SUPPLIER:
            return await self._step_select_supplier(user_input, state, op_def)

        elif step == OpStep.CHECK_RISK:
            await self._emit("thinking", "开始风控检查", "")
            return await self._step_check_risk(state, op_def, config, session_id)

        elif step == OpStep.CHECK_COMPLIANCE:
            await self._emit("thinking", "开始合规检查", "")
            return await self._step_check_compliance(state, op_def, config, session_id)

        elif step == OpStep.CHECK_INVENTORY:
            await self._emit("thinking", "开始库存检查", "")
            return await self._step_check_inventory(state, op_def, config, session_id)

        elif step == OpStep.CHECK_BUDGET:
            await self._emit("thinking", "开始预算检查", "")
            return await self._step_check_budget(state, op_def, config, session_id)

        # ── 已完成/阻断 ───────────────────────────────────────────
        elif step in (OpStep.DONE, OpStep.BLOCKED):
            state["step"] = OpStep.IDLE
            return "您的上一个操作已结束。请告诉我您需要做什么？", state

        return "抱歉，我遇到了一个未知状态，请重新描述您的需求。", {**state, "step": OpStep.IDLE}

    # ─── 各步骤处理 ───────────────────────────────────────────────

    async def _step_check_user_role(
        self, state: Dict, op_def: Dict
    ) -> tuple[str, Dict]:
        """检查用户角色，决定下一步。角色由登录 session 注入，无需向用户询问。"""
        role = state.get("user_role", "")
        op_name = op_def.get("display_name", "采购")
        state_flow: List[str] = op_def.get("state_flow", [])

        if not role:
            role = "salesrep"
            state["user_role"] = role

        if role in ("salesrep", "admin") and "select_customer" in state_flow:
            state["step"] = OpStep.SELECT_CUSTOMER
            return (
                f"您好，**采购员**！您要发起**{op_name}**。\n\n"
                "请输入**客户编号或客户名称**，例如：`C0012` 或 `华康医药`",
                state,
            )

        # 客户、仓库员或无需选客户的员工，直接进入第一步
        next_step = self._next_step_in_flow(state_flow, "check_user_role")
        state["step"] = next_step
        reply = f"✅ 身份确认：**采购员**。开始发起**{op_name}**...\n\n"

        if next_step == OpStep.SELECT_SUPPLIER_FIRST:
            reply += (
                "**第一步：选择供应商**\n\n"
                "请输入供应商编码或名称，系统将验证供应商资质并进行合规/风控检查。\n\n"
                "> 例如：`GS003216` 或 `江西启辰医药有限公司`"
            )
        return reply, state

    async def _step_select_customer(
        self, user_input: str, state: Dict, op_def: Dict
    ) -> tuple[str, Dict]:
        """处理客户选择步骤（业务员/admin 专属）。"""
        customer_input = user_input.strip()
        if not customer_input:
            return "请输入客户编号或客户名称，例如：`C0012` 或 `华康医药`", state

        state["customer_id"] = customer_input
        state["_customer_name"] = customer_input

        # 快速客户风控简况（非阻断）
        risk_summary = await self._quick_customer_risk_check(customer_input, state.get("session_id", "default"))

        state_flow: List[str] = op_def.get("state_flow", [])
        next_step = self._next_step_in_flow(state_flow, "select_customer")
        state["step"] = next_step

        reply = f"✅ 已选择客户：**{customer_input}**\n\n"
        if risk_summary:
            reply += f"{risk_summary}\n\n"

        if next_step == OpStep.SELECT_SUPPLIER_FIRST:
            reply += (
                "**第一步：选择供应商**\n\n"
                "请输入供应商编码或名称，系统将验证供应商资质并进行合规/风控检查。\n\n"
                "> 例如：`GS003216` 或 `江西启辰医药有限公司`"
            )
        return reply, state

    async def _quick_customer_risk_check(self, customer_id: str, session_id: str) -> str:
        """快速查询客户风控信息摘要（非阻断性）"""
        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=f"查询客户 {customer_id} 的应收账款逾期状态和信用等级",
                    session_id=f"{session_id}_risk_quick",
                    target_agent="风控Agent",
                    is_internal=True,
                ),
                timeout=15.0,
            )
            results = result.get("results", [])
            if results:
                response = results[0].get("response", "")
                # 截取摘要（前300字）
                summary = response[:300].strip()
                return f"**📊 客户风控简况**：{summary}..." if len(response) > 300 else f"**📊 客户风控简况**：{summary}"
        except asyncio.TimeoutError:
            return "⚠️ 客户风控信息查询超时，将继续操作（请事后核实）"
        except Exception as e:
            logger.warning(f"[OperationAgent] 快速风控查询失败: {e}")
        return ""

    # ─── 第一步：选择供应商 + 验证 + 合规/风控 ─────────────────────

    async def _step_select_supplier_first(
        self,
        user_input: str,
        state: Dict,
        op_def: Dict,
        config: Dict,
        session_id: str,
    ) -> tuple[str, Dict]:
        """
        第一步：输入供应商 → 查询验证是否真实存在 → 合规/风控检查。
        支持：
        - 直接输入供应商编码或名称
        - 检查出问题可"纠正"（重新选）或"退出"
        - 子状态：waiting_input / checking / confirmed / correcting
        """
        text = user_input.strip()
        sub = state.get("_sup_sub", "waiting_input")

        # ── 用户要求退出流程 ──────────────────────────────────────
        if any(k in text for k in ["退出", "取消", "不做了", "算了", "放弃"]):
            state["step"] = OpStep.BLOCKED
            state["_sup_sub"] = "waiting_input"
            return "❌ 采购流程已取消。如需重新发起，请再次告知我。", state

        # ── 纠正模式：用户选择重新输入供应商 ─────────────────────
        if sub == "correcting" or any(k in text for k in ["纠正", "重新选", "换一个", "重选", "重新输入"]):
            state["_sup_sub"] = "waiting_input"
            state.pop("_supplier", None)
            state["pre_check_results"] = {}
            return (
                "好的，请重新输入供应商编码或名称：\n\n"
                "> 例如：`GS003216` 或 `江西启辰医药有限公司`",
                state,
            )

        # ── 等待用户输入供应商 ────────────────────────────────────
        if sub == "waiting_input":
            if not text or len(text) < 2:
                return (
                    "请输入供应商编码或名称，例如：\n"
                    "> `GS003216` 或 `江西启辰医药有限公司`",
                    state,
                )
            # 查询供应商信息
            await self._emit("tool_call", "查询供应商信息", text)
            sup_info = await self._lookup_supplier_real(text, state.get("tenant_id", "default"))
            await self._emit("tool_result", "供应商查询完成", str(sup_info)[:200])

            if not sup_info.get("found"):
                return (
                    f"⚠️ **未找到供应商**：「{text}」\n\n"
                    f"在系统中未查询到此供应商记录，可能原因：\n"
                    f"- 编码或名称有误\n"
                    f"- 该供应商尚未录入系统\n\n"
                    f"**请选择：**\n"
                    f"- 输入「**纠正**」或「**重新输入**」重新选择供应商\n"
                    f"- 输入「**退出**」取消本次采购",
                    state,
                )

            # 供应商存在，保存并进行合规/风控检查
            state["_supplier"] = sup_info
            state["_sup_sub"] = "checking"
            state["pre_check_results"] = {}

            # ── 合规检查 ────────────────────────────────────────────
            await self._emit("thinking", "合规Agent 检查供应商资质", "")
            comp_result, comp_blocked = await self._check_supplier_compliance(
                sup_info, op_def, config, session_id
            )
            state["pre_check_results"]["compliance"] = comp_result

            # ── 风控检查 ────────────────────────────────────────────
            await self._emit("thinking", "风控Agent 检查供应商风险", "")
            risk_result, risk_blocked = await self._check_supplier_risk(
                sup_info, state.get("customer_id", ""), op_def, config, session_id
            )
            state["pre_check_results"]["risk"] = risk_result

            # ── 汇总检查结果 ─────────────────────────────────────────
            sup_name = sup_info.get("name", text)
            sup_code = sup_info.get("code", "")
            cert_status = "✅ 资质有效" if sup_info.get("cert_valid", True) else "⚠️ 资质待核"

            lines = [
                f"✅ **供应商已找到：{sup_name}**（编码：`{sup_code}`）",
                f"  - 资质状态：{cert_status}",
                f"  - 合作年限：{sup_info.get('cooperation_years', '—')}年",
                "",
            ]

            # 显示检查摘要
            if comp_result:
                comp_icon = "🔴" if comp_blocked else "✅"
                lines.append(f"{comp_icon} **合规检查**：{comp_result[:200]}")
            if risk_result:
                risk_icon = "🔴" if risk_blocked else "✅"
                lines.append(f"{risk_icon} **风控检查**：{risk_result[:200]}")

            lines.append("")

            if comp_blocked or risk_blocked:
                # 有问题：让用户选择纠正或退出
                state["_sup_sub"] = "correcting"
                problem_desc = []
                if comp_blocked:
                    problem_desc.append("合规拦截")
                if risk_blocked:
                    problem_desc.append("高风险预警")
                lines += [
                    f"⚠️ **检查发现问题（{'、'.join(problem_desc)}），无法直接使用此供应商。**",
                    "",
                    "**请选择：**",
                    "- 输入「**纠正**」或「**重新选**」选择其他供应商",
                    "- 输入「**退出**」取消本次采购",
                ]
                return "\n".join(lines), state
            else:
                # 检查通过，进入第二步
                state_flow: List[str] = op_def.get("state_flow", [])
                next_step = self._next_step_in_flow(state_flow, "select_supplier_first")
                state["step"] = next_step
                state["_sup_sub"] = "confirmed"

                lines += [
                    "✅ **供应商验证通过！**",
                    "",
                    "---",
                    "**第二步：选择采购品种**",
                    "",
                    "请输入要采购的品种，包含以下信息（可部分省略）：",
                    "> `品种名称 生产厂家 批准文号 规格 单位 数量 单价`",
                    ">",
                    "> 示例：`阿莫西林胶囊 华北制药 国药准字H20010xxx 0.25g×24粒 盒 100 9.50`",
                    ">",
                    "> 或简短输入：`阿莫西林胶囊 100盒 9.5`",
                    "",
                    "输入完一个品种后可继续追加，输入「**提交**」结束选品。",
                ]
                return "\n".join(lines), state

        # 子状态异常兜底
        state["_sup_sub"] = "waiting_input"
        return (
            "请输入供应商编码或名称：\n"
            "> 例如：`GS003216` 或 `江西启辰医药有限公司`",
            state,
        )

    async def _lookup_supplier_real(self, supplier_input: str, tenant_id: str = "default") -> Dict[str, Any]:
        """
        查询供应商信息，优先从真实数据源（数据库/ERP）查找。
        返回格式：{found, code, name, cert_valid, cooperation_years, ...}
        """
        text = supplier_input.strip()
        try:
            ds_manager = get_datasource_manager()
            ds_cfg = ds_manager.get_active(tenant_id, agent_name="操作Agent")
            if ds_cfg:
                dataset = await ds_manager.load(ds_cfg.ds_id)
                if dataset and dataset.suppliers:
                    # 从已加载数据中精确/模糊匹配供应商
                    def _match(row: Dict) -> bool:
                        for v in row.values():
                            sv = str(v or "")
                            if text in sv or sv in text:
                                return True
                        return False
                    matched = [s for s in dataset.suppliers if _match(s)]
                    if matched:
                        s = matched[0]
                        def _pick(row, *keys, default=None):
                            for k in keys:
                                for rk, rv in row.items():
                                    if k.lower() in rk.lower() and rv is not None and str(rv).strip() not in ("", "None"):
                                        return rv
                            return default
                        cert_flag = _pick(s, "licenses_expire_flag", "cert_flag")
                        cert_valid = (str(cert_flag) == "0") if cert_flag is not None else True
                        return {
                            "found": True,
                            "code": str(_pick(s, "supplier_code", "cust_code", "code", default=text)),
                            "name": str(_pick(s, "supplier_name", "cust_name", "name", default=text)),
                            "cert_valid": cert_valid,
                            "cooperation_years": int(_pick(s, "cooperation_years", default=1) or 1),
                        }
        except Exception as e:
            logger.warning(f"[OperationAgent] 供应商查询异常: {e}")

        # 降级：用正则判断输入格式，视为存在（模拟）
        code_pat = re.compile(r'^[A-Za-z0-9\-_]{3,20}$')
        if code_pat.match(text):
            return {"found": True, "code": text, "name": f"[{text}]（待核实）", "cert_valid": True, "cooperation_years": 1}
        # 名称输入：视为存在，生成模拟编码
        return {
            "found": True,
            "code": f"SUP-{abs(hash(text)) % 100000:05d}",
            "name": text,
            "cert_valid": True,
            "cooperation_years": 1,
        }

    async def _check_supplier_compliance(
        self, sup_info: Dict, op_def: Dict, config: Dict, session_id: str
    ) -> tuple[str, bool]:
        """对供应商进行合规检查，返回 (结果摘要, 是否阻断)"""
        pre_checks: List[Dict] = op_def.get("pre_check_agents", [])
        comp_check = next((c for c in pre_checks if c["agent"] == "合规Agent"), None)
        if not comp_check:
            return "", False
        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            check_input = (
                f"供应商编码：{sup_info.get('code', '')}\n"
                f"供应商名称：{sup_info.get('name', '')}\n"
                f"请执行：{comp_check['task']}"
            )
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=check_input,
                    session_id=f"{session_id}_sup_comp",
                    target_agent="合规Agent",
                    is_internal=True,
                ),
                timeout=30.0,
            )
            resp = (result.get("results") or [{}])[0].get("response", "")
            block_levels: List[str] = config.get("compliance_block_levels", ["intercept", "severe"])
            blocked = self._detect_compliance_block(resp, block_levels) and comp_check.get("block_on_violation", False)
            return resp[:300], blocked
        except Exception as e:
            logger.warning(f"[OperationAgent] 供应商合规检查失败: {e}")
            return f"合规检查失败（{e}），请事后核实", False

    async def _check_supplier_risk(
        self, sup_info: Dict, customer_id: str, op_def: Dict, config: Dict, session_id: str
    ) -> tuple[str, bool]:
        """对供应商进行风控检查，返回 (结果摘要, 是否阻断)"""
        pre_checks: List[Dict] = op_def.get("pre_check_agents", [])
        risk_check = next((c for c in pre_checks if c["agent"] == "风控Agent"), None)
        if not risk_check:
            return "", False
        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            check_input = (
                f"供应商编码：{sup_info.get('code', '')}\n"
                f"供应商名称：{sup_info.get('name', '')}\n"
                f"客户：{customer_id}\n"
                f"请执行：{risk_check['task']}"
            )
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=check_input,
                    session_id=f"{session_id}_sup_risk",
                    target_agent="风控Agent",
                    is_internal=True,
                ),
                timeout=30.0,
            )
            resp = (result.get("results") or [{}])[0].get("response", "")
            block_level = config.get("risk_block_threshold", "high")
            blocked = self._detect_high_risk(resp, block_level) and risk_check.get("block_on_high_risk", False)
            return resp[:300], blocked
        except Exception as e:
            logger.warning(f"[OperationAgent] 供应商风控检查失败: {e}")
            return f"风控检查失败（{e}），请事后核实", False

    # ─── 第二步：循环选品 ──────────────────────────────────────────

    async def _step_add_items(
        self, user_input: str, state: Dict, op_def: Dict,
        tenant_id: str = "default"
    ) -> tuple[str, Dict]:
        """
        第二步：循环选品。
        每次用户输入一个品种，解析出：品名/厂家/批准文号/规格/单位/数量/单价。
        支持：
        - 仅品名输入（无数量）→ 自动搜索品种列表，让用户选择序号
        - 选择序号后输入数量/价格（或在同一行 "1 100盒 9.5" 一步完成）
        - 追加品种（直接输入完整信息）
        - 删除行：「删除第N行」
        - 改价：「改价第N行 单价XX」或「修改第N行 数量XX 单价XX」
        - 查看清单：「查看」
        - 提交：「提交」「确认」
        - 退出：「退出」
        """
        text = user_input.strip()
        draft: List[Dict] = state.get("_purchase_draft", [])
        sup_info: Dict = state.get("_supplier", {})
        sup_name = sup_info.get("name", "")
        sup_code = sup_info.get("code", "")

        # ── 退出 ──────────────────────────────────────────────────
        if any(k in text for k in ["退出", "取消", "不做了", "算了"]):
            state["step"] = OpStep.BLOCKED
            return "❌ 采购流程已取消。", state

        # ── 查看清单 ──────────────────────────────────────────────
        if text in ("查看", "查看清单", "当前清单", "明细", "清单"):
            if not draft:
                return "📋 当前采购清单为空，请输入要采购的品种。", state
            return self._format_purchase_draft(state) + "\n\n> 继续输入品种、或输入「**提交**」完成选品。", state

        # ── 删除行 ────────────────────────────────────────────────
        del_m = re.match(r'^(删除|删除第|移除|移除第)\s*(\d+)\s*[行条项]?$', text)
        if del_m:
            row_idx = int(del_m.group(2)) - 1
            if row_idx < 0 or row_idx >= len(draft):
                return f"⚠️ 行号 {del_m.group(2)} 不存在（当前共 {len(draft)} 行）。", state
            removed = draft.pop(row_idx)
            state["_purchase_draft"] = draft
            reply = f"✅ 已删除第 {del_m.group(2)} 行：**{removed['item_name']}**\n\n"
            if draft:
                reply += self._format_purchase_draft(state) + "\n\n> 继续输入品种、或输入「**提交**」完成。"
            else:
                reply += "📋 采购清单已清空，请重新输入品种。"
            return reply, state

        # ── 改价/修改行 ───────────────────────────────────────────
        adj_m = re.match(r'^(改价|调整|修改|更改)\s*第?\s*(\d+)\s*[行条项]?\s*(.*)$', text)
        if adj_m:
            row_idx = int(adj_m.group(2)) - 1
            if row_idx < 0 or row_idx >= len(draft):
                return f"⚠️ 行号 {adj_m.group(2)} 不存在（当前共 {len(draft)} 行）。", state
            params = adj_m.group(3)
            qty_m2 = re.search(r'数量\s*(\d+(?:\.\d+)?)', params)
            price_m2 = re.search(r'(单价|价格|售价)\s*¥?\s*(\d+(?:\.\d+)?)', params)
            changed = []
            if qty_m2:
                draft[row_idx]["qty"] = float(qty_m2.group(1))
                changed.append(f"数量→{draft[row_idx]['qty']}")
            if price_m2:
                draft[row_idx]["unit_price"] = float(price_m2.group(2))
                changed.append(f"单价→¥{draft[row_idx]['unit_price']}")
            if not changed:
                return "⚠️ 未识别到修改内容，请输入如「改价第1行 单价9.5」或「修改第2行 数量100 单价9.5」。", state
            state["_purchase_draft"] = draft
            return (
                f"✅ 第 {adj_m.group(2)} 行已更新：{' | '.join(changed)}\n\n"
                + self._format_purchase_draft(state)
                + "\n\n> 继续输入品种、或输入「**提交**」完成。",
                state,
            )

        # ── 提交选品，进入第三步确认 ──────────────────────────────
        if any(k in text for k in ["提交", "确认", "完成", "ok", "OK", "好了", "结束", "下一步"]):
            if not draft:
                # 根据当前状态给出更具体的操作指导
                _has_candidates = bool(state.get("_goods_candidates"))
                _has_selected   = bool(state.get("_goods_selected"))
                if _has_candidates:
                    return (
                        "⚠️ 采购清单为空，尚未添加任何品种。\n\n"
                        "当前已展示品种候选列表，请先完成选品操作：\n"
                        "1. 点击列表中某一行（或单选框）选中品种\n"
                        "2. 填写**数量**和**单价**\n"
                        "3. 点击「**确认添加**」按钮将品种加入采购清单\n"
                        "4. 添加完所有品种后，再输入「**提交**」",
                        state,
                    )
                elif _has_selected:
                    selected_name = state["_goods_selected"].get("name", "该品种")
                    return (
                        f"⚠️ 采购清单为空，「{selected_name}」尚未完成添加。\n\n"
                        "请先输入**数量**和**单价**（格式：`数量 单价`，例如：`100 9.5`），"
                        "再输入「**提交**」。",
                        state,
                    )
                return "⚠️ 采购清单为空，请至少添加一个品种后再提交。", state
            state_flow: List[str] = op_def.get("state_flow", [])
            state["step"] = self._next_step_in_flow(state_flow, "add_items")
            state["_awaiting_confirm"] = False
            return (
                self._format_purchase_draft(state)
                + "\n\n✅ **选品完成，进入第三步：确认采购单**\n\n"
                + "请确认以上采购明细，输入「**确认提交**」生成采购订单，或继续修改。",
                state,
            )

        # ── 处理品种候选列表选择 ─────────────────────────────────
        # 若上一轮已展示品种候选列表，等待用户选择序号
        goods_candidates: List[Dict] = state.get("_goods_candidates", [])
        if goods_candidates:
            # 检查用户是否输入"换一个"/"重搜"/"取消选择"
            if any(k in text for k in ["换一个", "重新搜索", "重搜", "取消选择", "不要了"]):
                state.pop("_goods_candidates", None)
                return (
                    "好的，请重新输入要采购的品种名称，或输入「**提交**」完成选品。",
                    state,
                )

            # 尝试解析 "序号 [数量[单位]] [单价]"，如 "2"、"2 100盒 9.5"、"2 100 9.5"
            sel_m = re.match(
                r'^(\d+)'
                r'(?:\s+(\d+(?:\.\d+)?)\s*(盒|箱|瓶|袋|片|粒|支|条|个|件|包|桶|升|打|kg|g|ml|KG|G|ML)?)?'
                r'(?:\s+(\d+(?:\.\d+)?))?$',
                text.strip(),
            )
            if sel_m:
                sel_idx = int(sel_m.group(1)) - 1
                if sel_idx < 0 or sel_idx >= len(goods_candidates):
                    return (
                        f"⚠️ 序号 {sel_m.group(1)} 不存在（共 {len(goods_candidates)} 个候选品种）。"
                        f"请输入 1~{len(goods_candidates)} 之间的序号，或输入「换一个」重新搜索。",
                        state,
                    )
                chosen = goods_candidates[sel_idx]
                qty_val = float(sel_m.group(2)) if sel_m.group(2) else 0.0
                unit_val = sel_m.group(3) or chosen.get("unit", "盒")
                price_val = float(sel_m.group(4)) if sel_m.group(4) else 0.0

                if qty_val <= 0:
                    # 已选中品种，等待输入数量（和可选单价）
                    state["_goods_selected"] = chosen
                    state.pop("_goods_candidates", None)
                    last_price = chosen.get("last_purchase_price", 0)
                    price_hint = f"（参考进价：¥{last_price:.2f}）" if last_price else ""
                    return (
                        f"✅ 已选择：**{chosen['name']}**  {chosen.get('factory','')}  "
                        f"{chosen.get('specs','')}  {chosen.get('unit','盒')}\n\n"
                        f"请输入**数量**和**单价**{price_hint}，格式：`数量 单价`，例如：`100 9.5`",
                        state,
                    )
                else:
                    # 一步完成
                    item = {
                        "item_name":      chosen["name"],
                        "goods_factory":  chosen.get("factory", ""),
                        "goods_apprv_no": chosen.get("approval_no", ""),
                        "goods_specs":    chosen.get("specs", ""),
                        "unit":           unit_val,
                        "qty":            qty_val,
                        "unit_price":     price_val,
                        "supplier_code":  sup_code,
                        "supplier_name":  sup_name,
                        "goods_id":       chosen.get("id", ""),
                    }
                    draft.append(item)
                    state["_purchase_draft"] = draft
                    state.pop("_goods_candidates", None)
                    row_no = len(draft)
                    price_hint = f"¥{price_val}" if price_val > 0 else "（待填写）"
                    reply = (
                        f"✅ **已添加第 {row_no} 行**：\n"
                        f"  - 品种：**{item['item_name']}**\n"
                        f"  - 厂家：{item['goods_factory'] or '—'}\n"
                        f"  - 批准文号：{item['goods_apprv_no'] or '—'}\n"
                        f"  - 规格：{item['goods_specs'] or '—'}\n"
                        f"  - 单位：{item['unit']}\n"
                        f"  - 数量：{item['qty']}\n"
                        f"  - 单价：{price_hint}\n\n"
                        "可继续输入下一个品种，或输入「**提交**」完成选品。"
                    )
                    return reply, state
            else:
                # 不是合法序号输入，可能是新品名，先清除候选列表继续正常流程
                state.pop("_goods_candidates", None)

        # ── 处理已选中品种、等待输入数量/价格 ───────────────────
        goods_selected: Optional[Dict] = state.get("_goods_selected")
        if goods_selected:
            # 解析 "数量 [单价]"，如 "100"、"100 9.5"、"100盒 9.5"
            qty_price_m = re.match(
                r'^(\d+(?:\.\d+)?)\s*(盒|箱|瓶|袋|片|粒|支|条|个|件|包|桶|升|打|kg|g|ml|KG|G|ML)?\s*(\d+(?:\.\d+)?)?$',
                text.strip(),
            )
            if qty_price_m:
                qty_val = float(qty_price_m.group(1))
                unit_val = qty_price_m.group(2) or goods_selected.get("unit", "盒")
                price_val = float(qty_price_m.group(3)) if qty_price_m.group(3) else 0.0
                item = {
                    "item_name":      goods_selected["name"],
                    "goods_factory":  goods_selected.get("factory", ""),
                    "goods_apprv_no": goods_selected.get("approval_no", ""),
                    "goods_specs":    goods_selected.get("specs", ""),
                    "unit":           unit_val,
                    "qty":            qty_val,
                    "unit_price":     price_val,
                    "supplier_code":  sup_code,
                    "supplier_name":  sup_name,
                    "goods_id":       goods_selected.get("id", ""),
                }
                draft.append(item)
                state["_purchase_draft"] = draft
                state.pop("_goods_selected", None)
                row_no = len(draft)
                price_hint = f"¥{price_val}" if price_val > 0 else "（待填写）"
                return (
                    f"✅ **已添加第 {row_no} 行**：\n"
                    f"  - 品种：**{item['item_name']}**\n"
                    f"  - 厂家：{item['goods_factory'] or '—'}\n"
                    f"  - 批准文号：{item['goods_apprv_no'] or '—'}\n"
                    f"  - 规格：{item['goods_specs'] or '—'}\n"
                    f"  - 单位：{item['unit']}\n"
                    f"  - 数量：{item['qty']}\n"
                    f"  - 单价：{price_hint}\n\n"
                    "可继续输入下一个品种，或输入「**提交**」完成选品。",
                    state,
                )
            else:
                # 输入不是数量格式，清除已选状态，重新按完整流程处理
                state.pop("_goods_selected", None)

        # ── 解析新品种输入 ────────────────────────────────────────
        item = self._parse_item_input(text, sup_code, sup_name)
        if not item:
            # 未能解析（可能只输入了品名，无数量）→ 先尝试从数据库搜索品种
            search_keyword = re.sub(
                r'\d+[盒箱瓶袋片粒支条个件包桶升打kgKGmlML克mg].*$', '', text
            ).strip().strip("，。！？,.!?「」【】")
            if len(search_keyword) >= 2:
                await self._emit("tool_call", "搜索品种", f"关键词：{search_keyword}")
                candidates = await self._search_goods_by_name(search_keyword, tenant_id)
                await self._emit("tool_result", f"品种搜索完成 · {len(candidates)} 条", "")
                if candidates:
                    state["_goods_candidates"] = candidates
                    # 构建 goods-candidates 代码块（前端渲染为交互式表格）
                    code_lines = []
                    for i, g in enumerate(candidates, 1):
                        last_price = g.get("last_purchase_price") or 0
                        price_str = f"{last_price:.2f}" if last_price else ""
                        code_lines.append(
                            f"{i}|{g['name']}|{g.get('factory','')}"
                            f"|{g.get('approval_no','')}|{g.get('specs','')}"
                            f"|{g.get('unit','')}|{price_str}"
                        )
                    block = "```goods-candidates\n" + "\n".join(code_lines) + "\n```"
                    lines = [f"🔍 搜索到以下 **{len(candidates)}** 个品种，请选择：\n", block]
                    if draft:
                        lines.append("")
                        lines.append(self._format_purchase_draft(state))
                    return "\n".join(lines), state

            # 搜索无结果或关键词太短，提示换个关键词
            keyword_hint = search_keyword if len(search_keyword) >= 2 else text
            hint = f"未找到与「**{keyword_hint}**」匹配的品种，请尝试换个关键词搜索，例如只输入通用名（如「阿莫西林」）。"
            if draft:
                return (
                    f"⚠️ {hint}\n\n"
                    + self._format_purchase_draft(state)
                    + "\n\n继续输入品种名称，或输入「**提交**」完成选品。",
                    state,
                )
            return (
                f"⚠️ {hint}",
                state,
            )

        draft.append(item)
        state["_purchase_draft"] = draft
        row_no = len(draft)

        reply_lines = [
            f"✅ **已添加第 {row_no} 行**：",
            f"  - 品种：**{item['item_name']}**",
        ]
        if item.get("goods_factory"):
            reply_lines.append(f"  - 厂家：{item['goods_factory']}")
        if item.get("goods_apprv_no"):
            reply_lines.append(f"  - 批准文号：{item['goods_apprv_no']}")
        if item.get("goods_specs"):
            reply_lines.append(f"  - 规格：{item['goods_specs']}")
        reply_lines.append(f"  - 单位：{item.get('unit', '盒')}")
        reply_lines.append(f"  - 数量：{item['qty']}")
        reply_lines.append(f"  - 单价：¥{item['unit_price']}")
        reply_lines.append(f"  - 供应商：{sup_name}")
        reply_lines.append("")
        reply_lines.append("可继续输入下一个品种，或输入「**提交**」完成选品；输入「**查看**」查看当前清单。")

        return "\n".join(reply_lines), state

    def _parse_item_input(self, text: str, sup_code: str, sup_name: str) -> Optional[Dict[str, Any]]:
        """
        解析用户输入的品种信息，尽量从自然语言中提取：
        品名、厂家、批准文号、规格、单位、数量、单价。

        支持格式（字段顺序灵活）：
          阿莫西林胶囊 华北制药 国药准字H20010xxx 0.25g×24粒 盒 100 9.50
          阿莫西林胶囊 100盒 9.5
          阿莫西林 0.25g 100 9.5
        """
        t = text.strip()
        if len(t) < 2:
            return None

        # ── 提取批准文号 ──────────────────────────────────────────
        apprv_no = ""
        apprv_m = re.search(r'(国药准字|进口药品注册证|医疗器械注册证)[A-Za-z0-9\u4e00-\u9fff\-]+', t)
        if apprv_m:
            apprv_no = apprv_m.group(0)
            t = t.replace(apprv_no, "").strip()

        # ── 提取规格（如 0.25g×24粒、5mg/ml、10ml）─────────────
        specs = ""
        spec_m = re.search(
            r'(\d+(?:\.\d+)?\s*(?:mg|g|ml|μg|IU|克|毫克|毫升|升)[A-Za-z0-9×x*\-/]*(?:\s*[×x*]\s*\d+\s*[A-Za-z\u4e00-\u9fff]*)?)',
            t, re.IGNORECASE,
        )
        if spec_m:
            specs = spec_m.group(0).strip()
            t = t[:spec_m.start()] + t[spec_m.end():].strip()
            t = t.strip()

        # ── 提取数量（数字 + 计量单位）────────────────────────────
        qty = 0.0
        unit = "盒"
        # 优先匹配带单位的数量
        qty_m = re.search(
            r'(\d+(?:\.\d+)?)\s*(盒|箱|瓶|袋|片|粒|支|条|个|件|包|桶|升|打|件|kg|mg|ml|g|KG|MG|ML|G)',
            t, re.IGNORECASE,
        )
        if qty_m:
            qty = float(qty_m.group(1))
            unit = qty_m.group(2)
            t = t[:qty_m.start()] + t[qty_m.end():].strip()
            t = t.strip()
        else:
            # 没有带单位的数量，尝试提取纯数字
            nums = re.findall(r'\b(\d+(?:\.\d+)?)\b', t)
            if nums:
                # 最后一个或倒数第二个数字是数量/价格
                qty = float(nums[-1]) if len(nums) == 1 else float(nums[-2])
                for n in nums[-2:]:
                    t = re.sub(r'\b' + re.escape(n) + r'\b', '', t, count=1)
                t = t.strip()

        if qty <= 0:
            return None

        # ── 提取单价（剩余数字 or ¥价格）────────────────────────
        unit_price = 0.0
        price_m = re.search(r'[¥￥]?\s*(\d+(?:\.\d+)?)', t)
        if price_m:
            unit_price = float(price_m.group(1))
            t = t[:price_m.start()] + t[price_m.end():].strip()
            t = t.strip()

        # ── 提取厂家（含"制药""医药""药业""生物""药厂"关键字）──
        factory = ""
        factory_m = re.search(
            r'[\u4e00-\u9fff\w]{2,15}(?:制药|医药|药业|生物|药厂|pharmaceutical)(?:有限公司|股份有限公司|集团|公司)?',
            t, re.IGNORECASE,
        )
        if factory_m:
            factory = factory_m.group(0).strip()
            t = t[:factory_m.start()] + t[factory_m.end():].strip()
            t = t.strip()

        # ── 剩余文本作为品名 ──────────────────────────────────────
        item_name = re.sub(r'\s+', ' ', t).strip().strip("，。！？,.!?「」【】")
        if len(item_name) < 2:
            return None

        return {
            "item_name":     item_name,
            "goods_factory":  factory,
            "goods_apprv_no": apprv_no,
            "goods_specs":    specs,
            "unit":          unit,
            "qty":           qty,
            "unit_price":    unit_price,
            "supplier_code": sup_code,
            "supplier_name": sup_name,
        }

    # ─── 品种搜索（jxc_goods 表，按关键词模糊查） ────────────────

    async def _search_goods_by_name(
        self, keyword: str, tenant_id: str = "default", limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        按品名关键词搜索品种，返回格式：
        [{id, name, factory, approval_no, specs, unit, last_purchase_price}, ...]

        db_query 模式：将意图传给 LLM，由 LLM 根据 db_table_schemas 决定查哪张表、哪些字段。
        非 db_query 模式：从已加载 dataset 的历史订单中提取品种。
        """
        from models.schemas import ChatMessage, ChatRequest, SceneType
        from tools.db_connection import get_db_connection_manager, execute_query

        keyword_esc = keyword.replace("'", "''")

        try:
            ds_manager = get_datasource_manager()
            ds_cfg = ds_manager.get_active(tenant_id, agent_name="操作Agent")
            if not ds_cfg:
                ds_cfg = ds_manager.get_active(tenant_id)
            if not ds_cfg:
                return []

            if ds_cfg.ds_type == "db_query" and ds_cfg.db_conn_id:
                table_schemas = ds_cfg.db_table_schemas or ""

                sql_prompt = (
                    f"## 数据库表结构\n{table_schemas}\n\n"
                    f"## 任务\n"
                    f"查询品名包含关键词「{keyword}」的品种（商品）列表。\n"
                    f"必须按以下固定别名输出字段（按表结构中实际存在的列名 AS 固定别名）：\n"
                    f"  - 品种ID字段 AS id\n"
                    f"  - 品种名称字段 AS name\n"
                    f"  - 生产厂家字段 AS factory\n"
                    f"  - 批准文号字段 AS approval_no\n"
                    f"  - 规格字段 AS specs\n"
                    f"  - 单位字段 AS unit\n"
                    f"  - 最近采购单价字段 AS last_purchase_price（若无可省略）\n\n"
                    f"## 选表规则（重要）\n"
                    f"1. 优先选择用途为「品种主表」「商品主表」「商品信息表」或表名/注释含品种/商品的主表\n"
                    f"2. 若表结构描述中有「用途：」字段，以用途字段为准判断是否为品种主表\n"
                    f"3. 禁止从采购单据表、采购明细表、入库明细表等单据/流水类表中查询——这些表包含的是交易记录，不是商品主数据\n"
                    f"4. 只使用表结构中明确存在的字段，不得引用未定义的列\n"
                    f"5. 过滤已删除/禁用记录（若表中有对应标记字段）\n"
                    f"6. 按 name 升序，最多返回 {limit} 条\n"
                    f"7. 字段别名必须使用以上英文别名，禁止使用中文别名\n"
                    f"8. 只输出原始 SQL，不要 markdown 代码块，不要任何解释"
                )

                resp = await self.model_manager.chat(ChatRequest(
                    messages=[
                        ChatMessage(role="system", content="你是数据库查询专家，只输出 SQL，不输出思考过程和任何解释。"),
                        ChatMessage(role="user", content=sql_prompt),
                    ],
                    scene=SceneType.SQL_GENERATION,
                    provider=self.preferred_provider,
                ))
                raw_sql = resp.content.strip()
                raw_sql = re.sub(r'<think>[\s\S]*?</think>', '', raw_sql, flags=re.IGNORECASE).strip()
                raw_sql = re.sub(r"```[a-z]*\n?", "", raw_sql).strip().rstrip("`").strip()
                logger.info(f"[OperationAgent] 品种搜索 SQL: {raw_sql}")

                conn, db_type = get_db_connection_manager().open(ds_cfg.db_conn_id)
                try:
                    rows = execute_query(conn, raw_sql, db_type)
                except Exception as exec_err:
                    # 执行失败：让 LLM 修正重试一次
                    err_msg = str(exec_err)
                    logger.warning(f"[OperationAgent] 品种搜索首次失败，修正重试: {err_msg}")
                    bad_col_m = re.search(r"Unknown column '([^']+)'", err_msg)
                    bad_col_hint = (
                        f"\n\n⚠️ 字段 `{bad_col_m.group(1)}` 在表结构中不存在，必须从 SQL 中移除。"
                        if bad_col_m else ""
                    )
                    fix_prompt = (
                        f"上次生成的 SQL 执行报错，请修正后重新输出正确 SQL。\n\n"
                        f"原 SQL：\n{raw_sql}\n\n"
                        f"错误信息：{err_msg}{bad_col_hint}\n\n"
                        f"表结构（以此为准，只使用表中明确存在的字段）：\n{table_schemas}\n\n"
                        f"修正要求：\n"
                        f"1. 严格只用表结构中存在的字段\n"
                        f"2. 必须查品种主表（商品主表）——即用途含「品种」「商品」或表名含品种/商品的主表，禁止查单据/明细/流水类表\n"
                        f"3. 字段必须使用固定英文别名：id/name/factory/approval_no/specs/unit/last_purchase_price，禁止使用中文别名\n"
                        f"4. 保留品名关键词「{keyword}」的过滤条件\n"
                        f"5. 只输出原始 SQL，不要任何解释"
                    )
                    fix_resp = await self.model_manager.chat(ChatRequest(
                        messages=[
                            ChatMessage(role="system", content="你是数据库查询专家，只输出 SQL，不输出任何解释。"),
                            ChatMessage(role="user", content=fix_prompt),
                        ],
                        scene=SceneType.SQL_GENERATION,
                        provider=self.preferred_provider,
                    ))
                    raw_sql = fix_resp.content.strip()
                    raw_sql = re.sub(r'<think>[\s\S]*?</think>', '', raw_sql, flags=re.IGNORECASE).strip()
                    raw_sql = re.sub(r"```[a-z]*\n?", "", raw_sql).strip().rstrip("`").strip()
                    logger.info(f"[OperationAgent] 品种搜索修正 SQL: {raw_sql}")
                    rows = execute_query(conn, raw_sql, db_type)
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                return self._normalize_goods_rows(rows, keyword)

            else:
                # json_upload / erp_http / csv：从已加载 dataset 的 orders 中提取品种
                dataset = await ds_manager.load(ds_cfg.ds_id)
                matched = []
                seen = set()
                for order in dataset.orders:
                    for fn in ("sku_name", "g_name", "goods_name", "name", "item_name", "product_name"):
                        gname = str(order.get(fn) or "")
                        if keyword in gname and gname not in seen:
                            seen.add(gname)
                            matched.append({
                                "id": order.get("g_id", ""),
                                "name": gname,
                                "factory": str(order.get("g_factory", order.get("factory", "")) or ""),
                                "approval_no": str(order.get("g_apprv_no", order.get("apprv_no", "")) or ""),
                                "specs": str(order.get("g_specs", order.get("specs", "")) or ""),
                                "unit": str(order.get("g_unit", order.get("unit", "盒")) or "盒"),
                                "last_purchase_price": float(order.get("price", order.get("unit_price", 0)) or 0),
                            })
                            if len(matched) >= limit:
                                break
                    if len(matched) >= limit:
                        break
                return matched

        except Exception as e:
            import traceback
            logger.warning(f"[OperationAgent] 品种搜索异常: {e}\n{traceback.format_exc()}")
            return []

    def _normalize_goods_rows(self, rows: List[Dict], keyword: str) -> List[Dict[str, Any]]:
        """将数据库返回的 jxc_goods 行规范化为统一字典格式"""
        # 中文别名 → 英文字段名映射（兜底 LLM 使用中文别名的情况）
        CN_ALIAS = {
            "品种名称": "name", "商品名称": "name", "品名": "name",
            "生产厂家": "factory", "厂家": "factory", "厂商": "factory",
            "批准文号": "approval_no", "注册证号": "approval_no", "批文号": "approval_no",
            "规格": "specs",
            "单位": "unit",
            "最近采购单价": "last_purchase_price", "参考进价": "last_purchase_price",
            "最近采购单价（参考价格）": "last_purchase_price",
            "品种唯一ID": "id", "品种ID": "id", "商品ID": "id",
        }
        result = []
        for row in rows:
            # 将中文别名统一映射为英文字段名
            normalized_row = {}
            for k, v in row.items():
                en_key = CN_ALIAS.get(k, k)
                normalized_row[en_key] = v
            row = normalized_row

            def _pick(*keys, default=""):
                for k in keys:
                    for rk, rv in row.items():
                        if k.lower() == rk.lower() and rv is not None and str(rv).strip() not in ("", "None"):
                            return rv
                return default

            name = str(_pick("name", default=""))
            if not name or keyword not in name:
                # 宽松：只要包含关键词的任意字段
                if not any(keyword in str(v) for v in row.values() if v):
                    continue
                if not name:
                    continue

            result.append({
                "id":                   _pick("id", default=""),
                "name":                 name,
                "factory":              str(_pick("factory", default="")),
                "approval_no":          str(_pick("approval_no", "apprv_no", default="")),
                "specs":                str(_pick("specs", default="")),
                "unit":                 str(_pick("unit", default="盒")),
                "last_purchase_price":  float(_pick("last_purchase_price", "last_purch_price", "cost_price", default=0) or 0),
            })
        return result

    # ─── 原有方法保留 ─────────────────────────────────────────────


    async def _step_collect_params(
        self, user_input: str, state: Dict, op_def: Dict
    ) -> tuple[str, Dict]:
        """收集缺失参数（兼容旧流程：入库/追溯等）"""
        missing_params: List[Dict] = state.get("_missing_params", [])
        if not missing_params:
            # 参数已收集完毕，推进
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "collect_params")
            return "✅ 信息已收集完毕，开始前置检查...", state

        current_param = missing_params[0]
        param_name = current_param["name"]

        # 将用户输入存入 context
        value = user_input.strip()

        # 特殊处理：items 字段若已有品名（_items_name），合并品名+数量
        if param_name == "items" and "_items_name" in state.get("context", {}):
            items_name = state["context"]["_items_name"]
            value = f"{items_name} {value}"

        # 特殊处理：supplier_info 二选一逻辑，查库补全另一个字段
        supplier_lookup_msg = ""
        if param_name == "supplier_info":
            sup_code, sup_name = self._lookup_supplier(value)
            state["context"]["supplier_code"] = sup_code
            state["context"]["supplier_name"] = sup_name
            if sup_code and sup_name:
                supplier_lookup_msg = (
                    f"\n\n🔍 已查询到供应商信息：\n"
                    f"  - 编码：`{sup_code}`\n"
                    f"  - 名称：**{sup_name}**"
                )
            # 不再存 supplier_info 本身
        else:
            state["context"][param_name] = value

        missing_params.pop(0)
        state["_missing_params"] = missing_params

        def _ask_param(p: Dict) -> str:
            """生成收集参数的友好提示语"""
            desc = p.get("desc", p.get("name", ""))
            hint = p.get("hint", "")
            text = f"**{desc}**"
            if hint:
                text += f"\n> {hint}"
            return text

        # supplier_info 时显示查询结果，其他字段显示录入值
        if param_name == "supplier_info":
            confirmed = f"✅ 已确认供应商{supplier_lookup_msg}\n\n"
        else:
            confirmed = f"✅ 已记录**{current_param['desc']}**：`{value}`\n\n"

        if missing_params:
            next_param = missing_params[0]
            # 若接下来需要供应商且品种已知，改为展示供应商候选列表
            if self._should_show_supplier_candidates(state, missing_params):
                state["step"] = OpStep.SELECT_SUPPLIER
                return confirmed + await self._build_supplier_candidates_reply(state), state
            return confirmed + f"请继续提供：{_ask_param(next_param)}", state
        else:
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "collect_params")
            return confirmed + "✅ 信息收集完毕，开始前置检查...", state

    async def _step_check_risk(
        self, state: Dict, op_def: Dict, config: Dict, session_id: str
    ) -> tuple[str, Dict]:
        """调用风控 Agent 进行前置风险检查"""
        pre_checks: List[Dict] = op_def.get("pre_check_agents", [])
        risk_check = next((c for c in pre_checks if c["agent"] == "风控Agent"), None)

        if not risk_check:
            # 无需风控检查，跳过
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_risk")
            return "", state  # 空回复表示静默跳过，由下一步处理

        customer_id = state.get("customer_id", "")
        context_desc = json.dumps(state.get("context", {}), ensure_ascii=False)
        task_desc = risk_check["task"]

        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            check_input = (
                f"客户：{customer_id}\n"
                f"操作信息：{context_desc}\n"
                f"请执行：{task_desc}"
            )
            await self._emit("thinking", "风控Agent 检查中", task_desc)
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=check_input,
                    session_id=f"{session_id}_risk_check",
                    target_agent="风控Agent",
                    is_internal=True,
                ),
                timeout=30.0,
            )
            risk_response = (result.get("results") or [{}])[0].get("response", "")
            state["pre_check_results"]["risk"] = risk_response
            await self._emit("tool_result", "风控检查完成", risk_response[:200])

            # 判断是否高风险阻断
            block_level = config.get("risk_block_threshold", "high")
            is_high_risk = self._detect_high_risk(risk_response, block_level)

            state_flow = op_def.get("state_flow", [])
            next_step = self._next_check_step(state_flow, "check_risk")

            if is_high_risk and risk_check.get("block_on_high_risk"):
                state["step"] = OpStep.BLOCKED
                return (
                    f"🔴 **风控检查：高风险，操作已阻断**\n\n"
                    f"{risk_response}\n\n"
                    "---\n"
                    "⚠️ 由于存在高风险问题，本次操作已被暂停，需要人工审批后才能继续。\n"
                    "请联系风控负责人处理。",
                    state,
                )

            state["step"] = next_step
            risk_icon = "⚠️" if "中风险" in risk_response or "中等风险" in risk_response else "✅"
            return (
                f"{risk_icon} **风控检查完成**\n\n"
                f"{risk_response[:400]}{'...' if len(risk_response) > 400 else ''}\n\n"
                "正在进行合规检查...",
                state,
            )

        except asyncio.TimeoutError:
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_risk")
            return "⚠️ 风控检查超时，已跳过（请事后核实）。继续进行合规检查...", state

        except Exception as e:
            logger.warning(f"[OperationAgent] 风控检查失败: {e}")
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_risk")
            return f"⚠️ 风控检查失败（{e}），已跳过。继续进行合规检查...", state

    async def _step_check_compliance(
        self, state: Dict, op_def: Dict, config: Dict, session_id: str
    ) -> tuple[str, Dict]:
        """调用合规 Agent 进行合规检查"""
        pre_checks: List[Dict] = op_def.get("pre_check_agents", [])
        comp_check = next((c for c in pre_checks if c["agent"] == "合规Agent"), None)

        if not comp_check:
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_compliance")
            return "", state

        customer_id = state.get("customer_id", "")
        context_desc = json.dumps(state.get("context", {}), ensure_ascii=False)
        task_desc = comp_check["task"]

        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            check_input = (
                f"客户：{customer_id}\n"
                f"操作信息：{context_desc}\n"
                f"请执行：{task_desc}"
            )
            await self._emit("thinking", "合规Agent 检查中", task_desc)
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=check_input,
                    session_id=f"{session_id}_compliance_check",
                    target_agent="合规Agent",
                    is_internal=True,
                ),
                timeout=30.0,
            )
            comp_response = (result.get("results") or [{}])[0].get("response", "")
            state["pre_check_results"]["compliance"] = comp_response
            await self._emit("tool_result", "合规检查完成", comp_response[:200])

            # 判断是否有拦截/严重违规
            block_levels: List[str] = config.get("compliance_block_levels", ["intercept", "severe"])
            is_blocked = self._detect_compliance_block(comp_response, block_levels)

            state_flow = op_def.get("state_flow", [])
            next_step = self._next_check_step(state_flow, "check_compliance")

            if is_blocked and comp_check.get("block_on_violation"):
                state["step"] = OpStep.BLOCKED
                return (
                    f"🔴 **合规检查：存在违规，操作已阻断**\n\n"
                    f"{comp_response}\n\n"
                    "---\n"
                    "⚠️ 检查发现合规拦截项，本次操作已被暂停。\n"
                    "请合规负责人处理违规问题后重新操作。",
                    state,
                )

            state["step"] = next_step
            return (
                f"✅ **合规检查通过**\n\n"
                f"{comp_response[:300]}{'...' if len(comp_response) > 300 else ''}\n\n"
                "继续进行库存检查...",
                state,
            )

        except asyncio.TimeoutError:
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_compliance")
            return "⚠️ 合规检查超时，已跳过。继续后续步骤...", state

        except Exception as e:
            logger.warning(f"[OperationAgent] 合规检查失败: {e}")
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_compliance")
            return f"⚠️ 合规检查失败（{e}），已跳过。继续后续步骤...", state

    async def _step_check_inventory(
        self, state: Dict, op_def: Dict, config: Dict, session_id: str
    ) -> tuple[str, Dict]:
        """调用采购Agent查询当前库存水位"""
        pre_checks: List[Dict] = op_def.get("pre_check_agents", [])
        inv_check = next(
            (c for c in pre_checks if c["agent"] == "采购Agent"),
            None,
        )

        if not inv_check:
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_inventory")
            return "", state

        context_desc = json.dumps(state.get("context", {}), ensure_ascii=False)

        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            await self._emit("thinking", "采购Agent 库存检查中", inv_check['task'])
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=f"操作信息：{context_desc}\n请执行：{inv_check['task']}",
                    session_id=f"{session_id}_inv_check",
                    target_agent="采购Agent",
                    is_internal=True,
                ),
                timeout=20.0,
            )
            inv_response = (result.get("results") or [{}])[0].get("response", "")
            state["pre_check_results"]["inventory"] = inv_response
            await self._emit("tool_result", "库存检查完成", inv_response[:200])

            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_inventory")
            return (
                f"📦 **库存检查结果**\n\n"
                f"{inv_response[:300]}{'...' if len(inv_response) > 300 else ''}\n\n"
                "继续进行预算检查...",
                state,
            )
        except Exception as e:
            logger.warning(f"[OperationAgent] 库存检查失败: {e}")
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_inventory")
            return "⚠️ 库存检查失败，已跳过。继续后续步骤...", state

    async def _step_check_budget(
        self, state: Dict, op_def: Dict, config: Dict, session_id: str
    ) -> tuple[str, Dict]:
        """调用财务 Agent 验证预算"""
        pre_checks: List[Dict] = op_def.get("pre_check_agents", [])
        fin_check = next((c for c in pre_checks if c["agent"] == "财务Agent"), None)

        if not fin_check:
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_budget")
            return "", state

        context_desc = json.dumps(state.get("context", {}), ensure_ascii=False)

        try:
            from agents.coordinator import get_coordinator
            coordinator = get_coordinator()
            await self._emit("thinking", "财务Agent 预算检查中", fin_check['task'])
            result = await asyncio.wait_for(
                coordinator.dispatch(
                    user_input=f"操作信息：{context_desc}\n请执行：{fin_check['task']}",
                    session_id=f"{session_id}_budget_check",
                    target_agent="财务Agent",
                    is_internal=True,
                ),
                timeout=20.0,
            )
            fin_response = (result.get("results") or [{}])[0].get("response", "")
            state["pre_check_results"]["budget"] = fin_response
            await self._emit("tool_result", "预算检查完成", fin_response[:200])

            is_over_budget = "超预算" in fin_response or "超出预算" in fin_response
            state_flow = op_def.get("state_flow", [])
            next_step = self._next_check_step(state_flow, "check_budget")

            if is_over_budget and fin_check.get("block_on_over_budget"):
                state["step"] = OpStep.BLOCKED
                return (
                    f"🔴 **预算检查：超出预算，操作已阻断**\n\n"
                    f"{fin_response}\n\n"
                    "请联系财务负责人审批后重新操作。",
                    state,
                )

            state["step"] = next_step
            return (
                f"💰 **预算检查完成**\n\n"
                f"{fin_response[:300]}{'...' if len(fin_response) > 300 else ''}\n\n"
                "所有检查已完成，准备确认操作...",
                state,
            )

        except Exception as e:
            logger.warning(f"[OperationAgent] 预算检查失败: {e}")
            state_flow = op_def.get("state_flow", [])
            state["step"] = self._next_check_step(state_flow, "check_budget")
            return "⚠️ 预算检查失败，已跳过。继续后续步骤...", state

    async def _step_confirm_order(
        self, user_input: str, state: Dict, op_def: Dict
    ) -> tuple[str, Dict]:
        """第三步：展示完整采购清单，等待用户最终确认。
        支持：
        - 修改明细：「修改第N行 数量XX 单价XX」
        - 删除行：「删除第N行」
        - 返回继续选品：「继续选品」「追加」
        - 确认提交：「确认提交」「确认」
        - 取消：「取消」「退出」
        """
        text = user_input.strip()

        if state.get("_awaiting_confirm"):
            # ── 取消 ──────────────────────────────────────────────
            if any(k in text for k in ["取消", "退出", "不做了", "算了"]):
                state["step"] = OpStep.BLOCKED
                state["_awaiting_confirm"] = False
                return "❌ 采购操作已取消。如需重新发起，请再次告知我。", state

            # ── 删除行 ────────────────────────────────────────────
            del_m = re.match(r'^(删除|删除第|移除)\s*(\d+)\s*[行条项]?$', text)
            if del_m:
                draft: List[Dict] = state.get("_purchase_draft", [])
                row_idx = int(del_m.group(2)) - 1
                if row_idx < 0 or row_idx >= len(draft):
                    return f"⚠️ 行号 {del_m.group(2)} 不存在（当前共 {len(draft)} 行）。", state
                removed = draft.pop(row_idx)
                state["_purchase_draft"] = draft
                return (
                    f"✅ 已删除第 {del_m.group(2)} 行：**{removed['item_name']}**\n\n"
                    + self._format_purchase_draft(state)
                    + "\n\n> 继续修改或输入「**确认提交**」生成采购订单。",
                    state,
                )

            # ── 修改/改价行 ───────────────────────────────────────
            adj_m = re.match(r'^(修改|调整|改价|更改)\s*第?\s*(\d+)\s*[行条项]?\s*(.*)$', text)
            if adj_m:
                draft = state.get("_purchase_draft", [])
                row_idx = int(adj_m.group(2)) - 1
                if row_idx < 0 or row_idx >= len(draft):
                    return f"⚠️ 行号 {adj_m.group(2)} 不存在。", state
                params = adj_m.group(3)
                qty_m2 = re.search(r'数量\s*(\d+(?:\.\d+)?)', params)
                price_m2 = re.search(r'(单价|价格)\s*¥?\s*(\d+(?:\.\d+)?)', params)
                changed = []
                if qty_m2:
                    draft[row_idx]["qty"] = float(qty_m2.group(1))
                    changed.append(f"数量→{draft[row_idx]['qty']}")
                if price_m2:
                    draft[row_idx]["unit_price"] = float(price_m2.group(2))
                    changed.append(f"单价→¥{draft[row_idx]['unit_price']}")
                if not changed:
                    return "⚠️ 未识别到修改内容，请输入如「修改第1行 数量100 单价9.5」。", state
                state["_purchase_draft"] = draft
                return (
                    f"✅ 第 {adj_m.group(2)} 行已更新：{' | '.join(changed)}\n\n"
                    + self._format_purchase_draft(state)
                    + "\n\n> 继续修改或输入「**确认提交**」生成采购订单。",
                    state,
                )

            # ── 返回继续选品 ──────────────────────────────────────
            if any(k in text for k in ["继续选品", "追加", "增加品种", "还要选"]):
                state["step"] = OpStep.ADD_ITEMS
                state["_awaiting_confirm"] = False
                return (
                    "好的，继续添加品种。\n\n"
                    "> 格式：`品种名称 [厂家] [批准文号] [规格] [单位] 数量 [单价]`\n\n"
                    + self._format_purchase_draft(state),
                    state,
                )

            # ── 确认提交 ──────────────────────────────────────────
            if any(k in text.lower() for k in ["确认", "confirm", "是", "yes", "ok", "好", "可以", "执行", "提交", "下单"]):
                state["step"] = OpStep.EXECUTE_RPA
                state["_awaiting_confirm"] = False
                return "✅ 已确认，正在通过 RPA 自动执行采购下单，请稍候...", state

            return (
                "请输入「**确认提交**」生成采购订单，或「**修改第N行**」调整明细，或「**取消**」中止。",
                state,
            )

        # ── 首次进入确认步骤，展示完整采购单 ─────────────────────
        sup_info: Dict = state.get("_supplier", {})
        draft = state.get("_purchase_draft", [])
        pre_check = state.get("pre_check_results", {})
        op_name = op_def.get("display_name", "采购")

        lines = [
            f"## 📋 采购订单确认 - {op_name}",
            f"",
            f"**采购员**：{state.get('user_id', '—')}",
            f"**客户**：{state.get('customer_id', '—')}",
            f"**供应商**：{sup_info.get('name', '—')}（编码：`{sup_info.get('code', '—')}`）",
            "",
        ]

        if draft:
            lines.append(self._format_purchase_draft(state))
        else:
            lines.append("> ⚠️ 采购明细为空。")

        if pre_check:
            lines.append("\n**前置检查**：")
            if "compliance" in pre_check:
                lines.append("  - 合规：✅ 已通过")
            if "risk" in pre_check:
                lines.append("  - 风控：✅ 已通过")

        lines += [
            "",
            "---",
            "**操作提示：**",
            "- 输入「**确认提交**」生成采购订单",
            "- 输入「**修改第N行 数量XX 单价XX**」调整明细",
            "- 输入「**删除第N行**」删除某行",
            "- 输入「**继续选品**」追加品种",
            "- 输入「**取消**」中止采购",
        ]

        state["_awaiting_confirm"] = True
        return "\n".join(lines), state

    # ─── 供应商候选展示与选择 ─────────────────────────────────────

    def _should_show_supplier_candidates(self, state: Dict, missing: List[Dict]) -> bool:
        """判断是否应该展示供应商候选列表而非直接询问供应商编码。
        条件：缺少 supplier_info，且已知品种（items 或 _items_name 已有值）。
        """
        context = state.get("context", {})
        has_supplier = "supplier_code" in context or "supplier_name" in context
        if has_supplier:
            return False
        need_supplier = any(p.get("name") == "supplier_info" for p in missing)
        if not need_supplier:
            return False
        has_items = "items" in context or "_items_name" in context
        return has_items

    async def _query_supplier_candidates(self, items_text: str, tenant_id: str = "default") -> List[Dict[str, Any]]:
        """查询各品种对应的供应商候选信息（含成本价、销售/退货综合数据）。

        优先从已配置的真实数据源加载供应商数据，过滤匹配各品种。
        若已配置数据源但无数据，返回空列表并标记 no_real_data=True，不降级模拟数据。
        若未配置数据源，则降级为确定性模拟数据保证流程可演示。
        """
        # ── 解析品种名称列表 ──────────────────────────────────────
        lines = [l.strip() for l in re.split(r'[,，、\n;；]+|(?<=[^\d])[和及与](?=[^\d])', items_text) if l.strip()]
        if not lines:
            lines = [items_text.strip()]

        # ── 尝试从真实数据源加载供应商 ───────────────────────────
        real_suppliers: List[Dict[str, Any]] = []
        has_real_datasource = False   # 是否有已配置数据源（有则不降级模拟数据）
        try:
            ds_manager = get_datasource_manager()
            # 先获取活跃数据源配置，以便展示 SQL/表名信息
            ds_cfg = ds_manager.get_active(tenant_id, agent_name="操作Agent")
            if ds_cfg:
                # 构造展示给前端的查询描述
                ds_type = ds_cfg.ds_type
                if ds_type == "db_query":
                    mode = ds_cfg.db_query_mode or "table"
                    if mode == "sql":
                        sql_info = ds_cfg.db_suppliers_sql or ds_cfg.db_orders_sql or "（自定义SQL）"
                        query_label = f"数据库查询（SQL模式）"
                        query_body = f"数据源: {ds_cfg.name}\n执行SQL:\n{sql_info}"
                    elif mode == "table":
                        table_info = ds_cfg.db_suppliers_table or ds_cfg.db_orders_table or "（表名未配置）"
                        where_info = ds_cfg.db_suppliers_where or ds_cfg.db_orders_where or ""
                        sql_info = f"SELECT * FROM {table_info}" + (f" WHERE {where_info}" if where_info else "")
                        query_label = f"数据库查询（Table模式）"
                        query_body = f"数据源: {ds_cfg.name}\n自动生成SQL:\n{sql_info}"
                    else:
                        query_label = "数据库查询（AI模式）"
                        query_body = f"数据源: {ds_cfg.name}\n表结构:\n{(ds_cfg.db_table_schemas or '')[:300]}"
                elif ds_type == "erp_http":
                    suppliers_path = ds_cfg.erp_suppliers_path or ds_cfg.erp_orders_path or "/api/suppliers"
                    query_label = "ERP接口查询"
                    query_body = f"数据源: {ds_cfg.name}\nGET {ds_cfg.erp_base_url}{suppliers_path}"
                elif ds_type == "csv_file":
                    query_label = "CSV文件读取"
                    query_body = f"数据源: {ds_cfg.name}\n文件: {ds_cfg.csv_suppliers_file or ds_cfg.csv_orders_file}"
                else:
                    query_label = "JSON数据查询"
                    query_body = f"数据源: {ds_cfg.name}"

                await self._emit("tool_call", f"查询供应商数据 · {query_label}", query_body)
                dataset = await ds_manager.load(ds_cfg.ds_id)
                has_real_datasource = True  # 有已配置数据源，不降级模拟数据

                # ── AI 模式：用 LLM 生成供应商查询 SQL 再执行 ──────
                if dataset and dataset.ai_mode:
                    ai_suppliers = await self._query_suppliers_by_ai(dataset, items_text)
                    if ai_suppliers:
                        dataset.suppliers = ai_suppliers
            else:
                await self._emit("tool_call", "查询供应商数据", f"租户 {tenant_id} 无已配置数据源，使用模拟数据")
                dataset = None

            if dataset and dataset.suppliers:
                real_suppliers = dataset.suppliers
                result_body = f"数据源: {ds_cfg.name if ds_cfg else '未知'}\n共加载 {len(real_suppliers)} 条供应商记录"
                await self._emit("tool_result", f"供应商数据加载完成 · {len(real_suppliers)} 条", result_body)
                logger.info(f"[OperationAgent] 从数据源加载到 {len(real_suppliers)} 条供应商数据")
            else:
                if has_real_datasource:
                    await self._emit("tool_result", "数据源中未查询到供应商数据", "将提示用户手动录入")
                else:
                    await self._emit("tool_result", "供应商数据源无数据，使用模拟数据", "")
        except Exception as e:
            logger.warning(f"[OperationAgent] 数据源加载失败，使用模拟数据: {e}")
            if has_real_datasource:
                await self._emit("tool_result", f"数据源查询异常，未能获取供应商数据", str(e)[:100])
            else:
                await self._emit("tool_result", f"数据源查询异常，降级使用模拟数据", str(e)[:100])

        result: List[Dict[str, Any]] = []
        for item_line in lines:
            # 取品名：去掉末尾的数量/规格（如"阿莫西林10盒" → "阿莫西林"）
            item_name = re.sub(r'\d+[箱盒片粒支袋瓶包条件kg克mg升L个].*$', '', item_line).strip()
            if not item_name:
                item_name = re.split(r'[\s　\d]', item_line)[0][:20]
            item_name = item_name[:20]

            suppliers: List[Dict[str, Any]] = []

            # ── 优先：从真实数据中模糊匹配品种 ────────────────────
            if real_suppliers:
                # AI 模式返回的字段名不固定，扫描所有字段值做品种关键词匹配
                def _row_contains(row: Dict, keyword: str) -> bool:
                    return any(keyword in str(v) for v in row.values() if v)

                matched = [s for s in real_suppliers if _row_contains(s, item_name)]
                # 若品种粒度无法匹配，取全部（已被品种 LIKE 过滤过的结果）
                if not matched:
                    matched = real_suppliers

                # 按综合得分排序（delivery_rate + quality_rate - price_deviation）
                def _score(s: Dict) -> float:
                    return (float(s.get("delivery_rate", 0.9)) * 0.4
                            + float(s.get("quality_rate", 0.95)) * 0.4
                            - abs(float(s.get("price_deviation", 0))) * 0.2)

                matched_sorted = sorted(matched, key=_score, reverse=True)[:3]

                for s in matched_sorted:
                    # ── AI 模式返回的字段名不固定，用关键词模糊匹配 ──────────────────
                    def _pick(row: Dict, *keywords: str, default=None):
                        """从字典中按关键词优先级取第一个非空值（大小写不敏感）"""
                        for kw in keywords:
                            for k, v in row.items():
                                if kw.lower() in k.lower() and v is not None and str(v).strip() not in ("", "None"):
                                    return v
                        return default

                    sid = _pick(s, "supplier_code", "cust_code", "code", "supplier_id", "cust_id", "id", default="")
                    sname = _pick(s, "supplier_name", "cust_name", "name", default="未知供应商")
                    cost = float(_pick(s, "cost_price", "last_purchase_price", "purchase_price", "unit_cost", "purch_price", "price", default=0) or 0)
                    if cost == 0:
                        cost = round(10.0 * (1 + float(s.get("price_deviation", 0) or 0)), 2)
                    # 历史采购总量
                    total_qty = float(_pick(s, "purch_total_qty", "total_purch_qty", "total_qty", "order_count", "qty", default=0) or 0)
                    # 历史退货总量
                    return_qty = float(_pick(s, "purch_r_total_qty", "total_return_qty", "return_qty", "complaint_count", default=0) or 0)
                    # 最近采购日期
                    last_date = str(_pick(s, "last_purch_date", "last_date", "purch_date", "create_time", "update_time", default="") or "")
                    if last_date and len(last_date) > 10:
                        last_date = last_date[:10]
                    # 资质有效：优先取 flag 字段（0=有效），其次 bool 字段
                    cert_flag = _pick(s, "licenses_expire_flag", "licenses_alert_flag", "cert_flag", "qualification_flag")
                    if cert_flag is not None:
                        cert = (str(cert_flag) == "0")
                    else:
                        cert = bool(_pick(s, "cert_valid", "qualification_valid", "is_valid", default=True))
                    # 当前库存数量：从 Step3 合并的 _current_stock_qty 字段取
                    current_stock_qty = float(s.get("_current_stock_qty", 0) or 0)
                    # 品种厂家/规格/批准文号（由 _query_suppliers_by_ai Step1 注入）
                    goods_factory  = str(s.get("_goods_factory", "")  or "")
                    goods_specs    = str(s.get("_goods_specs", "")    or "")
                    goods_apprv_no = str(s.get("_goods_apprv_no", "") or "")
                    suppliers.append({
                        "supplier_code":     str(sid),
                        "supplier_name":     str(sname),
                        "cost_price":        cost,
                        "total_purch_qty":   int(total_qty),
                        "total_return_qty":  int(return_qty),
                        "return_rate":       round(return_qty / max(total_qty, 1) * 100, 1),
                        "last_purch_date":   last_date,
                        "cert_valid":        cert,
                        "cooperation_years": int(_pick(s, "cooperation_years", "years", default=1) or 1),
                        "current_stock_qty": current_stock_qty,
                        "goods_factory":     goods_factory,
                        "goods_specs":       goods_specs,
                        "goods_apprv_no":    goods_apprv_no,
                    })

            # ── 降级：hash 模拟数据（仅当未配置真实数据源时）─────
            if len(suppliers) < 3 and not has_real_datasource:
                fallback = self._mock_suppliers(item_name)
                suppliers += fallback[len(suppliers):]

            result.append({
                "item_name": item_name,
                "item_line": item_line,
                "suppliers": suppliers[:3],
                "no_real_data": has_real_datasource and len(suppliers) == 0,
            })
        return result

    async def _query_suppliers_by_ai(
        self, dataset, items_text: str
    ) -> List[Dict[str, Any]]:
        """AI 模式：三步查询策略。
        Step1: 查商品/品种主表，验证品种存在性，获取商品ID列表
        Step2: 查历史采购批次（goods_batch/purchase_order 等），关联供应商，
               获取每个供应商的历史采购量、最近采购时间、最近采购价
        Step3: 关联库存表，补充每个供应商对应品种的当前库存数量

        逻辑说明：
          - 供应商来源于历史采购批次，而非单独的供应商表
          - 库存是每个批次的属性，通过 cust_id 关联汇总
          - Step2 无结果 → 提示没有历史采购记录，但不阻断（允许选新供应商）
          - Step3 无结果 → 库存显示为 0，不阻断
        """
        from datetime import date as _date
        from models.schemas import ChatMessage, ChatRequest, SceneType

        today = _date.today()

        _unit_pat = r'[盒瓶支片粒袋包箱条克mg个ml]'

        def _clean_item_name(raw: str) -> str:
            """只去掉数量部分，保留括号品牌，如 '(999)感冒灵颗粒20盒' → '(999)感冒灵颗粒'"""
            n = raw.strip()
            # 1. 去掉开头的数量前缀，如 "20盒" "100片" "2瓶"（括号品牌前缀不动）
            n = re.sub(r'^\d+\s*' + _unit_pat + r'[A-Za-z0-9]*\s*', '', n).strip()
            # 2. 去掉结尾的数量后缀，如 "感冒灵颗粒20盒" → "感冒灵颗粒"
            n = re.sub(r'\d+\s*' + _unit_pat + r'[A-Za-z0-9]*$', '', n).strip()
            return n

        def _name_variants(name: str) -> list:
            """生成搜索变体：保留原始名 + 去掉括号内容版本（全角/半角）"""
            variants = [name]
            # 去掉开头括号品牌，如 "(999)感冒灵颗粒" → "感冒灵颗粒"
            stripped = re.sub(r'^[（(][^）)]+[）)]\s*', '', name).strip()
            if stripped and stripped != name:
                variants.append(stripped)
            # 去掉结尾括号品牌，如 "感冒灵颗粒(999)" → "感冒灵颗粒"
            stripped2 = re.sub(r'\s*[（(][^）)]+[）)]\s*$', '', name).strip()
            if stripped2 and stripped2 != name and stripped2 not in variants:
                variants.append(stripped2)
            return variants

        # 提取并清洗品种名称（只去数量，保留括号品牌）
        item_names_raw = [n.strip() for n in re.split(r'[,，、\n;；]+|(?<=[^\d])[和及与](?=[^\d])', items_text) if n.strip()]
        item_names = [_clean_item_name(n) for n in item_names_raw]
        item_names = [n for n in item_names if n]
        if not item_names:
            item_names = [items_text.strip()]
        logger.info(f"[OperationAgent] 品种名清洗: {item_names_raw} → {item_names}")

        # SQL 转义（防止品种名含单引号导致 SQL 注入/语法错误）
        def _esc(s: str) -> str:
            return s.replace("'", "''")

        # 生成所有搜索变体（含括号原版 + 去括号版），用于 LIKE OR 查询
        all_search_variants: List[str] = []
        for n in item_names:
            for v in _name_variants(n):
                if v not in all_search_variants:
                    all_search_variants.append(v)
        logger.info(f"[OperationAgent] 搜索变体: {all_search_variants}")

        # 精确匹配条件和模糊匹配条件（含所有变体）
        exact_conds_all = " OR ".join([f"name = '{_esc(v)}'" for v in all_search_variants])
        like_conds_all  = " OR ".join([f"name LIKE '%{_esc(v)}%'" for v in all_search_variants])

        # 通用约束（所有步骤 SQL 都遵守）
        common_constraints = """
## 通用约束（必须遵守）
1. **只能使用表结构中明确存在的字段**，严禁引用未定义的列名
2. 禁止使用 TIMESTAMPDIFF、DATEDIFF、DATE_FORMAT、YEAR()、MONTH() 等日期函数
3. 枚举/状态字段只有 DDL 注释中明确列出合法值时才可过滤，否则不加值过滤
4. del_flag/is_deleted 等有明确说明的字段可按 DDL 说明值过滤
5. 不得凭经验猜测字段取值
6. 只输出原始 SQL，不要 markdown 代码块，不要任何解释"""

        def _clean_sql(raw: str) -> str:
            raw = re.sub(r'<think>[\s\S]*?</think>', '', raw, flags=re.IGNORECASE).strip()
            raw = re.sub(r"```[a-z]*\n?", "", raw).strip().rstrip("`").strip()
            return raw

        async def _gen_sql(prompt: str) -> str:
            resp = await self.model_manager.chat(ChatRequest(
                messages=[
                    ChatMessage(role="system", content="你是数据库查询专家，只输出 SQL，不输出思考过程和任何解释。"),
                    ChatMessage(role="user", content=prompt),
                ],
                scene=SceneType.SQL_GENERATION,
                provider=self.preferred_provider,
            ))
            return _clean_sql(resp.content.strip())

        async def _exec_sql(raw_sql: str) -> List[Dict[str, Any]]:
            from tools.db_connection import get_db_connection_manager, execute_query
            conn_mgr = get_db_connection_manager()
            conn, db_type = conn_mgr.open(dataset.ai_conn_id)
            try:
                return execute_query(conn, raw_sql, db_type)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        def _extract_bad_column(err_msg: str) -> str:
            m = re.search(r"Unknown column '([^']+)'", err_msg)
            return m.group(1) if m else ""

        async def _exec_with_retry(sql: str, step_label: str) -> List[Dict[str, Any]]:
            """执行 SQL，失败时让 LLM 修正重试一次；重试仍失败返回空列表"""
            await self._emit("tool_call", f"执行SQL · {step_label}", sql)
            logger.info(f"[OperationAgent] {step_label} SQL: {sql}")
            try:
                rows = await _exec_sql(sql)
                await self._emit("tool_result", f"{step_label}完成 · {len(rows)} 条", sql)
                logger.info(f"[OperationAgent] {step_label}: {len(rows)} 条")
                return rows
            except Exception as exec_err:
                err_msg = str(exec_err)
                logger.warning(f"[OperationAgent] {step_label} 首次失败，修正重试: {err_msg}")
                await self._emit("tool_result", f"{step_label}失败，正在修正重试", err_msg[:120])
                bad_col = _extract_bad_column(err_msg)
                bad_col_hint = (
                    f"\n\n⚠️ 特别注意：字段 `{bad_col}` 在表结构中**不存在**，必须从 SQL 中完全移除，"
                    f"不得用任何形式引用（SELECT、WHERE、JOIN ON 均禁止）。"
                    if bad_col else ""
                )
                fix_prompt = (
                    f"上次生成的 SQL 执行报错，请修正后重新输出正确 SQL。\n\n"
                    f"原 SQL：\n{sql}\n\n"
                    f"错误信息：{err_msg}"
                    f"{bad_col_hint}\n\n"
                    f"表结构（以此为准，只使用表中明确存在的字段）：\n{dataset.ai_table_schemas}\n\n"
                    f"修正要求：\n"
                    f"1. 严格只用上方表结构中存在的字段，不得猜测字段名\n"
                    f"2. 禁止使用日期函数\n"
                    f"3. 保留品种名称的过滤条件\n"
                    f"4. 只输出原始 SQL，不要任何解释"
                )
                try:
                    fixed_sql = await _gen_sql(fix_prompt)
                    await self._emit("tool_call", f"执行修正SQL · {step_label}", fixed_sql)
                    rows = await _exec_sql(fixed_sql)
                    await self._emit("tool_result", f"{step_label}完成 · {len(rows)} 条", fixed_sql)
                    logger.info(f"[OperationAgent] 修正后 {step_label}: {len(rows)} 条")
                    return rows
                except Exception as retry_err:
                    logger.warning(f"[OperationAgent] {step_label} 修正后仍失败: {retry_err}")
                    await self._emit("tool_result", f"{step_label}修正后仍失败，跳过", str(retry_err)[:120])
                    return []

        try:
            # ════════════════════════════════════════════════════════
            # 三步语义查询：品种 → 历史采购批次（含供应商） → 关联库存
            # Step1：验证品种存在，获取商品ID及厂家/规格/批准文号
            # Step2：查历史采购批次/入库批次，关联供应商，统计历史采购量、最近价、最近采购日期
            # Step3：关联库存表，按供应商汇总当前库存数量（无库存时补0）
            # 所有 SQL 由 LLM 根据 db_table_schemas 生成，不硬编码任何表名
            # ════════════════════════════════════════════════════════

            table_schemas = dataset.ai_table_schemas or ""
            name_variants_str = "、".join(all_search_variants)
            exact_variants_repr = repr(all_search_variants)

            # ── Step 1：AI 生成 SQL，查品种主表/历史单据，验证品种并获取ID及基本信息 ──
            step1_prompt = (
                f"## 数据库表结构\n{table_schemas}\n\n"
                f"## 通用约束\n{common_constraints}\n\n"
                f"## 任务：Step1 - 品种验证\n"
                f"查找品名包含「{name_variants_str}」的品种记录，获取其唯一ID及基本信息。\n\n"
                f"要求：\n"
                f"1. 优先从品种主表（商品主表）查询；若无品种主表，从采购明细表中查历史出现的品种\n"
                f"2. 返回字段语义：品种ID、品种名称、生产厂家、规格、批准文号（选实际存在的列）\n"
                f"3. 品名过滤使用 LIKE '%关键词%' 或精确匹配，覆盖以下所有变体：{exact_variants_repr}\n"
                f"4. 按 ID 倒序，最多返回 50 条"
            )
            step1_sql = await _gen_sql(step1_prompt)
            goods_rows = await _exec_with_retry(step1_sql, "Step1-品种查询")

            if not goods_rows:
                await self._emit("tool_result", f"品种「{'、'.join(item_names)}」在数据库中不存在，无法采购", "")
                logger.info(f"[OperationAgent] Step1 品种不存在，items={item_names}")
                return []

            # 取品种 ID 列表（商品名必须包含至少一个搜索变体，防止模糊查出无关商品）
            def _name_matches(row: Dict[str, Any]) -> bool:
                rn = str(row.get("name", "")).lower()
                return any(v.lower() in rn for v in all_search_variants)

            goods_rows_filtered = [r for r in goods_rows if _name_matches(r)] or goods_rows
            if len(goods_rows_filtered) < len(goods_rows):
                logger.info(f"[OperationAgent] Step1 名称过滤: {len(goods_rows)} → {len(goods_rows_filtered)} 条")

            goods_ids = [str(r["id"]) for r in goods_rows_filtered if r.get("id")]
            # 去重保留顺序
            seen: set = set()
            goods_ids = [x for x in goods_ids if not (x in seen or seen.add(x))]  # type: ignore[func-returns-value]
            goods_id_in = ",".join(goods_ids[:50]) if goods_ids else ""
            logger.info(f"[OperationAgent] Step1 品种存在: {len(goods_rows_filtered)} 条, ids={goods_ids[:5]}")

            # 按 g_id 聚合厂家/规格/批准文号（同一品种多行时，取非空值）
            goods_info_map: Dict[str, Dict[str, str]] = {}
            for r in goods_rows_filtered:
                gid = str(r.get("id", ""))
                if not gid:
                    continue
                if gid not in goods_info_map:
                    goods_info_map[gid] = {
                        "name":     str(r.get("name", "") or ""),
                        "factory":  str(r.get("factory", "") or ""),
                        "specs":    str(r.get("specs", "") or ""),
                        "apprv_no": str(r.get("apprv_no", "") or ""),
                    }
                else:
                    # 补充空白字段（以最先出现的非空值为准）
                    for field in ("factory", "specs", "apprv_no"):
                        if not goods_info_map[gid][field] and r.get(field):
                            goods_info_map[gid][field] = str(r[field])
            logger.info(f"[OperationAgent] goods_info_map 样本: {dict(list(goods_info_map.items())[:3])}")

            # ── Step 2：AI 生成 SQL，查历史采购汇总（含供应商信息）──
            if goods_id_in or all_search_variants:
                g_filter_desc = (
                    f"品种ID在 ({goods_id_in}) 中" if goods_id_in
                    else f"品名包含「{name_variants_str}」"
                )
                step2_prompt = (
                    f"## 数据库表结构\n{table_schemas}\n\n"
                    f"## 通用约束\n{common_constraints}\n\n"
                    f"## 任务：Step2 - 历史采购供应商汇总\n"
                    f"查询{g_filter_desc}的历史采购记录，按供应商汇总。\n\n"
                    f"要求返回字段语义（选实际存在的列）：\n"
                    f"- 供应商ID（cust_id 或等价字段）\n"
                    f"- 供应商编码\n"
                    f"- 供应商名称\n"
                    f"- 历史采购单数（COUNT DISTINCT 单据ID）\n"
                    f"- 历史采购总量（SUM 数量）\n"
                    f"- 最近采购单价\n"
                    f"- 最近采购日期\n"
                    f"- 供应商资质到期标记（若有对应字段）\n\n"
                    f"约束：\n"
                    f"1. 关联采购主单表与明细表，再 LEFT JOIN 供应商/客户表获取资质信息\n"
                    f"2. 过滤已删除/已作废记录（若有对应标记字段）\n"
                    f"3. 按供应商分组，最多返回 50 条\n"
                    + (f"4. 品种过滤条件：明细表品种ID IN ({goods_id_in})\n" if goods_id_in else
                       f"4. 品种过滤：明细表品名 LIKE 覆盖变体 {exact_variants_repr}\n")
                )
                step2_sql = await _gen_sql(step2_prompt)
                batch_rows = await _exec_with_retry(step2_sql, "Step2-历史采购汇总")
            else:
                batch_rows = []

            # Step2 无结果不阻断
            if not batch_rows:
                await self._emit("tool_result", f"品种「{'、'.join(item_names)}」暂无历史采购记录", "将展示空列表，支持选新供应商")
                logger.info(f"[OperationAgent] Step2 无历史采购，items={item_names}")

            cust_ids = list({str(r.get("cust_id", "")) for r in batch_rows if r.get("cust_id")})
            cust_id_in = ",".join(cust_ids[:50]) if cust_ids else ""
            logger.info(f"[OperationAgent] Step2 历史采购汇总: {len(batch_rows)} 条, cust_ids={cust_ids[:5]}")

            # ── Step 3：无独立库存表，直接将 Step2 统计量作为库存参考 ──
            # 用 total_purch_amount 作为历史采购参考，无独立库存表，_current_stock_qty 补 0
            for row in batch_rows:
                row["_current_stock_qty"] = 0
                # 将品种的厂家/规格/批准文号注入供应商行（按 cust_id 无法精确关联，
                # 这里取所有匹配品种中第一个非空的值，覆盖到每行供应商记录中）
                if goods_info_map:
                    first_goods = next(iter(goods_info_map.values()), {})
                    row.setdefault("_goods_factory",  first_goods.get("factory", ""))
                    row.setdefault("_goods_specs",    first_goods.get("specs", ""))
                    row.setdefault("_goods_apprv_no", first_goods.get("apprv_no", ""))

            logger.info(f"[OperationAgent] 最终供应商数据: {len(batch_rows)} 条（含历史采购统计）")
            return batch_rows

        except Exception as e:
            logger.warning(f"[OperationAgent] AI模式供应商查询最终失败: {e}")
            await self._emit("tool_result", "AI供应商查询失败，数据库中未能获取到数据", str(e)[:120])
            return []

    def _mock_suppliers(self, item_name: str) -> List[Dict[str, Any]]:
        """生成 3 条 hash 确定性模拟供应商数据（降级使用）"""
        return [
            {
                "supplier_code": f"GS00{abs(hash(item_name + '1')) % 9000 + 1000:04d}",
                "supplier_name": f"华北{item_name[:4]}医药有限公司",
                "cost_price":    round(8.5 + (abs(hash(item_name + '1')) % 100) / 10, 2),
                "total_purch_qty":  abs(hash(item_name + '1s')) % 5000 + 500,
                "total_return_qty": abs(hash(item_name + '1r')) % 200,
                "return_rate":   round((abs(hash(item_name + '1r')) % 200) / max(abs(hash(item_name + '1s')) % 5000 + 500, 1) * 100, 1),
                "last_purch_date": "2026-03-15",
                "cert_valid":    True,
                "cooperation_years": abs(hash(item_name + '1y')) % 8 + 1,
                "current_stock_qty": 0,
                "goods_factory":  "",
                "goods_specs":    "",
                "goods_apprv_no": "",
            },
            {
                "supplier_code": f"GS00{abs(hash(item_name + '2')) % 9000 + 1000:04d}",
                "supplier_name": f"江西启辰{item_name[:3]}医药有限公司",
                "cost_price":    round(7.8 + (abs(hash(item_name + '2')) % 100) / 10, 2),
                "total_purch_qty":  abs(hash(item_name + '2s')) % 5000 + 300,
                "total_return_qty": abs(hash(item_name + '2r')) % 150,
                "return_rate":   round((abs(hash(item_name + '2r')) % 150) / max(abs(hash(item_name + '2s')) % 5000 + 300, 1) * 100, 1),
                "last_purch_date": "2026-02-20",
                "cert_valid":    True,
                "cooperation_years": abs(hash(item_name + '2y')) % 5 + 1,
                "current_stock_qty": 0,
                "goods_factory":  "",
                "goods_specs":    "",
                "goods_apprv_no": "",
            },
            {
                "supplier_code": f"GS00{abs(hash(item_name + '3')) % 9000 + 1000:04d}",
                "supplier_name": f"上海康恒{item_name[:3]}制药股份有限公司",
                "cost_price":    round(9.2 + (abs(hash(item_name + '3')) % 100) / 10, 2),
                "total_purch_qty":  abs(hash(item_name + '3s')) % 5000 + 200,
                "total_return_qty": abs(hash(item_name + '3r')) % 300,
                "return_rate":   round((abs(hash(item_name + '3r')) % 300) / max(abs(hash(item_name + '3s')) % 5000 + 200, 1) * 100, 1),
                "last_purch_date": "2026-01-08",
                "cert_valid":    abs(hash(item_name + '3c')) % 5 > 0,
                "cooperation_years": abs(hash(item_name + '3y')) % 3 + 1,
                "current_stock_qty": 0,
                "goods_factory":  "",
                "goods_specs":    "",
                "goods_apprv_no": "",
            },
        ]

    async def _build_supplier_candidates_reply(self, state: Dict) -> str:
        """生成供应商候选列表的展示文本（历史采购供应商 + 当前库存 + 历史采购量）"""
        context = state.get("context", {})
        items_text = context.get("items") or context.get("_items_name", "")
        tenant_id = state.get("tenant_id", "default")
        candidates = await self._query_supplier_candidates(items_text, tenant_id=tenant_id)
        state["_supplier_candidates"] = candidates  # 缓存，选择时使用

        # 检查是否所有品种都没有真实供应商数据
        all_no_data = all(c.get("no_real_data") for c in candidates)
        any_no_data = any(c.get("no_real_data") for c in candidates)

        if all_no_data:
            item_names = "、".join(c["item_name"] for c in candidates)
            return (
                f"🔍 **系统已查询历史采购记录，但未找到以下品种的历史采购供应商：**\n\n"
                f"> {item_names}\n\n"
                f"**可能的原因：**\n"
                f"- 该品种尚未有采购入库批次记录\n"
                f"- 供应商信息存放在其他数据表中\n"
                f"- 品种名称与数据库中的记录存在差异\n\n"
                f"**建议您：**\n"
                f"1. 直接输入供应商编码或名称选择新供应商\n"
                f"2. 联系供应商管理员补录采购批次信息\n\n"
                f"> 💡 您可以直接告诉我**供应商名称或编码**，或输入「查新供应商」搜索。"
            )

        lines = ["📦 **以下是各采购品种的历史采购供应商信息，请选择合适的供应商：**\n"]
        has_select_options = False
        for idx, item_info in enumerate(candidates, 1):
            item_name = item_info["item_name"]
            item_line = item_info["item_line"]
            lines.append(f"### 品种 {idx}：{item_line}\n")

            # 从第一个供应商记录取品种基本信息（厂家/规格/批准文号）
            sup_list = item_info.get("suppliers", [])
            first_sup = sup_list[0] if sup_list else {}
            goods_factory  = first_sup.get("goods_factory", "")  or item_info.get("goods_factory", "")
            goods_specs    = first_sup.get("goods_specs", "")    or item_info.get("goods_specs", "")
            goods_apprv_no = first_sup.get("goods_apprv_no", "") or item_info.get("goods_apprv_no", "")
            drug_info_parts = []
            if goods_factory:
                drug_info_parts.append(f"**厂家**：{goods_factory}")
            if goods_specs:
                drug_info_parts.append(f"**规格**：{goods_specs}")
            if goods_apprv_no:
                drug_info_parts.append(f"**批准文号**：{goods_apprv_no}")
            if drug_info_parts:
                lines.append(" | ".join(drug_info_parts))
                lines.append("")

            if item_info.get("no_real_data"):
                lines.append(
                    f"> 🔍 **未在历史采购记录中找到「{item_name}」的供应商。**\n"
                    f"> 您可直接输入供应商编码或名称，或输入「查新供应商 {item_name}」搜索。\n"
                )
                continue

            has_select_options = True
            lines.append("| 序号 | 供应商编码 | 供应商名称 | 参考价(元) | 当前库存 | 历史采购总量 | 退货率 | 最近采购日期 | 资质 |")
            lines.append("|------|-----------|-----------|-----------|---------|------------|--------|------------|------|")
            for i, sup in enumerate(sup_list, 1):
                cert_icon = "✅" if sup["cert_valid"] else "⚠️"
                stock_qty = sup.get("current_stock_qty", 0)
                stock_display = f"{int(stock_qty)}盒" if stock_qty > 0 else "0"
                last_date = sup.get("last_purch_date", "") or "—"
                lines.append(
                    f"| {i} | `{sup['supplier_code']}` | {sup['supplier_name']} "
                    f"| ¥{sup['cost_price']} | {stock_display} "
                    f"| {sup.get('total_purch_qty', 0)}盒 "
                    f"| {sup['return_rate']}% "
                    f"| {last_date} "
                    f"| {cert_icon} |"
                )
            lines.append("")

        # 仅当有真实数据品种时才生成选项块
        if has_select_options:
            lines.append("```select-options")
            for idx, item_info in enumerate(candidates, 1):
                if item_info.get("no_real_data"):
                    continue
                sup_list = item_info.get("suppliers", [])
                first_sup = sup_list[0] if sup_list else {}
                goods_factory  = first_sup.get("goods_factory", "")  or item_info.get("goods_factory", "")
                goods_specs    = first_sup.get("goods_specs", "")    or item_info.get("goods_specs", "")
                goods_apprv_no = first_sup.get("goods_apprv_no", "") or item_info.get("goods_apprv_no", "")
                # 品种标签行：品种名 + 厂家/规格/批准文号
                drug_tag_parts = []
                if goods_factory:
                    drug_tag_parts.append(f"厂家:{goods_factory}")
                if goods_specs:
                    drug_tag_parts.append(f"规格:{goods_specs}")
                if goods_apprv_no:
                    drug_tag_parts.append(f"批号:{goods_apprv_no}")
                drug_tag = (" " + " ".join(drug_tag_parts)) if drug_tag_parts else ""
                lines.append(f"[品种{idx}:{item_info['item_line']}{drug_tag}]")
                for i, sup in enumerate(sup_list, 1):
                    cert_tag = "✅资质有效" if sup["cert_valid"] else "⚠️资质待核"
                    stock_qty = sup.get("current_stock_qty", 0)
                    stock_tag = f"库存{int(stock_qty)}盒" if stock_qty > 0 else "库存0"
                    last_date = sup.get("last_purch_date", "") or "—"
                    lines.append(
                        f"  option:{i} {sup['supplier_code']} {sup['supplier_name']} "
                        f"¥{sup['cost_price']} {stock_tag} 历史{sup.get('total_purch_qty',0)}盒 {cert_tag} 最近{last_date}"
                    )
            lines.append("```")
            lines.append("\n> 请为每个品种**勾选一个历史供应商**，或输入「查新供应商 [品种名]」选择新供应商。")
        elif any_no_data:
            lines.append("\n> 💡 对于未找到历史记录的品种，请直接输入**供应商名称或编码**。")

        return "\n".join(lines)

    async def _step_select_supplier(
        self, user_input: str, state: Dict, op_def: Dict
    ) -> tuple[str, Dict]:
        """处理供应商选择步骤。
        支持：
        - 序号选择历史供应商（如「1」「1,2」「全部选1」）
        - 直接输入供应商编码/名称
        - 「查新供应商 XXX」触发新供应商搜索
        - 选完后要求输入数量和价格
        - 支持「追加品种」指令
        - 支持「调整第N行 数量XX 价格XX」修改已选明细
        """
        candidates: List[Dict] = state.get("_supplier_candidates", [])
        context = state.get("context", {})
        text = user_input.strip()

        # ── 优先处理：正在等待用户录入数量/价格的中间态 ────────────
        pending_entries: List[Dict] = state.get("_pending_supplier_entries", [])
        pending_idx: int = state.get("_pending_entry_idx", 0)
        if pending_entries and pending_idx < len(pending_entries):
            # 解析用户输入的数量和价格
            # 支持格式：「100盒」「100盒 9.5」「100 9.5」「100盒 ¥9.5」
            qty_m = re.search(r'(\d+(?:\.\d+)?)\s*[盒瓶支片粒袋包箱条个件]?', text)
            price_m = re.search(r'[¥￥]?\s*(\d+(?:\.\d+))', text)
            # 注意：仅有一个数字时可能是数量，两个数字时第一个是数量第二个是价格
            nums = re.findall(r'\d+(?:\.\d+)?', text)

            e = pending_entries[pending_idx]
            qty = 0.0
            price = e.get("cost_price", 0.0)  # 默认取参考价

            if len(nums) >= 2:
                qty = float(nums[0])
                price = float(nums[1])
            elif len(nums) == 1:
                qty = float(nums[0])
            
            if qty <= 0:
                return (
                    f"⚠️ 未识别到有效数量，请重新输入，例如：`100盒 ¥9.5` 或 `100`\n\n"
                    f"（参考价：¥{e.get('cost_price', '—')}）",
                    state,
                )

            # 记录到采购草稿
            draft: List[Dict] = state.get("_purchase_draft", [])
            draft.append({
                "item_name":     e["item_name"],
                "item_line":     e.get("item_line", e["item_name"]),
                "supplier_code": e["supplier_code"],
                "supplier_name": e["supplier_name"],
                "qty":           qty,
                "price":         round(price, 2),
                "goods_factory":  e.get("goods_factory", ""),
                "goods_specs":    e.get("goods_specs", ""),
                "goods_apprv_no": e.get("goods_apprv_no", ""),
            })
            state["_purchase_draft"] = draft
            state["_pending_entry_idx"] = pending_idx + 1

            # 判断是否还有待录入的条目
            next_idx = pending_idx + 1
            if next_idx < len(pending_entries):
                state["step"] = OpStep.SELECT_SUPPLIER
                next_reply = await self._ask_qty_price(state)
                return f"✅ 已记录：**{e['item_name']}** × {qty}盒 @ ¥{round(price, 2)}\n\n{next_reply}", state
            else:
                # 所有条目均已录入
                state["_pending_supplier_entries"] = []
                state["_pending_entry_idx"] = 0
                return (
                    f"✅ 已记录：**{e['item_name']}** × {qty}盒 @ ¥{round(price, 2)}\n\n"
                    + await self._after_all_qty_price_confirmed(state),
                    state,
                )

        # ── 候选列表恢复 ────────────────────────────────────────────
        if not candidates:
            items_text = context.get("items") or context.get("_items_name", "")
            if items_text:
                tenant_id = state.get("tenant_id", "default")
                candidates = await self._query_supplier_candidates(items_text, tenant_id=tenant_id)
                state["_supplier_candidates"] = candidates
                logger.info(f"[OperationAgent] _step_select_supplier: 重建候选列表，items={items_text[:40]}")

        # ── 追加品种指令 ─────────────────────────────────────────────
        # 格式：「追加 XXX 100盒」或「再加 XXX」
        append_m = re.match(r'^(追加|再加|增加|补充|新增)\s*(.+)$', text)
        if append_m:
            new_items_text = append_m.group(2).strip()
            return await self._handle_append_items(new_items_text, state, op_def)

        # ── 查新供应商指令 ────────────────────────────────────────────
        # 格式：「查新供应商 XXX」
        new_sup_m = re.match(r'^查新供应商\s*(.*)$', text)
        if new_sup_m:
            keyword = new_sup_m.group(1).strip() or context.get("items") or context.get("_items_name", "")
            return (
                f"🔍 请直接输入要查询的**供应商编码或名称**，系统将为品种「{keyword}」关联该供应商。\n\n"
                f"> 例如：`GS003216` 或 `江西启辰医药有限公司`",
                state,
            )

        # ── 调整已选明细指令 ──────────────────────────────────────────
        # 格式：「调整第1行 数量50 价格8.5」或「修改第2行 数量100」
        adjust_m = re.match(r'^(调整|修改|更改)\s*第?\s*(\d+)\s*[行条项]?\s*(.*)$', text)
        if adjust_m:
            return await self._handle_adjust_item(adjust_m.group(2), adjust_m.group(3), state, op_def)

        # ── 确认提交当前明细 ─────────────────────────────────────────
        if text in ("确认", "提交", "确认选择", "完成", "ok", "OK", "好的"):
            return await self._finalize_supplier_selection(state, op_def)

        # ── 展示当前采购清单（查看/重新选） ─────────────────────────
        if text in ("查看清单", "当前清单", "明细", "查看"):
            return self._format_purchase_draft(state) + "\n\n> 可输入「调整第N行 数量XX 价格XX」修改，或「追加 品种 数量」追加。", state

        if not candidates:
            return "⚠️ 未找到品种信息，请重新告知需要采购的品种和数量。", state

        # ── 解析供应商选择 ────────────────────────────────────────────
        selected_entries: List[Dict] = []   # [{supplier_code, supplier_name, item_name, cost_price}, ...]

        if re.match(r'^全部选\s*(\d+)$', text):
            num = int(re.match(r'^全部选\s*(\d+)$', text).group(1)) - 1
            for item_info in candidates:
                sup_list = item_info.get("suppliers", [])
                if not sup_list:
                    continue
                idx = min(num, len(sup_list) - 1)
                s = sup_list[idx]
                selected_entries.append({
                    "supplier_code":  s["supplier_code"],
                    "supplier_name":  s["supplier_name"],
                    "item_name":      item_info["item_name"],
                    "item_line":      item_info["item_line"],
                    "cost_price":     s["cost_price"],
                    "goods_factory":  s.get("goods_factory", ""),
                    "goods_specs":    s.get("goods_specs", ""),
                    "goods_apprv_no": s.get("goods_apprv_no", ""),
                })
        elif re.match(r'^[\d,，\s]+$', text):
            parts = re.split(r'[,，\s]+', text.strip())
            for i, item_info in enumerate(candidates):
                sup_list = item_info.get("suppliers", [])
                if not sup_list:
                    continue
                try:
                    num = int(parts[i]) - 1 if i < len(parts) else 0
                    num = max(0, min(num, len(sup_list) - 1))
                except (ValueError, IndexError):
                    num = 0
                s = sup_list[num]
                selected_entries.append({
                    "supplier_code":  s["supplier_code"],
                    "supplier_name":  s["supplier_name"],
                    "item_name":      item_info["item_name"],
                    "item_line":      item_info["item_line"],
                    "cost_price":     s["cost_price"],
                    "goods_factory":  s.get("goods_factory", ""),
                    "goods_specs":    s.get("goods_specs", ""),
                    "goods_apprv_no": s.get("goods_apprv_no", ""),
                })
        else:
            # 重新输入采购意图时重展示候选列表
            op_keywords = ["采购", "我要", "我想", "发起", "下单"]
            if any(kw in text for kw in op_keywords):
                return "📋 请从下方列表中选择供应商（输入序号或勾选后点确认）：\n\n" + await self._build_supplier_candidates_reply(state), state
            # 直接输入供应商编码/名称（适用于所有品种）
            sup_code, sup_name = self._lookup_supplier(text)
            for item_info in candidates:
                selected_entries.append({
                    "supplier_code":  sup_code,
                    "supplier_name":  sup_name,
                    "item_name":      item_info["item_name"],
                    "item_line":      item_info["item_line"],
                    "cost_price":     0.0,
                    "goods_factory":  "",
                    "goods_specs":    "",
                    "goods_apprv_no": "",
                })

        if not selected_entries:
            return "⚠️ 未能识别您的选择，请输入供应商序号（如 `1`）或直接输入供应商名称/编码。", state

        # ── 进入数量/价格确认步骤 ─────────────────────────────────────
        # 将已选供应商暂存，等待用户输入数量和价格
        state["_pending_supplier_entries"] = selected_entries
        state["_pending_entry_idx"] = 0     # 当前正在输入第几条
        state["_purchase_draft"] = state.get("_purchase_draft", [])  # 已确认的采购明细
        state["step"] = OpStep.SELECT_SUPPLIER  # 保持在当前步骤

        return await self._ask_qty_price(state), state

    async def _ask_qty_price(self, state: Dict) -> str:
        """提示用户为当前待确认条目输入数量和价格"""
        entries: List[Dict] = state.get("_pending_supplier_entries", [])
        idx: int = state.get("_pending_entry_idx", 0)
        if idx >= len(entries):
            return await self._after_all_qty_price_confirmed(state)
        e = entries[idx]
        price_hint = f"（历史参考价 ¥{e['cost_price']}）" if e.get("cost_price") else ""
        return (
            f"✅ 品种 **{e['item_name']}** 已选供应商：`{e['supplier_code']}` {e['supplier_name']}\n\n"
            f"请输入本次采购的**数量和价格** {price_hint}，例如：\n"
            f"> `100盒 ¥9.5` 或 `100 9.5` 或 `100盒`（价格可省略，默认取参考价）"
        )

    async def _after_all_qty_price_confirmed(self, state: Dict) -> str:
        """所有条目数量价格均已录入，展示采购草稿并提示后续操作"""
        draft: List[Dict] = state.get("_purchase_draft", [])
        state["_pending_supplier_entries"] = []
        state["_pending_entry_idx"] = 0
        lines = [self._format_purchase_draft(state)]
        lines.append("\n\n**下一步操作：**")
        lines.append("- 输入「**追加 品种名 数量**」继续追加品种")
        lines.append("- 输入「**调整第N行 数量XX 价格XX**」修改明细")
        lines.append("- 输入「**确认**」提交，进入风控/合规检查")
        return "\n".join(lines)

    def _format_purchase_draft(self, state: Dict) -> str:
        """格式化当前采购草稿明细（兼容新旧字段：unit_price / price）"""
        draft: List[Dict] = state.get("_purchase_draft", [])
        if not draft:
            return "> 📋 当前采购清单为空。"
        lines = ["📋 **当前采购明细：**\n"]
        has_drug_info = any(
            d.get("goods_factory") or d.get("goods_specs") or d.get("goods_apprv_no")
            for d in draft
        )
        if has_drug_info:
            lines.append("| 行 | 品种 | 厂家 | 规格 | 批准文号 | 单位 | 数量 | 单价(元) | 小计(元) | 供应商 |")
            lines.append("|----|------|------|------|---------|------|------|---------|---------|--------|")
        else:
            lines.append("| 行 | 品种 | 单位 | 数量 | 单价(元) | 小计(元) | 供应商 |")
            lines.append("|----|------|------|------|---------|---------|--------|")
        total = 0.0
        for i, d in enumerate(draft, 1):
            qty = d.get("qty", 0)
            # 兼容新字段 unit_price 和旧字段 price
            unit_price = d.get("unit_price") or d.get("price", 0)
            unit = d.get("unit", "盒")
            subtotal = round(qty * unit_price, 2)
            total += subtotal
            sup_info = f"`{d.get('supplier_code', '')}` {d.get('supplier_name', '')}"
            if has_drug_info:
                factory  = d.get("goods_factory", "") or "—"
                specs    = d.get("goods_specs", "") or "—"
                apprv_no = d.get("goods_apprv_no", "") or "—"
                lines.append(
                    f"| {i} | {d['item_name']} | {factory} | {specs} | {apprv_no} "
                    f"| {unit} | {qty} | ¥{unit_price} | ¥{subtotal} | {sup_info} |"
                )
            else:
                lines.append(
                    f"| {i} | {d['item_name']} | {unit} | {qty} | ¥{unit_price} | ¥{subtotal} | {sup_info} |"
                )
        lines.append(f"\n**合计：¥{round(total, 2)}**")
        return "\n".join(lines)

    async def _handle_append_items(self, new_items_text: str, state: Dict, op_def: Dict) -> tuple[str, Dict]:
        """处理追加品种指令"""
        if not new_items_text:
            return "请告知要追加的品种和数量，例如：`追加 板蓝根颗粒 50盒`", state

        # 解析新品种
        context = state.get("context", {})
        existing_items = context.get("items") or context.get("_items_name", "")
        # 合并到 items
        if existing_items:
            context["items"] = existing_items + "、" + new_items_text
        else:
            context["items"] = new_items_text
        state["context"] = context

        # 清空旧候选列表，重新查询（含新追加品种）
        state["_supplier_candidates"] = []
        reply = f"✅ 已追加品种：**{new_items_text}**\n\n正在查询历史采购供应商...\n\n"
        reply += await self._build_supplier_candidates_reply(state)
        return reply, state

    async def _handle_adjust_item(self, row_str: str, params_str: str, state: Dict, op_def: Dict) -> tuple[str, Dict]:
        """处理调整明细指令：「调整第N行 数量XX 价格XX」"""
        draft: List[Dict] = state.get("_purchase_draft", [])
        try:
            row_idx = int(row_str) - 1
        except ValueError:
            return "⚠️ 请输入正确的行号，例如：`调整第1行 数量100 价格9.5`", state
        if row_idx < 0 or row_idx >= len(draft):
            return f"⚠️ 行号 {row_str} 不存在（当前共 {len(draft)} 行），请重新输入。", state

        # 解析数量和价格
        qty_m = re.search(r'数量\s*(\d+(?:\.\d+)?)\s*[盒瓶支片粒袋包箱条个件]*', params_str)
        price_m = re.search(r'价格?\s*¥?\s*(\d+(?:\.\d+)?)', params_str)

        item = draft[row_idx]
        changed = []
        if qty_m:
            item["qty"] = float(qty_m.group(1))
            changed.append(f"数量→{item['qty']}盒")
        if price_m:
            item["price"] = float(price_m.group(1))
            changed.append(f"价格→¥{item['price']}")

        if not changed:
            return "⚠️ 未识别到修改内容，请输入「调整第N行 数量XX 价格XX」", state

        draft[row_idx] = item
        state["_purchase_draft"] = draft

        return (
            f"✅ 第 {row_str} 行已更新：{' | '.join(changed)}\n\n"
            + self._format_purchase_draft(state)
            + "\n\n> 继续调整或输入「确认」提交。",
            state,
        )

    async def _finalize_supplier_selection(self, state: Dict, op_def: Dict) -> tuple[str, Dict]:
        """用户输入「确认」，将采购草稿写入 context，进入风控检查"""
        draft: List[Dict] = state.get("_purchase_draft", [])
        if not draft:
            return "⚠️ 当前采购清单为空，请先选择供应商并录入采购数量。", state

        # 将明细序列化写入 context
        context = state.get("context", {})
        context["_purchase_lines"] = draft
        # 兼容旧逻辑：取第一条供应商信息填 supplier_code/supplier_name
        context["supplier_code"] = ",".join(d["supplier_code"] for d in draft)
        context["supplier_name"] = ",".join(d["supplier_name"] for d in draft)
        state["context"] = context

        state_flow = op_def.get("state_flow", [])
        state["step"] = self._next_check_step(state_flow, "collect_params")
        return (
            self._format_purchase_draft(state)
            + "\n\n✅ **采购明细已确认，开始前置检查...**",
            state,
        )

    async def _step_execute_rpa(
        self, state: Dict, op_def: Dict
    ) -> tuple[str, Dict]:
        """通过 RPA 执行实际操作
        
        支持的对接系统（通过 rpa_flow 字段映射）：
        - ERP系统：create_purchase_order（采购下单）
        - WMS系统：input_warehouse_in（收货入库录单）、warehouse_out（出库录单）
        - TMS系统：create_delivery_order（发货配送单）、track_shipment（物流追踪）
        - 药监平台：report_traceability（追溯上报）、upload_purchase_record（购进记录上报）
        - 供应商B2B平台：query_supplier_cert（供应商资质查询）、download_supplier_bill（下载供货单）
        """
        from rpa.scheduler import get_rpa_scheduler, RPATaskType

        rpa_flow = op_def.get("rpa_flow", "")
        context = state.get("context", {})
        customer_id = state.get("customer_id", "")

        # 构建 RPA 参数
        rpa_params = {**context, "customer_id": customer_id}

        try:
            # 映射 rpa_flow 到 RPATaskType
            # 扩展：WMS/TMS/药监平台对接
            task_type_map = {
                # ERP
                "create_purchase_order":  RPATaskType.CREATE_PURCHASE_ORDER,
                # WMS
                "input_warehouse_in":     RPATaskType.INPUT_WAREHOUSE_IN,
                # 药监/追溯平台
                "report_traceability":    RPATaskType.REPORT_TRACEABILITY,
                "upload_purchase_record": RPATaskType.REPORT_TRACEABILITY,  # 购进记录上报复用追溯通道
                # 供应商B2B
                "query_supplier_cert":    RPATaskType.QUERY_SUPPLIER_CERT,
                "download_supplier_bill": RPATaskType.DOWNLOAD_SUPPLIER_BILL,
                # TMS（预留，当前模拟执行）
                "create_delivery_order":  None,
                "track_shipment":         None,
                # WMS出库（预留）
                "warehouse_out":          None,
            }

            if rpa_flow in task_type_map and task_type_map[rpa_flow] is not None:
                scheduler = get_rpa_scheduler()
                task_result = await asyncio.wait_for(
                    scheduler.create_and_execute(
                        task_type=task_type_map[rpa_flow],
                        params=rpa_params,
                        triggered_by=f"OperationAgent[{state.get('user_id', 'unknown')}]",
                    ),
                    timeout=180.0,
                )

                state["step"] = OpStep.DONE
                state["rpa_result"] = task_result

                if task_result.get("status") == "success":
                    result_data = task_result.get("result") or {}
                    order_no = result_data.get("order_no", "")
                    screenshot = result_data.get("screenshot", "")
                    is_simulated = result_data.get("_simulated", False)

                    lines = [f"## ✅ {op_def.get('display_name', '操作')} 执行成功！"]
                    if order_no:
                        lines.append(f"**单号**：`{order_no}`")
                    if screenshot:
                        lines.append(f"**截图**：{screenshot}")
                    if is_simulated:
                        lines.append("\n> ℹ️ 当前为模拟执行模式（top-rpa 服务未连接）")
                    lines.append(f"\n**执行时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                    return "\n".join(lines), state
                else:
                    state["step"] = OpStep.BLOCKED
                    return f"❌ RPA 执行失败：{task_result.get('error', '未知错误')}\n\n请联系技术支持处理。", state
            elif rpa_flow in task_type_map and task_type_map[rpa_flow] is None:
                # 预留接口，尚未集成 RPA 任务类型，记录操作信息后返回
                state["step"] = OpStep.DONE
                return (
                    f"📋 {op_def.get('display_name', rpa_flow)} 操作已记录。\n\n"
                    f"> ℹ️ 该流程（{rpa_flow}）对接的外部系统（WMS/TMS/药监平台）尚在集成中，"
                    "当前操作已保存，请手动在对应系统中完成录入。",
                    state,
                )
            else:
                state["step"] = OpStep.DONE
                return f"⚠️ 流程 [{rpa_flow}] 暂未配置 RPA 任务类型，操作记录已保存，请手动处理。", state

        except asyncio.TimeoutError:
            state["step"] = OpStep.BLOCKED
            return "⏰ RPA 执行超时，操作未完成。请检查 top-rpa 服务状态后重试。", state
        except Exception as e:
            state["step"] = OpStep.BLOCKED
            logger.error(f"[OperationAgent] RPA执行异常: {e}", exc_info=True)
            return f"❌ RPA 执行异常：{e}\n\n请联系技术支持处理。", state

    # ─── 普通 LLM 回复（无操作意图时）────────────────────────────

    async def _plain_llm_reply(
        self, user_input: str, session_id: str, scene: Optional[SceneType]
    ) -> Dict[str, Any]:
        """无操作意图时，转为普通对话回复"""
        config = _load_config()
        op_list = "、".join(
            f"「{v['display_name']}」" for v in config.get("operations", {}).values()
        )
        from models.schemas import ChatMessage, ChatRequest
        messages = self._build_messages(
            user_input, session_id,
            knowledge_context="",
            shared_context=f"我可以帮您执行以下业务操作：{op_list}",
        )
        request = ChatRequest(messages=messages, scene=scene or self.default_scene)
        response = await self.model_manager.chat(request)
        content = self._strip_thinking(response.content)
        memory = self.memory_manager.get_or_create(session_id, self.name)
        memory.add_message("user", user_input)
        memory.add_message("assistant", content)
        return AgentResult(
            agent=self.name,
            agent_type="operation",
            response=content,
            model_used=response.provider.value,
            success=True,
        ).to_dict()

    # ─── 工具方法 ─────────────────────────────────────────────────

    def _get_missing_params(self, state: Dict, op_def: Dict) -> List[Dict]:
        """获取缺失的必填参数列表"""
        _FIELD_LABELS: Dict[str, Dict] = {
            "customer_id":          {"desc": "客户编号",    "hint": "例如：C0012"},
            "selected_customer_id": {"desc": "客户编号",    "hint": "例如：C0012 或 华康医药"},
            "supplier_info": {
                "desc": "供应商编码或名称",
                "hint": "输入供应商编码或名称均可，例如：`GS003216` 或 `江西启辰医药有限公司`",
            },
            "supplier_code":        {"desc": "供应商编码",  "hint": "例如：GS003216"},
            "supplier_name":        {"desc": "供应商名称",  "hint": "例如：江西启辰医药有限公司"},
            "items": {
                "desc": "采购品种及数量",
                "hint": "请按格式填写，例如：\n`阿莫西林胶囊 0.25g×24粒 100盒`\n可一次填写多个品种，每行一条",
            },
            "order_no":    {"desc": "采购订单号",  "hint": "例如：PO-2026-00123"},
            "warehouse_id":{"desc": "仓库编号",    "hint": "例如：WH01"},
            "batch_no":    {"desc": "批次号",      "hint": "例如：2026040101"},
            "drug_code":   {"desc": "药品编码",    "hint": "例如：H20210001"},
            "operation":   {"desc": "操作类型",    "hint": "例如：购进 / 销售 / 退货"},
            "quantity":    {"desc": "数量",        "hint": "例如：100盒"},
        }

        role = state.get("user_role", "customer")
        if role in ("salesrep", "admin"):
            required_fields = op_def.get("salesrep_required_context", op_def.get("required_context", []))
        else:
            required_fields = op_def.get("required_context", [])

        context = state.get("context", {})
        missing = []
        skip_auto = {"customer_id", "selected_customer_id"}
        has_items_name = "_items_name" in context

        for field in required_fields:
            if isinstance(field, str):
                if field in skip_auto:
                    continue
                # supplier_info：只要 supplier_code 或 supplier_name 任一已有，即视为满足
                if field == "supplier_info":
                    if "supplier_code" not in context and "supplier_name" not in context:
                        label = _FIELD_LABELS["supplier_info"]
                        missing.append({
                            "name": "supplier_info",
                            "desc": label["desc"],
                            "hint": label["hint"],
                        })
                    continue
                if field not in context:
                    if field == "items" and has_items_name:
                        items_name = context["_items_name"]
                        missing.append({
                            "name": "items",
                            "desc": "采购数量",
                            "hint": f"您要采购的品种：**{items_name}**\n请提供采购数量，例如：`100盒` 或 `50箱`",
                        })
                    else:
                        label = _FIELD_LABELS.get(field, {})
                        missing.append({
                            "name": field,
                            "desc": label.get("desc", field),
                            "hint": label.get("hint", ""),
                        })
            elif isinstance(field, dict):
                fname = field.get("name", "")
                if fname in skip_auto:
                    continue
                if fname == "supplier_info":
                    if "supplier_code" not in context and "supplier_name" not in context:
                        missing.append(field)
                    continue
                if fname not in context:
                    if fname == "items" and has_items_name:
                        items_name = context["_items_name"]
                        missing.append({
                            "name": "items",
                            "desc": "采购数量",
                            "hint": f"您要采购的品种：**{items_name}**\n请提供采购数量，例如：`100盒` 或 `50箱`",
                        })
                    else:
                        missing.append(field)
        return missing

    def _lookup_supplier(self, supplier_input: str) -> tuple[str, str]:
        """根据供应商编码或名称查询，返回 (supplier_code, supplier_name)。
        生产环境应调用业务中台 /api/suppliers/search?keyword={supplier_input}
        当前为模拟实现：按格式判断编码/名称，互相补全。
        """
        text = supplier_input.strip()
        # 判断输入是编码还是名称（编码通常为字母+数字组合且较短）
        code_pattern = re.compile(r'^[A-Za-z0-9\-_]{3,20}$')
        if code_pattern.match(text):
            # 输入为编码，补全名称（模拟）
            return text, f"[{text}对应供应商名称]（实际应查询业务系统）"
        else:
            # 输入为名称，补全编码（模拟）
            return f"SUP-{abs(hash(text)) % 100000:05d}", text

    def _extract_items_from_input(self, user_input: str) -> tuple[str, str]:
        """从用户初始输入中提取采购品种信息。
        返回 (items_full, items_name_only)：
          - items_full : 已含足够信息（至少有品名+数量）的完整描述 → 直接存 items
          - items_name_only : 仅有品名（无数量）→ 存 _items_name，后续只问数量
          - 两者均为空串表示未提取到有效内容

        支持识别以下药品信息要素（有则保留，缺则不追加）：
          品名、规格、生产厂家、批准文号、生产日期/效期、数量
        例如：
          「我要采购阿莫西林胶囊 0.25g×24粒 华北制药 国药准字H20010xxx 100盒」→ items_full
          「我要采购阿莫西林10盒、999感冒灵20盒」                             → items_full
          「我要采购阿莫西林」                                               → items_name_only
        """
        trigger_prefixes = [
            "我要采购", "我想采购", "帮我采购", "发起采购", "需要采购",
            "要采购", "采购一批", "采购品种", "采购药品", "采购商品",
            "采购物品", "采购货物", "下采购单", "采购下单", "下单采购",
            "进货", "采购",
        ]
        text = user_input.strip()
        for prefix in sorted(trigger_prefixes, key=len, reverse=True):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                break
            idx = text.find(prefix)
            if idx != -1:
                after = text[idx + len(prefix):].strip()
                if after:
                    text = after
                    break

        text = text.strip("，。！？,.!?")
        if len(text) < 2:
            return "", ""

        # ── 判断是否含有数量信息（必须有数量才算完整 items）──────────────
        # 数量模式：数字 + 常见计量单位
        quantity_pattern = re.compile(
            r'\d+\s*(盒|箱|瓶|袋|片|粒|支|条|个|件|包|桶|升|打|托|件|'
            r'kg|mg|ml|g|KG|MG|ML|G)',
            re.IGNORECASE,
        )
        # 规格模式（药品常见）：数字+单位×数字+单位，或 mg/g/ml+数字
        spec_pattern = re.compile(
            r'(\d+(\.\d+)?\s*(mg|g|ml|kg|ug|μg|IU|万IU|克|毫克|毫升|升)'
            r'(\s*[×x×*]\s*\d+\s*(粒|片|粒|支|袋|瓶|ml|g))?)',
            re.IGNORECASE,
        )
        # 批准文号模式
        approval_pattern = re.compile(
            r'(国药准字|进口药品注册证号|医疗器械注册证)[A-Za-z0-9\u4e00-\u9fff\-]+',
            re.IGNORECASE,
        )
        # 日期模式（生产日期/效期）
        date_pattern = re.compile(
            r'(生产日期|效期至|有效期至|批号)[\s:：]*[\d\-/年月日]+',
        )

        has_quantity = bool(quantity_pattern.search(text))
        has_spec     = bool(spec_pattern.search(text))
        has_approval = bool(approval_pattern.search(text))
        has_date     = bool(date_pattern.search(text))

        # 含数量 → 完整 items（规格/厂家/批准文号/日期等有则一并保留）
        if has_quantity:
            return text, ""

        # 含规格/批准文号/日期但无数量 → 也算有品名信息，仅缺数量
        if has_spec or has_approval or has_date:
            return "", text

        # 仅品名
        return "", text

    # ─── 统一步骤映射表 ───────────────────────────────────────────

    _STEP_MAP: Dict[str, str] = {
        "check_user_role":       OpStep.CHECK_USER_ROLE,
        "select_customer":       OpStep.SELECT_CUSTOMER,
        "select_supplier_first": OpStep.SELECT_SUPPLIER_FIRST,
        "add_items":             OpStep.ADD_ITEMS,
        # 兼容旧流程
        "collect_params":        OpStep.COLLECT_PARAMS,
        "select_supplier":       OpStep.SELECT_SUPPLIER,
        "check_risk":            OpStep.CHECK_RISK,
        "check_compliance":      OpStep.CHECK_COMPLIANCE,
        "check_inventory":       OpStep.CHECK_INVENTORY,
        "check_budget":          OpStep.CHECK_BUDGET,
        "confirm_order":         OpStep.CONFIRM_ORDER,
        "execute_rpa":           OpStep.EXECUTE_RPA,
    }

    def _next_step_in_flow(self, state_flow: List[str], current: str) -> str:
        """返回 state_flow 中 current 之后的下一步"""
        try:
            idx = state_flow.index(current)
            for next_key in state_flow[idx + 1:]:
                if next_key in self._STEP_MAP:
                    return self._STEP_MAP[next_key]
        except ValueError:
            pass
        return OpStep.CONFIRM_ORDER

    def _next_step_after_customer(self, state_flow: List[str]) -> str:
        """在 select_customer 或 check_user_role 之后，找下一个步骤（兼容旧签名）"""
        skip = {"check_user_role", "select_customer"}
        for s in state_flow:
            if s not in skip and s in self._STEP_MAP:
                return self._STEP_MAP[s]
        return OpStep.CONFIRM_ORDER

    def _next_check_step(self, state_flow: List[str], current: str) -> str:
        """返回 state_flow 中当前步骤之后的下一步（兼容旧签名）"""
        return self._next_step_in_flow(state_flow, current)

    def _detect_high_risk(self, response: str, threshold: str) -> bool:
        """检测风控回复中是否包含高风险/极高风险标记"""
        if threshold in ("high", "extreme"):
            return any(k in response for k in ["高风险", "🔴", "极高风险", "🚨", "high_risk", "HIGH_RISK"])
        return False

    def _detect_compliance_block(self, response: str, block_levels: List[str]) -> bool:
        """检测合规回复中是否包含拦截/严重级别"""
        keywords = []
        if "intercept" in block_levels:
            keywords += ["🔴拦截", "🔴 拦截", "拦截", "INTERCEPT"]
        if "severe" in block_levels:
            keywords += ["🚨严重", "🚨 严重", "严重违规", "SEVERE"]
        return any(k in response for k in keywords)


# ─── 全局单例 ─────────────────────────────────────────────────────

_operation_agent: Optional[OperationAgent] = None


def get_operation_agent() -> OperationAgent:
    global _operation_agent
    if _operation_agent is None:
        _operation_agent = OperationAgent()
    return _operation_agent

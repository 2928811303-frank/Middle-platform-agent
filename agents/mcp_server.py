"""MCP (Model Context Protocol) 服务支持层

实现目标：
  1. 将 top-ai 的技能库、RAG知识库、RPA调度等能力
     以 MCP 标准协议暴露，供外部 LLM Client（如 Claude Desktop / Cursor 等）调用
  2. 支持 MCP Tool 注册与发现（tools/list）
  3. 支持 MCP Tool 调用（tools/call）
  4. 支持 MCP Resource 读取（resources/read）- 知识库文档
  5. 支持 MCP Prompt 获取（prompts/get）- 提示词库
  6. 基于 HTTP/SSE 传输（兼容标准 MCP 传输层）

参考：https://spec.modelcontextprotocol.io/specification/
"""

import json
import uuid
import asyncio
from typing import Any, Dict, List, Optional
from datetime import datetime
from loguru import logger
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel


router = APIRouter(prefix="/mcp", tags=["MCP协议"])


# ─── MCP 协议数据结构 ────────────────────────────────────────────

class MCPRequest(BaseModel):
    """MCP JSON-RPC 2.0 请求"""
    jsonrpc: str = "2.0"
    id: Optional[Any] = None
    method: str
    params: Optional[Dict[str, Any]] = None


class MCPResponse(BaseModel):
    """MCP JSON-RPC 2.0 响应"""
    jsonrpc: str = "2.0"
    id: Optional[Any] = None
    result: Optional[Any] = None
    error: Optional[Dict[str, Any]] = None


class MCPError:
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    # MCP 自定义错误码
    TOOL_NOT_FOUND = -32000
    RESOURCE_NOT_FOUND = -32001
    PROMPT_NOT_FOUND = -32002


def mcp_error(code: int, message: str, data: Any = None) -> dict:
    err = {"code": code, "message": message}
    if data:
        err["data"] = data
    return err


def mcp_ok(request_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


# ─── MCP 工具定义 ───────────────────────────────────────────────

def _build_mcp_tools() -> List[dict]:
    """将 top-ai 技能库中的技能转换为 MCP Tool 格式"""
    from agents.skills_manager import get_skill_registry
    registry = get_skill_registry()
    all_skills = registry.list_skills(enabled_only=True)

    tools = []
    for skill in all_skills:
        # 构建 input schema
        properties = {}
        for field_name, field_type in skill.input_schema.items():
            type_map = {
                "string": "string", "integer": "integer", "number": "number",
                "boolean": "boolean", "list": "array", "object": "object"
            }
            properties[field_name] = {"type": type_map.get(field_type, "string")}

        tools.append({
            "name": f"skill_{skill.skill_id}",
            "description": f"[{skill.industry}] {skill.description}",
            "inputSchema": {
                "type": "object",
                "properties": properties,
            }
        })

    # 追加内置 top-ai 工具
    tools.extend([
        {
            "name": "rag_search",
            "description": "在 top-ai 知识库中检索相关文档片段",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索查询"},
                    "category": {"type": "string", "description": "知识分类：compliance/drug_info/supply_chain/business"},
                    "top_k": {"type": "integer", "description": "返回结果数，默认5"},
                },
                "required": ["query"]
            }
        },
        {
            "name": "rpa_task_create",
            "description": "创建并提交 RPA 自动化任务（调用 top-rpa api_server）",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_type": {"type": "string", "description": "RPA任务类型，如 create_purchase_order / query_supplier_cert 等"},
                    "params":    {"type": "object", "description": "任务参数，与流程输入参数对应"},
                    "priority":  {"type": "integer", "description": "优先级1-10，默认5"},
                    "triggered_by": {"type": "string", "description": "触发来源标识，默认 mcp_client"},
                },
                "required": ["task_type"]
            }
        },
        {
            "name": "operation_execute",
            "description": "发起业务操作（采购下单/入库录入等），自动触发多 Agent 前置检查 + RPA 执行",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "description": "操作类型，如 create_purchase_order / input_warehouse_in"},
                    "user_input": {"type": "string", "description": "用户的自然语言操作描述"},
                    "session_id": {"type": "string", "description": "会话ID（用于多轮对话状态保持）"},
                    "user_info":  {
                        "type": "object",
                        "description": "用户身份信息：{role: customer|salesrep|admin, user_id, customer_id}",
                    },
                    "context":   {"type": "object", "description": "额外的业务上下文参数（可选）"},
                },
                "required": ["user_input"]
            }
        },
        {
            "name": "agent_dispatch",
            "description": "向 top-ai 智能体协调器发送任务请求",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "用户需求描述"},
                    "target_agent": {"type": "string", "description": "目标智能体名称（可选）"},
                    "tenant_id": {"type": "string", "description": "租户ID（可选）"},
                },
                "required": ["user_input"]
            }
        },
        # ── 采购分析专用 MCP 工具 ──
        {
            "name": "purchase_analysis_full_report",
            "description": (
                "【采购分析场景】对上半年采购订单数据进行完整分析并预测下半年需求，"
                "一次性输出：汇总统计 / 月度趋势 / 异常识别 / 供应商评级 / 商品预测 / 补货计划"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "orders": {
                        "type": "array",
                        "description": (
                            "上半年采购订单列表，每条需包含字段："
                            "order_id, sku_id, sku_name, category, supplier_id, "
                            "quantity, unit_price, order_date(YYYY-MM-DD), is_urgent(bool)"
                        ),
                    },
                    "current_stock": {
                        "type": "array",
                        "description": "当前库存，每条含 sku_id/sku_name/stock_qty/unit_cost/lead_time_days（可选）",
                    },
                    "suppliers": {
                        "type": "array",
                        "description": (
                            "供应商绩效数据，每条含 supplier_id/supplier_name/"
                            "delivery_rate/quality_rate/price_deviation/complaint_count/order_count（可选）"
                        ),
                    },
                    "seasonal_index": {
                        "type": "object",
                        "description": '各月季节指数（可选），如 {"7": 0.9, "10": 1.2, "11": 1.3, "12": 1.2}',
                    },
                    "monthly_budget": {
                        "type": "number",
                        "description": "月度采购预算上限（万元），0为不限（可选）",
                    },
                    "company_name": {
                        "type": "string",
                        "description": "公司名称，用于报告标题（可选，默认\"公司\"）",
                    },
                },
                "required": ["orders"],
            },
        },
        {
            "name": "purchase_aggregate",
            "description": "【采购分析】对上半年采购订单按指定维度汇总统计（月/品类/供应商/SKU）",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "orders": {"type": "array", "description": "采购订单列表"},
                    "group_by": {
                        "type": "string",
                        "description": "聚合维度：month/category/supplier/sku",
                        "enum": ["month", "category", "supplier", "sku"],
                    },
                },
                "required": ["orders"],
            },
        },
        {
            "name": "purchase_forecast",
            "description": "【采购分析】基于上半年SKU历史数据预测下半年7-12月需求量（加权移动平均+季节调整）",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sku_history": {
                        "type": "array",
                        "description": "SKU历史采购记录，每条含 sku_id/sku_name/month/quantity",
                    },
                    "seasonal_index": {
                        "type": "object",
                        "description": '月季节指数，如 {"7": 0.9, "12": 1.2}（可选）',
                    },
                    "trend_weight": {
                        "type": "number",
                        "description": "趋势权重0-1，默认0.6",
                    },
                },
                "required": ["sku_history"],
            },
        },
        {
            "name": "purchase_anomaly_detect",
            "description": "【采购分析】识别上半年采购中的价格异常、超量采购、紧急采购集中等异常订单",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "orders": {"type": "array", "description": "采购订单列表"},
                    "price_deviation_pct": {"type": "number", "description": "价格偏差告警阈值%，默认20"},
                    "overstock_days": {"type": "integer", "description": "超量天数阈值，默认90天"},
                },
                "required": ["orders"],
            },
        },
        {
            "name": "purchase_replenishment",
            "description": "【采购分析】根据需求预测和当前库存生成下半年分月补货计划与预算分配",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "demand_forecast": {
                        "type": "array",
                        "description": "需求预测数据，每条含 sku_id/sku_name/month/forecast_qty",
                    },
                    "current_stock": {
                        "type": "array",
                        "description": "当前库存列表，含 sku_id/stock_qty/unit_cost/lead_time_days",
                    },
                    "safety_stock_days": {"type": "integer", "description": "安全库存天数，默认15"},
                    "monthly_budget": {"type": "number", "description": "月度预算上限（万元），0为不限"},
                },
                "required": ["demand_forecast", "current_stock"],
            },
        },
        {
            "name": "purchase_get_prompt",
            "description": "【采购分析】获取指定采购分析提示词模板（支持变量渲染），供外部 LLM 调用",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt_id": {
                        "type": "string",
                        "description": (
                            "提示词ID，可选值：\n"
                            "- agent_data_analysis_system（数据分析Agent系统提示词，别名：purchase_h1_analysis_system）\n"
                            "- purchase_h1_order_analysis（采购单分析框架）\n"
                            "- purchase_goods_forecast（需求预测CoT）\n"
                            "- purchase_replenishment_plan（补货计划生成）\n"
                            "- purchase_supplier_performance（供应商绩效评估）"
                        ),
                    },
                    "variables": {
                        "type": "object",
                        "description": "提示词变量，如 {\"company_name\": \"XX医药\", \"analyst_name\": \"张三\"}（可选）",
                    },
                },
                "required": ["prompt_id"],
            },
        },
    ])
    return tools


def _build_mcp_resources() -> List[dict]:
    """将 RAG 知识库暴露为 MCP Resources"""
    return [
        {
            "uri": "topai://rag/compliance",
            "name": "合规知识库",
            "description": "医药GSP合规、法规、质量标准等文档",
            "mimeType": "text/plain",
        },
        {
            "uri": "topai://rag/drug_info",
            "name": "药品信息库",
            "description": "药品说明书、剂量信息、效期规范等",
            "mimeType": "text/plain",
        },
        {
            "uri": "topai://rag/supply_chain",
            "name": "供应链知识库",
            "description": "采购流程、仓储管理、物流规范等",
            "mimeType": "text/plain",
        },
        {
            "uri": "topai://rag/business",
            "name": "业务知识库",
            "description": "对账规则、审批流程、业务标准等",
            "mimeType": "text/plain",
        },
        {
            "uri": "topai://agents/list",
            "name": "智能体列表",
            "description": "当前可用智能体及其描述",
            "mimeType": "application/json",
        },
        {
            "uri": "topai://skills/list",
            "name": "技能列表",
            "description": "当前注册的所有技能",
            "mimeType": "application/json",
        },
    ]


def _build_mcp_prompts() -> List[dict]:
    """将提示词库暴露为 MCP Prompts"""
    from agents.prompt_library import get_prompt_library
    lib = get_prompt_library()
    all_prompts = lib.list_prompts(enabled_only=True)

    mcp_prompts = []
    for p in all_prompts:
        args = [{"name": v, "description": f"变量: {v}", "required": False} for v in p.variables]
        mcp_prompts.append({
            "name": p.prompt_id,
            "description": p.description or p.name,
            "arguments": args,
        })
    return mcp_prompts


# ─── MCP 方法分发器 ─────────────────────────────────────────────

async def _handle_initialize(params: dict) -> dict:
    """MCP initialize 握手"""
    return {
        "protocolVersion": "2024-11-05",
        "capabilities": {
            "tools": {"listChanged": True},
            "resources": {"subscribe": False, "listChanged": False},
            "prompts": {"listChanged": False},
            "logging": {},
        },
        "serverInfo": {
            "name": "top-ai",
            "version": "2.0.0",
            "description": "top-ai 多租户多行业AI智能体平台 MCP Server",
        },
    }


async def _handle_tools_list(params: dict) -> dict:
    return {"tools": _build_mcp_tools()}


async def _handle_tools_call(params: dict) -> dict:
    tool_name: str = params.get("name", "")
    arguments: dict = params.get("arguments", {})

    # ── 技能调用 ──
    if tool_name.startswith("skill_"):
        from agents.skills_manager import get_skill_registry
        skill_id = tool_name[len("skill_"):]
        result = await get_skill_registry().execute(skill_id, arguments)
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
            "isError": not result.get("success", True),
        }

    # ── RAG 检索 ──
    if tool_name == "rag_search":
        from rag.knowledge_base import get_rag_kb
        query = arguments.get("query", "")
        category = arguments.get("category")
        top_k = arguments.get("top_k", 5)
        kb = get_rag_kb()
        text = await kb.search_for_agent(query, category=category, top_k=top_k)
        return {"content": [{"type": "text", "text": text or "未检索到相关知识。"}]}

    # ── RPA 任务 ──
    if tool_name == "rpa_task_create":
        from rpa.scheduler import get_rpa_scheduler, RPATaskType
        scheduler = get_rpa_scheduler()
        task_type_str = arguments.get("task_type", "")
        try:
            task_type = RPATaskType(task_type_str)
        except ValueError:
            return {
                "content": [{"type": "text", "text": f"不支持的 RPA 任务类型: {task_type_str}，可用类型: {[t.value for t in RPATaskType]}"}],
                "isError": True,
            }
        result = await scheduler.create_and_execute(
            task_type=task_type,
            params=arguments.get("params", {}),
            priority=arguments.get("priority", 5),
            triggered_by=arguments.get("triggered_by", "mcp_client"),
        )
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]}

    # ── 业务操作执行 ──
    if tool_name == "operation_execute":
        from agents.operation_agent import get_operation_agent
        agent = get_operation_agent()
        session_id = arguments.get("session_id") or f"mcp_op_{uuid.uuid4().hex[:8]}"
        user_input = arguments.get("user_input", "")
        user_info = arguments.get("user_info", {})
        context = arguments.get("context", {})
        result = await agent.run(
            user_input=user_input,
            session_id=session_id,
            extra_context={"user_info": user_info, "initial_context": context},
        )
        return {
            "content": [{"type": "text", "text": result.get("response", "")}],
            "isError": not result.get("success", True),
        }

    # ── 智能体分派 ──
    if tool_name == "agent_dispatch":
        from agents.coordinator import get_coordinator
        coordinator = get_coordinator()
        result = await coordinator.dispatch(
            user_input=arguments.get("user_input", ""),
            target_agent=arguments.get("target_agent"),
            tenant_id=arguments.get("tenant_id"),
            session_id=f"mcp_{uuid.uuid4().hex[:8]}",
        )
        return {"content": [{"type": "text", "text": result.get("summary", "")}]}

    # ── 采购分析：完整报告（一键分析） ──
    if tool_name == "purchase_analysis_full_report":
        from agents.purchase_analysis_agent import PurchaseAnalysisAgent
        from tools.purchase_data_source import get_datasource_manager

        # 提取 tenant_id（MCP 调用方可通过 _meta.tenant_id 传入）
        tenant_id = arguments.get("_meta", {}).get("tenant_id", "default") if isinstance(arguments.get("_meta"), dict) else "default"
        orders = arguments.get("orders") or []

        # 若调用方没有传 orders，尝试从活跃数据源加载
        if not orders:
            ds_manager = get_datasource_manager()
            dataset = await ds_manager.load_active(tenant_id, agent_name="采购Agent")
            if dataset.is_empty():
                return {
                    "content": [{"type": "text", "text": "当前租户未配置采购数据源，请先通过 POST /purchase/datasource/upload/json 或 /register 注册数据源。"}],
                    "isError": True,
                }
            orders = dataset.orders
            current_stock = arguments.get("current_stock") or dataset.current_stock or None
            suppliers = arguments.get("suppliers") or dataset.suppliers or None
            seasonal_index = arguments.get("seasonal_index") or dataset.seasonal_index or None
        else:
            current_stock = arguments.get("current_stock")
            suppliers = arguments.get("suppliers")
            seasonal_index = arguments.get("seasonal_index")

        agent = PurchaseAnalysisAgent(
            company_name=arguments.get("company_name", "公司"),
            tenant_id=tenant_id,
        )
        result = await agent.analyze_h1_full_report(
            orders=orders,
            current_stock=current_stock,
            suppliers=suppliers,
            seasonal_index=seasonal_index,
            monthly_budget=float(arguments.get("monthly_budget", 0)),
            session_id=f"mcp_{uuid.uuid4().hex[:8]}",
        )
        return {
            "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
            "isError": not result.get("success", True),
        }

    # ── 采购汇总 ──
    if tool_name == "purchase_aggregate":
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        result = toolkit.aggregate_purchase_orders(
            orders=arguments.get("orders", []),
            group_by=arguments.get("group_by", "month"),
        )
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]}

    # ── 商品需求预测 ──
    if tool_name == "purchase_forecast":
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        result = toolkit.forecast_goods_demand(
            sku_history=arguments.get("sku_history", []),
            seasonal_index=arguments.get("seasonal_index"),
            trend_weight=float(arguments.get("trend_weight", 0.6)),
        )
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]}

    # ── 异常采购识别 ──
    if tool_name == "purchase_anomaly_detect":
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        result = toolkit.detect_purchase_anomalies(
            orders=arguments.get("orders", []),
            price_deviation_pct=float(arguments.get("price_deviation_pct", 20.0)),
            overstock_days=int(arguments.get("overstock_days", 90)),
        )
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]}

    # ── 补货计划 ──
    if tool_name == "purchase_replenishment":
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        result = toolkit.generate_replenishment_plan(
            demand_forecast=arguments.get("demand_forecast", []),
            current_stock=arguments.get("current_stock", []),
            safety_stock_days=int(arguments.get("safety_stock_days", 15)),
            monthly_budget=float(arguments.get("monthly_budget", 0)),
        )
        return {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}]}

    # ── 获取采购分析提示词 ──
    if tool_name == "purchase_get_prompt":
        from agents.prompt_library import get_prompt_library
        lib = get_prompt_library()
        prompt_id = arguments.get("prompt_id", "")
        variables = arguments.get("variables", {})
        rendered = lib.render(prompt_id, variables)
        if not rendered:
            raise ValueError(f"提示词不存在: {prompt_id}")
        return {"content": [{"type": "text", "text": rendered}]}

    raise ValueError(f"未知工具: {tool_name}")


async def _handle_resources_list(params: dict) -> dict:
    return {"resources": _build_mcp_resources()}


async def _handle_resources_read(params: dict) -> dict:
    uri: str = params.get("uri", "")

    if uri.startswith("topai://rag/"):
        from rag.knowledge_base import get_rag_kb
        category = uri.split("/")[-1]
        kb = get_rag_kb()
        text = await kb.search_for_agent("", category=category, top_k=10)
        return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": text or "暂无内容"}]}

    if uri == "topai://agents/list":
        from agents.coordinator import get_coordinator
        agents = get_coordinator().list_agents()
        return {"contents": [{"uri": uri, "mimeType": "application/json",
                               "text": json.dumps(agents, ensure_ascii=False, indent=2)}]}

    if uri == "topai://skills/list":
        from agents.skills_manager import get_skill_registry
        skills = [s.to_dict() for s in get_skill_registry().list_skills()]
        return {"contents": [{"uri": uri, "mimeType": "application/json",
                               "text": json.dumps(skills, ensure_ascii=False, indent=2)}]}

    raise ValueError(f"资源不存在: {uri}")


async def _handle_prompts_list(params: dict) -> dict:
    return {"prompts": _build_mcp_prompts()}


async def _handle_prompts_get(params: dict) -> dict:
    from agents.prompt_library import get_prompt_library
    prompt_name = params.get("name", "")
    arguments = params.get("arguments", {})
    lib = get_prompt_library()
    rendered = lib.render(prompt_name, arguments)
    if not rendered:
        raise ValueError(f"提示词不存在: {prompt_name}")
    template = lib.get(prompt_name)
    return {
        "description": template.description if template else "",
        "messages": [{"role": "user", "content": {"type": "text", "text": rendered}}],
    }


# ─── 方法路由表 ─────────────────────────────────────────────────

METHOD_HANDLERS = {
    "initialize": _handle_initialize,
    "tools/list": _handle_tools_list,
    "tools/call": _handle_tools_call,
    "resources/list": _handle_resources_list,
    "resources/read": _handle_resources_read,
    "prompts/list": _handle_prompts_list,
    "prompts/get": _handle_prompts_get,
    "ping": lambda p: {},
    "notifications/initialized": lambda p: None,
}


# ─── FastAPI 路由 ────────────────────────────────────────────────

@router.post("", summary="MCP JSON-RPC 入口")
async def mcp_endpoint(request: Request):
    """统一 MCP 请求处理入口（JSON-RPC 2.0 over HTTP POST）"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"jsonrpc": "2.0", "id": None,
                             "error": mcp_error(MCPError.PARSE_ERROR, "无法解析JSON")})

    # 支持批量请求（JSON-RPC batch）
    if isinstance(body, list):
        responses = []
        for item in body:
            resp = await _process_single_request(item)
            if resp is not None:
                responses.append(resp)
        return JSONResponse(responses)

    resp = await _process_single_request(body)
    if resp is None:
        return JSONResponse({"jsonrpc": "2.0", "id": None, "result": None})
    return JSONResponse(resp)


async def _process_single_request(body: dict) -> Optional[dict]:
    req_id = body.get("id")
    method = body.get("method", "")
    params = body.get("params") or {}

    logger.info(f"[MCP] 请求: method={method}, id={req_id}")

    handler = METHOD_HANDLERS.get(method)
    if not handler:
        return {"jsonrpc": "2.0", "id": req_id,
                "error": mcp_error(MCPError.METHOD_NOT_FOUND, f"方法不存在: {method}")}

    try:
        result = await handler(params) if asyncio.iscoroutinefunction(handler) else handler(params)
        # notification（无id）不需要返回响应
        if req_id is None:
            return None
        return mcp_ok(req_id, result)
    except ValueError as e:
        return {"jsonrpc": "2.0", "id": req_id,
                "error": mcp_error(MCPError.TOOL_NOT_FOUND, str(e))}
    except Exception as e:
        logger.error(f"[MCP] 处理失败 method={method}: {e}")
        return {"jsonrpc": "2.0", "id": req_id,
                "error": mcp_error(MCPError.INTERNAL_ERROR, str(e))}


@router.get("/sse", summary="MCP SSE 传输入口")
async def mcp_sse(request: Request):
    """MCP SSE 传输层（用于支持 SSE 模式的 MCP Client）"""
    session_id = str(uuid.uuid4())
    logger.info(f"[MCP SSE] 新连接: session={session_id}")

    async def event_generator():
        # 发送 endpoint 事件，告知 Client POST 端点
        endpoint_url = str(request.base_url).rstrip("/") + f"/mcp/messages?session={session_id}"
        yield f"event: endpoint\ndata: {endpoint_url}\n\n"

        # 保持连接
        try:
            while True:
                await asyncio.sleep(15)
                yield f": keepalive {datetime.utcnow().isoformat()}\n\n"
        except asyncio.CancelledError:
            logger.info(f"[MCP SSE] 连接断开: session={session_id}")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
    )


@router.get("/info", summary="MCP 服务信息")
async def mcp_info():
    """返回 MCP 服务能力描述"""
    return {
        "server": "top-ai MCP Server",
        "version": "2.0.0",
        "protocol_version": "2024-11-05",
        "transport": ["http_post", "sse"],
        "endpoint": "/mcp",
        "sse_endpoint": "/mcp/sse",
        "capabilities": {
            "tools": len(_build_mcp_tools()),
            "resources": len(_build_mcp_resources()),
            "prompts": "dynamic (from prompt library)",
        },
        "description": "top-ai 多租户AI智能体平台，提供技能调用、知识检索、RPA调度、智能体分派等能力",
    }

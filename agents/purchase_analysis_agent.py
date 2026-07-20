"""数据分析智能体 - 全品类经营分析、采购趋势、需求预测、补货计划、供应商评级

场景定位：
  输入：任意时间范围的采购/库存/销售数据
  输出：
    1. 采购单多维度汇总报告（月度趋势 / 品类分布 / 供应商集中度）
    2. 异常采购识别（价格偏差 / 超量 / 紧急集中）
    3. 供应商绩效评级
    4. 商品需求预测（逐月，支持跨年）
    5. 分月补货计划与预算分配
    6. 库存周转率、动销率、缺货率分析
    7. 经营日报/周报自动生成

调用链路：
  用户输入 → DataAnalysisAgent.run()
    → 提示词库：purchase_h1_analysis_system（系统人设）
    → LLM 规划（决定调用哪些工具）
    → 并行工具调用（purchase_analysis_tools）
      ├── aggregate_purchase_orders  （汇总）
      ├── analyze_purchase_trend     （趋势，支持任意时间范围/跨年）
      ├── detect_purchase_anomalies  （异常）
      ├── evaluate_supplier_h1       （供应商）
      ├── forecast_goods_demand      （预测）
      └── generate_replenishment_plan（补货计划）
    → 工具结果 + CoT提示词 → LLM 二次推理
    → 结构化 AgentResult 返回
"""

import json
from typing import Any, Dict, List, Optional

from loguru import logger

from agents.base_agent import BaseAgent
from agents.prompt_library import get_prompt_library
from models.schemas import SceneType
from tools.purchase_analysis_tools import (
    PURCHASE_ANALYSIS_TOOL_DEFINITIONS,
    get_purchase_analysis_toolkit,
)
from tools.purchase_data_source import get_datasource_manager, PurchaseDataSet


class PurchaseAnalysisAgent(BaseAgent):
    """数据分析智能体（Data-Analysis-Agent）

    继承 BaseAgent：
      - 自动拥有 RAG 检索、记忆管理、并行工具调用、超时保护等能力
      - 通过覆盖 _execute_tool() 将工具调用路由到 PurchaseAnalysisToolkit
      - 系统提示词动态从 PromptLibrary 加载，支持变量渲染
      - 支持任意时间范围（含跨年），不再限制上半年
      - 扩展支持全品类经营分析：库存周转、动销率、客户分层、毛利分析
    """

    def __init__(
        self,
        company_name: str = "公司",
        analyst_name: str = "采购分析师",
        analysis_period: str = "",     # 空字符串 = 动态从数据推导，不硬编码
        data_source: str = "ERP采购系统",
        tenant_id: str = "default",
    ):
        super().__init__()
        self._company_name = company_name
        self._analyst_name = analyst_name
        self._analysis_period = analysis_period
        self._data_source = data_source
        self._tenant_id = tenant_id
        # 直接引用采购分析工具集（覆盖 BaseAgent 的 pharma toolkit）
        self._purchase_toolkit = get_purchase_analysis_toolkit()
        self._prompt_lib = get_prompt_library()

    # ─── 抽象属性实现 ────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "数据分析Agent"

    @property
    def description(self) -> str:
        return "负责全品类经营分析、采购数据多维度分析、供应商评级、需求预测与补货计划，支持任意时间范围"

    @property
    def default_scene(self) -> SceneType:
        return SceneType.COMPLEX_REASONING

    @property
    def rag_categories(self) -> List[str]:
        return ["supply_chain"]

    @property
    def available_tools(self) -> List[Dict[str, Any]]:
        """返回采购分析专属工具定义（OpenAI Function Calling 格式）"""
        return PURCHASE_ANALYSIS_TOOL_DEFINITIONS

    @property
    def system_prompt(self) -> str:
        """从提示词库动态加载系统提示词，支持公司/分析师等变量"""
        rendered = self._prompt_lib.render(
            "purchase_h1_analysis_system",
            variables={
                "company_name": self._company_name,
                "analysis_period": self._analysis_period,
                "data_source": self._data_source,
                "analyst_name": self._analyst_name,
            },
        )
        # 如果提示词库中未找到，使用内嵌默认值
        return rendered or self._default_system_prompt()

    def _default_system_prompt(self) -> str:
        return (
            f"你是{self._company_name}的AI数据分析专家（数据分析Agent / Data-Analysis-Agent），"
            f"专门负责医药商业全品类经营数据分析，支持采购、库存、销售多维度分析与业务预测。\n\n"
            "## 分析能力\n"
            "1. **采购分析**：采购单汇总（月度/品类/供应商维度）、趋势识别、异常采购识别\n"
            "2. **供应商评级**：综合绩效评估（准时率/合格率/价格稳定性），输出A/B/C/D评级\n"
            "3. **需求预测**：商品需求预测（加权移动平均+季节调整），支持任意时间范围\n"
            "4. **补货计划**：分月补货计划生成与预算分配\n"
            "5. **经营分析**：库存周转率、动销率、缺货率、客户分层、毛利分析\n"
            "6. **经营报表**：日报/周报/月报自动生成\n\n"
            "请基于真实数据进行分析，预测结论需给出置信度，建议具体可执行。"
        )

    # ─── 工具执行覆盖：路由到采购分析工具集 ─────────────────────

    async def _execute_tool(self, tool_name: str, tool_args: Dict[str, Any]):
        """覆盖 BaseAgent._execute_tool，将调用路由到 PurchaseAnalysisToolkit"""
        import time
        import asyncio
        from models.schemas import ToolCallResult

        start = time.time()
        try:
            loop = asyncio.get_running_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None, self._purchase_toolkit.execute_tool, tool_name, tool_args
                ),
                timeout=15,  # 分析工具允许更长超时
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
            from models.schemas import ToolCallResult
            return ToolCallResult(
                tool=tool_name, args=tool_args,
                success=False, error=f"工具 {tool_name} 执行超时",
                elapsed_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            logger.error(f"[{self.name}] 工具异常: {tool_name}, err={e}")
            from models.schemas import ToolCallResult
            return ToolCallResult(
                tool=tool_name, args=tool_args,
                success=False, error=str(e),
                elapsed_ms=(time.time() - start) * 1000,
            )

    # ─── 业务快捷入口 ─────────────────────────────────────────────

    async def run(
        self,
        user_input: str,
        session_id: str = "default",
        **kwargs,
    ) -> Dict[str, Any]:
        """覆盖 BaseAgent.run：检测采购分析意图后从动态数据源加载数据并执行分析"""
        is_analysis_request = any(kw in user_input for kw in _ANALYSIS_KEYWORDS)

        if is_analysis_request:
            # 从动态数据源管理器加载当前租户的活跃数据源
            manager = get_datasource_manager()
            dataset: PurchaseDataSet = await manager.load_active(self._tenant_id, agent_name=self.name)

            if dataset.is_empty():
                # 没有配置数据源时，给出明确引导而非使用假数据
                return {
                    "response": (
                        "## 采购分析\n\n"
                        "当前租户尚未配置采购数据源，无法执行分析。\n\n"
                        "**请先通过以下任一方式注册数据源：**\n\n"
                        "**方式一：直接上传 JSON 数据**\n"
                        "```\nPOST /purchase/datasource/upload/json\n```\n"
                        "Body 包含 `orders`（采购订单列表）、`current_stock`（可选）、`suppliers`（可选）\n\n"
                        "**方式二：上传 CSV 文件**\n"
                        "1. `POST /purchase/datasource/upload/csv` 上传订单/库存/供应商 CSV 文件\n"
                        "2. `POST /purchase/datasource/register` 注册 `ds_type=csv_file` 数据源\n\n"
                        "**方式三：对接 ERP 系统**\n"
                        "```\nPOST /purchase/datasource/register\n```\n"
                        "Body 包含 `ds_type=erp_http` 和 `erp.base_url`、`erp.headers`（Token）等\n\n"
                        "注册完成后重新发送分析请求即可。"
                    ),
                    "success": False,
                    "error": "no_datasource",
                    "data_source": "无",
                }

            logger.info(
                f"[{self.name}] 检测到采购分析意图，加载数据源: "
                f"{dataset.source_name}({dataset.source_type}), orders={dataset.row_count}"
            )

            result = await self.analyze_h1_full_report(
                orders=dataset.orders,
                current_stock=dataset.current_stock or None,
                suppliers=dataset.suppliers or None,
                seasonal_index=dataset.seasonal_index or None,
                session_id=session_id,
            )
            return {
                "response": result.get("llm_report", ""),
                "success": result.get("success", False),
                "analysis_results": result.get("analysis_results", {}),
                "response_time_ms": result.get("response_time_ms", 0),
                "data_source": f"{dataset.source_name}（{dataset.source_type}，共 {dataset.row_count} 条订单）",
            }

        # 非分析意图 → 走父类普通对话路径
        return await super().run(user_input=user_input, session_id=session_id, **kwargs)

    async def analyze_h1_full_report(
        self,
        orders: List[Dict[str, Any]],
        current_stock: Optional[List[Dict[str, Any]]] = None,
        suppliers: Optional[List[Dict[str, Any]]] = None,
        seasonal_index: Optional[Dict[str, float]] = None,
        monthly_budget: float = 0,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        """一键执行上半年完整分析流程

        按顺序执行：
          1. 采购单汇总（月度维度）
          2. 月度趋势分析
          3. 品类汇总
          4. 异常采购识别
          5. 供应商绩效评估（如有供应商数据）
          6. 商品需求预测
          7. 补货计划生成（如有库存数据）
          8. LLM 综合报告生成
        """
        import asyncio
        toolkit = self._purchase_toolkit

        if not orders:
            raise ValueError(
                "orders 不能为空。请先通过 POST /purchase/datasource/upload/json 或 "
                "/register 注册数据源，然后重试。"
            )

        logger.info(f"[{self.name}] 开始上半年完整分析，订单数={len(orders)}")

        # ── 并行执行基础分析工具 ──
        monthly_data_raw = _extract_monthly_amounts(orders)
        sku_history = _extract_sku_history(orders)

        loop = asyncio.get_running_loop()
        tasks = {
            "aggregate_month": loop.run_in_executor(
                None, toolkit.aggregate_purchase_orders, orders, "month"
            ),
            "aggregate_category": loop.run_in_executor(
                None, toolkit.aggregate_purchase_orders, orders, "category"
            ),
            "trend": loop.run_in_executor(
                None, toolkit.analyze_purchase_trend, monthly_data_raw, None
            ),
            "anomaly": loop.run_in_executor(
                None, toolkit.detect_purchase_anomalies, orders, 20.0, 90
            ),
            "forecast": loop.run_in_executor(
                None, toolkit.forecast_goods_demand, sku_history, seasonal_index, 0.6
            ),
        }

        results = {}
        gathered = await asyncio.gather(*tasks.values(), return_exceptions=True)
        for key, res in zip(tasks.keys(), gathered):
            if isinstance(res, Exception):
                logger.warning(f"[{self.name}] 分析步骤 {key} 失败: {res}")
                results[key] = {"status": "error", "message": str(res)}
            else:
                results[key] = res

        # ── 供应商评估（可选）──
        if suppliers:
            try:
                results["supplier_eval"] = await loop.run_in_executor(
                    None, toolkit.evaluate_supplier_h1, suppliers, None
                )
            except Exception as e:
                results["supplier_eval"] = {"status": "error", "message": str(e)}

        # ── 补货计划（可选）──
        if current_stock and results.get("forecast", {}).get("status") == "ok":
            # 展开预测数据为 [{"sku_id":..., "month":7, "forecast_qty":...}, ...]
            flat_forecast = []
            for fc in results["forecast"].get("forecasts", []):
                for month_str, qty in fc.get("forecast", {}).items():
                    flat_forecast.append({
                        "sku_id": fc["sku_id"],
                        "sku_name": fc["sku_name"],
                        "month": int(month_str.replace("月", "")),
                        "forecast_qty": qty,
                    })
            try:
                results["replenishment"] = await loop.run_in_executor(
                    None,
                    toolkit.generate_replenishment_plan,
                    flat_forecast, current_stock, 15, monthly_budget,
                )
            except Exception as e:
                results["replenishment"] = {"status": "error", "message": str(e)}

        # ── 用 LLM 生成综合报告 ──
        analysis_summary = _format_analysis_for_llm(results)
        forecast_prompt = self._prompt_lib.render(
            "purchase_goods_forecast",
            variables={
                "h1_purchase_data": json.dumps(sku_history[:20], ensure_ascii=False),
                "seasonal_factors": "医药行业：Q3为相对平淡季，Q4为采购旺季（年度备货）",
                "market_trends": "整体价格平稳，部分原料药受供应链影响存在波动",
                "special_events": "无重大突发事件",
                "peak_months": "10月、11月、12月",
                "off_peak_months": "7月、8月",
            },
        ) or ""

        llm_input = (
            f"以下是上半年采购数据的分析结果，请综合生成完整的采购分析报告：\n\n"
            f"{analysis_summary}\n\n"
            f"---\n\n{forecast_prompt}"
        )

        llm_result = await self.run(
            user_input=llm_input,
            session_id=session_id,
            scene=SceneType.COMPLEX_REASONING,
        )

        return {
            "analysis_results": results,
            "llm_report": llm_result.get("response", ""),
            "agent": self.name,
            "success": llm_result.get("success", False),
            "response_time_ms": llm_result.get("response_time_ms", 0),
        }


# ─── 工具函数（数据格式转换）────────────────────────────────────

def _extract_monthly_amounts(orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """从订单列表提取月度金额汇总"""
    month_map: Dict[int, float] = {}
    for o in orders:
        raw = o.get("order_date", "")
        try:
            from datetime import datetime
            m = datetime.strptime(raw[:10], "%Y-%m-%d").month
        except Exception:
            continue
        amt = float(o.get("quantity", 0)) * float(o.get("unit_price", 0))
        month_map[m] = month_map.get(m, 0) + amt

    return [
        {"month": m, "total_amount": round(amt, 2), "order_count": 0}
        for m, amt in sorted(month_map.items())
    ]


def _extract_sku_history(orders: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """从订单列表提取 SKU 月度采购量"""
    from collections import defaultdict
    from datetime import datetime

    sku_month: Dict = defaultdict(lambda: defaultdict(float))
    sku_names: Dict[str, str] = {}

    for o in orders:
        sid = o.get("sku_id", "")
        name = o.get("sku_name", sid)
        raw = o.get("order_date", "")
        qty = float(o.get("quantity", 0))
        try:
            m = datetime.strptime(raw[:10], "%Y-%m-%d").month
        except Exception:
            continue
        sku_month[sid][m] += qty
        sku_names[sid] = name

    records = []
    for sid, months in sku_month.items():
        for m, qty in months.items():
            records.append({
                "sku_id": sid,
                "sku_name": sku_names[sid],
                "month": m,
                "quantity": round(qty, 0),
            })
    return records



# ── 用于意图匹配的关键词 ──
_ANALYSIS_KEYWORDS = [
    "上半年", "下半年", "全年", "年度",
    "采购分析", "采购报告", "采购汇总", "采购趋势",
    "商品预测", "需求预测", "补货计划", "供应商评估", "供应商绩效",
    "异常采购", "采购数据", "品类分析",
]


def _format_analysis_for_llm(results: Dict[str, Any]) -> str:
    """将分析结果格式化为 LLM 可读文本"""
    parts = []

    agg = results.get("aggregate_month", {})
    if agg.get("status") == "ok":
        ov = agg["overview"]
        parts.append(
            f"## 采购总览\n"
            f"- 上半年总金额：{ov.get('total_amount', 0):,.2f} 元\n"
            f"- 订单总数：{ov.get('total_orders', 0)} 笔\n"
            f"- 供应商数：{ov.get('unique_suppliers', 0)} 家\n"
            f"- SKU种数：{ov.get('unique_skus', 0)} 种"
        )

    trend = results.get("trend", {})
    if trend.get("status") == "ok":
        parts.append(
            f"## 月度趋势\n"
            f"- 整体趋势：{trend.get('trend_direction', '')}\n"
            f"- 峰值月份：{trend.get('peak_month', '')}月\n"
            f"- 谷值月份：{trend.get('valley_month', '')}月\n"
            f"- 月均金额：{trend.get('avg_monthly', 0):,.2f} 元"
        )

    anomaly = results.get("anomaly", {})
    if anomaly.get("status") == "ok":
        s = anomaly["summary"]
        parts.append(
            f"## 异常采购\n"
            f"- 价格异常订单：{s.get('price_anomaly_count', 0)} 笔\n"
            f"- 超量采购订单：{s.get('overstock_anomaly_count', 0)} 笔\n"
            f"- 紧急采购比例：{s.get('urgent_pct', 0):.1f}%"
        )

    forecast = results.get("forecast", {})
    if forecast.get("status") == "ok":
        parts.append(
            f"## 需求预测\n"
            f"- 已预测SKU数：{forecast.get('total_skus', 0)} 种\n"
            f"- 预测方法：{forecast.get('method', '')}"
        )

    replenish = results.get("replenishment", {})
    if replenish.get("status") == "ok":
        parts.append(
            f"## 补货计划\n"
            f"- 补货计划条数：{replenish.get('total_plan_items', 0)} 条\n"
            f"- 预估总金额：{replenish.get('total_est_cost_wan', 0):.2f} 万元"
        )

    supplier = results.get("supplier_eval", {})
    if supplier.get("status") == "ok":
        dist = supplier.get("grade_distribution", {})
        parts.append(
            f"## 供应商评级\n"
            f"- 评估供应商数：{supplier.get('total_suppliers', 0)} 家\n"
            f"- A级：{dist.get('A', 0)} 家 | B级：{dist.get('B', 0)} 家 | "
            f"C级：{dist.get('C', 0)} 家 | D级：{dist.get('D', 0)} 家"
        )

    return "\n\n".join(parts) if parts else "（暂无汇总数据）"

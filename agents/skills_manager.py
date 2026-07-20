"""技能(Skills)管理系统 - 供智能体动态调用的技能库

技能 = 可注册、可发现、可执行的原子能力单元
设计目标：
  1. 技能注册：代码注册 + 持久化配置双渠道
  2. 技能发现：按关键词 / 行业 / 标签检索可用技能
  3. 技能执行：统一入口，参数校验 + 结果标准化
  4. 技能权限：按租户 / 角色控制可访问技能
"""

import json
import os
import asyncio
import httpx
from typing import Any, Dict, List, Optional, Callable
from datetime import datetime
from loguru import logger


_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SKILLS_CONFIG_FILE = os.path.join(_DATA_DIR, "skills_config.json")


# ─── 技能元数据模型 ─────────────────────────────────────────────

class SkillMeta:
    """技能元数据描述"""

    def __init__(
        self,
        skill_id: str,
        name: str,
        description: str,
        industry: str = "通用",           # 行业标签：通用/医药/电商/物流/财务/运营
        tags: Optional[List[str]] = None,  # 自定义标签
        input_schema: Optional[Dict] = None,  # 入参 JSON Schema
        output_schema: Optional[Dict] = None, # 出参 JSON Schema
        requires_rpa: bool = False,        # 是否需要 RPA 执行
        requires_http: bool = False,       # 是否需要 HTTP 外部调用
        allowed_roles: Optional[List[str]] = None,  # 可使用此技能的角色列表
        enabled: bool = True,
    ):
        self.skill_id = skill_id
        self.name = name
        self.description = description
        self.industry = industry
        self.tags = tags or []
        self.input_schema = input_schema or {}
        self.output_schema = output_schema or {}
        self.requires_rpa = requires_rpa
        self.requires_http = requires_http
        self.allowed_roles = allowed_roles or ["admin", "user"]
        self.enabled = enabled
        self.created_at = datetime.utcnow().isoformat()

    def to_dict(self) -> dict:
        return {
            "skill_id": self.skill_id,
            "name": self.name,
            "description": self.description,
            "industry": self.industry,
            "tags": self.tags,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "requires_rpa": self.requires_rpa,
            "requires_http": self.requires_http,
            "allowed_roles": self.allowed_roles,
            "enabled": self.enabled,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SkillMeta":
        obj = cls(
            skill_id=data["skill_id"],
            name=data["name"],
            description=data["description"],
            industry=data.get("industry", "通用"),
            tags=data.get("tags", []),
            input_schema=data.get("input_schema", {}),
            output_schema=data.get("output_schema", {}),
            requires_rpa=data.get("requires_rpa", False),
            requires_http=data.get("requires_http", False),
            allowed_roles=data.get("allowed_roles", ["admin", "user"]),
            enabled=data.get("enabled", True),
        )
        obj.created_at = data.get("created_at", obj.created_at)
        return obj


# ─── 内置技能定义 ───────────────────────────────────────────────

BUILTIN_SKILLS: List[SkillMeta] = [
    # ── 通用工具技能 ──
    SkillMeta(
        skill_id="web_search",
        name="网络搜索",
        description="通过搜索引擎获取最新的网络信息，适用于查询实时数据、新闻、政策等",
        industry="通用",
        tags=["搜索", "信息获取", "实时数据"],
        input_schema={"query": "string", "max_results": "integer"},
        output_schema={"results": "list", "total": "integer"},
        requires_http=True,
        allowed_roles=["admin", "user"],
    ),
    SkillMeta(
        skill_id="data_query",
        name="数据查询",
        description="查询业务系统中的数据，支持按条件过滤和聚合统计",
        industry="通用",
        tags=["数据", "查询", "统计"],
        input_schema={"table": "string", "filters": "object", "fields": "list"},
        output_schema={"data": "list", "total": "integer", "summary": "object"},
        allowed_roles=["admin", "user"],
    ),
    SkillMeta(
        skill_id="document_parse",
        name="文档解析",
        description="解析 PDF/Word/Excel 文档，提取结构化数据",
        industry="通用",
        tags=["文档", "解析", "OCR"],
        input_schema={"file_path": "string", "output_format": "string"},
        output_schema={"content": "string", "tables": "list", "metadata": "object"},
        allowed_roles=["admin", "user"],
    ),
    SkillMeta(
        skill_id="report_generate",
        name="报表生成",
        description="根据数据生成业务报表，支持图表和汇总",
        industry="通用",
        tags=["报表", "图表", "汇总"],
        input_schema={"data": "list", "template": "string", "format": "string"},
        output_schema={"report_url": "string", "summary": "string"},
        allowed_roles=["admin", "user"],
    ),
    SkillMeta(
        skill_id="notification_send",
        name="消息通知",
        description="发送消息通知，支持邮件、短信、企业微信等渠道",
        industry="通用",
        tags=["通知", "消息", "提醒"],
        input_schema={"channel": "string", "recipients": "list", "content": "string"},
        output_schema={"sent": "integer", "failed": "integer"},
        allowed_roles=["admin", "user"],
    ),
    # ── 销售技能 ──
    SkillMeta(
        skill_id="sales_order_create",
        name="创建销售订单",
        description="根据用户需求创建销售订单，支持调用RPA自动录入ERP系统",
        industry="销售",
        tags=["销售", "订单", "ERP", "RPA"],
        input_schema={"customer": "string", "products": "list", "delivery_date": "string"},
        output_schema={"order_id": "string", "status": "string", "amount": "number"},
        requires_rpa=True,
        allowed_roles=["admin", "user", "sales"],
    ),
    SkillMeta(
        skill_id="sales_data_analysis",
        name="销售数据分析",
        description="分析销售数据趋势、客户分布、产品排名等运营指标",
        industry="销售",
        tags=["销售", "分析", "数据", "运营"],
        input_schema={"period": "string", "dimensions": "list"},
        output_schema={"metrics": "object", "charts": "list"},
        allowed_roles=["admin", "user", "sales", "operation"],
    ),
    SkillMeta(
        skill_id="customer_query",
        name="客户信息查询",
        description="查询客户基本信息、历史订单、账期、信用等级等",
        industry="销售",
        tags=["客户", "CRM", "账期", "信用"],
        input_schema={"customer_id": "string", "fields": "list"},
        output_schema={"customer_info": "object", "credit_level": "string"},
        allowed_roles=["admin", "user", "sales"],
    ),
    # ── 采购技能 ──
    SkillMeta(
        skill_id="purchase_order_create",
        name="创建采购订单",
        description="生成并提交采购订单，支持多供应商询价对比",
        industry="采购",
        tags=["采购", "订单", "供应商", "询价"],
        input_schema={"supplier_id": "string", "items": "list", "urgency": "string"},
        output_schema={"order_id": "string", "estimated_delivery": "string"},
        requires_rpa=True,
        allowed_roles=["admin", "user", "purchase"],
    ),
    SkillMeta(
        skill_id="supplier_compare",
        name="供应商比价",
        description="对多家供应商进行价格、质量、交期的综合对比评估",
        industry="采购",
        tags=["供应商", "比价", "评估", "采购"],
        input_schema={"product": "string", "quantity": "number", "suppliers": "list"},
        output_schema={"comparison": "list", "recommended": "string"},
        allowed_roles=["admin", "user", "purchase"],
    ),
    # ── 财务技能 ──
    SkillMeta(
        skill_id="financial_reconciliation",
        name="财务对账",
        description="自动下载银行流水，与业务系统账单进行差异比对，生成对账报告",
        industry="财务",
        tags=["财务", "对账", "银行", "差异"],
        input_schema={"period": "string", "account": "string"},
        output_schema={"matched": "integer", "unmatched": "list", "diff_amount": "number"},
        requires_rpa=True,
        allowed_roles=["admin", "finance"],
    ),
    SkillMeta(
        skill_id="invoice_query",
        name="发票查询",
        description="查询发票状态、金额、开票日期等信息，支持批量查询",
        industry="财务",
        tags=["发票", "财务", "查询", "税务"],
        input_schema={"invoice_numbers": "list"},
        output_schema={"invoices": "list", "total_amount": "number"},
        allowed_roles=["admin", "finance"],
    ),
    # ── 运营技能 ──
    SkillMeta(
        skill_id="operation_dashboard",
        name="运营数据看板",
        description="获取核心运营指标，包括订单量、营收、库存周转率等实时数据",
        industry="运营",
        tags=["运营", "数据", "看板", "KPI"],
        input_schema={"metrics": "list", "period": "string", "granularity": "string"},
        output_schema={"data": "object", "trends": "list"},
        allowed_roles=["admin", "user", "operation"],
    ),
    SkillMeta(
        skill_id="inventory_forecast",
        name="库存预测",
        description="基于历史数据和销售趋势预测未来库存需求，提供补货建议",
        industry="运营",
        tags=["库存", "预测", "补货", "运营"],
        input_schema={"product_ids": "list", "forecast_days": "integer"},
        output_schema={"forecasts": "list", "replenish_suggestions": "list"},
        allowed_roles=["admin", "user", "operation", "purchase"],
    ),
    # ── 物流技能 ──
    SkillMeta(
        skill_id="logistics_track",
        name="物流追踪",
        description="实时查询物流运单状态，追踪货物位置和预计到达时间",
        industry="物流",
        tags=["物流", "追踪", "运单", "配送"],
        input_schema={"tracking_numbers": "list"},
        output_schema={"tracking_info": "list"},
        requires_http=True,
        allowed_roles=["admin", "user", "logistics"],
    ),
    SkillMeta(
        skill_id="delivery_schedule",
        name="配送计划",
        description="优化配送路线，生成最优配送计划",
        industry="物流",
        tags=["物流", "配送", "路线", "调度"],
        input_schema={"orders": "list", "vehicles": "list", "constraints": "object"},
        output_schema={"schedule": "list", "total_distance": "number"},
        allowed_roles=["admin", "user", "logistics"],
    ),
    # ── 采购分析技能（上半年分析 + 商品预测场景）──
    SkillMeta(
        skill_id="purchase_h1_aggregate",
        name="上半年采购单汇总",
        description="对上半年（1-6月）采购订单进行多维度汇总统计，支持按月/品类/供应商/SKU聚合，输出总金额、品类集中度等",
        industry="采购",
        tags=["采购", "上半年", "汇总", "统计", "分析"],
        input_schema={"orders": "list", "group_by": "string"},
        output_schema={"overview": "object", "breakdown": "list", "concentration": "object"},
        allowed_roles=["admin", "user", "purchase", "operation"],
    ),
    SkillMeta(
        skill_id="purchase_trend_analysis",
        name="采购趋势分析",
        description="分析上半年月度采购趋势，计算环比增幅、识别采购峰谷月份、标注统计异常月份",
        industry="采购",
        tags=["采购", "趋势", "分析", "环比", "月度"],
        input_schema={"monthly_data": "list", "category": "string"},
        output_schema={"monthly_amounts": "list", "mom_changes": "list", "trend_direction": "string"},
        allowed_roles=["admin", "user", "purchase", "operation"],
    ),
    SkillMeta(
        skill_id="goods_demand_forecast",
        name="商品需求预测",
        description="基于上半年历史采购数据，使用加权移动平均+季节调整预测下半年7-12月各商品需求量，输出置信度评估",
        industry="采购",
        tags=["预测", "需求预测", "商品", "下半年", "采购"],
        input_schema={"sku_history": "list", "seasonal_index": "object", "trend_weight": "number"},
        output_schema={"forecasts": "list", "total_skus": "integer"},
        allowed_roles=["admin", "user", "purchase", "operation"],
    ),
    SkillMeta(
        skill_id="supplier_h1_evaluation",
        name="供应商上半年绩效评估",
        description="对供应商上半年综合绩效进行多维度评分（交货率/质量/价格/服务），输出等级认定和下半年合作策略建议",
        industry="采购",
        tags=["供应商", "评估", "绩效", "上半年", "评级"],
        input_schema={"suppliers": "list", "weights": "object"},
        output_schema={"results": "list", "grade_distribution": "object"},
        allowed_roles=["admin", "user", "purchase"],
    ),
    SkillMeta(
        skill_id="h2_replenishment_plan",
        name="下半年补货计划生成",
        description="根据需求预测结果和当前库存，自动生成下半年分月补货计划，包含优先级排序和月度预算分配",
        industry="采购",
        tags=["补货", "计划", "下半年", "预算", "采购"],
        input_schema={
            "demand_forecast": "list",
            "current_stock": "list",
            "safety_stock_days": "integer",
            "monthly_budget": "number",
        },
        output_schema={"plan_items": "list", "monthly_summary": "list", "total_est_cost_wan": "number"},
        allowed_roles=["admin", "user", "purchase"],
    ),
    SkillMeta(
        skill_id="purchase_anomaly_detection",
        name="异常采购识别",
        description="扫描上半年采购订单，识别价格异常（偏差>阈值%）、超量采购（超N天库存）、紧急采购集中等异常模式",
        industry="采购",
        tags=["异常", "采购", "预警", "价格", "风控"],
        input_schema={"orders": "list", "price_deviation_pct": "number", "overstock_days": "integer"},
        output_schema={"price_anomalies": "list", "overstock_anomalies": "list", "urgent_orders": "list"},
        allowed_roles=["admin", "user", "purchase", "risk_control"],
    ),
]


# ─── 技能执行器 ─────────────────────────────────────────────────

class SkillExecutor:
    """技能执行器 - 提供统一执行入口"""

    def __init__(self):
        # 技能处理函数注册表（skill_id -> async callable）
        self._handlers: Dict[str, Callable] = {}
        self._register_default_handlers()

    def _register_default_handlers(self):
        """注册内置技能的处理函数"""
        self._handlers["web_search"] = self._handle_web_search
        self._handlers["data_query"] = self._handle_data_query
        self._handlers["document_parse"] = self._handle_document_parse
        self._handlers["report_generate"] = self._handle_report_generate
        self._handlers["notification_send"] = self._handle_notification_send
        self._handlers["sales_order_create"] = self._handle_sales_order
        self._handlers["sales_data_analysis"] = self._handle_sales_analysis
        self._handlers["customer_query"] = self._handle_customer_query
        self._handlers["purchase_order_create"] = self._handle_purchase_order
        self._handlers["supplier_compare"] = self._handle_supplier_compare
        self._handlers["financial_reconciliation"] = self._handle_financial_recon
        self._handlers["invoice_query"] = self._handle_invoice_query
        self._handlers["operation_dashboard"] = self._handle_operation_dashboard
        self._handlers["inventory_forecast"] = self._handle_inventory_forecast
        self._handlers["logistics_track"] = self._handle_logistics_track
        self._handlers["delivery_schedule"] = self._handle_delivery_schedule
        # 采购分析技能处理器
        self._handlers["purchase_h1_aggregate"] = self._handle_purchase_h1_aggregate
        self._handlers["purchase_trend_analysis"] = self._handle_purchase_trend_analysis
        self._handlers["goods_demand_forecast"] = self._handle_goods_demand_forecast
        self._handlers["supplier_h1_evaluation"] = self._handle_supplier_h1_evaluation
        self._handlers["h2_replenishment_plan"] = self._handle_h2_replenishment_plan
        self._handlers["purchase_anomaly_detection"] = self._handle_purchase_anomaly_detection

    def register_handler(self, skill_id: str, handler: Callable):
        """外部注册技能处理函数"""
        self._handlers[skill_id] = handler
        logger.info(f"[技能执行器] 已注册技能处理器: {skill_id}")

    async def execute(self, skill_id: str, params: Dict[str, Any], context: Optional[Dict] = None) -> Dict[str, Any]:
        """执行技能"""
        handler = self._handlers.get(skill_id)
        if not handler:
            return {"success": False, "error": f"技能 {skill_id} 未找到执行处理器", "data": None}
        try:
            result = await handler(params, context or {})
            logger.info(f"[技能执行器] 执行成功: {skill_id}")
            return {"success": True, "skill_id": skill_id, "data": result, "error": None}
        except Exception as e:
            logger.error(f"[技能执行器] 执行失败 {skill_id}: {e}")
            return {"success": False, "skill_id": skill_id, "data": None, "error": str(e)}

    # ── 内置处理函数（模拟实现，生产环境替换为真实逻辑）──

    async def _handle_web_search(self, params: dict, ctx: dict) -> dict:
        query = params.get("query", "")
        max_results = params.get("max_results", 5)
        logger.info(f"[技能] 网络搜索: {query}")
        # 生产环境接入 Bing/Tavily/SerpAPI
        return {
            "results": [
                {"title": f"搜索结果示例 - {query}", "url": "https://example.com", "snippet": f"关于 {query} 的相关信息..."}
            ],
            "total": 1,
            "query": query,
        }

    async def _handle_data_query(self, params: dict, ctx: dict) -> dict:
        table = params.get("table", "")
        filters = params.get("filters", {})
        logger.info(f"[技能] 数据查询: table={table}, filters={filters}")
        return {"data": [], "total": 0, "summary": {"executed_at": datetime.utcnow().isoformat()}}

    async def _handle_document_parse(self, params: dict, ctx: dict) -> dict:
        file_path = params.get("file_path", "")
        logger.info(f"[技能] 文档解析: {file_path}")
        return {"content": "", "tables": [], "metadata": {"file_path": file_path}}

    async def _handle_report_generate(self, params: dict, ctx: dict) -> dict:
        template = params.get("template", "default")
        logger.info(f"[技能] 报表生成: template={template}")
        return {"report_url": "", "summary": "报表已生成"}

    async def _handle_notification_send(self, params: dict, ctx: dict) -> dict:
        channel = params.get("channel", "wechat")
        recipients = params.get("recipients", [])
        content = params.get("content", "")
        logger.info(f"[技能] 发送通知: channel={channel}, to={recipients}")
        return {"sent": len(recipients), "failed": 0, "channel": channel}

    async def _handle_sales_order(self, params: dict, ctx: dict) -> dict:
        customer = params.get("customer", "")
        products = params.get("products", [])
        logger.info(f"[技能] 创建销售订单: customer={customer}, products={len(products)}")
        import uuid
        order_id = f"SO{datetime.now().strftime('%Y%m%d')}{str(uuid.uuid4())[:6].upper()}"
        return {"order_id": order_id, "status": "pending_review", "amount": 0, "customer": customer}

    async def _handle_sales_analysis(self, params: dict, ctx: dict) -> dict:
        period = params.get("period", "last_30_days")
        dimensions = params.get("dimensions", ["product", "region"])
        logger.info(f"[技能] 销售数据分析: period={period}, dimensions={dimensions}")
        return {
            "metrics": {"total_orders": 0, "total_revenue": 0, "avg_order_value": 0},
            "charts": [],
            "period": period,
        }

    async def _handle_customer_query(self, params: dict, ctx: dict) -> dict:
        customer_id = params.get("customer_id", "")
        logger.info(f"[技能] 客户信息查询: {customer_id}")
        return {"customer_info": {"id": customer_id}, "credit_level": "A"}

    async def _handle_purchase_order(self, params: dict, ctx: dict) -> dict:
        supplier_id = params.get("supplier_id", "")
        items = params.get("items", [])
        logger.info(f"[技能] 创建采购订单: supplier={supplier_id}, items={len(items)}")
        import uuid
        order_id = f"PO{datetime.now().strftime('%Y%m%d')}{str(uuid.uuid4())[:6].upper()}"
        return {"order_id": order_id, "estimated_delivery": "", "supplier_id": supplier_id}

    async def _handle_supplier_compare(self, params: dict, ctx: dict) -> dict:
        product = params.get("product", "")
        suppliers = params.get("suppliers", [])
        logger.info(f"[技能] 供应商比价: product={product}, suppliers={suppliers}")
        return {"comparison": [], "recommended": suppliers[0] if suppliers else ""}

    async def _handle_financial_recon(self, params: dict, ctx: dict) -> dict:
        period = params.get("period", "")
        account = params.get("account", "")
        logger.info(f"[技能] 财务对账: period={period}, account={account}")
        return {"matched": 0, "unmatched": [], "diff_amount": 0.0, "period": period}

    async def _handle_invoice_query(self, params: dict, ctx: dict) -> dict:
        invoice_numbers = params.get("invoice_numbers", [])
        logger.info(f"[技能] 发票查询: count={len(invoice_numbers)}")
        return {"invoices": [], "total_amount": 0.0}

    async def _handle_operation_dashboard(self, params: dict, ctx: dict) -> dict:
        period = params.get("period", "today")
        metrics = params.get("metrics", [])
        logger.info(f"[技能] 运营数据看板: period={period}, metrics={metrics}")
        return {
            "data": {"order_count": 0, "revenue": 0, "inventory_turnover": 0},
            "trends": [],
            "period": period,
        }

    async def _handle_inventory_forecast(self, params: dict, ctx: dict) -> dict:
        product_ids = params.get("product_ids", [])
        forecast_days = params.get("forecast_days", 30)
        logger.info(f"[技能] 库存预测: products={len(product_ids)}, days={forecast_days}")
        return {"forecasts": [], "replenish_suggestions": []}

    async def _handle_logistics_track(self, params: dict, ctx: dict) -> dict:
        tracking_numbers = params.get("tracking_numbers", [])
        logger.info(f"[技能] 物流追踪: count={len(tracking_numbers)}")
        return {"tracking_info": [{"number": n, "status": "in_transit"} for n in tracking_numbers]}

    async def _handle_delivery_schedule(self, params: dict, ctx: dict) -> dict:
        orders = params.get("orders", [])
        logger.info(f"[技能] 配送计划: orders={len(orders)}")
        return {"schedule": [], "total_distance": 0}

    # ── 采购分析技能处理器 ──

    async def _handle_purchase_h1_aggregate(self, params: dict, ctx: dict) -> dict:
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        orders = params.get("orders", [])
        group_by = params.get("group_by", "month")
        logger.info(f"[技能] 上半年采购汇总: orders={len(orders)}, group_by={group_by}")
        return toolkit.aggregate_purchase_orders(orders=orders, group_by=group_by)

    async def _handle_purchase_trend_analysis(self, params: dict, ctx: dict) -> dict:
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        monthly_data = params.get("monthly_data", [])
        category = params.get("category")
        logger.info(f"[技能] 采购趋势分析: months={len(monthly_data)}, category={category}")
        return toolkit.analyze_purchase_trend(monthly_data=monthly_data, category=category)

    async def _handle_goods_demand_forecast(self, params: dict, ctx: dict) -> dict:
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        sku_history = params.get("sku_history", [])
        seasonal_index = params.get("seasonal_index")
        trend_weight = float(params.get("trend_weight", 0.6))
        logger.info(f"[技能] 商品需求预测: sku_records={len(sku_history)}")
        return toolkit.forecast_goods_demand(
            sku_history=sku_history,
            seasonal_index=seasonal_index,
            trend_weight=trend_weight,
        )

    async def _handle_supplier_h1_evaluation(self, params: dict, ctx: dict) -> dict:
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        suppliers = params.get("suppliers", [])
        weights = params.get("weights")
        logger.info(f"[技能] 供应商绩效评估: count={len(suppliers)}")
        return toolkit.evaluate_supplier_h1(suppliers=suppliers, weights=weights)

    async def _handle_h2_replenishment_plan(self, params: dict, ctx: dict) -> dict:
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        logger.info("[技能] 下半年补货计划生成")
        return toolkit.generate_replenishment_plan(
            demand_forecast=params.get("demand_forecast", []),
            current_stock=params.get("current_stock", []),
            safety_stock_days=int(params.get("safety_stock_days", 15)),
            monthly_budget=float(params.get("monthly_budget", 0)),
        )

    async def _handle_purchase_anomaly_detection(self, params: dict, ctx: dict) -> dict:
        from tools.purchase_analysis_tools import get_purchase_analysis_toolkit
        toolkit = get_purchase_analysis_toolkit()
        orders = params.get("orders", [])
        logger.info(f"[技能] 异常采购识别: orders={len(orders)}")
        return toolkit.detect_purchase_anomalies(
            orders=orders,
            price_deviation_pct=float(params.get("price_deviation_pct", 20.0)),
            overstock_days=int(params.get("overstock_days", 90)),
        )


# ─── 技能注册表 ─────────────────────────────────────────────────

class SkillRegistry:
    """技能注册表 - 管理所有可用技能"""

    def __init__(self):
        self._skills: Dict[str, SkillMeta] = {}
        self._executor = SkillExecutor()
        self._load_skills()

    def _load_skills(self):
        """加载技能：内置 + 持久化配置"""
        # 注册内置技能
        for skill in BUILTIN_SKILLS:
            self._skills[skill.skill_id] = skill

        # 加载持久化的自定义技能
        if os.path.exists(SKILLS_CONFIG_FILE):
            try:
                with open(SKILLS_CONFIG_FILE, "r", encoding="utf-8") as f:
                    custom_skills = json.load(f)
                for skill_data in custom_skills.get("custom_skills", []):
                    meta = SkillMeta.from_dict(skill_data)
                    self._skills[meta.skill_id] = meta
                logger.info(f"[技能库] 加载自定义技能 {len(custom_skills.get('custom_skills', []))} 个")
            except Exception as e:
                logger.error(f"[技能库] 加载持久化技能失败: {e}")

        logger.info(f"[技能库] 初始化完成，共 {len(self._skills)} 个技能")

    def _save_custom_skills(self):
        """保存自定义技能到持久化文件"""
        os.makedirs(_DATA_DIR, exist_ok=True)
        builtin_ids = {s.skill_id for s in BUILTIN_SKILLS}
        custom = [m.to_dict() for sid, m in self._skills.items() if sid not in builtin_ids]
        with open(SKILLS_CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"custom_skills": custom, "updated_at": datetime.utcnow().isoformat()}, f, ensure_ascii=False, indent=2)

    def register(self, skill_meta: SkillMeta, handler: Optional[Callable] = None, persist: bool = True):
        """注册新技能"""
        self._skills[skill_meta.skill_id] = skill_meta
        if handler:
            self._executor.register_handler(skill_meta.skill_id, handler)
        if persist:
            self._save_custom_skills()
        logger.info(f"[技能库] 注册技能: {skill_meta.skill_id} - {skill_meta.name}")

    def get(self, skill_id: str) -> Optional[SkillMeta]:
        return self._skills.get(skill_id)

    def list_skills(
        self,
        industry: Optional[str] = None,
        tags: Optional[List[str]] = None,
        enabled_only: bool = True,
        role: Optional[str] = None,
    ) -> List[SkillMeta]:
        """按条件检索技能"""
        results = []
        for skill in self._skills.values():
            if enabled_only and not skill.enabled:
                continue
            if industry and skill.industry not in ("通用", industry):
                continue
            if tags and not any(t in skill.tags for t in tags):
                continue
            if role and role not in skill.allowed_roles:
                continue
            results.append(skill)
        return results

    def search_by_description(self, query: str) -> List[SkillMeta]:
        """根据描述文本模糊匹配技能（用于LLM驱动的技能发现）"""
        query_lower = query.lower()
        results = []
        for skill in self._skills.values():
            if not skill.enabled:
                continue
            text = f"{skill.name} {skill.description} {' '.join(skill.tags)}".lower()
            if any(kw in text for kw in query_lower.split()):
                results.append(skill)
        return results

    async def execute(self, skill_id: str, params: Dict[str, Any], context: Optional[Dict] = None) -> Dict[str, Any]:
        """执行技能"""
        skill = self._skills.get(skill_id)
        if not skill:
            return {"success": False, "error": f"技能 {skill_id} 不存在", "data": None}
        if not skill.enabled:
            return {"success": False, "error": f"技能 {skill_id} 已禁用", "data": None}
        return await self._executor.execute(skill_id, params, context)

    def update_skill(self, skill_id: str, updates: dict) -> bool:
        """更新技能配置"""
        skill = self._skills.get(skill_id)
        if not skill:
            return False
        for k, v in updates.items():
            if hasattr(skill, k):
                setattr(skill, k, v)
        self._save_custom_skills()
        return True

    def delete_skill(self, skill_id: str) -> bool:
        """删除自定义技能（内置技能不可删除）"""
        builtin_ids = {s.skill_id for s in BUILTIN_SKILLS}
        if skill_id in builtin_ids:
            return False
        if skill_id not in self._skills:
            return False
        del self._skills[skill_id]
        self._save_custom_skills()
        return True

    def get_skills_for_agent(self, industry: str, role: str = "user") -> List[Dict[str, Any]]:
        """为智能体获取可用技能（OpenAI Function Calling 格式）"""
        skills = self.list_skills(industry=industry, role=role)
        tool_defs = []
        for skill in skills:
            tool_defs.append({
                "type": "function",
                "function": {
                    "name": f"skill_{skill.skill_id}",
                    "description": skill.description,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            k: {"type": v, "description": k}
                            for k, v in skill.input_schema.items()
                        },
                    }
                }
            })
        return tool_defs


# ─── 全局单例 ───────────────────────────────────────────────────

_skill_registry: Optional[SkillRegistry] = None


def get_skill_registry() -> SkillRegistry:
    global _skill_registry
    if _skill_registry is None:
        _skill_registry = SkillRegistry()
    return _skill_registry

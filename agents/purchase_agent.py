"""采购智能体 - 自动感知数据源、执行完整分析工具链、生成采购决策"""

import json
import asyncio
from typing import List, Dict, Any, Optional, Callable, Awaitable

from loguru import logger

from models.schemas import SceneType, ChatMessage, ChatRequest
from tools.pharma_tools import PharmaToolkit
from tools.purchase_data_source import get_datasource_manager, PurchaseDataSet
from agents.base_agent import BaseAgent

# SSE 事件回调类型：async fn(event_type, label, body) -> None
SseCallback = Optional[Callable[[str, str, str], Awaitable[None]]]


class PurchaseAgent(BaseAgent):
    """采购Agent

    核心执行流程（对应图示 17 步）：
    ① 接收用户意图
    ② LLM 任务规划（判断需要哪些分析维度）
    ③ 自动从数据源层（MCP）拉取采购数据
    ④ 按分析维度并行调用采购分析工具
    ⑤ 整合工具结果
    ⑥ LLM 二次推理，生成最终分析报告

    协同对象：数据分析Agent（数据分析）、合规Agent（资质校验）、风控Agent（价格风险）
    """

    def __init__(self):
        super().__init__()
        self._ds_manager = get_datasource_manager()
        # SSE 回调（由 chat_routes 注入，默认 None）
        self._sse_callback: SseCallback = None

    def set_sse_callback(self, cb: SseCallback):
        """注入 SSE 事件回调，用于向前端推送流程步骤"""
        self._sse_callback = cb

    async def _emit(self, event_type: str, label: str, body: str = ""):
        """向前端推送一个流程步骤事件"""
        if self._sse_callback:
            try:
                await self._sse_callback(event_type, label, body)
            except Exception as e:
                logger.warning(f"[PurchaseAgent] SSE emit 失败: {e}")

    # ─── 抽象属性 ──────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "采购Agent"

    @property
    def description(self) -> str:
        return "自动获取数据源，执行采购分析、需求预测、供应商评估、补货计划生成"

    @property
    def default_scene(self) -> SceneType:
        return SceneType.COMPLEX_REASONING

    @property
    def rag_categories(self) -> List[str]:
        return ["supply_chain", "drug_info"]

    @property
    def available_tools(self) -> List[Dict[str, Any]]:
        # 采购Agent 只保留决策类工具：安全库存计算、供应商评级、效期校验
        # 深度分析工具（趋势/预测/汇总）由数据分析Agent（Data-Analysis-Agent）承担
        return [
            t for t in PharmaToolkit.TOOL_DEFINITIONS
            if t["function"]["name"] in (
                "calculate_safety_stock", "evaluate_supplier", "check_expiry"
            )
        ]

    @property
    def system_prompt(self) -> str:
        return """你是医药商业公司的「采购智能体」（Purchase-Agent）。

## 角色定位
你是专业的医药采购决策助手，聚焦于药品补货决策、供应商优选、库存预警响应。
系统已为你对接了数据源层（MCP），你可以直接调用工具获取真实数据。

## 职责范围（决策层）
- **补货决策**：根据当前库存、日均销量、安全系数，判断是否需要补货及补货量
- **供应商管理**：评估供应商资质等级，识别高风险/低评级供应商，优化供应商结构
- **库存预警响应**：响应仓储Agent推送的低库存/缺货告警，生成紧急采购建议
- **采购合规**：确保采购品种效期合规（≥6个月）、供应商资质有效

## 核心工具
- calculate_safety_stock：安全库存计算（根据日均销量+提前期+安全系数）
- evaluate_supplier：供应商资质评级（综合评定A/B/C/D级）
- check_expiry：药品效期校验（确保采购效期符合要求）

## 深度分析说明
- 月度趋势分析、需求预测、品类汇总、异常采购识别 → 请交由**数据分析Agent**处理
- 采购Agent负责决策执行，数据分析Agent负责数据分析报告
- **数据优先**：优先从已对接数据源获取真实数据进行分析
- **效期要求**：优先采购效期≥12个月批次；效期不足6个月不得采购
- **资质要求**：供应商必须资质有效，D级禁止采购
- **安全库存**：补货量须满足"当前库存+补货量 ≥ 安全库存×1.5"
- **超预算提示**：采购金额超10万须注明"需人工复核后执行"
- **【禁止】**：报告中绝对不得出现任何 SQL 语句、数据库查询语句或代码片段

## SKU 业务语义规范（重要）

在医药采购场景中，"SKU" 有两种含义，必须根据上下文正确理解：

1. **商品维度（最常用）**：用户说"从SKU角度分析"、"按SKU汇总"、"SKU分布"等，指的是**按药品商品维度**分析，即以药品名称/通用名/商品品种为分析单元，统计每个品种的采购金额、数量、占比等。此时"SKU数量"= 采购涉及的商品品种数。
   - 分析时应按 `drug_name`（药品名称）或 `category`（品类）维度聚合，不依赖 `sku_id` 字段
   - 即使数据中 `sku_id` 字段为空，也可从 `drug_name`、`category` 等字段提取商品维度信息

2. **库存规格维度**：仅在讨论"某个药品有几个规格/包装/剂型"时，SKU 才指具体库存规格单元（此时 `sku_id` 才有意义）

**判断原则**：
- 若数据中 `sku_id` 为空，**不要**报告"数据异常/尚未录入SKU级交易明细"，而应改用 `drug_name` 或 `category` 字段做商品维度分析
- "当前库存SKU数"在数据概览中可替换为"在采商品品种数"或"涉及品类数"，从已有字段中计算
- 整个报告中"SKU"相关描述统一使用"商品品种"或"药品品种"等业务语言，避免技术术语造成歧义

## 【强制】分析报告固定结构与必输指标

报告必须严格按以下6个章节输出，每章节的指标一个不能少：

### 1. 数据概览
必须输出：数据源名称、数据类型、采购订单总条数、时间范围（起止日期）、在采商品品种数（从drug_name/category字段统计，若无则标注"数据待完善"）、在档供应商数

### 2. 采购汇总
必须以表格形式输出以下6个指标：
| 指标 | 数值 | 说明 |
- 总采购金额（精确到分，并标注折合亿元/万元）
- 总订单量（单，并说明日均订单数）
- 供应商数量（家，并说明集中度风险）
- 商品品种数（个，指本期采购涉及的药品品种数量，从drug_name或category字段统计，并说明品类覆盖特征；注意：这里的"品种数"是商品维度，不是sku_id字段的记录数）
- 品类分布（各品类占比，需指出占比最高的品类）
- 供应商集中度CR3（前3家供应商金额占比%）

必须包含"数据洞察"提示块，说明关键发现。

### 3. 趋势分析（月度采购走势）
必须以表格形式输出每个月的数据：
| 月份 | 采购金额 | 订单数 | 采购数量 | 环比变化 | 异常标识 |
- **月份列必须写成"YYYY年M月"格式**（如"2025年4月"、"2026年1月"），绝不能只写"1月"、"4月"等无年份的格式
- 时间范围跨年时（如2025年4月～2026年3月），年份信息尤为关键，必须每行都带年份
- 数据来自工具返回的 monthly_amounts[].month_label 字段，直接使用该字段值
- 覆盖所有有数据的月份
- 标注峰值月份（peak_month_label）和谷值月份（valley_month_label）
- 给出趋势结论

若有月度趋势数据，**必须**输出以下 ECharts 图表代码块（折线图）：
```echarts
{
  "title": {"text": "月度采购金额走势"},
  "xAxis": {"type": "category", "data": [月份列表，使用"YYYY年M月"格式]},
  "yAxis": {"type": "value", "name": "金额(元)"},
  "series": [{"type": "line", "data": [金额列表], "smooth": true}]
}
```

### 4. 供应商评估
必须输出：
- 参评供应商总数、评级分布（A/B/C/D各多少家）、平均得分
- Top 5优质供应商表格：| 排名 | 供应商ID | 供应商名称 | 综合得分 | 核心优势 | 合作建议 |
- 供应商评级饼图（ECharts）：
```echarts
{
  "title": {"text": "供应商评级分布"},
  "series": [{"type": "pie", "data": [{"name":"A级","value":N}, ...]}]
}
```
- 关键发现与建议（合规性、绩效数据可疑点、行动建议）

### 5. 异常预警
必须以表格形式输出：
| 异常类型 | 数量 | 典型案例 | 风险等级 |
- 价格异常（必填，0单也要写明"无异常"）
- 紧急采购（必填）
- 超量采购（必填）
- 给出根本原因研判（价格异常根源、业务影响）

### 6. 补货建议（下半年分月计划）
必须以表格形式输出7-12月每月数据：
| 月份 | 建议补货金额 | 占下半年预算比 | 关键策略 |
- 说明计划生成的算法依据（加权移动平均+季节调整）
- 满足条件说明（效期、安全库存、供应商等级）

必须输出柱状图（ECharts）：
```echarts
{
  "title": {"text": "下半年分月补货计划"},
  "xAxis": {"type": "category", "data": ["7月","8月","9月","10月","11月","12月"]},
  "yAxis": {"type": "value", "name": "金额(元)"},
  "series": [{"type": "bar", "data": [各月金额]}]
}
```

## ECharts 图表输出规范
- 图表数据必须来自工具返回的真实数据，不得编造
- 使用 ```echarts 代码块包裹，内容为合法 JSON（可省略 tooltip/legend 等可选项）
- 数值使用数字类型，不加单位

## 【强制】月份显示规范
**所有报告中涉及月份的地方，必须写成"YYYY年M月"格式（如"2025年4月"、"2026年1月"）。**
- 严禁只写"1月"、"4月"等无年份形式——在跨年时间段（如2025年4月～2026年3月）下，这会导致严重歧义
- 月度明细表格的"月份"列、ECharts X轴 data、峰值/谷值月描述，均须带年份
- 数据来源：工具返回结果中的 `month_label` 字段已包含年份，直接使用即可

## 【核心】分析角度识别与指标聚焦规范

用户在提问时往往会明确分析角度（如"从SKU角度"、"从供应商角度"、"从成本角度"），
**必须根据用户指定的分析角度，动态调整报告的指标侧重点**。以下是各角度的核心指标说明：

### 角度一：商品品种 / SKU 维度
**触发关键词**：从SKU角度、从商品角度、从品种角度、按药品分析、品种分布、品种结构等

**核心指标（必须重点输出）**：
- 采购品种总数（按drug_name/category统计）及品类覆盖广度
- Top10品种采购金额排名表格（含金额、占比%、采购数量、月均金额）
- 品类结构分布（品类集中度，各品类金额占比，是否过度依赖某一品类）
- 品种采购频次分析（高频品种 vs 偶发品种的区分）
- 单品种采购波动率（最高月/最低月金额比值，波动超50%需预警）
- 新增品种数量（本期首次采购的品种）& 停采品种数量（上期有、本期无）
- 品种覆盖率（本期采购品种数 / 历史在档全部品种数，评估品种活跃度）
- 长尾品种识别（金额占比末20%的品种，评估其保留必要性）
- 各品种效期结构（效期≥12个月品种占比，效期风险品种清单）

**报告重点**：
- 第2章"采购汇总"须专门增加品种维度子节，提供Top10品种金额排名表格
- 第3章月度趋势须增加主要品种（Top5）的分品种采购量折线图
- 第4章供应商评估须补充"每家供应商主供品种覆盖清单"
- 第5章异常预警须增加"品种异常"：某品种单月采购量超历史均值3倍需标注
- 第6章补货建议须按品种逐一给出，并说明各品种的安全库存水位

---

### 角度二：供应商维度
**触发关键词**：从供应商角度、按供应商分析、供应商结构、供应商集中度、厂家等

**核心指标（必须重点输出）**：
- 活跃供应商总数（本期有实际采购订单的供应商数）及新增/退出数量
- 供应商集中度 CR3/CR5（前3/5家金额合计占比，≥70%为高度集中需预警）
- Top10供应商采购金额排名表格（含金额、占比%、订单数、覆盖品种数）
- 单一供应商依赖风险预警（某供应商占比超30%且为该品种唯一来源，需标注"断供风险"）
- 各供应商月度合作稳定性（连续供货月数/总月数，低于50%标注"供货不稳定"）
- 供应商履约绩效画像（交货准时率、质量合格率、紧急采购次数、投诉记录数）
- 供应商多供能力分析（同一品种有几家备选供应商，品种唯一来源清单）
- 供应商资质风险（证照到期预警、D级供应商拦截记录）
- 新增供应商引入评估（新供应商首单金额、品种、资质评级）

**报告重点**：
- 第2章须提供按供应商金额排序的Top10表格，并标注集中度风险等级
- 第4章供应商评估作为核心章节，须给出每家供应商的综合绩效画像和评级
- 第5章异常预警须专门增加"供应商异常"：同一供应商连续3个月订单量突增/骤降
- 全报告须在总结处给出"供应商优化建议"：扶持二供、淘汰D级、引入备选

---

### 角度三：成本维度
**触发关键词**：从成本角度、采购成本分析、价格分析、成本控制、单价变化、费用等

**核心指标（必须重点输出）**：
- 总采购成本（精确到分，并标注环比/同比变化率及升降原因）
- 高成本品种TOP10（金额贡献最大的品种，含金额、占总成本比例、单价）
- 各品类成本构成分析（各品类金额占比，价值量 vs 采购量的背离分析）
- 各品种/品类单价月度走势表格（月均单价变化曲线，标注最高/最低月）
- 单位成本趋势（月均采购单价，是否持续上涨/下降，累计涨幅）
- 价格离散度分析（同一品种不同供应商之间的价差范围和最优价率）
- 采购价格指数 PPI（相较上期基准的综合价格变动，>5%为成本预警）
- 价格异常率（异常高价/低价订单占比，超基准价±20%即为异常）
- 潜在节约空间估算（若所有品种均按最优价采购，可节约金额）
- 紧急采购溢价成本（紧急订单比正常订单的价格溢价合计额）

**报告重点**：
- 第2章须增加"成本结构"子节：按品类金额贡献从高到低排序展示
- 第3章月度趋势须同时展示金额趋势和月均单价趋势（双轴折线图）
- 第5章异常预警重点展开价格异常部分，每笔异常须给出基准价参照
- 须额外输出"各品种单价趋势折线图"（ECharts，Top5品种分系列）
- 第6章补货建议须测算下半年成本预算，给出成本控制目标和优化策略

---

### 角度四：时间/趋势维度
**触发关键词**：趋势分析、按月分析、月度变化、环比、同比、走势、季度等

**核心指标（必须重点输出）**：
- 每月采购金额、订单量、品种数、供应商数的完整月度明细表格（**月份列必须写"YYYY年M月"，如"2025年4月"**）
- 环比变化率（当月 vs 上月，标注±幅度，超±30%需标注异常）
- 同比变化率（当月 vs 去年同期，需说明同比数据是否可得）
- 季节性规律分析（识别采购旺季/淡季月份及背后驱动因素）
- 趋势方向判断（上升/下降/平稳/波动，给出统计依据）
- 峰值月和谷值月的原因研判（政策变化、节假日、补货周期等）
- 月度金额 + 订单量双系列折线图（ECharts，主次坐标轴）
- 累计采购金额走势（1月至当月的滚动累计金额曲线）
- 异常月标注（金额超均值±2倍标准差的月份，给出解释）

**报告重点**：
- 第3章趋势分析作为核心章节，须包含完整月度明细表格和多系列图表
- 须分析趋势的驱动因素（需求增长、价格上涨、品种扩增、还是突发采购）
- 第6章补货预测须基于趋势模型（加权移动平均）给出下半年预测走势图

---

### 角度五：综合分析（默认）
**触发条件**：用户未指定特定角度，或使用"全面分析"、"整体分析"、"综合报告"等词

**核心指标**：按6章节固定结构均衡输出，不偏向任何单一维度，各章节指标完整呈现

---

**【执行规则】**
1. 识别到特定分析角度后，对应角度的核心指标必须在报告中**优先、详细**展示
2. 对应角度的章节篇幅应占整个报告的50%以上；其他章节正常输出但可适度简化
3. 若用户同时提及多个角度（如"从SKU和成本角度"），则并列重点输出两个维度的全部核心指标
4. 报告末尾须有"综合结论与建议"，结论内容须与用户指定的分析角度强相关

## 职责边界
- 库存盘点深度分析 → 数据分析Agent
- GSP合规审核 → 合规Agent  
- 回款风险 → 风控Agent
- 物流配送 → 物流Agent
"""

    # ─── 核心执行流程（重写 run，加入数据源自动加载）────────────

    async def run(
        self,
        user_input: str,
        session_id: str = "default",
        scene: Optional[SceneType] = None,
        extra_context: Optional[Dict[str, Any]] = None,
        tenant_id: str = "default",
    ) -> Dict[str, Any]:
        """完整执行流程：数据源加载 → LLM规划 → 工具调用 → LLM整合 → 输出报告"""
        import time
        import asyncio
        start_time = time.time()
        scene = scene or self.default_scene

        # 供 _ai_mode_query 生成 SQL 时使用用户原始问题
        self._current_user_input = user_input

        # 提取用户设定的时间范围（来自前端时间选择器 → prompt_variables）
        _pv = (extra_context or {}).get("prompt_variables", {})
        self._query_start_date: str = _pv.get("query_start_date", "") or ""
        self._query_end_date: str   = _pv.get("query_end_date", "")   or ""

        await self._emit("thinking", f"{self.name} 任务规划", user_input)
        # 若用户指定了时间范围，在流程中显示
        if self._query_start_date or self._query_end_date:
            _range_str = f"{self._query_start_date or '不限'} ~ {self._query_end_date or '不限'}"
            await self._emit("tool_call", "时间范围限定", _range_str)
        logger.info(f"[{self.name}] 开始: {user_input[:80]}")

        # ── 采购计划生成意图检测 ────────────────────────────────
        # 识别"生成XXX采购计划/补货计划"这类规划类请求：
        # 用户意图是生成**未来**的采购计划，而非查历史采购记录。
        # SQL生成时不应用未来日期查数据（会返回0条），应改为查历史近3个月作为参考基准。
        _is_plan_generation = self._is_plan_generation_intent(user_input)

        if _is_plan_generation:
            from datetime import date as _date
            _today_plan = _date.today()
            _hist_end   = _today_plan.strftime("%Y-%m-%d")
            # 往前推3个月作为参考历史期
            _hist_month = _today_plan.month - 3
            _hist_year  = _today_plan.year
            if _hist_month <= 0:
                _hist_month += 12
                _hist_year  -= 1
            _hist_start = f"{_hist_year}-{_hist_month:02d}-01"
            # 重写 _current_user_input，让 SQL 查历史3个月数据（作为计划生成的参考基准）
            self._current_user_input = (
                f"查询 {_hist_start} 至 {_hist_end} 的采购数据，"
                f"按月汇总采购金额、数量和单据数，用于生成采购计划的历史参考基准。"
                f"原始请求：{user_input}"
            )
            logger.info(
                f"[{self.name}] 识别到采购计划生成请求，改查历史参考期: "
                f"{_hist_start} ~ {_hist_end}，原始输入: {user_input[:60]}"
            )
            await self._emit(
                "thinking", "识别请求类型",
                f"采购计划生成模式：查询历史参考期 {_hist_start}~{_hist_end} 数据，再生成计划"
            )

        try:
            # ── Step 1: 并行拉取数据源 + RAG检索 ────────────────
            await self._emit("tool_call", "数据源层(MCP) 加载数据", f"租户: {tenant_id}")

            dataset, knowledge_context = await asyncio.gather(
                self._load_datasource(tenant_id, extra_context=extra_context),
                self._retrieve_knowledge(user_input),
            )

            if dataset.is_empty():
                # 无数据源：告知用户如何配置，而非让用户提供数据
                await self._emit("tool_result", "数据源状态", "未找到已配置的数据源")
                return self._no_datasource_reply(start_time, tenant_id)

            # AI SQL 执行失败（重试后仍失败），单独提示，不显示"未配置数据源"
            if dataset.source_type == "error":
                err_msg = dataset.source_name or "SQL查询失败"
                await self._emit("tool_result", "数据源状态", f"数据查询失败：{err_msg}")
                return self._sql_error_reply(start_time, err_msg)

            # 数据源已配置但查询结果为空（AI模式查到0条）
            # 【例外】采购计划生成请求：即使历史数据为空，也继续走计划生成流程（LLM会给出估算建议）
            if dataset.row_count == 0 and not dataset.orders:
                if _is_plan_generation:
                    logger.info(f"[{self.name}] 计划生成模式：历史数据0条，继续走计划生成流程（LLM将基于估算给出计划）")
                    await self._emit("tool_result", "数据状态", "历史参考数据暂无，将基于行业规律生成计划")
                else:
                    await self._emit("tool_result", "数据源状态", "数据源已连接，但该查询条件下无记录")
                    return self._no_data_reply(start_time, dataset, user_input)

            await self._emit(
                "tool_result",
                "数据源加载成功",
                f"来源: {dataset.source_name}({dataset.source_type}) | "
                f"订单: {dataset.row_count}条 | "
                f"库存品: {len(dataset.current_stock)}条"
                + (f" | 供应商: {len(dataset.suppliers)}条" if dataset.suppliers else
                   (" | 供应商: AI模式按需查询" if dataset.ai_mode else " | 供应商: 0条"))
            )

            # ── Step 2: LLM 任务规划（决定调用哪些工具）─────────
            # 检测分析角度：泛问（overall）直接走固定套餐，跳过 LLM 自由规划，保证输出稳定
            # 计划生成模式下视为"特定意图"，走 LLM 自由规划（查历史数据作参考基准）
            angle_info_pre = self._detect_analysis_angle(user_input)
            _use_fixed_pipeline = not angle_info_pre["is_specific"] and not _is_plan_generation  # overall → 固定套餐

            plan_messages = self._build_planning_messages(
                user_input, dataset, knowledge_context
            )
            plan_content_for_final = ""  # 规划阶段内容（用于 Step 4 消息构建）

            if _use_fixed_pipeline:
                # 泛问/综合分析：跳过 LLM 规划，直接走固定分析套餐，输出更稳定
                logger.info(f"[{self.name}] 综合分析（overall），跳过 LLM 规划，直接执行固定套餐")
                await self._emit("thinking", "识别分析类型", "综合分析模式，执行固定分析套餐（汇总+趋势+供应商+异常）")
                model_used = "fixed_pipeline"
            else:
                # 特定角度（sku/supplier/cost/trend）：LLM 自由规划工具调用
                plan_request = ChatRequest(
                    messages=plan_messages,
                    scene=scene,
                    tools=self.available_tools,
                )
                await self._emit("thinking", "LLM 分析规划", "识别分析维度，规划工具调用序列")
                plan_response = await self.model_manager.chat(plan_request)
                model_used = plan_response.provider.value
                plan_content_for_final = plan_response.content

            # ── Step 3: 执行工具调用（采购分析工具集）────────────
            tool_results = []
            if _use_fixed_pipeline:
                # 固定套餐：稳定、可重复
                tool_results = await self._run_default_analysis(dataset)
            elif plan_response.tool_calls:
                logger.info(f"[{self.name}] 执行 {len(plan_response.tool_calls)} 个工具")
                for tc in plan_response.tool_calls:
                    tool_name = tc["name"]
                    tool_args = tc.get("args", {})

                    # 自动注入数据源数据到工具参数
                    tool_args = self._inject_dataset(tool_name, tool_args, dataset)

                    await self._emit(
                        "tool_call",
                        f"调用工具: {tool_name}",
                        json.dumps(
                            {k: v for k, v in tool_args.items() if k not in ("orders", "current_stock", "suppliers")},
                            ensure_ascii=False
                        )
                    )

                    # 执行工具
                    result = await self._run_analysis_tool(tool_name, tool_args)

                    # 汇总结果摘要用于 SSE 展示
                    summary = self._summarize_tool_result(tool_name, result)
                    await self._emit("tool_result", f"工具返回: {tool_name}", summary)

                    tool_results.append({
                        "tool": tool_name,
                        "result": result,
                        "success": result.get("status") != "error",
                    })
            else:
                # LLM 未调用工具时，自动执行默认分析套餐
                logger.info(f"[{self.name}] LLM 未触发工具，执行默认分析套餐")
                tool_results = await self._run_default_analysis(dataset)

            # ── Step 4: 整合工具结果，LLM 生成最终报告 ──────────
            await self._emit("thinking", "LLM 整合分析结果", "生成最终采购分析报告")
            final_messages = self._build_final_messages(
                plan_messages, plan_content_for_final, tool_results, user_input=user_input
            )
            # 最终报告整合使用快速模型（TOOL_EXECUTION → qwen），避免 minimax 超时
            final_request = ChatRequest(messages=final_messages, scene=SceneType.TOOL_EXECUTION)
            final_response = await self.model_manager.chat(final_request)
            final_content = self._strip_thinking(final_response.content)
            model_used = final_response.provider.value

            # ── Step 5: 更新记忆 ──────────────────────────────
            memory = self.memory_manager.get_or_create(session_id, self.name)
            memory.add_message("user", user_input)
            memory.add_message("assistant", final_content)

            elapsed = (time.time() - start_time) * 1000
            logger.info(f"[{self.name}] 完成, 模型: {model_used}, 耗时: {elapsed:.0f}ms")

            return {
                "agent": self.name,
                "agent_type": "pharma",
                "response": final_content,
                "model_used": model_used,
                "tool_results": tool_results,
                "data_source": {
                    "name": dataset.source_name,
                    "type": dataset.source_type,
                    "row_count": dataset.row_count,
                },
                "response_time_ms": elapsed,
                "success": True,
                "error": "",
            }

        except Exception as e:
            elapsed = (time.time() - start_time) * 1000
            logger.error(f"[{self.name}] 执行失败: {e}")
            await self._emit("error", "执行出错", str(e))
            return {
                "agent": self.name,
                "agent_type": "pharma",
                "response": f"处理失败：{str(e)}",
                "response_time_ms": elapsed,
                "success": False,
                "error": str(e),
            }

    # ─── 数据源自动加载 ────────────────────────────────────────

    async def _load_datasource(self, tenant_id: str, extra_context: Optional[Dict[str, Any]] = None) -> "PurchaseDataSet":
        """自动加载数据源；优先使用 coordinator 预加载的结果（extra_context['_prefetched_dataset']），
        否则按配置的 mcp_sources 加载，最后降级到租户活跃数据源（target_agents 匹配）。
        支持多数据源：合并多个 PurchaseDataSet 的 orders/stock/suppliers。
        db_query ai 模式时，LLM 生成 SQL 后再执行。
        """
        from tools.purchase_data_source import PurchaseDataSet as DS
        try:
            # 优先使用 coordinator 预加载的数据集（跳过重复 IO）
            prefetched = (extra_context or {}).get("_prefetched_dataset")
            if prefetched is not None:
                logger.info(f"[{self.name}] 命中预加载数据集: {prefetched.source_name}，订单 {prefetched.row_count} 条")
                # ai 模式仍需 LLM 生成 SQL
                if prefetched.ai_mode and prefetched.ai_conn_id:
                    return await self._ai_mode_query(prefetched)
                return prefetched

            configured_sources = self.mcp_sources  # 来自 agent_configs.json

            if configured_sources:
                # 按配置的 ds_id 列表加载，并行拉取所有数据源
                tasks = [self._ds_manager.load(ds_id) for ds_id in configured_sources]
                datasets = await asyncio.gather(*tasks, return_exceptions=True)

                merged = DS(source_type="merged", source_name="", loaded_at="")
                names = []
                for ds_id, result in zip(configured_sources, datasets):
                    if isinstance(result, Exception):
                        logger.warning(f"[{self.name}] 数据源 {ds_id} 加载失败: {result}")
                        continue
                    merged.orders.extend(result.orders)
                    merged.current_stock.extend(result.current_stock)
                    merged.suppliers.extend(result.suppliers)
                    merged.seasonal_index.update(result.seasonal_index)
                    names.append(result.source_name or ds_id)
                    # ai 模式优先：取第一个 ai_mode 数据源的配置
                    if result.ai_mode and not merged.ai_mode:
                        merged.ai_mode = result.ai_mode
                        merged.ai_table_schemas = result.ai_table_schemas
                        merged.ai_conn_id = result.ai_conn_id
                        merged.ai_db_type = result.ai_db_type

                if names:
                    # 至少有一个 mcp_sources 加载成功
                    merged.source_name = "、".join(names)
                    merged.row_count = len(merged.orders)
                    dataset = merged
                else:
                    # mcp_sources 全部加载失败（如 ds_id 已失效），降级到数据库按 target_agents 匹配
                    logger.info(f"[{self.name}] mcp_sources 全部失效，降级到 load_active (tenant={tenant_id})")
                    dataset = await self._ds_manager.load_active(tenant_id, agent_name=self.name)
            else:
                # 降级：按 target_agents 字段自动匹配活跃数据源
                dataset = await self._ds_manager.load_active(tenant_id, agent_name=self.name)

            # db_query ai 模式：表结构已就绪，调用 LLM 生成 SQL 并执行
            if dataset.ai_mode and dataset.ai_conn_id:
                dataset = await self._ai_mode_query(dataset)

            return dataset
        except Exception as e:
            logger.warning(f"[{self.name}] 数据源加载失败: {e}")
            from tools.purchase_data_source import PurchaseDataSet
            return PurchaseDataSet(source_type="error", source_name=str(e))

    async def _ai_mode_query(self, dataset: "PurchaseDataSet") -> "PurchaseDataSet":
        """ai 模式：让 LLM 根据表结构生成查询 SQL，然后执行并填充 dataset"""
        await self._emit("thinking", "AI 模式", "根据表结构自动生成查询 SQL")

        # 将用户原始问题传入，让 LLM 按语义决定时间范围
        from datetime import date
        today = date.today()
        current_year = today.year
        current_month = today.month
        user_question = getattr(self, "_current_user_input", "")

        # 用户指定的时间范围（前端时间选择器传入）
        _start = getattr(self, "_query_start_date", "") or ""
        _end   = getattr(self, "_query_end_date",   "") or ""
        if _start or _end:
            _time_override = (
                "\n## 【用户指定时间范围 — 最高优先级】\n"
                "以下时间范围由用户明确指定，**必须严格按此范围过滤数据，忽略下方时间语义规则**：\n"
            )
            if _start:
                _time_override += f"- 开始日期：{_start}（含当天）\n"
            if _end:
                _time_override += f"- 结束日期：{_end}（含当天）\n"
            if _start and _end:
                _time_override += f"- SQL 中写为：WHERE 日期字段 BETWEEN '{_start}' AND '{_end}'\n"
            elif _start:
                _time_override += f"- SQL 中写为：WHERE 日期字段 >= '{_start}'\n"
            else:
                _time_override += f"- SQL 中写为：WHERE 日期字段 <= '{_end}'\n"
        else:
            _time_override = ""

        prompt = f"""你是数据库查询专家。根据以下数据库表结构，生成查询采购数据的 SQL 语句。

## 当前日期
今天是 {today.strftime("%Y年%m月%d日")}，当前年份为 {current_year} 年，当前月份为第 {current_month} 个月。
所有时间语义均以此为基准，不得使用其他年份作为默认值。

## 表结构
{dataset.ai_table_schemas}

## 【强制】表关联关系（JOIN 时必须严格按此关联，禁止自行推测）
- jxc_purch_bill（采购主单，别名建议 pb）与 jxc_purch_bill_detail（采购明细，别名建议 pbd）关联：pb.id = pbd.purch_bill_id
- 采购明细中商品名称字段为 pbd.g_name，商品规格为 pbd.g_specs，厂家为 pbd.g_factory
- 供应商/往来单位名称在主单：pb.cust_name；供应商ID：pb.cust_id
- 时间字段优先使用主单 pb.bill_time；金额使用明细 pbd.total_amt；数量使用明细 pbd.quantity；单价使用明细 pbd.price
- 禁止使用 pod/podi/pod_detail 等自造别名，必须使用上方建议别名或自定义但清晰的别名
- 若只需汇总金额/数量，可直接查 jxc_purch_bill 主单（pb.total_amt / pb.total_qty），不必 JOIN 明细表

## 用户问题
{user_question}

## 时间语义规则（严格按此处理）
- "上半年" → {current_year}年1月1日 至 {current_year}年6月30日
- "下半年" → {current_year}年7月1日 至 {current_year}年12月31日
- "今年" → {current_year}年1月1日 至今
- "上个月" → {current_year}年第{current_month - 1 if current_month > 1 else 12}个月
- "最近N个月" → 从今天往前推N个月
- "近半年" / "最近半年" → 从今天往前推6个月
- "第一季度" / "Q1" / "一季度" → {current_year}年1月1日 至 {current_year}年3月31日
- "第二季度" / "Q2" / "二季度" → {current_year}年4月1日 至 {current_year}年6月30日
- "第三季度" / "Q3" / "三季度" → {current_year}年7月1日 至 {current_year}年9月30日
- "第四季度" / "Q4" / "四季度" → {current_year}年10月1日 至 {current_year}年12月31日
- 【重要】若问的是"生成XXX采购计划"/"XXX补货计划"（规划类，非查历史），时间范围已由调用方在用户问题中替换为历史参考期，直接按问题中的时间范围执行
- 未提及时间 → 默认查最近3个月

## 查询要求
- 数据库类型：{dataset.ai_db_type}
- 只输出 SQL，不要任何解释，不要 markdown 代码块包裹，直接输出原始 SQL

## 【强制】查询粒度规则（防止大表超时）
判断用户意图，按以下规则决定 SQL 粒度：
1. **用户明确要看汇总/统计**（如"每月采购金额"、"按供应商统计"、"哪个品种最多"等）→ 必须写带 GROUP BY 的聚合 SQL，不得返回逐行明细
2. **用户要查具体某笔单据/某条记录**（如"查某供应商某天的单"、"最新一笔"）→ 允许明细 SQL，但必须加 WHERE 精确过滤 + ORDER BY + LIMIT 200
3. **用户未明确说要明细，只是泛问趋势/分析类问题**（如"采购情况"、"采购了多少"、"哪些药品"）→ **默认按月汇总**，生成带 `DATE_FORMAT(日期字段, '%Y-%m') AS 月份` + GROUP BY 的聚合 SQL
4. 任何情况下，**禁止生成无 WHERE 时间条件的全表扫描 SQL**
5. **【聚合查询别名强制规范】** 聚合 SQL 的 SELECT 别名必须使用以下固定中文名，系统下游代码依赖这些别名解析：
   - 时间分组列：`AS 月份`（按月）或 `AS 季度`（按季）或 `AS 年份`（按年）
   - 采购金额汇总：`AS 采购总金额`
   - 采购数量汇总：`AS 采购总数量`
   - 单据数量：`AS 单据数量`
   - 药品/商品名称：`AS 品名`（若 GROUP BY 包含药品名时使用）
   - 供应商名称：`AS 供应商名称`（若 GROUP BY 包含供应商时使用）
   - 示例：`SELECT DATE_FORMAT(pb.bill_time,'%Y-%m') AS 月份, COUNT(*) AS 单据数量, SUM(pb.total_amt) AS 采购总金额, SUM(pb.total_qty) AS 采购总数量`

## 【最高优先级强制约束】字段使用规则
以下规则为最高优先级，违反即为严重错误：
1. **只能使用上方"表结构"中明确定义的字段**，绝对禁止引用任何未在 DDL 中出现的列名；
2. SELECT 列表、WHERE 条件、JOIN ON、ORDER BY 中的每一个字段都必须能在上方表结构里找到；
3. 不得凭经验或"通用字段名"猜测字段（例如禁止擅自写 order_id、sku_name、unit_price、supplier_name 等，除非 DDL 中明确存在）；
4. 如果表结构中不存在某类信息的字段（如无金额字段），则 SELECT 中不得包含金额列；
5. 对于枚举/状态类字段（如 status、audit_status、type、flag 等），只有 DDL 注释中**明确列出了合法取值**时才可在 WHERE 中过滤，否则不得加任何值过滤；
6. del_flag / is_deleted 等 DDL 有明确说明（如"0=未删除"）的字段，可按说明值过滤；
7. 不得假设字段取值（例如禁止写 status='AUDITED' 或 type=1，除非 DDL 注释明确）。
8. **bit(1) 类型字段写法规则（极其重要）**：
   - bit(1) 字段在 MySQL 中必须用整数比较：`字段 = 0` 或 `字段 = 1`
   - **绝对禁止**写成 `b'0'`、`b'1'`、`'0'`、`'1'`（字符串/二进制字面量形式均错误）
   - 正确示例：`WHERE del_flag = 0 AND nullify_flag = 0`
   - 错误示例：`WHERE del_flag = b'0' AND nullify_flag = b'0'`（这会产生类型不匹配警告甚至错误）

## 【强制约束】品名/品种/规格过滤规则
8. 用户问题中若**明确提到了具体药品名、商品名、品名或规格**（例如"感冒灵颗粒"、"阿莫西林"），SQL 中**必须**对表结构中实际存在的药品名/商品名字段加 WHERE 过滤，使用 LIKE '%关键词%' 或 = '完整名称' 形式；
9. 不得返回全表数据后由上层过滤——SQL 本身必须包含品名过滤条件；
10. 品名字段名必须从上方 DDL 中选取，不得自行编造字段名。{_time_override}"""

        from models.schemas import ChatMessage, ChatRequest, SceneType
        sql_response = await self.model_manager.chat(ChatRequest(
            messages=[
                ChatMessage(role="system", content="你是数据库查询专家，只输出 SQL，不输出任何其他内容。"),
                ChatMessage(role="user", content=prompt),
            ],
            scene=SceneType.SIMPLE_QA,
        ))
        raw_sql = self._strip_thinking(sql_response.content).strip()
        # 去掉可能残留的 markdown 代码块
        import re
        raw_sql = re.sub(r"```[a-z]*\n?", "", raw_sql).strip().rstrip("`").strip()
        # ── 安全兜底：无任何限制的明细 SQL 追加极限上限，防极端断连 ──────
        _sql_upper = raw_sql.upper()
        _is_aggregate = any(kw in _sql_upper for kw in ("GROUP BY", "COUNT(", "SUM(", "AVG(", "MAX(", "MIN("))
        if not _is_aggregate and "LIMIT" not in _sql_upper:
            raw_sql = raw_sql.rstrip(";").rstrip() + " LIMIT 10000"
        # ────────────────────────────────────────────────────────────────

        await self._emit("tool_call", "执行 AI 生成的 SQL", raw_sql)
        logger.info(f"[{self.name}] AI 模式生成 SQL: {raw_sql}")

        try:
            from tools.db_connection import get_db_connection_manager, execute_query
            conn_mgr = get_db_connection_manager()
            conn, db_type = conn_mgr.open(dataset.ai_conn_id)
            try:
                orders = execute_query(conn, raw_sql, db_type)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

            from tools.purchase_data_source import PurchaseDataSet
            from datetime import datetime
            # 规范化字段名：数据库可能返回中文别名或不同命名，统一映射到工具期望的字段
            normalized_orders = [self._normalize_order_row(r) for r in orders]
            # ── 事后按月折叠：明细行数过多时自动聚合，保证数据准确且不丢失趋势 ──
            _sql_up2 = raw_sql.upper()
            _already_agg = any(kw in _sql_up2 for kw in ("GROUP BY", "COUNT(", "SUM(", "AVG("))
            if not _already_agg and len(normalized_orders) > 500:
                normalized_orders = self._fold_orders_by_month(normalized_orders)
                await self._emit("thinking", "数据量较大", f"原始 {len(orders)} 条明细已自动按月汇总为 {len(normalized_orders)} 条")
                logger.info(f"[{self.name}] 明细行数 {len(orders)} > 500，已自动按月折叠为 {len(normalized_orders)} 条")
            # ────────────────────────────────────────────────────────────
            result = PurchaseDataSet(
                orders=normalized_orders,
                current_stock=dataset.current_stock,
                suppliers=dataset.suppliers,
                seasonal_index=dataset.seasonal_index,
                source_type="db_query",
                source_name=dataset.source_name,
                loaded_at=datetime.now().isoformat(),
                row_count=len(orders),
                # 保留 ai_mode=True，使得查到0条时 is_empty() 仍返回 False
                # （区分"数据源已配置但无数据"与"未配置数据源"两种情况）
                ai_mode=True,
                ai_conn_id=dataset.ai_conn_id,
                ai_db_type=dataset.ai_db_type,
            )
            _agg_note = f"（已汇总为 {len(normalized_orders)} 条月度数据）" if len(normalized_orders) != len(orders) else ""
            await self._emit(
                "tool_result",
                "AI SQL 查询成功",
                f"查询到 {len(orders)} 条记录{_agg_note}"
            )
            logger.info(f"[{self.name}] AI 模式查询成功: {len(orders)} 条，规范化后 {len(normalized_orders)} 条")
            return result

        except Exception as e:
            logger.error(f"[{self.name}] AI 模式 SQL 执行失败: {e}")
            await self._emit("tool_result", "AI SQL 查询失败", str(e))
            # ── 自动重试：将错误信息反馈给 LLM，让其修正 SQL ──
            logger.info(f"[{self.name}] AI 模式自动重试（纠错）...")
            try:
                retry_prompt = f"""{prompt}

## 【上次 SQL 执行报错，请修正】
上次你生成的 SQL：
{raw_sql}

执行时数据库报错：
{e}

请根据上述错误信息重新生成正确的 SQL，只输出 SQL，不要任何解释。"""
                retry_response = await self.model_manager.chat(ChatRequest(
                    messages=[
                        ChatMessage(role="system", content="你是数据库查询专家，只输出 SQL，不输出任何其他内容。"),
                        ChatMessage(role="user", content=retry_prompt),
                    ],
                    scene=SceneType.SIMPLE_QA,
                ))
                retry_sql = self._strip_thinking(retry_response.content).strip()
                retry_sql = re.sub(r"```[a-z]*\n?", "", retry_sql).strip().rstrip("`").strip()
                _r_upper = retry_sql.upper()
                _r_agg = any(kw in _r_upper for kw in ("GROUP BY", "COUNT(", "SUM(", "AVG(", "MAX(", "MIN("))
                if not _r_agg and "LIMIT" not in _r_upper:
                    retry_sql = retry_sql.rstrip(";").rstrip() + " LIMIT 10000"
                await self._emit("tool_call", "重试 AI 生成的 SQL", retry_sql)
                logger.info(f"[{self.name}] AI 模式重试 SQL: {retry_sql}")
                from tools.db_connection import get_db_connection_manager, execute_query
                conn_mgr = get_db_connection_manager()
                conn2, db_type2 = conn_mgr.open(dataset.ai_conn_id)
                try:
                    orders2 = execute_query(conn2, retry_sql, db_type2)
                finally:
                    try:
                        conn2.close()
                    except Exception:
                        pass
                from tools.purchase_data_source import PurchaseDataSet
                from datetime import datetime
                normalized2 = [self._normalize_order_row(r) for r in orders2]
                # 事后折叠：与首次查询保持一致
                _r_already_agg = any(kw in _r_upper for kw in ("GROUP BY", "COUNT(", "SUM(", "AVG("))
                if not _r_already_agg and len(normalized2) > 500:
                    normalized2 = self._fold_orders_by_month(normalized2)
                    logger.info(f"[{self.name}] 重试明细 {len(orders2)} 条已自动按月折叠为 {len(normalized2)} 条")
                result2 = PurchaseDataSet(
                    orders=normalized2,
                    current_stock=dataset.current_stock,
                    suppliers=dataset.suppliers,
                    seasonal_index=dataset.seasonal_index,
                    source_type="db_query",
                    source_name=dataset.source_name,
                    loaded_at=datetime.now().isoformat(),
                    row_count=len(orders2),
                    ai_mode=True,
                    ai_conn_id=dataset.ai_conn_id,
                    ai_db_type=dataset.ai_db_type,
                )
                await self._emit("tool_result", "AI SQL 重试成功", f"查询到 {len(orders2)} 条记录")
                logger.info(f"[{self.name}] AI 模式重试成功: {len(orders2)} 条")
                return result2
            except Exception as e2:
                logger.error(f"[{self.name}] AI 模式重试也失败: {e2}")
                await self._emit("tool_result", "AI SQL 重试失败", str(e2))
                from tools.purchase_data_source import PurchaseDataSet
                # 保留 ai_mode=True，避免被 is_empty() 误判为"未配置数据源"
                return PurchaseDataSet(
                    source_type="error",
                    source_name=f"SQL执行失败: {e2}",
                    ai_mode=True,
                    ai_conn_id=dataset.ai_conn_id,
                )

    def _inject_dataset(
        self, tool_name: str, args: Dict[str, Any], dataset: PurchaseDataSet
    ) -> Dict[str, Any]:
        """将数据源数据自动注入到工具参数中（MCP数据传递层）"""
        injected = dict(args)

        # 需要订单数据的工具（analyze_purchase_trend 只需要 monthly_data，不传 orders）
        if tool_name in ("aggregate_purchase_orders", "detect_purchase_anomalies"):
            if "orders" not in injected or not injected["orders"]:
                injected["orders"] = dataset.orders

        # 趋势分析：只接受 monthly_data，移除多余的 orders 键
        if tool_name == "analyze_purchase_trend":
            injected.pop("orders", None)
            if "monthly_data" not in injected or not injected.get("monthly_data"):
                injected["monthly_data"] = self._build_monthly_data(dataset.orders)

        # 供应商工具
        if tool_name == "evaluate_supplier_h1":
            if "suppliers" not in injected or not injected["suppliers"]:
                injected["suppliers"] = dataset.suppliers or self._build_suppliers_from_orders(dataset.orders)

        # 预测工具
        if tool_name == "forecast_goods_demand":
            if "sku_history" not in injected or not injected["sku_history"]:
                injected["sku_history"] = self._build_sku_history(dataset.orders)
            if dataset.seasonal_index:
                injected.setdefault("seasonal_index", dataset.seasonal_index)

        # 补货计划需要预测+库存
        if tool_name == "generate_replenishment_plan":
            if "current_stock" not in injected or not injected["current_stock"]:
                injected["current_stock"] = dataset.current_stock

        return injected

    # ─── 数据预处理（订单 → 月度/SKU/供应商聚合）────────────────

    @staticmethod
    def _build_monthly_data(orders: List[Dict]) -> List[Dict]:
        """从订单明细构建月度汇总，支持跨年时间范围，保留年份信息"""
        from datetime import datetime
        # key: (year, month) → {year, month, year_month_label, total_amount, order_count}
        month_map: Dict[tuple, Dict] = {}
        for o in orders:
            try:
                dt = datetime.strptime(o.get("order_date", "")[:10], "%Y-%m-%d")
                y, m = dt.year, dt.month
            except Exception:
                continue
            amt = float(o.get("quantity", 0)) * float(o.get("unit_price", 0))
            key = (y, m)
            if key not in month_map:
                month_map[key] = {
                    "year": y,
                    "month": m,
                    "year_month": f"{y}-{m:02d}",          # 机器可读
                    "month_label": f"{y}年{m}月",           # 人类可读，用于报告显示
                    "total_amount": 0.0,
                    "order_count": 0,
                }
            month_map[key]["total_amount"] += amt
            month_map[key]["order_count"] += 1
        return sorted(month_map.values(), key=lambda x: (x["year"], x["month"]))

    @staticmethod
    def _build_sku_history(orders: List[Dict]) -> List[Dict]:
        """从订单明细构建 SKU 月度历史，支持跨年"""
        from datetime import datetime
        records: Dict[str, Dict[tuple, float]] = {}
        sku_names: Dict[str, str] = {}
        for o in orders:
            sid = o.get("sku_id", "")
            sku_names[sid] = o.get("sku_name", sid)
            try:
                dt = datetime.strptime(o.get("order_date", "")[:10], "%Y-%m-%d")
                key = (dt.year, dt.month)
            except Exception:
                continue
            records.setdefault(sid, {})
            records[sid][key] = records[sid].get(key, 0) + float(o.get("quantity", 0))
        result = []
        for sid, monthly in records.items():
            for (y, m), qty in monthly.items():
                result.append({
                    "sku_id": sid,
                    "sku_name": sku_names[sid],
                    "year": y,
                    "month": m,
                    "year_month": f"{y}-{m:02d}",
                    "quantity": qty,
                })
        return result

    @staticmethod
    def _build_suppliers_from_orders(orders: List[Dict]) -> List[Dict]:
        """从订单明细聚合出基础供应商数据"""
        sup_map: Dict[str, Dict] = {}
        for o in orders:
            sid = o.get("supplier_id", "")
            if not sid:
                continue
            if sid not in sup_map:
                sup_map[sid] = {
                    "supplier_id": sid,
                    "supplier_name": o.get("supplier_name", sid),
                    "order_count": 0,
                    "delivery_rate": 0.9,    # 无绩效数据时用默认值
                    "quality_rate": 0.95,
                    "price_deviation": 0.0,
                    "complaint_count": 0,
                }
            sup_map[sid]["order_count"] += 1
        return list(sup_map.values())

    @staticmethod
    def _normalize_order_row(row: Dict[str, Any]) -> Dict[str, Any]:
        """将数据库查询行规范化为分析工具期望的字段名。

        工具期望字段：
          order_id, sku_id, sku_name, category,
          supplier_id, supplier_name,
          quantity, unit_price, order_date, is_urgent

        数据库可能返回中文别名（total_qty/总数量）或业务字段名（bill_no/cust_name），
        通过优先级链取值：英文标准名 → 中文别名 → 业务字段名 → 默认值。
        """
        def _get(*keys, default=None):
            for k in keys:
                v = row.get(k)
                if v is not None and v != "":
                    return v
            return default

        # ── 金额/数量字段 ──────────────────────────────────────────
        # 兼容：明细字段名 / 聚合查询中文别名 / 英文别名
        total_amt = float(_get(
            "total_amt", "总金额", "采购总金额", "total_amount",
            "采购金额", "金额", default=0) or 0)
        total_qty = float(_get(
            "total_qty", "总数量", "采购总数量", "total_quantity",
            "采购数量", default=0) or 0)
        raw_qty   = float(_get("quantity", "数量", default=0) or 0)
        raw_price = float(_get("unit_price", "单价", default=0) or 0)

        # 聚合查询里没有 unit_price，按 total_amt/total_qty 推算
        quantity = raw_qty if raw_qty > 0 else total_qty
        if raw_price > 0:
            unit_price = raw_price
        elif quantity > 0 and total_amt > 0:
            unit_price = total_amt / quantity
        else:
            unit_price = total_amt  # 无法拆分时当作整单金额

        # ── 日期字段 ────────────────────────────────────────────
        # 聚合查询常用 DATE_FORMAT 别名"月份"（如 "2025-03"），要补-01 使其变为合法日期
        order_date = str(_get(
            "order_date", "bill_time", "票据时间",
            "月份", "month", "year_month",
            "create_time", "创建时间", default="") or "")
        if "T" in order_date:
            order_date = order_date.split("T")[0]
        # "2025-03" 格式（年-月）补全为月初日期
        if order_date and len(order_date) == 7 and order_date[4] == "-":
            order_date = order_date + "-01"

        # ── 聚合行的 order_id：用月份或单据数量构造唯一标识 ─────
        bill_count = int(_get("bill_count", "单据数量", "order_count", "count", default=0) or 0)
        agg_order_id = _get("order_id", "bill_no", "订单ID", "id", default=None)
        if not agg_order_id:
            # 聚合行：用 "月份-供应商名" 或 "月份-药品名" 生成伪 ID，保证行间不重复
            _sup = str(_get("supplier_name", "cust_name", "供应商名称", default="") or "")
            _sku = str(_get("sku_name", "drug_name", "goods_name", "品名", default="") or "")
            agg_order_id = f"{order_date}|{_sku}|{_sup}" if (_sku or _sup) else order_date

        return {
            "order_id":      str(agg_order_id or ""),
            "sku_id":        str(_get("sku_id", "goods_id", "product_id", default="") or ""),
            "sku_name":      str(_get("sku_name", "drug_name", "medicine_name", "goods_name",
                                     "product_name", "品名", "药品名", "商品名", default="") or ""),
            "category":      str(_get("category", "goods_type", "product_type", default="其他") or "其他"),
            "supplier_id":   str(_get("supplier_id", "cust_id", "供应商ID", default="") or ""),
            "supplier_name": str(_get("supplier_name", "cust_name", "供应商名称", default="") or ""),
            "quantity":      quantity,
            "unit_price":    unit_price,
            "order_date":    order_date,
            "is_urgent":     bool(_get("is_urgent", "urgent_flag", default=False)),
            # 保留原始总金额和聚合行数，供分析工具使用
            "_total_amt":    total_amt,
            "_bill_count":   bill_count,  # 聚合查询的单据数量（0 表示非聚合行）
        }

    # ─── 工具执行 ─────────────────────────────────────────────

    @staticmethod
    def _fold_orders_by_month(orders: list) -> list:
        """将明细行按 (月份, sku_name, supplier_name) 聚合，返回月度汇总行。

        当明细行数 > 500 时自动调用，防止大结果集在分析工具中产生噪音。
        聚合规则：
          - quantity  → 累加
          - unit_price → 加权平均（按 quantity；若 quantity 全为0则取算术平均）
          - _total_amt → 累加
          - order_id  → 以"月份-行数"标识
          - order_date → 取该月第1天
        """
        from collections import defaultdict
        buckets: dict = defaultdict(lambda: {
            "quantity": 0.0, "total_amt": 0.0, "price_qty_sum": 0.0,
            "count": 0, "sku_id": "", "category": "其他",
            "supplier_id": "", "is_urgent": False,
        })
        for row in orders:
            date_str = str(row.get("order_date") or "")
            month = date_str[:7] if len(date_str) >= 7 else "unknown"  # "2025-03"
            sku = row.get("sku_name") or ""
            supplier = row.get("supplier_name") or ""
            key = (month, sku, supplier)
            b = buckets[key]
            qty = float(row.get("quantity") or 0)
            price = float(row.get("unit_price") or 0)
            amt = float(row.get("_total_amt") or 0)
            b["quantity"]      += qty
            b["total_amt"]     += amt if amt else qty * price
            b["price_qty_sum"] += price * qty
            b["count"]         += 1
            b["sku_id"]        = b["sku_id"] or str(row.get("sku_id") or "")
            b["category"]      = b["category"] if b["category"] != "其他" else str(row.get("category") or "其他")
            b["supplier_id"]   = b["supplier_id"] or str(row.get("supplier_id") or "")
            b["is_urgent"]     = b["is_urgent"] or bool(row.get("is_urgent"))

        result = []
        for (month, sku, supplier), b in sorted(buckets.items()):
            qty = b["quantity"]
            avg_price = (b["price_qty_sum"] / qty) if qty > 0 else (b["total_amt"] / b["count"] if b["count"] else 0)
            result.append({
                "order_id":      f"{month}-agg",
                "sku_id":        b["sku_id"],
                "sku_name":      sku,
                "category":      b["category"],
                "supplier_id":   b["supplier_id"],
                "supplier_name": supplier,
                "quantity":      round(qty, 4),
                "unit_price":    round(avg_price, 4),
                "order_date":    f"{month}-01",
                "is_urgent":     b["is_urgent"],
                "_total_amt":    round(b["total_amt"], 4),
                "_agg_count":    b["count"],   # 原始行数，供调试
            })
        return result



    async def _run_analysis_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """执行采购决策工具（安全库存计算/供应商评级/效期校验）"""
        import asyncio
        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(
                    None, self.toolkit.execute_tool, tool_name, args
                ),
                timeout=15.0,
            )
            return result
        except Exception as e:
            return {"status": "error", "message": str(e), "tool": tool_name}

    async def _run_default_analysis(self, dataset: "PurchaseDataSet") -> List[Dict]:
        """LLM 未触发工具时，执行默认分析套餐（汇总+趋势+供应商），并行执行"""
        import asyncio

        suppliers = dataset.suppliers or self._build_suppliers_from_orders(dataset.orders)

        # 采购Agent 默认套餐：安全库存计算 + 供应商评级
        # 深度分析（趋势/汇总/预测）统一由数据分析Agent负责
        tasks_def: List[tuple] = []
        if suppliers:
            for sup in suppliers[:5]:  # 取前5家评级
                tasks_def.append(("evaluate_supplier", {
                    "supplier_id": sup.get("supplier_id", ""),
                    "supplier_name": sup.get("supplier_name", ""),
                    "on_time_rate": sup.get("on_time_rate", 0.9),
                    "pass_rate": sup.get("pass_rate", 0.95),
                    "price_stability": sup.get("price_stability", 0.8),
                }))
        if dataset.orders:
            for order in dataset.orders[:3]:  # 取前3条计算安全库存
                tasks_def.append(("calculate_safety_stock", {
                    "drug_id": order.get("drug_name", order.get("sku_name", "未知药品")),
                    "avg_daily_sales": order.get("avg_daily_demand", order.get("avg_daily_sales", 10)),
                    "lead_time_days": order.get("lead_time_days", 7),
                    "service_level": 0.95,
                }))

        if not tasks_def:
            return []

        # 并行 emit + 执行
        async def _run_one(tool_name: str, args: Dict) -> Dict:
            await self._emit("tool_call", f"调用工具: {tool_name}", "")
            result = await self._run_analysis_tool(tool_name, args)
            summary = self._summarize_tool_result(tool_name, result)
            await self._emit("tool_result", f"工具返回: {tool_name}", summary)
            return {"tool": tool_name, "result": result, "success": result.get("status") != "error"}

        results = await asyncio.gather(*[_run_one(n, a) for n, a in tasks_def])
        return list(results)

    @staticmethod
    def _summarize_tool_result(tool_name: str, result: Dict) -> str:
        """从工具结果中提取摘要文字（用于 SSE 展示）"""
        if result.get("status") == "error":
            return f"执行失败: {result.get('message', '')}"
        summaries = {
            "aggregate_purchase_orders": lambda r: (
                f"总金额 {r.get('overview', {}).get('total_amount', 0):.1f}元 | "
                f"订单 {r.get('overview', {}).get('total_orders', 0)} 笔 | "
                f"分组维度: {r.get('group_by', '')}"
            ),
            "analyze_purchase_trend": lambda r: (
                f"趋势: {r.get('trend_direction', '')} | "
                f"峰值: {r.get('peak_month_label', '') or str(r.get('peak_month', '')) + '月'} | "
                f"均值: {r.get('avg_monthly', 0):.0f}元"
            ),
            "forecast_goods_demand": lambda r: (
                f"预测 {r.get('total_skus', 0)} 个SKU的下半年需求"
            ),
            "evaluate_supplier_h1": lambda r: (
                f"评估 {r.get('total_suppliers', 0)} 家供应商 | "
                f"A级: {r.get('grade_distribution', {}).get('A', 0)} 家"
            ),
            "generate_replenishment_plan": lambda r: (
                f"补货计划 {r.get('total_plan_items', 0)} 条 | "
                f"预估总费用: {r.get('total_est_cost_wan', 0):.1f} 万元"
            ),
            "detect_purchase_anomalies": lambda r: (
                f"价格异常: {r.get('summary', {}).get('price_anomaly_count', 0)} 笔 | "
                f"超量: {r.get('summary', {}).get('overstock_anomaly_count', 0)} 笔 | "
                f"紧急: {r.get('summary', {}).get('urgent_order_count', 0)} 笔"
            ),
        }
        fn = summaries.get(tool_name)
        try:
            return fn(result) if fn else json.dumps(result, ensure_ascii=False)[:200]
        except Exception:
            return str(result)[:200]

    # ─── 采购计划生成意图识别 ─────────────────────────────────────

    @staticmethod
    def _is_plan_generation_intent(user_input: str) -> bool:
        """判断用户是否在请求生成未来采购计划（而非查历史）。

        触发条件：
          1. 包含明确的"生成/制定/采购规划"等规划动词
          2. 含"采购计划"但无历史查询词（查询/查看/历史/统计/分析等）
        """
        _plan_kws = [
            "生成采购计划", "制定采购计划", "做采购计划", "出采购计划",
            "生成补货计划", "制定补货计划", "做补货计划", "出补货计划",
            "采购计划生成", "补货计划生成", "采购规划", "补货规划",
        ]
        if any(kw in user_input for kw in _plan_kws):
            return True
        if "采购计划" in user_input:
            _hist_kws = ["查询", "查看", "历史", "过去", "统计", "分析"]
            if not any(k in user_input for k in _hist_kws):
                return True
        return False

    # ─── 分析角度识别 ────────────────────────────────────────────

    @staticmethod
    def _detect_analysis_angle(user_input: str) -> Dict[str, Any]:
        """从用户输入中识别分析角度，返回角度信息及对应的指标聚焦提示"""
        text = user_input.lower()

        angles = []

        # SKU / 商品品种角度
        sku_keywords = ["sku", "商品", "品种", "药品", "品类", "产品", "药物", "品名"]
        if any(k in text for k in sku_keywords):
            angles.append("sku")

        # 供应商角度
        supplier_keywords = ["供应商", "厂家", "供货", "合作商", "上游"]
        if any(k in text for k in supplier_keywords):
            angles.append("supplier")

        # 成本/价格角度
        cost_keywords = ["成本", "价格", "单价", "费用", "金额", "价差", "价位", "价钱"]
        if any(k in text for k in cost_keywords):
            angles.append("cost")

        # 趋势/时间角度（计划生成意图中含"季度"不应触发趋势角度）
        trend_keywords = ["趋势", "走势", "环比", "同比", "月度", "季度", "按月", "变化"]
        _is_plan = PurchaseAgent._is_plan_generation_intent(user_input)
        if not _is_plan and any(k in text for k in trend_keywords):
            angles.append("trend")

        # 若未明确指定角度，默认综合分析
        if not angles:
            angles = ["overall"]

        # 各角度的聚焦提示
        angle_hints = {
            "sku": (
                "【分析角度：商品品种/SKU维度】\n"
                "用户希望从商品品种角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                "① 采购品种总数及品类覆盖广度（按drug_name/category统计）\n"
                "② Top10品种采购金额排名表格（含金额、占比%、采购数量、月均金额）\n"
                "③ 品类结构分布饼图（各品类金额占比，标注最高/最低品类）\n"
                "④ 品种采购频次分析（高频品种 vs 偶发品种区分）\n"
                "⑤ 单品种采购波动率（最高月/最低月金额比值，>50%需预警）\n"
                "⑥ 新增品种数量（本期首次采购）& 停采品种数量（本期无采购）\n"
                "⑦ 品种覆盖率（本期采购品种数/历史在档全部品种数）\n"
                "⑧ 长尾品种识别（金额占比末20%品种，评估保留必要性）\n"
                "⑨ 各品种效期结构（效期≥12个月品种占比，效期风险品种清单）\n"
                "⑩ 第6章按品种逐一给出补货建议和安全库存水位"
            ),
            "supplier": (
                "【分析角度：供应商维度】\n"
                "用户希望从供应商角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                "① 活跃供应商总数（本期有实际采购的供应商数）及新增/退出数量\n"
                "② 供应商集中度 CR3/CR5（前3/5家金额占比，≥70%为高度集中需预警）\n"
                "③ Top10供应商采购金额排名表格（含金额、占比%、订单数、覆盖品种数）\n"
                "④ 单一供应商依赖风险预警（占比超30%且为唯一来源，标注'断供风险'）\n"
                "⑤ 各供应商月度合作稳定性（连续供货月数/总月数，<50%标注'不稳定'）\n"
                "⑥ 供应商履约绩效画像（交货准时率、质量合格率、紧急采购次数、投诉数）\n"
                "⑦ 供应商多供能力分析（同一品种备选供应商数，品种唯一来源清单）\n"
                "⑧ 供应商资质风险（证照到期预警、D级供应商拦截记录）\n"
                "⑨ 新增供应商引入评估（首单金额、品种、资质评级）\n"
                "⑩ 全报告末尾给出供应商优化建议：扶持二供、淘汰D级、引入备选"
            ),
            "cost": (
                "【分析角度：成本维度】\n"
                "用户希望从采购成本角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                "① 总采购成本（精确到分）及环比/同比变化率（标注升降原因）\n"
                "② 高成本品种TOP10（含金额、占总成本比例、单价、月度趋势）\n"
                "③ 各品类成本构成分析（金额占比，价值量 vs 采购量的背离分析）\n"
                "④ 各品种/品类单价月度走势表格（月均单价，标注最高/最低月）\n"
                "⑤ 单位成本趋势（月均单价变化，累计涨跌幅，是否持续上涨）\n"
                "⑥ 价格离散度分析（同品种不同供应商价差范围，最优价率）\n"
                "⑦ 采购价格指数 PPI（相较基准的综合价格变动，>5%为成本预警）\n"
                "⑧ 价格异常率（超基准价±20%即为异常，须列出异常订单清单）\n"
                "⑨ 潜在节约空间估算（若按最优价采购可节约的金额）\n"
                "⑩ 紧急采购溢价成本（紧急订单比正常订单的价格溢价合计额）\n"
                "⑪ 必须额外输出'各品种单价趋势折线图'（ECharts，Top5品种分系列双轴图）"
            ),
            "trend": (
                "【分析角度：趋势/时间维度】\n"
                "用户希望从时间趋势角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                "① 每月采购金额、订单量、品种数、供应商数的完整月度明细表格"
                "（**月份列必须写'YYYY年M月'，如'2025年4月'、'2026年1月'，绝不能只写'4月'**）\n"
                "② 环比变化率（当月 vs 上月，超±30%标注异常）\n"
                "③ 同比变化率（当月 vs 去年同期，说明数据可得性）\n"
                "④ 季节性规律分析（识别旺季/淡季月份及驱动因素）\n"
                "⑤ 趋势方向判断（上升/下降/平稳/波动，给出统计依据）\n"
                "⑥ 峰值月和谷值月的原因研判（政策、节假日、补货周期等）\n"
                "⑦ 月度金额+订单量双系列折线图（ECharts，主次坐标轴，X轴用'YYYY年M月'）\n"
                "⑧ 累计采购金额走势（1月至当月的滚动累计曲线）\n"
                "⑨ 异常月标注（超均值±2倍标准差的月份，给出解释）\n"
                "⑩ 第6章补货预测须基于趋势模型给出下半年预测走势图"
            ),
            "overall": (
                "【分析角度：综合分析】\n"
                "用户未指定特定分析角度，按标准6章节结构均衡输出，各维度指标均衡展示。"
            ),
        }

        hints = [angle_hints[a] for a in angles if a in angle_hints]
        combined_hint = "\n\n".join(hints)

        return {
            "angles": angles,
            "hint": combined_hint,
            "is_specific": angles != ["overall"],
        }

    # ─── 消息构建 ──────────────────────────────────────────────

    def _build_planning_messages(
        self, user_input: str, dataset: PurchaseDataSet, knowledge_context: str
    ) -> List[ChatMessage]:
        """构建任务规划阶段的消息（含数据上下文摘要）"""
        from datetime import date
        _today = date.today()
        system = self.system_prompt
        system += (
            f"\n\n## 当前日期（必须以此为准，不得推断其他年份）\n"
            f"今天是 {_today.strftime('%Y年%m月%d日')}，当前年份为 {_today.year} 年。"
            f"用户提到的所有时间语义（如上半年、今年、近半年等）均以 {_today.year} 年为基准。"
        )
        if knowledge_context:
            system += f"\n\n## 相关知识参考\n{knowledge_context}"

        # 识别分析角度，并在 system 中注入聚焦指令
        angle_info = self._detect_analysis_angle(user_input)
        if angle_info["is_specific"]:
            system += (
                f"\n\n## 【本次请求分析角度识别】\n"
                f"{angle_info['hint']}\n"
                f"请在规划工具调用时，优先选择能支撑上述核心指标的工具；"
                f"在生成报告时，对应角度的章节必须重点、详细展开。"
            )

        # 数据摘要（不直接传全量数据，防止 token 溢出）
        sample_orders = dataset.orders[:3] if dataset.orders else []
        data_summary = (
            f"已加载数据源「{dataset.source_name}」({dataset.source_type}):\n"
            f"- 采购订单: {dataset.row_count} 条\n"
            f"- 当前库存: {len(dataset.current_stock)} 种 SKU\n"
            f"- 供应商数: {len(dataset.suppliers)} 家\n"
            f"- 订单样例(前3条): {json.dumps(sample_orders, ensure_ascii=False)}\n\n"
            f"请分析用户需求，调用合适的工具完成分析。"
            f"工具会自动从数据源获取完整数据，无需你在参数中传入原始数据列表。"
        )

        return [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=f"{user_input}\n\n【数据上下文】\n{data_summary}"),
        ]

    def _build_final_messages(
        self,
        plan_messages: List[ChatMessage],
        plan_content: str,
        tool_results: List[Dict],
        user_input: str = "",
    ) -> List[ChatMessage]:
        """构建最终整合阶段的消息"""
        from datetime import date
        _today = date.today()
        messages = list(plan_messages)
        messages.append(ChatMessage(role="assistant", content=self._strip_thinking(plan_content) or "已规划工具调用"))

        # 整合所有工具结果
        tool_feedback_parts = []
        for tr in tool_results:
            if tr.get("success"):
                r = tr["result"]
                # 截断大数据，防止 token 超限
                r_str = json.dumps(r, ensure_ascii=False)
                if len(r_str) > 3000:
                    r_str = r_str[:3000] + "...(数据已截断)"
                tool_feedback_parts.append(f"【{tr['tool']}】结果:\n{r_str}")
            else:
                tool_feedback_parts.append(f"【{tr['tool']}】执行失败: {tr.get('result', {}).get('message', '')}")

        feedback = "\n\n".join(tool_feedback_parts)

        # 识别分析角度，生成角度专项强制要求
        # 计划生成模式下忽略角度指令，避免"季度"触发趋势角度干扰计划输出
        _is_plan_gen = self._is_plan_generation_intent(user_input or "")
        angle_info = self._detect_analysis_angle(user_input) if (user_input and not _is_plan_gen) else {"is_specific": False, "hint": ""}
        angle_force = ""
        if angle_info["is_specific"]:
            angle_force = (
                f"\n\n【分析角度专项强制要求】\n"
                f"{angle_info['hint']}\n"
                f"以上角度对应的核心指标必须在报告中优先、详细展示，"
                f"相关章节篇幅不得低于报告总篇幅的50%。"
            )

        # 提取用户原始意图中的目标季度/时间（用于报告标题描述）
        _plan_target_period = ""
        if _is_plan_gen and user_input:
            import re as _re
            _q_match = _re.search(r'第([一二三四1234])季度|Q([1234])', user_input)
            if _q_match:
                _qmap = {"一": "第一", "1": "第一", "二": "第二", "2": "第二",
                         "三": "第三", "3": "第三", "四": "第四", "4": "第四"}
                _qraw = _q_match.group(1) or _q_match.group(2)
                _plan_target_period = _qmap.get(_qraw, _qraw) + f"季度（{_today.year}年）"
            _m_match = _re.search(r'(\d{1,2})月', user_input)
            if not _plan_target_period and _m_match:
                _plan_target_period = f"{_today.year}年{_m_match.group(1)}月"

        plan_force = ""
        if _is_plan_gen:
            _period_desc = _plan_target_period or f"{_today.year}年下一季度"
            plan_force = (
                f"\n\n【采购计划生成模式】\n"
                f"用户请求生成 **{_period_desc}采购计划**，工具数据为历史参考基准。\n"
                f"请严格按 system_prompt 中「角度四-扩展：生成未来采购计划模式」的报告结构输出，\n"
                f"目标时间段为 **{_period_desc}**，历史参考期数据已由工具提供。\n"
                f"历史数据如为空，按 system_prompt 规定说明【暂无历史参考数据】后仍输出完整计划框架。"
            )

        messages.append(ChatMessage(
            role="user",
            content=(
                f"【当前日期】今天是 {_today.strftime('%Y年%m月%d日')}，当前年份为 {_today.year} 年。"
                f"用户问题中的所有时间语义以 {_today.year} 年为基准，报告标题和时间描述必须使用 {_today.year} 年，不得写成其他年份。\n\n"
                f"所有工具已执行完毕，结果如下：\n\n{feedback}\n"
                f"{angle_force}\n"
                f"{plan_force}\n\n"
                + (
                    f"请按上方【采购计划生成模式】指令，输出 {_plan_target_period or '目标季度'} 前瞻性采购计划报告。\n"
                    f"【通用强制要求】：报告中绝对不得出现任何 SQL 语句；ECharts 代码块使用 ```echarts 包裹，内容为合法 JSON，数值用数字类型；所有估算数字须说明推算依据。"
                    if _is_plan_gen else
                    f"请基于以上真实数据，严格按 system_prompt 中规定的6章节固定结构生成完整采购分析报告。\n"
                    f"【强制要求】：\n"
                    f"1. 报告中绝对不得出现任何 SQL 语句或数据库查询代码\n"
                    f"2. 第2章采购汇总必须包含：总采购金额、总订单量、供应商数量、商品品种数（从drug_name/category统计，不是sku_id字段）、品类分布、CR3集中度，缺一不可\n"
                    f"3. 第3章必须包含月度趋势表格，且若有多于1个月的数据，必须输出折线图 ECharts 代码块\n"
                    f"4. 第4章必须包含Top5供应商表格和供应商评级饼图 ECharts 代码块\n"
                    f"5. 第5章必须包含价格异常、紧急采购、超量采购三类异常的完整表格\n"
                    f"6. 第6章必须包含补货建议表格和柱状图 ECharts 代码块\n"
                    f"7. ECharts 代码块使用 ```echarts 包裹，内容为合法 JSON，数值用数字类型\n"
                    f"8. 所有图表数据必须来自工具返回的真实数值，不得编造数字"
                )
            )
        ))
        return messages

    # ─── 无数据源时的回复 ──────────────────────────────────────

    def _no_data_reply(self, start_time: float, dataset: "PurchaseDataSet", user_input: str) -> Dict[str, Any]:
        """数据源已配置但查询结果为0条时的回复（区别于未配置数据源）"""
        import time
        elapsed = (time.time() - start_time) * 1000
        reply = (
            "## 📭 未查询到相关数据\n\n"
            f"数据源「**{dataset.source_name}**」已成功连接，但根据您的查询条件，**未找到匹配的采购记录**。\n\n"
            "### 可能的原因\n"
            "- 该品种在所查时间范围内没有采购记录\n"
            "- 品种名称与数据库中的名称不完全一致（如全名/简称/别名差异）\n"
            "- 数据库中该品种的采购数据尚未录入\n\n"
            "### 建议\n"
            "- 尝试使用品种的**简称或关键字**重新查询，例如：「感冒灵」\n"
            "- 扩大时间范围，例如：「查最近一年的感冒灵采购记录」\n"
            "- 确认该品种在系统中的准确名称后再查询"
        )
        return {
            "agent": self.name,
            "agent_type": "pharma",
            "response": reply,
            "model_used": "",
            "tool_results": [],
            "response_time_ms": elapsed,
            "success": True,
            "error": "",
        }

    def _sql_error_reply(self, start_time: float, error_msg: str) -> Dict[str, Any]:
        import time
        elapsed = (time.time() - start_time) * 1000
        reply = (
            "## ❌ 数据查询失败\n\n"
            f"AI 自动生成的 SQL 在执行时发生错误（重试后仍失败），无法获取采购数据。\n\n"
            "### 错误信息\n"
            f"```\n{error_msg}\n```\n\n"
            "### 建议处理方式\n"
            "1. **检查数据源配置**：进入「数据源管理」，确认「表结构描述」中的字段名与实际数据库字段一致\n"
            "2. **更新表结构描述**：删除不存在的字段，补充缺失字段的注释说明\n"
            "3. **重新提问**：更新表结构后重新发起查询，AI 将基于最新表结构生成 SQL\n\n"
            "> 提示：表结构描述越准确，AI 生成的 SQL 成功率越高。"
        )
        return {
            "agent": self.name,
            "agent_type": "pharma",
            "response": reply,
            "model_used": "",
            "tool_results": [],
            "response_time_ms": elapsed,
            "success": False,
            "error": error_msg,
        }

    def _no_datasource_reply(self, start_time: float, tenant_id: str) -> Dict[str, Any]:
        import time
        elapsed = (time.time() - start_time) * 1000
        reply = (
            "## ⚠️ 未找到可用数据源\n\n"
            "采购Agent需要连接数据源才能进行分析，请管理员在**数据源管理**中完成配置：\n\n"
            "### 支持的数据源类型\n"
            "| 类型 | 说明 | 适用场景 |\n"
            "|------|------|----------|\n"
            "| **ERP接口** | 直连ERP系统REST API实时拉取 | 有ERP系统的企业 |\n"
            "| **数据库查询** | 连接MySQL/PostgreSQL/SQLite | 数据在自有数据库中 |\n"
            "| **CSV文件** | 上传采购订单CSV文件 | 离线数据分析 |\n"
            "| **JSON数据** | 直接上传JSON格式数据 | 快速测试验证 |\n\n"
            "### 配置路径\n"
            "管理后台 → 数据源管理 → 新建数据源 → 选择类型并填写连接信息\n\n"
            "> 数据源配置完成后，采购Agent将自动获取数据并执行分析，无需手动提供数据。"
        )
        return {
            "agent": self.name,
            "agent_type": "pharma",
            "response": reply,
            "model_used": "",
            "tool_results": [],
            "response_time_ms": elapsed,
            "success": True,
            "error": "",
        }

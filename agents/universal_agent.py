"""通用智能体 - 基于行业/角色动态配置的可扩展智能体

与原有医药专用智能体不同，UniversalAgent 的系统提示词和技能
完全由运行时的 租户配置 + 提示词库 + 技能库 动态注入，
无需为每个行业/公司硬编码一个 Agent 类。

v2 改进：
- 继承 BaseAgent，复用并行工具调用、超时控制、RAG检索、记忆管理
- 重写 name/description/system_prompt/available_tools 四个属性
- 技能库工具与医药工具统一走 BaseAgent.run() 流程
"""

import json
from typing import Any, Dict, List, Optional
from loguru import logger

from models.schemas import SceneType, AgentResult, ToolCallResult
from agents.base_agent import BaseAgent
from agents.skills_manager import get_skill_registry
from agents.prompt_library import get_prompt_library


class UniversalAgent(BaseAgent):
    """通用可配置智能体（继承 BaseAgent）

    通过 agent_config 字典动态描述属性：
      - name: 智能体名称
      - description: 描述
      - agent_type: 业务类型（销售/采购/财务/运营/物流/合规/风控/对账）
      - industry: 行业（通用/医药/电商/制造...）
      - tenant_id: 所属租户
      - user_role: 当前用户角色
      - prompt_variables: 提示词变量字典
      - scene: 业务场景 (SceneType 字符串)
      - rag_categories: RAG 检索分类列表
    """

    def __init__(self, agent_config: Dict[str, Any]):
        super().__init__()
        self._config = agent_config
        self._skill_registry = get_skill_registry()
        self._prompt_library = get_prompt_library()

    # ─── 覆盖 BaseAgent 抽象属性 ──────────────────────────────

    @property
    def name(self) -> str:
        return self._config.get("name", "通用Agent")

    @property
    def description(self) -> str:
        return self._config.get("description", f"{self.name} - 通用AI助理")

    @property
    def system_prompt(self) -> str:
        """从提示词库动态获取系统提示词"""
        variables = self._config.get("prompt_variables", {})
        return self._prompt_library.get_agent_system_prompt(
            agent_type=self.agent_type,
            variables=variables,
            tenant_id=self.tenant_id,
        )

    @property
    def default_scene(self) -> SceneType:
        scene_str = self._config.get("scene", "complex_reasoning")
        try:
            return SceneType(scene_str)
        except ValueError:
            return SceneType.COMPLEX_REASONING

    @property
    def rag_categories(self) -> List[str]:
        return self._config.get("rag_categories", [])

    @property
    def available_tools(self) -> List[Dict[str, Any]]:
        """从技能库动态获取工具定义"""
        return self._skill_registry.get_skills_for_agent(
            industry=self.industry,
            role=self.user_role,
        )

    # ─── 扩展属性 ─────────────────────────────────────────────

    @property
    def agent_type(self) -> str:
        return self._config.get("agent_type", "通用")

    @property
    def industry(self) -> str:
        return self._config.get("industry", "通用")

    @property
    def tenant_id(self) -> Optional[str]:
        return self._config.get("tenant_id")

    @property
    def user_role(self) -> str:
        return self._config.get("user_role", "user")

    # ─── 分析角度识别 ────────────────────────────────────────────

    @staticmethod
    def _detect_analysis_angle(user_input: str, agent_type: str = "销售") -> dict:
        """从用户输入中识别分析角度，返回角度信息及对应的指标聚焦提示

        支持 agent_type: "销售" | "财务" | "库存" | "合规" | "风控"
        """
        text = user_input.lower()
        angles = []

        if agent_type == "销售":
            # 商品品种/SKU 角度
            if any(k in text for k in ["sku", "商品", "品种", "药品", "品类", "产品", "品名", "药物"]):
                angles.append("sku")
            # 客户角度
            if any(k in text for k in ["客户", "买家", "客商", "下游", "客群", "用户", "终端"]):
                angles.append("customer")
            # 毛利/成本角度
            if any(k in text for k in ["毛利", "利润", "成本", "盈利", "价格", "单价", "费用", "价差"]):
                angles.append("profit")
            # 渠道/区域角度
            if any(k in text for k in ["渠道", "区域", "地区", "门店", "线上", "线下", "直销", "分销"]):
                angles.append("channel")
            # 趋势/时间角度
            if any(k in text for k in ["趋势", "走势", "环比", "同比", "月度", "季度", "按月", "变化"]):
                angles.append("trend")

            if not angles:
                angles = ["overall"]

            angle_hints = {
                "sku": (
                    "【分析角度：商品品种/SKU维度】\n"
                    "用户希望从商品品种角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 销售品种总数及品类覆盖广度\n"
                    "② Top10品种销售额排名表格（含金额、占比%、销售数量、毛利率）\n"
                    "③ 品类结构分布饼图（各品类金额占比，标注最高/最低品类）\n"
                    "④ 品种销售频次分析（高频品种 vs 偶发品种区分）\n"
                    "⑤ 单品种销售波动率（最高月/最低月金额比值，>50%需预警）\n"
                    "⑥ 滞销品识别（近3个月销售量为零或低于安全库存10%的品种）\n"
                    "⑦ 新品销售表现（上市后月度销售爬坡曲线）\n"
                    "⑧ 品种生命周期判断（成长/成熟/衰退，基于销售趋势）\n"
                    "⑨ 长尾品种分析（销售额末20%品种，评估继续经营必要性）\n"
                    "⑩ 第6章按品种逐一给出推广/维持/清仓建议"
                ),
                "customer": (
                    "【分析角度：客户维度】\n"
                    "用户希望从客户角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 活跃客户总数及新增/流失数量\n"
                    "② 客户集中度 CR3/CR5（前3/5家金额占比，≥60%为高度集中需预警）\n"
                    "③ Top10客户销售额排名表格（含金额、占比%、订单数、覆盖品种数、毛利率）\n"
                    "④ RFM客户分级：A级（高频高额）、B级（中频中额）、C级（低频）、D级（即将流失）\n"
                    "⑤ 单一客户依赖风险预警（某客户占比超30%需标注'集中度风险'）\n"
                    "⑥ 客户购买稳定性（连续购买月数/总月数，<50%标注'不稳定'）\n"
                    "⑦ 客户购买品种广度（每客户平均品种数，评估交叉销售潜力）\n"
                    "⑧ 流失客户清单（上期有购买、本期无购买，按历史价值排序）\n"
                    "⑨ 客户生命周期阶段识别（新客/成长/成熟/衰退/流失）\n"
                    "⑩ 第4章客户分析作为核心章节，给出每位Top客户的详细画像和维护优先级"
                ),
                "profit": (
                    "【分析角度：毛利/成本维度】\n"
                    "用户希望从毛利成本角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 总毛利额及综合毛利率（环比/同比变化率，标注升降原因）\n"
                    "② 各品种毛利率排名（Top10高毛利品种 + Bottom10低毛利品种）\n"
                    "③ 各品类毛利结构分析（金额贡献 vs 毛利贡献对比，识别'高销低利'品类）\n"
                    "④ 各客户毛利贡献分析（识别'贡献倒挂'客户：高销售额低毛利）\n"
                    "⑤ 毛利率月度走势表格（月均毛利率变化，是否持续下降）\n"
                    "⑥ 价格倒挂品种识别（销售价低于采购成本的品种，需立即预警）\n"
                    "⑦ 成本价上涨对毛利的侵蚀分析（采购价上涨导致的毛利损失额）\n"
                    "⑧ 折扣/让利分析（折扣导致的毛利损失金额）\n"
                    "⑨ 潜在毛利改善空间估算（提价或降成本可增加的毛利额）\n"
                    "⑩ 必须额外输出'毛利率趋势折线图'（ECharts，月度毛利率+销售额双轴）"
                ),
                "channel": (
                    "【分析角度：渠道/区域维度】\n"
                    "用户希望从渠道区域角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 各渠道销售额占比及环比变化（线上/线下/直销/分销等）\n"
                    "② 各区域销售额排名及增长率（Top5区域详细分析）\n"
                    "③ 渠道效率对比（单渠道每客户平均贡献额）\n"
                    "④ 渠道/区域增长极识别（增速最快的渠道/区域）\n"
                    "⑤ 渠道/区域萎缩预警（同比下降超20%需标注）\n"
                    "⑥ 各渠道品种结构差异（不同渠道主销品种是否存在差异）\n"
                    "⑦ 渠道覆盖空白分析（尚未覆盖的高潜力区域）\n"
                    "⑧ 须输出渠道/区域对比柱状图（ECharts）"
                ),
                "trend": (
                    "【分析角度：趋势/时间维度】\n"
                    "用户希望从时间趋势角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 每月销售额、订单量、客户数、品种数的完整月度明细表格\n"
                    "② 环比变化率（当月 vs 上月，超±30%标注异常）\n"
                    "③ 同比变化率（当月 vs 去年同期）\n"
                    "④ 季节性规律分析（识别销售旺季/淡季月份及驱动因素）\n"
                    "⑤ 趋势方向判断（上升/下降/平稳/波动，给出统计依据）\n"
                    "⑥ 峰值月和谷值月的原因研判（促销活动、节假日、政策变化等）\n"
                    "⑦ 月度销售额+订单量双系列折线图（ECharts，主次坐标轴）\n"
                    "⑧ 累计销售额走势（1月至当月的滚动累计曲线）\n"
                    "⑨ 异常月标注（超均值±2倍标准差的月份，给出解释）\n"
                    "⑩ 第6章预测须基于趋势模型给出下期预测走势图"
                ),
                "overall": (
                    "【分析角度：综合分析】\n"
                    "用户未指定特定分析角度，按标准6章节结构均衡输出，各维度指标均衡展示。"
                ),
            }

        elif agent_type == "财务":
            # 收入/营收角度
            if any(k in text for k in ["收入", "营收", "销售收入", "创收", "营业额", "营业收入"]):
                angles.append("revenue")
            # 成本/费用角度
            if any(k in text for k in ["成本", "费用", "开支", "支出", "费率", "成本结构", "费用率"]):
                angles.append("cost")
            # 利润/盈利角度
            if any(k in text for k in ["利润", "毛利", "净利", "盈利", "盈亏", "roi", "roe", "roa", "利润率"]):
                angles.append("profit")
            # 应收账款/账期角度
            if any(k in text for k in ["应收", "账期", "回款", "逾期", "坏账", "催收", "欠款", "收款"]):
                angles.append("receivable")
            # 现金流/资金角度
            if any(k in text for k in ["现金流", "资金", "流动性", "资金头寸", "现金余额", "现金", "付款"]):
                angles.append("cashflow")
            # 发票/税务角度
            if any(k in text for k in ["发票", "税务", "增值税", "进项税", "销项税", "税负", "税额", "开票"]):
                angles.append("invoice")
            # 趋势/时间角度
            if any(k in text for k in ["趋势", "走势", "环比", "同比", "月度", "季度", "按月", "变化"]):
                angles.append("trend")

            if not angles:
                angles = ["overall"]

            angle_hints = {
                "revenue": (
                    "【分析角度：收入/营收维度】\n"
                    "用户希望从收入角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 总收入及环比/同比变化率（标注增减原因）\n"
                    "② 收入来源结构分析（各业务线/品类/渠道收入占比饼图）\n"
                    "③ 月度收入明细表格（每月收入、环比变化、同比变化、达标率）\n"
                    "④ 收入集中度分析（Top3业务/品类收入占总收入比例）\n"
                    "⑤ 季节性收入规律（旺季/淡季月份及驱动因素）\n"
                    "⑥ 收入增长贡献拆解（量增 vs 价增 vs 结构优化各自贡献额）\n"
                    "⑦ 单价趋势分析（各品类客单价月度变化）\n"
                    "⑧ 收入目标完成率（实际收入 vs 预算/目标的达成情况）\n"
                    "⑨ 收入预测（基于趋势模型预测下期收入，含高/中/低三情景）\n"
                    "⑩ 第6章建议须重点给出收入增长策略和弱势业务线改善方案"
                ),
                "cost": (
                    "【分析角度：成本/费用维度】\n"
                    "用户希望从成本费用角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 总成本及各费用科目明细（采购成本、人工、运营、营销、管理费用等）\n"
                    "② 各科目成本占比结构（饼图，标注最大/最小成本科目）\n"
                    "③ 费用率走势（各主要科目费用率月度变化，是否持续上升）\n"
                    "④ 成本环比/同比变化率（超±20%的科目需重点分析原因）\n"
                    "⑤ 固定成本 vs 变动成本分析（成本弹性评估）\n"
                    "⑥ 高成本科目TOP5（金额贡献最大，分析是否合理）\n"
                    "⑦ 成本超支预警（实际 vs 预算，超支科目明细）\n"
                    "⑧ 单位成本趋势（每单位收入对应的成本变化，是否改善）\n"
                    "⑨ 潜在节约空间估算（对比行业基准可节约的成本金额）\n"
                    "⑩ 第6章须给出各科目的成本控制目标和削减路径"
                ),
                "profit": (
                    "【分析角度：利润/盈利维度】\n"
                    "用户希望从利润盈利角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 毛利润、毛利率（总体及各业务线/品类分别列示）\n"
                    "② 净利润及净利率（环比/同比变化率）\n"
                    "③ 各业务线/品类毛利率排名（Top高毛利 + Bottom低毛利）\n"
                    "④ 利润构成分析（收入贡献 vs 成本侵蚀 vs 费用侵蚀的瀑布图）\n"
                    "⑤ 毛利率月度走势（是否持续下降，标注拐点月）\n"
                    "⑥ 盈亏平衡分析（当前收入距盈亏平衡点的距离）\n"
                    "⑦ 价格倒挂识别（销售价低于成本的品类/订单）\n"
                    "⑧ ROE/ROA指标（与行业基准对比）\n"
                    "⑨ 利润敏感性分析（收入±5%/成本±5%对净利润的影响）\n"
                    "⑩ 第6章须给出利润改善路径（提价策略、降本策略、结构优化）\n"
                    "⑪ 必须额外输出利润瀑布图（ECharts）"
                ),
                "receivable": (
                    "【分析角度：应收账款/账期维度】\n"
                    "用户希望从应收账款角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 应收账款总额及占总收入比例\n"
                    "② 账龄结构分布（0-30/31-60/61-90/90天以上各档金额及占比）\n"
                    "③ 逾期账款明细表（客户名、金额、逾期天数、联系人、风险等级）\n"
                    "④ 应收账款周转天数（DSO）及月度趋势（DSO上升为预警信号）\n"
                    "⑤ 坏账准备计提建议（按账龄分段计提比例，估算坏账金额）\n"
                    "⑥ Top10欠款客户排名（含欠款金额、账龄、历史信用评级）\n"
                    "⑦ 新增逾期客户统计（本期首次逾期的客户）\n"
                    "⑧ 回款趋势分析（月度回款金额、回款率、未回款余额走势）\n"
                    "⑨ 集中度风险（前3家客户欠款占应收总额比例）\n"
                    "⑩ 第6章须给出催收优先级排序和催收策略（按金额+账龄综合打分）\n"
                    "⑪ 必须额外输出账龄分布条形图（ECharts）"
                ),
                "cashflow": (
                    "【分析角度：现金流/资金维度】\n"
                    "用户希望从现金流资金角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 期末现金余额及较期初变化额\n"
                    "② 经营/投资/筹资三大活动现金净流量（结构分析）\n"
                    "③ 月度现金流量明细表格（流入、流出、净流量、期末余额）\n"
                    "④ 现金流量充足性评估（期末余额 vs 月均支出的倍数）\n"
                    "⑤ 资金缺口预测（未来3个月预计资金缺口/盈余）\n"
                    "⑥ 大额资金流出明细（单笔超均值3倍的流出项目）\n"
                    "⑦ 资金周转效率（营业周期、现金周期计算）\n"
                    "⑧ 流动比率/速动比率（与安全线对比）\n"
                    "⑨ 现金余额月度走势折线图（ECharts，含预警线标注）\n"
                    "⑩ 第6章须给出资金调度建议（融资计划、付款时序优化）"
                ),
                "invoice": (
                    "【分析角度：发票/税务维度】\n"
                    "用户希望从发票税务角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 本期开具发票总张数、总金额、总税额\n"
                    "② 进项税额合计、销项税额合计、应缴增值税净额\n"
                    "③ 发票类型分布（增值税专用票/普通票/电子票各占比）\n"
                    "④ 进项/销项匹配率（进项票是否能足额抵扣销项）\n"
                    "⑤ 税负率走势（综合税负率月度变化，是否异常偏高）\n"
                    "⑥ 发票异常清单（金额不符、重复、无对应业务的发票）\n"
                    "⑦ 认证逾期风险（距抵扣截止日<30天的进项票）\n"
                    "⑧ 供应商发票合规性（未及时开票的供应商清单）\n"
                    "⑨ 第6章须给出税务优化建议（合理利用进项抵扣、税收优惠）"
                ),
                "trend": (
                    "【分析角度：趋势/时间维度】\n"
                    "用户希望从时间趋势角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 每月收入、成本、净利润的完整月度明细表格\n"
                    "② 环比变化率（当月 vs 上月，超±20%标注异常）\n"
                    "③ 同比变化率（当月 vs 去年同期）\n"
                    "④ 财务指标趋势方向判断（上升/下降/平稳/波动）\n"
                    "⑤ 收入+成本+净利润三线趋势图（ECharts，多系列折线图）\n"
                    "⑥ 峰值月和谷值月的原因研判（季节性、政策、业务变化等）\n"
                    "⑦ 累计收入/累计利润走势（1月至当月滚动累计曲线）\n"
                    "⑧ 异常月标注（超均值±2倍标准差的月份，给出解释）\n"
                    "⑨ 第6章须基于趋势模型给出下期收入/利润预测走势图"
                ),
                "overall": (
                    "【分析角度：综合财务分析】\n"
                    "用户未指定特定分析角度，按标准6章节结构均衡输出，各维度财务指标均衡展示。"
                ),
            }

        elif agent_type == "库存":
            # 效期风险角度
            if any(k in text for k in ["效期", "有效期", "过期", "临期", "近效期", "批号", "效期管理", "临效"]):
                angles.append("expiry")
            # 库存水位/安全库存角度
            if any(k in text for k in ["库存水位", "安全库存", "库存量", "库存不足", "缺货", "备货", "库存水平", "低库存"]):
                angles.append("stock_level")
            # 补货/采购计划角度
            if any(k in text for k in ["补货", "采购计划", "需要采购", "缺货补充", "下单", "采购建议", "补充库存", "补采"]):
                angles.append("replenishment")
            # 积压/周转效率角度
            if any(k in text for k in ["积压", "滞销", "周转", "周转率", "库存积压", "动销", "压货", "库存天数"]):
                angles.append("turnover")
            # 资金占用/库存成本角度
            if any(k in text for k in ["资金占用", "库存成本", "占用资金", "库存投资", "资金效率", "库存价值"]):
                angles.append("capital")

            if not angles:
                angles = ["overall"]

            angle_hints = {
                "expiry": (
                    "【分析角度：效期风险维度】\n"
                    "用户希望从效期角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 效期预警品种总数及金额（按90天/60天/30天分级）\n"
                    "② 效期预警品种完整明细表格（品种名、批号、库存量、到期日、剩余天数、风险等级、建议）\n"
                    "③ 紧急处理品种（≤30天）逐一给出处理方案（退货/优先出库/销毁）\n"
                    "④ 效期风险金额趋势（近3个月效期预警金额是否上升）\n"
                    "⑤ 各供应商效期管理质量（效期预警品种集中在哪些供应商）\n"
                    "⑥ 效期损失金额估算（若无法处理将损失的金额）\n"
                    "⑦ 效期管理改善建议（FEFO先到期先出原则执行情况评估）\n"
                    "⑧ 必须额外输出效期风险分级柱状图（ECharts，按90/60/30天分组）"
                ),
                "stock_level": (
                    "【分析角度：库存水位/安全库存维度】\n"
                    "用户希望从库存水位角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 全品种库存水位分布（充裕/正常/偏低/紧缺各档品种数量）\n"
                    "② 低库存品种明细表（品种名、当前库存量、安全库存线、库存天数、缺口量）\n"
                    "③ 安全库存设置合理性评估（各品种安全库存系数是否匹配需求波动）\n"
                    "④ 近期缺货风险品种（按当前库存量/日均消耗量计算，≤7天即告急）\n"
                    "⑤ 超量库存品种（库存量超最大库存线或超60天消耗量）\n"
                    "⑥ 库存水位优化建议（调整安全库存参数、调整采购策略）\n"
                    "⑦ 必须额外输出库存水位分布图（ECharts，条形图）"
                ),
                "replenishment": (
                    "【分析角度：补货/采购计划维度】\n"
                    "用户希望从补货角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 紧急补货品种清单（≤7天库存，需立即采购，按紧急程度排序）\n"
                    "② 常规补货计划表格（品种名、当前库存量、日均消耗、建议补货量、建议下单时间、推荐供应商）\n"
                    "③ 各品种经济订货量（EOQ）建议（基于采购成本、持有成本、缺货成本）\n"
                    "④ 本月/下月补货预算估算（按建议补货量×近期采购价）\n"
                    "⑤ 补货优先级排序（按缺货紧迫性+销售重要性综合打分）\n"
                    "⑥ 采购提前期风险品种（提前期较长但库存不足的品种需提前预警）\n"
                    "⑦ 季节性补货提示（即将到来的旺季库存准备建议）\n"
                    "⑧ 第6章补货建议作为核心章节，补货计划表格为必输"
                ),
                "turnover": (
                    "【分析角度：库存积压/周转效率维度】\n"
                    "用户希望从积压周转角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 整体库存周转天数及环比变化（是否改善）\n"
                    "② 各品类库存周转天数排名（识别积压严重品类）\n"
                    "③ 积压品种明细表（品种名、库存量、库存金额、库存天数、近30天销量、积压原因分析）\n"
                    "④ 滞销品种清单（近30天无销售记录，按金额倒序排列）\n"
                    "⑤ 积压资金占用分析（积压品种占用的资金金额及占总库存资金比例）\n"
                    "⑥ 积压品种处置建议（促销、退货供应商、调仓、降价清库）\n"
                    "⑦ 改善周转效率的策略建议（优化采购批次、调整安全库存系数等）\n"
                    "⑧ 必须额外输出各品类周转天数对比柱状图（ECharts）"
                ),
                "capital": (
                    "【分析角度：资金占用/库存成本维度】\n"
                    "用户希望从资金占用角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 库存总占用资金金额及环比变化\n"
                    "② 各品类库存资金占比（饼图，识别资金占用最高的品类）\n"
                    "③ Top10资金占用品种排名（含品种名、库存量、库存金额、周转天数、资金效率评级）\n"
                    "④ 资金效率评估（库存资金 vs 对应销售额，资金回报率分析）\n"
                    "⑤ 低效资金品种清单（高占用+低周转的品种，重点优化对象）\n"
                    "⑥ 库存资金月度趋势（资金占用量是否持续攀升）\n"
                    "⑦ 释放资金的具体建议（优化哪些品种的库存量可释放多少资金）\n"
                    "⑧ 必须额外输出资金占用结构饼图（ECharts）"
                ),
                "overall": (
                    "【分析角度：综合库存分析】\n"
                    "用户未指定特定分析角度，按标准6章节结构均衡输出，各维度库存指标均衡展示。"
                ),
            }

        elif agent_type == "合规":
            # GSP合规/存储运输角度
            if any(k in text for k in ["gsp", "合规检查", "存储条件", "温度", "湿度", "运输", "冷链", "温控", "储存"]):
                angles.append("gsp")
            # 资质管理角度
            if any(k in text for k in ["资质", "许可证", "证件", "gmp", "gsp证书", "批准文号", "注册证", "资质到期"]):
                angles.append("qualification")
            # 药品追溯角度
            if any(k in text for k in ["追溯", "追溯码", "溯源", "电子监管码", "扫码", "追踪", "追溯链路"]):
                angles.append("traceability")
            # 效期合规角度
            if any(k in text for k in ["效期合规", "过期药品", "效期管理", "近效期", "fefo", "先进先出", "效期违规"]):
                angles.append("expiry_compliance")
            # 审计/合规统计角度
            if any(k in text for k in ["审计", "合规统计", "合规率", "整改", "整改完成率", "合规报告", "合规评估"]):
                angles.append("audit")

            if not angles:
                angles = ["overall"]

            angle_hints = {
                "gsp": (
                    "【分析角度：GSP合规/存储运输维度】\n"
                    "用户希望从GSP合规角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① GSP检查项通过率（总体及各业务环节分别统计）\n"
                    "② GSP违规项明细表（违规类型、环节、风险等级、整改建议、责任人）\n"
                    "③ 冷链温控合规详情（各冷链品种温度记录完整性、超温次数、超温时长）\n"
                    "④ 存储条件违规（温湿度超标、分区存放违规、标识不规范等）\n"
                    "⑤ 运输环节违规（无温控记录、委托不合规承运商等）\n"
                    "⑥ 各仓库/库区GSP合规评分（ECharts雷达图）\n"
                    "⑦ GSP整改建议（每项违规对应的纠正措施和预防措施）\n"
                    "⑧ 必须额外输出GSP合规雷达图（ECharts）"
                ),
                "qualification": (
                    "【分析角度：资质管理维度】\n"
                    "用户希望从资质管理角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 全部供应商资质有效性状态汇总表（供应商名、证件类型、证件号、有效期、状态）\n"
                    "② 资质即将到期预警清单（90天内/60天内/30天内分级，逐家列出续证建议）\n"
                    "③ 已过期资质供应商（必须立即暂停交易，列出涉及的在途/在库品种处理建议）\n"
                    "④ 药品品种批准文号/注册证到期情况（按剩余天数排序）\n"
                    "⑤ 资质管理合规率（有效资质品种数/总品种数，有效资质供应商数/总供应商数）\n"
                    "⑥ 资质到期分月分布图（ECharts，未来12个月各月到期资质数量柱状图）\n"
                    "⑦ 第3章资质管理作为核心章节，资质到期明细表为必输"
                ),
                "traceability": (
                    "【分析角度：药品追溯维度】\n"
                    "用户希望从药品追溯角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 追溯码扫码率（入库/出库各环节扫码完成率）\n"
                    "② 追溯异常品种批次明细（异常类型：未扫码/重复扫码/链路断裂/格式错误）\n"
                    "③ 追溯链路完整性评估（从采购入库→在库存储→销售出库全链路完整率）\n"
                    "④ 追溯异常高发供应商（追溯问题集中在哪些供应商，是否需要约谈）\n"
                    "⑤ 追溯合规趋势（近3个月追溯异常数量变化）\n"
                    "⑥ 追溯整改建议（针对各类追溯异常的处理流程和系统优化建议）\n"
                    "⑦ 第4章违规明细须以追溯异常为核心，追溯异常明细表为必输"
                ),
                "expiry_compliance": (
                    "【分析角度：效期合规维度】\n"
                    "用户希望从效期合规角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 效期合规违规品种清单（已过期未处理/出库、效期管理违规的批次明细）\n"
                    "② FEFO执行情况评估（是否严格执行先到期先出，违规出库批次明细）\n"
                    "③ 效期预警合规处理率（预警发出后在规定时限内完成处理的比例）\n"
                    "④ 效期销毁记录合规性（销毁记录是否完整、是否有双人见证等GSP要求）\n"
                    "⑤ 效期退货处理合规性（退货流程是否符合规范）\n"
                    "⑥ 效期合规改善建议（FEFO执行机制、系统提醒设置、人员操作规范）\n"
                    "⑦ 第6章须给出效期合规专项整改方案"
                ),
                "audit": (
                    "【分析角度：审计/合规统计维度】\n"
                    "用户希望从审计统计角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 整体合规通过率（本期 vs 上期 vs 年初至今趋势）\n"
                    "② 各业务环节合规通过率对比（采购/存储/销售/运输）\n"
                    "③ 各违规类型频次统计（按违规类型排名，识别高频问题）\n"
                    "④ 整改完成率跟踪（历史预警/拦截问题的整改落实情况）\n"
                    "⑤ 合规问题月度趋势图（ECharts，各类违规项数量月度对比柱状图）\n"
                    "⑥ 各部门/仓库合规表现对比（识别合规薄弱环节）\n"
                    "⑦ 必须额外输出合规趋势图和整改完成率表格"
                ),
                "overall": (
                    "【分析角度：综合合规分析】\n"
                    "用户未指定特定分析角度，按标准6章节结构均衡输出，各维度合规指标均衡展示。"
                ),
            }

        elif agent_type == "风控":
            # 价格风险角度
            if any(k in text for k in ["价格风险", "价格异常", "价格波动", "价格倒挂", "采购价", "价差", "市场价", "价格欺诈"]):
                angles.append("price_risk")
            # 回款/应收账款风险角度
            if any(k in text for k in ["回款", "应收账款", "逾期", "坏账", "账期", "催收", "信用风险", "收款"]):
                angles.append("receivable_risk")
            # 供应商风险角度
            if any(k in text for k in ["供应商风险", "供应商评估", "供应中断", "依赖风险", "供应商集中", "货源"]):
                angles.append("supplier_risk")
            # 库存积压风险角度
            if any(k in text for k in ["库存风险", "积压风险", "库存损失", "滞销风险", "资金占用风险", "库存积压"]):
                angles.append("inventory_risk")
            # 集中度/依赖风险角度
            if any(k in text for k in ["集中度风险", "依赖风险", "单一来源", "客户集中", "供应商集中", "品种集中"]):
                angles.append("concentration_risk")

            if not angles:
                angles = ["overall"]

            angle_hints = {
                "price_risk": (
                    "【分析角度：价格风险维度】\n"
                    "用户希望从价格风险角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 全品种价格异常汇总（偏离市场均价±20%的全部品种及订单明细）\n"
                    "② 价格倒挂品种完整清单（销售价低于采购成本，逐品种列示倒挂金额和累计损失）\n"
                    "③ 价格波动超标采购单明细（单次采购价异常偏高/偏低的订单，含供应商信息）\n"
                    "④ 供应商价格竞争力对比（同品种不同供应商报价对比，识别高价供应商）\n"
                    "⑤ 重点品种价格趋势折线图（ECharts，近6个月采购价与市场均价对比）\n"
                    "⑥ 价格异常导致的毛利损失估算（按实际采购价 vs 合理价计算额外成本）\n"
                    "⑦ 价格风险应对建议（价格谈判策略、多供应商比价机制、价格预警阈值设置）\n"
                    "⑧ 第3章价格风险作为核心章节，价格异常明细表和价格趋势图为必输"
                ),
                "receivable_risk": (
                    "【分析角度：回款/应收账款风险维度】\n"
                    "用户希望从回款风险角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 应收账款总额及逾期金额（逾期率，标注预警线）\n"
                    "② 逾期账款完整明细表（客户名、逾期金额、逾期天数、联系人、历史回款记录、风险等级）\n"
                    "③ 账龄结构分析（0-30/31-60/61-90/90天以上各档金额及坏账计提建议）\n"
                    "④ 高风险客户信用评估（D级客户逐一分析，建议是否继续授信）\n"
                    "⑤ 回款趋势分析（月度回款金额、回款率、应收账款余额走势折线图）\n"
                    "⑥ 客户集中度风险（Top3欠款客户金额占比，评估单一客户违约冲击）\n"
                    "⑦ 坏账潜在损失估算（按账龄分段计提比例）\n"
                    "⑧ 催收优先级排序及催收策略（按金额+账龄+客户等级综合打分）\n"
                    "⑨ 第4章回款与信用风险作为核心章节，逾期明细表和账龄分布图（ECharts）为必输"
                ),
                "supplier_risk": (
                    "【分析角度：供应商风险维度】\n"
                    "用户希望从供应商风险角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 供应商风险全景评估表（供应商名、交货准时率、质量合格率、资质状态、综合风险等级）\n"
                    "② 高风险供应商明细（逐一分析风险原因：资质到期/交货异常/经营异常/集中依赖）\n"
                    "③ 单一来源品种清单（仅有1家供应商的品种，标注供应中断风险等级）\n"
                    "④ 供应商集中度分析（Top3供应商采购金额占比，≥60%需标注'集中风险'）\n"
                    "⑤ 供应商稳定性评分（近6个月各供应商综合评分）\n"
                    "⑥ 供应中断风险品种（唯一来源+库存紧张双重叠加，最高优先级）\n"
                    "⑦ 供应商风险雷达图（ECharts，各维度评分）\n"
                    "⑧ 第5章供应商风险作为核心章节，供应商风险评估表为必输"
                ),
                "inventory_risk": (
                    "【分析角度：库存积压风险维度】\n"
                    "用户希望从库存积压风险角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 积压高风险品种清单（库存天数超60天+金额超阈值，按风险金额倒序）\n"
                    "② 效期损失风险估算（临期品种若无法及时处理，可能造成的损失金额）\n"
                    "③ 滞销品种风险（近30天无销售记录，按库存金额排序，评估可处置性）\n"
                    "④ 库存积压资金占用分析（积压品种占用资金 vs 总库存资金比例）\n"
                    "⑤ 各品类积压风险热力图（ECharts，横轴库存天数，纵轴金额）\n"
                    "⑥ 积压品种可处置方案（退货/促销清库/降价/跨仓调拨/销毁各方案适用品种）\n"
                    "⑦ 第5章库存风险作为核心章节，积压品种明细表为必输"
                ),
                "concentration_risk": (
                    "【分析角度：集中度/依赖风险维度】\n"
                    "用户希望从集中度风险角度进行分析，请将以下指标作为报告核心（篇幅占比≥50%）：\n"
                    "① 客户集中度：CR3/CR5销售额占比，最高单客户占比，集中度趋势变化\n"
                    "② 供应商集中度：CR3/CR5采购额占比，最高单供应商占比，单一来源品种数\n"
                    "③ 品种集中度：Top10品种销售/采购额占比，核心品种依赖评估\n"
                    "④ 集中度风险矩阵（各维度集中度 vs 风险影响矩阵分析）\n"
                    "⑤ 集中度风险情景模拟（若最大客户/供应商发生违约/断供的影响评估）\n"
                    "⑥ 分散化策略建议（引入备选供应商、拓展客户基础、优化品种结构）\n"
                    "⑦ 必须额外输出集中度风险全景图（ECharts）"
                ),
                "overall": (
                    "【分析角度：综合风险分析】\n"
                    "用户未指定特定分析角度，按标准6章节结构均衡输出，各维度风险指标均衡展示。"
                ),
            }

        else:
            # 其他 agent_type 不做角度识别，直接返回 overall
            return {"angles": ["overall"], "hint": "", "is_specific": False}

        hints = [angle_hints[a] for a in angles if a in angle_hints]
        combined_hint = "\n\n".join(hints)

        return {
            "angles": angles,
            "hint": combined_hint,
            "is_specific": angles != ["overall"],
        }

    # ─── 覆盖消息构建：注入分析角度感知 ──────────────────────

    def _build_messages(
        self,
        user_input: str,
        session_id: str,
        knowledge_context: str = "",
        shared_context: str = "",
        tenant_id=None,
        prompt_variables=None,
    ) -> list:
        """覆盖 BaseAgent._build_messages，额外注入分析角度聚焦提示"""
        from datetime import date
        from models.schemas import ChatMessage

        _today = date.today()
        full_system = self.get_dynamic_system_prompt(
            tenant_id=tenant_id, variables=prompt_variables
        )

        # 注入当前日期
        full_system += (
            f"\n\n## 当前日期（必须以此为准，不得推断其他年份）\n"
            f"今天是 {_today.strftime('%Y年%m月%d日')}，当前年份为 {_today.year} 年。"
            f"用户提到的所有时间语义以 {_today.year} 年为基准。"
        )

        if knowledge_context:
            full_system += f"\n\n## 相关知识参考\n{knowledge_context}"
        if shared_context:
            full_system += f"\n\n## 跨智能体共享信息\n{shared_context}"

        # 识别分析角度并注入聚焦指令（销售/财务/库存/合规/风控 Agent 生效）
        if self.agent_type in ("销售", "财务", "库存", "合规", "风控"):
            angle_info = self._detect_analysis_angle(user_input, agent_type=self.agent_type)
            if angle_info["is_specific"]:
                full_system += (
                    f"\n\n## 【本次请求分析角度识别】\n"
                    f"{angle_info['hint']}\n"
                    f"请在生成报告时，对应角度的章节必须重点、详细展开，"
                    f"篇幅占比不得低于报告总篇幅的50%。"
                )

        messages = [ChatMessage(role="system", content=full_system)]

        # 历史对话
        memory = self.memory_manager.get_or_create(session_id, self.name)
        messages.extend(memory.get_messages())

        # 当前用户输入
        messages.append(ChatMessage(role="user", content=user_input))
        return messages

    # ─── 覆盖工具执行：技能库走异步 execute ───────────────────

    async def _execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> ToolCallResult:
        """优先走技能库执行，fallback 到医药工具"""
        import time, asyncio
        start = time.time()
        # skill_{skill_id} 格式 -> 技能库
        if tool_name.startswith("skill_"):
            skill_id = tool_name[len("skill_"):]
            logger.info(f"[{self.name}] 调用技能: {skill_id}({tool_args})")
            try:
                result = await self._skill_registry.execute(skill_id, tool_args, context={
                    "tenant_id": self.tenant_id,
                    "user_role": self.user_role,
                })
                return ToolCallResult(
                    tool=tool_name, args=tool_args, result=result, success=True,
                    elapsed_ms=(time.time() - start) * 1000,
                )
            except Exception as e:
                logger.error(f"[{self.name}] 技能执行失败: {skill_id}, err={e}")
                return ToolCallResult(
                    tool=tool_name, args=tool_args,
                    success=False, error=str(e),
                    elapsed_ms=(time.time() - start) * 1000,
                )
        # 其他工具走父类医药工具
        return await super()._execute_tool(tool_name, tool_args)

    # ─── 覆盖 run()：返回中增加 agent_type ────────────────────

    async def run(
        self,
        user_input: str,
        session_id: str = "default",
        scene: Optional[SceneType] = None,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        result = await super().run(user_input, session_id, scene, extra_context)
        result["agent_type"] = self.agent_type
        return result

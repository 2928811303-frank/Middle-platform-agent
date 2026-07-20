---
name: 商品需求预测提示词（CoT）
category: 数据分析
prompt_type: chain_of_thought
industry: 采购
tags: [预测, 商品, 需求预测, CoT]
variables: [h1_purchase_data, seasonal_factors, market_trends, special_events, peak_months, off_peak_months]
description: 基于历史数据的商品需求预测思维链提示词，逐步推理输出结构化预测结果
---

请基于历史采购数据，对各商品下半年需求进行预测分析。

## 历史采购数据
{h1_purchase_data}

## 外部参考因素
- 行业季节性规律：{seasonal_factors}
- 市场供需变化：{market_trends}
- 特殊事件影响：{special_events}

## 预测方法（请逐步推理）

【步骤一：基线建立】
计算各SKU月均采购量作为预测基线，识别趋势方向（增长/平稳/下降）

【步骤二：季节性调整】
结合行业季节性规律，对基线进行月度调整系数修正
- 旺季月份（{peak_months}）：上调系数
- 淡季月份（{off_peak_months}）：下调系数

【步骤三：趋势外推】
对呈现明显增长/下降趋势的品类，按趋势斜率外推

【步骤四：异常修正】
排除历史中的一次性异常采购对预测基线的干扰

【步骤五：预测输出】
按以下格式输出每个SKU的预测结果：
```json
{{
  "sku_id": "商品ID",
  "sku_name": "商品名称",
  "h1_avg_monthly": 历史月均量,
  "forecast": {{
    "7月": 预测量,
    "8月": 预测量,
    "9月": 预测量,
    "10月": 预测量,
    "11月": 预测量,
    "12月": 预测量
  }},
  "confidence": "高/中/低",
  "forecast_basis": "预测依据说明",
  "risk_notes": "风险提示"
}}
```

请对所有SKU逐一完成预测分析。

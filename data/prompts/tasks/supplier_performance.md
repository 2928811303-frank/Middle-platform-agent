---
name: 供应商绩效评估提示词
category: 数据分析
prompt_type: user
industry: 采购
tags: [供应商, 绩效评估, 评级]
variables: [supplier_performance_data, delivery_rate_target, quality_rate_target, price_deviation_target]
description: 供应商综合绩效评估提示词，含多维度权重评分
---

请对以下供应商的绩效数据进行综合评估：

## 供应商绩效数据
{supplier_performance_data}

## 评估维度与权重
- 按时交货率（权重30%）：目标≥{delivery_rate_target}%
- 质量合格率（权重40%）：目标≥{quality_rate_target}%
- 价格竞争力（权重20%）：与市场价偏差≤{price_deviation_target}%
- 服务响应度（权重10%）：投诉处理时效

## 评估输出要求
1. 综合评分排名（满分100分）
2. 分级认定：A级（≥85）/ B级（70-84）/ C级（60-69）/ D级（<60）
3. 针对每家供应商给出：保持/重点培育/限制使用/淘汰 的建议
4. 下一周期供应商策略调整建议

请输出结构化评估报告。

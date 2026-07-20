---
name: 补货计划生成提示词
category: 数据分析
prompt_type: user
industry: 采购
tags: [补货计划, 预测, 采购]
variables: [demand_forecast, current_inventory, supplier_lead_times, safety_stock_factor, monthly_budget, preferred_suppliers]
description: 基于预测结果生成分月补货计划的提示词
---

基于以下预测结果和库存现状，生成分月补货计划：

## 商品需求预测
{demand_forecast}

## 当前库存现状
{current_inventory}

## 供应商交货周期
{supplier_lead_times}

## 补货计划要求
- 安全库存系数：{safety_stock_factor}（即保持N倍月均销量的安全库存）
- 预算上限（月度）：{monthly_budget}万元
- 优先供应商：{preferred_suppliers}

请按以下格式输出补货计划：

### 分月补货计划
| 月份 | 商品名称 | 建议采购量 | 建议采购时间 | 推荐供应商 | 预估金额 | 优先级 |
|------|---------|-----------|------------|---------|---------|------|

### 月度预算分配
各月总预算需求及与预算上限对比

### 重点关注事项
列出需要重点跟进的补货风险项（库存紧张、长货期品类等）

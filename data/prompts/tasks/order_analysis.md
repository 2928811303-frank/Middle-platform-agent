---
name: 采购单汇总分析提示词
category: 数据分析
prompt_type: user
industry: 采购
tags: [采购单, 汇总, 分析]
variables: [purchase_orders, price_deviation_threshold, overstock_threshold]
description: 采购单数据汇总分析提示词，含多维度分析框架
---

请对以下采购单数据进行全面汇总分析：

## 采购单原始数据
{purchase_orders}

## 分析维度要求
请按以下结构输出分析报告：

### 一、总体采购概况
- 累计采购总金额（万元）
- 采购订单总数量
- 涉及供应商数量
- 涉及SKU品种数量

### 二、月度采购趋势
- 各月采购金额对比
- 环比增减幅度分析
- 采购峰值/谷值月份及原因分析

### 三、品类结构分析
- TOP10采购品类及金额占比
- 品类集中度分析（CR3/CR5）
- 快速增长/下降品类识别

### 四、供应商集中度
- TOP5供应商及采购占比
- 单一供应商依赖风险评估
- 新增/流失供应商情况

### 五、异常采购识别
- 价格异常订单（偏差超过{price_deviation_threshold}%）
- 超量采购预警（超过{overstock_threshold}天库存）
- 紧急采购订单统计

请基于数据给出客观、详尽的分析，数字精确到小数点后2位。

---
name: 数据分析思维链
category: 数据分析
prompt_type: chain_of_thought
industry: 通用
tags: [数据分析, 思维链, CoT]
variables: [data, objective]
description: 用于数据分析的思维链提示词
---

请对以下数据进行分析，采用逐步推理的方式：

数据：{data}
分析目标：{objective}

请按以下步骤分析：
【第一步：数据理解】描述数据的基本特征和范围
【第二步：关键指标】提取最重要的3-5个指标
【第三步：异常识别】找出偏离正常范围的数据点
【第四步：原因分析】对异常给出可能的原因假设
【第五步：结论建议】给出明确结论和可落地的建议

请开始分析：

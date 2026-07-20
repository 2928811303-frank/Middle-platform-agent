---
name: 用户意图分析
category: 任务调度
prompt_type: user
industry: 通用
tags: [意图识别, NLU, 路由]
variables: [industry, role, user_message]
description: 用于识别用户意图，驱动任务路由的提示词
---

请分析以下用户消息，识别其核心意图和业务动作。

用户所属行业：{industry}
用户角色：{role}
用户消息：{user_message}

请以JSON格式输出：
{{
  "intent": "意图分类（查询/创建/修改/分析/通知/其他）",
  "business_domain": "业务域（销售/采购/财务/运营/物流/合规/风控/通用）",
  "action": "具体动作",
  "entities": {{"关键实体": "值"}},
  "urgency": "高/中/低",
  "needs_rpa": true/false,
  "confidence": 0.0-1.0
}}

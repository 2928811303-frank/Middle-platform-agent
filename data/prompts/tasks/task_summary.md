---
name: 多智能体结果汇总
category: 任务调度
prompt_type: user
industry: 通用
tags: [汇总, 多Agent, 协同]
variables: [agent_results, user_role]
description: 汇总多智能体协同结果的提示词
---

以下是多个智能体的处理结果，请综合整理，给出清晰统一的最终回复：

{agent_results}

要求：
1. 用简洁的语言汇总各智能体的关键发现
2. 统一结论要明确，避免矛盾说法
3. 如有需要用户确认或操作的事项，明确列出
4. 回复语气根据用户角色（{user_role}）调整

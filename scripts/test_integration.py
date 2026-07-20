"""集成测试脚本 - 覆盖 6 大核心业务场景

运行方式：
    # 直接运行（无需启动 HTTP 服务）
    python scripts/test_integration.py

    # 仅测试某个场景（场景编号 1~6）
    python scripts/test_integration.py --scene 1

测试场景：
    1. 药品补货决策（采购Agent）
    2. 效期预警处置（合规Agent）
    3. 物流异常协同（物流Agent + 风控Agent 并行）
    4. 采购合规拦截（合规Agent）
    5. 供应商风险预警（风控Agent）
    6. 财务对账分析（风控Agent）
"""

import sys
import os
import asyncio
import argparse
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger
from agents.coordinator import get_coordinator


# ─────────────────────────────────────────────
#  测试用例定义
# ─────────────────────────────────────────────

TEST_CASES = [
    {
        "scene": 1,
        "name": "药品补货决策",
        "description": "库存不足时，由采购Agent判断并生成补货方案",
        "mode": "dispatch",
        "input": {
            "message": (
                "阿莫西林胶囊（0.5g）当前库存1200盒，"
                "日均销量120盒，供应商提前期7天，"
                "安全系数1.65，请分析是否需要补货并给出采购建议。"
            ),
            "task_type": "replenish",
            "session_id": "test_scene_1",
        },
        "expected_keywords": ["安全库存", "补货", "采购"],
    },
    {
        "scene": 2,
        "name": "效期预警处置",
        "description": "库存中发现近效期药品，触发合规Agent确认处理方案",
        "mode": "dispatch",
        "input": {
            "message": (
                "仓库中头孢克洛胶囊批号20231005，效期至2026-05-15，"
                "当前库存800盒。请评估效期风险并给出处理建议。"
            ),
            "task_type": "expiry_warning",
            "session_id": "test_scene_2",
        },
        "expected_keywords": ["效期", "预警", "处理"],
    },
    {
        "scene": 3,
        "name": "物流异常协同（并行）",
        "description": "物流延误触发多Agent并行响应",
        "mode": "exception",
        "input": {
            "exception_type": "logistics_delay",
            "exception_data": {
                "order_no": "PO-20260401-0023",
                "drug_name": "注射用头孢曲松钠",
                "expected_arrival": "2026-04-01",
                "current_date": "2026-04-02",
                "delay_hours": 28,
                "carrier": "顺丰医药冷链",
                "current_location": "上海转运中心",
            },
            "session_id": "test_scene_3",
        },
        "expected_keywords": ["延误", "物流", "处理"],
    },
    {
        "scene": 4,
        "name": "采购合规拦截",
        "description": "合规Agent检查供应商资质并决定放行或拦截",
        "mode": "dispatch",
        "input": {
            "message": (
                "采购申请：XX药业有限公司提供的硝苯地平缓释片（20mg）100件。"
                "供应商GSP证书到期日：2026-04-25，追溯码已上传。"
                "请进行合规校验，判断是否可以放行采购。"
            ),
            "task_type": "compliance_check",
            "session_id": "test_scene_4",
        },
        "expected_keywords": ["合规", "资质", "GSP"],
    },
    {
        "scene": 5,
        "name": "供应商风险预警",
        "description": "风控Agent综合评估供应商风险等级",
        "mode": "dispatch",
        "input": {
            "message": (
                "供应商评估请求：YY医药有限公司\n"
                "- 近6个月准时交货率：82%\n"
                "- 质量合格率：96%\n"
                "- 价格竞争力评分：0.75\n"
                "- GSP证书到期：2026-05-30\n"
                "- 本月采购金额：85万元\n"
                "请进行风险评估并给出处理建议。"
            ),
            "task_type": "risk_assessment",
            "session_id": "test_scene_5",
        },
        "expected_keywords": ["风险", "评级", "建议"],
    },
    {
        "scene": 6,
        "name": "财务对账分析",
        "description": "风控Agent识别业务系统与银行流水的差异",
        "mode": "dispatch",
        "input": {
            "message": (
                "请对以下数据进行对账分析：\n"
                "业务系统记录：\n"
                "  - 订单PO001：应收金额 50000元，状态：已收款\n"
                "  - 订单PO002：应收金额 30000元，状态：已收款\n"
                "  - 订单PO003：应收金额 20000元，状态：已收款\n"
                "银行流水记录：\n"
                "  - 流水BK001：到账 50000元，备注：PO001\n"
                "  - 流水BK002：到账 29500元，备注：PO002（金额差异500元）\n"
                "请识别差异并给出处理建议。"
            ),
            "task_type": "reconciliation",
            "session_id": "test_scene_6",
        },
        "expected_keywords": ["差异", "对账", "处理"],
    },
]


# ─────────────────────────────────────────────
#  测试执行器
# ─────────────────────────────────────────────

async def run_test_case(coordinator, case: dict) -> dict:
    """执行单个测试用例"""
    scene_no = case["scene"]
    name = case["name"]
    mode = case["mode"]
    start_time = time.time()

    logger.info(f"\n{'─' * 60}")
    logger.info(f"场景 {scene_no}: {name}")
    logger.info(f"模式: {mode} | 描述: {case['description']}")
    logger.info(f"{'─' * 60}")

    try:
        if mode == "dispatch":
            inp = case["input"]
            result = await coordinator.dispatch(
                user_input=inp["message"],
                task_type=inp.get("task_type"),
                session_id=inp.get("session_id", "test"),
            )
        elif mode == "exception":
            inp = case["input"]
            result = await coordinator.handle_exception(
                exception_type=inp["exception_type"],
                exception_data=inp["exception_data"],
                session_id=inp.get("session_id", "test"),
            )
        else:
            return {"scene": scene_no, "status": "skip", "reason": f"未知模式: {mode}"}

        elapsed = (time.time() - start_time) * 1000

        # 检查期望关键词
        summary = result.get("summary", "")
        keywords_hit = [kw for kw in case["expected_keywords"] if kw in summary]
        keywords_miss = [kw for kw in case["expected_keywords"] if kw not in summary]

        status = "PASS" if len(keywords_hit) > 0 else "WARN"

        logger.info(f"执行模式: {result.get('mode', '未知')}")
        logger.info(f"执行耗时: {elapsed:.0f}ms")
        logger.info(f"关键词命中: {keywords_hit}")
        if keywords_miss:
            logger.warning(f"关键词未命中: {keywords_miss}")
        logger.info(f"响应摘要（前200字）:\n{summary[:200]}...")
        logger.info(f"结果: {status}")

        return {
            "scene": scene_no,
            "name": name,
            "status": status,
            "elapsed_ms": round(elapsed),
            "mode": result.get("mode"),
            "keywords_hit": keywords_hit,
            "keywords_miss": keywords_miss,
            "agent_chain": result.get("agent_chain", result.get("agent_names", [])),
            "result_count": len(result.get("results", [])),
        }

    except Exception as e:
        elapsed = (time.time() - start_time) * 1000
        logger.error(f"场景 {scene_no} 执行异常: {e}")
        return {
            "scene": scene_no,
            "name": name,
            "status": "FAIL",
            "elapsed_ms": round(elapsed),
            "error": str(e),
        }


async def main(scene_filter: int = None):
    coordinator = get_coordinator()
    cases = TEST_CASES if scene_filter is None else [
        c for c in TEST_CASES if c["scene"] == scene_filter
    ]

    if not cases:
        logger.error(f"未找到场景编号: {scene_filter}")
        return

    logger.info(f"\n{'=' * 60}")
    logger.info(f"医药供应链 AI 智能层 集成测试")
    logger.info(f"共 {len(cases)} 个测试场景")
    logger.info(f"{'=' * 60}")

    results = []
    for case in cases:
        result = await run_test_case(coordinator, case)
        results.append(result)

    # 汇总报告
    passed = [r for r in results if r["status"] == "PASS"]
    warned = [r for r in results if r["status"] == "WARN"]
    failed = [r for r in results if r["status"] == "FAIL"]

    logger.info(f"\n{'=' * 60}")
    logger.info(f"测试汇总报告")
    logger.info(f"{'=' * 60}")
    logger.info(f"通过(PASS): {len(passed)} / {len(results)}")
    logger.info(f"警告(WARN): {len(warned)} / {len(results)}")
    logger.info(f"失败(FAIL): {len(failed)} / {len(results)}")
    logger.info(f"{'─' * 60}")
    for r in results:
        icon = "✓" if r["status"] == "PASS" else ("△" if r["status"] == "WARN" else "✗")
        elapsed = r.get("elapsed_ms", 0)
        logger.info(f"  {icon} 场景{r['scene']} {r['name']:<16} {elapsed:>6}ms  {r['status']}")
    logger.info(f"{'=' * 60}")

    # 输出 JSON 报告
    report_path = Path(__file__).parent.parent / "data" / "test_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"详细报告已保存: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI 智能层集成测试")
    parser.add_argument("--scene", type=int, default=None, help="指定测试场景编号 (1~6)")
    args = parser.parse_args()

    asyncio.run(main(scene_filter=args.scene))

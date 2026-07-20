"""采购分析专用工具集

上半年采购单分析 + 商品需求预测场景的核心工具：
1. aggregate_purchase_orders   - 采购单多维度汇总统计
2. analyze_purchase_trend      - 月度采购趋势分析
3. forecast_goods_demand       - 商品需求预测（移动平均 + 季节调整）
4. evaluate_supplier_h1        - 供应商上半年绩效评估
5. generate_replenishment_plan - 下半年分月补货计划生成
6. detect_purchase_anomalies   - 异常采购识别（价格/超量/紧急）
"""

import math
from typing import Any, Dict, List, Optional
from datetime import datetime, date
from loguru import logger


# ─── 工具定义（OpenAI Function Calling 格式）────────────────────

PURCHASE_ANALYSIS_TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "aggregate_purchase_orders",
            "description": (
                "对上半年采购订单进行多维度汇总统计，"
                "输出总金额、订单量、品类分布、供应商集中度等核心指标"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "orders": {
                        "type": "array",
                        "description": "采购订单列表，每条含 order_id/sku_id/sku_name/category/supplier_id/quantity/unit_price/order_date",
                        "items": {"type": "object"},
                    },
                    "group_by": {
                        "type": "string",
                        "description": "聚合维度：month / category / supplier / sku，默认 month",
                        "enum": ["month", "category", "supplier", "sku"],
                    },
                },
                "required": ["orders"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_purchase_trend",
            "description": "分析上半年月度采购趋势，计算环比增幅、识别峰谷、标注异常月份",
            "parameters": {
                "type": "object",
                "properties": {
                    "monthly_data": {
                        "type": "array",
                        "description": "月度采购汇总，每条含 month(1-6)/total_amount/order_count",
                        "items": {"type": "object"},
                    },
                    "category": {
                        "type": "string",
                        "description": "品类名称（可选），为空则分析全品类",
                    },
                },
                "required": ["monthly_data"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forecast_goods_demand",
            "description": (
                "基于上半年历史采购数据，使用加权移动平均+季节调整预测下半年各月商品需求量，"
                "返回7-12月逐月预测值及置信度"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku_history": {
                        "type": "array",
                        "description": "SKU历史采购记录，每条含 sku_id/sku_name/month(1-6)/quantity",
                        "items": {"type": "object"},
                    },
                    "seasonal_index": {
                        "type": "object",
                        "description": "各月季节指数（可选），格式 {\"7\": 1.1, \"8\": 1.2, ...}，默认全为1.0",
                    },
                    "trend_weight": {
                        "type": "number",
                        "description": "趋势权重（0-1），越高越倾向近期数据，默认0.6",
                    },
                },
                "required": ["sku_history"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_supplier_h1",
            "description": "对供应商上半年综合绩效进行多维度评分，输出等级认定和下半年合作建议",
            "parameters": {
                "type": "object",
                "properties": {
                    "suppliers": {
                        "type": "array",
                        "description": (
                            "供应商绩效数据列表，每条含 supplier_id/supplier_name/"
                            "delivery_rate/quality_rate/price_deviation/complaint_count/order_count"
                        ),
                        "items": {"type": "object"},
                    },
                    "weights": {
                        "type": "object",
                        "description": "各维度权重（可选），默认 delivery:0.3, quality:0.4, price:0.2, service:0.1",
                    },
                },
                "required": ["suppliers"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_replenishment_plan",
            "description": "根据需求预测和当前库存，生成下半年分月补货计划及预算分配",
            "parameters": {
                "type": "object",
                "properties": {
                    "demand_forecast": {
                        "type": "array",
                        "description": "需求预测数据，每条含 sku_id/sku_name/month/forecast_qty",
                        "items": {"type": "object"},
                    },
                    "current_stock": {
                        "type": "array",
                        "description": "当前库存，每条含 sku_id/sku_name/stock_qty/unit_cost/lead_time_days",
                        "items": {"type": "object"},
                    },
                    "safety_stock_days": {
                        "type": "integer",
                        "description": "安全库存天数，默认15天",
                    },
                    "monthly_budget": {
                        "type": "number",
                        "description": "月度采购预算上限（万元），0表示不限制",
                    },
                },
                "required": ["demand_forecast", "current_stock"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_purchase_anomalies",
            "description": "识别上半年采购数据中的异常订单，包括价格异常、超量采购、紧急采购集中等",
            "parameters": {
                "type": "object",
                "properties": {
                    "orders": {
                        "type": "array",
                        "description": "采购订单列表（同 aggregate_purchase_orders 的 orders 参数）",
                        "items": {"type": "object"},
                    },
                    "price_deviation_pct": {
                        "type": "number",
                        "description": "价格偏差告警阈值（百分比），默认20%",
                    },
                    "overstock_days": {
                        "type": "integer",
                        "description": "超量采购阈值（天），库存超过N天用量视为超量，默认90天",
                    },
                },
                "required": ["orders"],
            },
        },
    },
]


# ─── 工具执行逻辑 ────────────────────────────────────────────────

class PurchaseAnalysisToolkit:
    """采购分析工具集"""

    # ── 1. 采购单汇总 ────────────────────────────────────────────

    @staticmethod
    def aggregate_purchase_orders(
        orders: List[Dict[str, Any]],
        group_by: str = "month",
    ) -> Dict[str, Any]:
        """多维度汇总采购订单"""
        if not orders:
            return {"status": "error", "message": "采购订单列表为空"}

        # 总体统计
        total_amount = sum(
            o.get("quantity", 0) * o.get("unit_price", 0) for o in orders
        )
        total_orders = len(orders)
        supplier_set = {o.get("supplier_id", "") for o in orders}
        sku_set = {o.get("sku_id", "") for o in orders}

        overview = {
            "total_amount": round(total_amount, 2),
            "total_orders": total_orders,
            "unique_suppliers": len(supplier_set),
            "unique_skus": len(sku_set),
        }

        # 分组统计
        groups: Dict[str, Dict[str, Any]] = {}
        for o in orders:
            if group_by == "month":
                raw = o.get("order_date", "")
                try:
                    key = str(datetime.strptime(raw[:10], "%Y-%m-%d").month) + "月"
                except Exception:
                    key = raw[:7] if len(raw) >= 7 else "未知"
            elif group_by == "category":
                key = o.get("category", "未分类")
            elif group_by == "supplier":
                key = o.get("supplier_id", "未知")
            else:  # sku
                key = f"{o.get('sku_id', '')} {o.get('sku_name', '')}".strip()

            amt = o.get("quantity", 0) * o.get("unit_price", 0)
            if key not in groups:
                groups[key] = {"amount": 0.0, "order_count": 0, "quantity": 0}
            groups[key]["amount"] += amt
            groups[key]["order_count"] += 1
            groups[key]["quantity"] += o.get("quantity", 0)

        # 排序 + 占比
        sorted_groups = sorted(groups.items(), key=lambda x: x[1]["amount"], reverse=True)
        breakdown = []
        for k, v in sorted_groups:
            pct = round(v["amount"] / total_amount * 100, 1) if total_amount else 0
            breakdown.append({
                "key": k,
                "amount": round(v["amount"], 2),
                "order_count": v["order_count"],
                "quantity": v["quantity"],
                "amount_pct": pct,
            })

        # CR3 / CR5 集中度
        top3_pct = sum(b["amount_pct"] for b in breakdown[:3])
        top5_pct = sum(b["amount_pct"] for b in breakdown[:5])

        logger.info(f"[采购汇总] group_by={group_by}, 总金额={total_amount:.2f}, 分组数={len(breakdown)}")
        return {
            "status": "ok",
            "overview": overview,
            "breakdown": breakdown,
            "concentration": {"cr3_pct": round(top3_pct, 1), "cr5_pct": round(top5_pct, 1)},
            "group_by": group_by,
        }

    # ── 2. 趋势分析 ─────────────────────────────────────────────

    @staticmethod
    def analyze_purchase_trend(
        monthly_data: List[Dict[str, Any]],
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        """月度趋势分析：环比、峰谷、异常（支持跨年任意时间范围）"""
        if not monthly_data:
            return {"status": "error", "message": "月度数据为空"}

        # 构建 key=(year,month) → amount 的映射
        # 兼容旧格式（只有 month 整数）和新格式（带 year + month）
        from collections import OrderedDict
        ym_map: Dict[tuple, float] = {}
        label_map: Dict[tuple, str] = {}
        for d in monthly_data:
            y = int(d.get("year", 0))
            m = int(d.get("month", 0))
            if m < 1 or m > 12:
                continue
            # 没有 year 字段时，用 month_label 反推，或直接用 (0, m) 作降级兼容
            key = (y, m)
            amt = float(d.get("total_amount", 0))
            ym_map[key] = ym_map.get(key, 0) + amt
            # 优先用 month_label，没有就自动生成
            if d.get("month_label"):
                label_map[key] = d["month_label"]
            elif y > 0:
                label_map[key] = f"{y}年{m}月"
            else:
                label_map[key] = f"{m}月"

        # 按时间顺序排列
        sorted_keys = sorted(ym_map.keys())
        months_seq = sorted_keys          # list of (year, month) tuples
        amounts = [ym_map[k] for k in sorted_keys]
        labels = [label_map[k] for k in sorted_keys]
        n = len(months_seq)

        if n == 0:
            return {"status": "error", "message": "有效月度数据为空"}

        # 环比
        mom_changes = []
        for i in range(1, n):
            prev = amounts[i - 1]
            curr = amounts[i]
            if prev == 0:
                change = None
            else:
                change = round((curr - prev) / prev * 100, 1)
            y, m = months_seq[i]
            mom_changes.append({
                "month": m,
                "year": y,
                "month_label": labels[i],
                "mom_pct": change,
            })

        # 峰谷
        peak_idx = amounts.index(max(amounts))
        valley_idx = amounts.index(min(amounts))
        peak_key = months_seq[peak_idx]
        valley_key = months_seq[valley_idx]

        # 均值 + 标准差
        non_zero = [a for a in amounts if a > 0]
        avg = sum(non_zero) / len(non_zero) if non_zero else 0
        std = math.sqrt(sum((a - avg) ** 2 for a in non_zero) / len(non_zero)) if len(non_zero) > 1 else 0

        # 异常月（偏离均值2倍标准差）
        anomaly_months = []
        for i, a in enumerate(amounts):
            if std > 0 and abs(a - avg) > 2 * std:
                y, m = months_seq[i]
                anomaly_months.append({
                    "month": m,
                    "year": y,
                    "month_label": labels[i],
                    "amount": a,
                    "deviation_sigma": round((a - avg) / std, 1),
                })

        # 总体趋势（线性回归）
        x_vals = list(range(n))
        x_mean = sum(x_vals) / n
        y_mean = avg
        slope_num = sum((x_vals[i] - x_mean) * (amounts[i] - y_mean) for i in range(n))
        slope_den = sum((x_vals[i] - x_mean) ** 2 for i in range(n))
        slope = slope_num / slope_den if slope_den else 0
        trend_direction = "上升" if slope > avg * 0.03 else ("下降" if slope < -avg * 0.03 else "平稳")

        peak_y, peak_m = peak_key
        logger.info(f"[趋势分析] category={category}, 趋势={trend_direction}, 峰值={peak_y}年{peak_m}月")
        return {
            "status": "ok",
            "category": category or "全品类",
            "monthly_amounts": [
                {
                    "year": months_seq[i][0],
                    "month": months_seq[i][1],
                    "month_label": labels[i],
                    "amount": amounts[i],
                }
                for i in range(n)
            ],
            "mom_changes": mom_changes,
            "peak_month": peak_m,
            "peak_year": peak_y,
            "peak_month_label": label_map[peak_key],
            "valley_month": valley_key[1],
            "valley_year": valley_key[0],
            "valley_month_label": label_map[valley_key],
            "avg_monthly": round(avg, 2),
            "std_dev": round(std, 2),
            "trend_direction": trend_direction,
            "trend_slope": round(slope, 2),
            "anomaly_months": anomaly_months,
        }

    # ── 3. 需求预测 ─────────────────────────────────────────────

    @staticmethod
    def forecast_goods_demand(
        sku_history: List[Dict[str, Any]],
        seasonal_index: Optional[Dict[str, float]] = None,
        trend_weight: float = 0.6,
    ) -> Dict[str, Any]:
        """加权移动平均 + 季节调整的需求预测"""
        if not sku_history:
            return {"status": "error", "message": "SKU历史数据为空"}

        # 默认季节指数（全为1.0）
        if seasonal_index is None:
            seasonal_index = {str(m): 1.0 for m in range(1, 13)}

        # 按 sku 分组
        sku_map: Dict[str, Dict[str, Any]] = {}
        for record in sku_history:
            sid = record.get("sku_id", "")
            if sid not in sku_map:
                sku_map[sid] = {
                    "sku_name": record.get("sku_name", sid),
                    "monthly_qty": {},
                }
            m = int(record.get("month", 0))
            qty = float(record.get("quantity", 0))
            sku_map[sid]["monthly_qty"][m] = sku_map[sid]["monthly_qty"].get(m, 0) + qty

        forecasts = []
        for sid, info in sku_map.items():
            mq = info["monthly_qty"]
            # 补齐1-6月
            h1_qty = [mq.get(m, 0.0) for m in range(1, 7)]

            # 加权移动平均（近期权重高）：权重 1,2,3,4,5,6 归一化
            weights = [1, 2, 3, 4, 5, 6]
            w_total = sum(weights)
            wma_base = sum(h1_qty[i] * weights[i] for i in range(6)) / w_total

            # 趋势斜率
            x_mean = 3.5
            y_mean = sum(h1_qty) / 6
            slope_num = sum((i + 1 - x_mean) * (h1_qty[i] - y_mean) for i in range(6))
            slope_den = sum((i + 1 - x_mean) ** 2 for i in range(6))
            slope = slope_num / slope_den if slope_den else 0

            # 标准差（用于置信度）
            std = math.sqrt(sum((q - y_mean) ** 2 for q in h1_qty) / 6) if y_mean > 0 else 0
            cv = std / y_mean if y_mean > 0 else 1.0  # 变异系数

            # 置信度
            if cv < 0.2:
                confidence = "高"
            elif cv < 0.5:
                confidence = "中"
            else:
                confidence = "低"

            # 下半年逐月预测
            monthly_forecast = {}
            for m in range(7, 13):
                # 基线 = 加权均值 * 趋势权重 + 纯移动平均 * (1-趋势权重)
                months_ahead = m - 6
                trend_adj = slope * months_ahead * trend_weight
                base_forecast = max(0, wma_base + trend_adj)

                # 季节调整
                s_idx = float(seasonal_index.get(str(m), 1.0))
                forecast_qty = round(base_forecast * s_idx, 0)
                monthly_forecast[f"{m}月"] = int(forecast_qty)

            forecasts.append({
                "sku_id": sid,
                "sku_name": info["sku_name"],
                "h1_avg_monthly": round(y_mean, 1),
                "h1_total": sum(h1_qty),
                "trend_slope": round(slope, 2),
                "forecast": monthly_forecast,
                "confidence": confidence,
                "forecast_basis": (
                    f"加权移动平均基线={round(wma_base, 1)}，"
                    f"趋势斜率={round(slope, 2)}，"
                    f"季节调整已应用"
                ),
                "risk_notes": (
                    "变异系数较高，历史波动大，预测参考价值有限" if cv > 0.5
                    else ("需求趋势下降，注意控制采购量" if slope < -y_mean * 0.05 else "")
                ),
            })

        logger.info(f"[需求预测] 共预测 {len(forecasts)} 个SKU")
        return {
            "status": "ok",
            "forecast_period": "7月-12月",
            "method": "加权移动平均 + 季节调整",
            "total_skus": len(forecasts),
            "forecasts": forecasts,
        }

    # ── 4. 供应商绩效评估 ────────────────────────────────────────

    @staticmethod
    def evaluate_supplier_h1(
        suppliers: List[Dict[str, Any]],
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """供应商上半年综合绩效评估"""
        if not suppliers:
            return {"status": "error", "message": "供应商数据为空"}

        w = weights or {"delivery": 0.30, "quality": 0.40, "price": 0.20, "service": 0.10}

        results = []
        for s in suppliers:
            sid = s.get("supplier_id", "")
            name = s.get("supplier_name", sid)

            delivery_rate = float(s.get("delivery_rate", 0))      # 0-1
            quality_rate = float(s.get("quality_rate", 0))        # 0-1
            price_deviation = abs(float(s.get("price_deviation", 0)))  # 百分比绝对值，越低越好
            complaints = int(s.get("complaint_count", 0))
            order_cnt = max(int(s.get("order_count", 1)), 1)

            # 价格竞争力分（偏差5%内满分，偏差超20%得0分）
            price_score = max(0, 1 - price_deviation / 20) * 100

            # 服务响应分（投诉率越低越好）
            complaint_rate = complaints / order_cnt
            service_score = max(0, 1 - complaint_rate * 10) * 100

            # 综合加权分
            total_score = (
                delivery_rate * 100 * w.get("delivery", 0.30)
                + quality_rate * 100 * w.get("quality", 0.40)
                + price_score * w.get("price", 0.20)
                + service_score * w.get("service", 0.10)
            )
            total_score = round(total_score, 1)

            # 等级
            if total_score >= 85:
                grade, recommendation = "A（优秀）", "preferred"
                strategy = "保持深度合作，可考虑战略框架协议"
            elif total_score >= 70:
                grade, recommendation = "B（良好）", "normal"
                strategy = "维持正常合作，关注改进空间"
            elif total_score >= 60:
                grade, recommendation = "C（一般）", "caution"
                strategy = "限制采购比例，重点改善交货率/质量"
            else:
                grade, recommendation = "D（较差）", "avoid"
                strategy = "停止新增订单，推进替代供应商"

            results.append({
                "supplier_id": sid,
                "supplier_name": name,
                "total_score": total_score,
                "grade": grade,
                "recommendation": recommendation,
                "strategy": strategy,
                "detail": {
                    "delivery_score": round(delivery_rate * 100, 1),
                    "quality_score": round(quality_rate * 100, 1),
                    "price_score": round(price_score, 1),
                    "service_score": round(service_score, 1),
                },
                "raw": {
                    "delivery_rate_pct": round(delivery_rate * 100, 1),
                    "quality_rate_pct": round(quality_rate * 100, 1),
                    "price_deviation_pct": price_deviation,
                    "complaint_count": complaints,
                },
            })

        # 按分数排名
        results.sort(key=lambda x: x["total_score"], reverse=True)
        for i, r in enumerate(results):
            r["rank"] = i + 1

        grade_dist = {"A": 0, "B": 0, "C": 0, "D": 0}
        for r in results:
            grade_dist[r["grade"][0]] += 1

        logger.info(f"[供应商评估] 共评估 {len(results)} 家供应商")
        return {
            "status": "ok",
            "total_suppliers": len(results),
            "grade_distribution": grade_dist,
            "results": results,
            "weights_used": w,
        }

    # ── 5. 补货计划生成 ──────────────────────────────────────────

    @staticmethod
    def generate_replenishment_plan(
        demand_forecast: List[Dict[str, Any]],
        current_stock: List[Dict[str, Any]],
        safety_stock_days: int = 15,
        monthly_budget: float = 0,
    ) -> Dict[str, Any]:
        """生成下半年分月补货计划"""
        if not demand_forecast or not current_stock:
            return {"status": "error", "message": "预测数据或库存数据为空"}

        # 库存字典
        stock_map = {s["sku_id"]: s for s in current_stock}

        # 按 sku + 月份整理预测
        fc_map: Dict[str, Dict[int, float]] = {}
        fc_name_map: Dict[str, str] = {}
        for fc in demand_forecast:
            sid = fc["sku_id"]
            month_str = str(fc.get("month", "0"))
            # 兼容 "7月" 或 "7" 格式
            month_num = int(month_str.replace("月", ""))
            fc_map.setdefault(sid, {})[month_num] = float(fc.get("forecast_qty", 0))
            fc_name_map[sid] = fc.get("sku_name", sid)

        plan_items = []
        month_budgets: Dict[int, float] = {m: 0.0 for m in range(7, 13)}

        for sid, monthly_fc in fc_map.items():
            stock_info = stock_map.get(sid, {})
            current_qty = float(stock_info.get("stock_qty", 0))
            unit_cost = float(stock_info.get("unit_cost", 0))
            lead_days = int(stock_info.get("lead_time_days", 14))

            # 每月计划
            rolling_stock = current_qty
            for m in range(7, 13):
                forecast_qty = monthly_fc.get(m, 0.0)
                daily_demand = forecast_qty / 30

                # 安全库存量
                safety_qty = daily_demand * safety_stock_days
                # 补货触发点：提前 lead_days 订购
                reorder_point = daily_demand * lead_days + safety_qty

                # 本月末预计库存
                expected_end_stock = rolling_stock - forecast_qty

                # 是否需要补货
                if expected_end_stock < reorder_point:
                    order_qty = max(0, forecast_qty + reorder_point - rolling_stock)
                    order_qty = math.ceil(order_qty)
                    est_cost = round(order_qty * unit_cost / 10000, 2)  # 万元

                    # 预算检查
                    budget_flag = ""
                    if monthly_budget > 0 and month_budgets[m] + est_cost > monthly_budget:
                        budget_flag = "⚠️超预算"

                    priority = "高" if expected_end_stock < 0 else ("中" if expected_end_stock < safety_qty else "低")

                    plan_items.append({
                        "month": m,
                        "sku_id": sid,
                        "sku_name": fc_name_map[sid],
                        "forecast_demand": forecast_qty,
                        "current_stock_start": round(rolling_stock, 0),
                        "order_qty": order_qty,
                        "suggested_order_date": f"{2026 if m >= 7 else 2025}-{m:02d}-01",
                        "est_cost_wan": est_cost,
                        "priority": priority,
                        "budget_flag": budget_flag,
                    })
                    month_budgets[m] += est_cost
                    rolling_stock = rolling_stock - forecast_qty + order_qty
                else:
                    rolling_stock = expected_end_stock

        # 月度汇总
        monthly_summary = []
        for m in range(7, 13):
            items_this_month = [p for p in plan_items if p["month"] == m]
            total_cost = sum(p["est_cost_wan"] for p in items_this_month)
            monthly_summary.append({
                "month": m,
                "order_items": len(items_this_month),
                "total_cost_wan": round(total_cost, 2),
                "budget_remaining_wan": round(monthly_budget - total_cost, 2) if monthly_budget > 0 else None,
                "over_budget": total_cost > monthly_budget if monthly_budget > 0 else False,
            })

        # 按月 + 优先级排序
        priority_order = {"高": 0, "中": 1, "低": 2}
        plan_items.sort(key=lambda x: (x["month"], priority_order.get(x["priority"], 9)))

        logger.info(f"[补货计划] 生成 {len(plan_items)} 条补货建议，涉及 {len(fc_map)} 个SKU")
        return {
            "status": "ok",
            "plan_period": "7月-12月",
            "total_plan_items": len(plan_items),
            "total_est_cost_wan": round(sum(p["est_cost_wan"] for p in plan_items), 2),
            "monthly_budget_limit": monthly_budget,
            "monthly_summary": monthly_summary,
            "plan_items": plan_items,
        }

    # ── 6. 异常采购识别 ──────────────────────────────────────────

    @staticmethod
    def detect_purchase_anomalies(
        orders: List[Dict[str, Any]],
        price_deviation_pct: float = 20.0,
        overstock_days: int = 90,
    ) -> Dict[str, Any]:
        """识别异常采购订单"""
        if not orders:
            return {"status": "error", "message": "采购订单列表为空"}

        # 计算各 SKU 均价
        sku_prices: Dict[str, List[float]] = {}
        for o in orders:
            sid = o.get("sku_id", "")
            price = float(o.get("unit_price", 0))
            if price > 0:
                sku_prices.setdefault(sid, []).append(price)
        sku_avg_price = {sid: sum(ps) / len(ps) for sid, ps in sku_prices.items()}

        # 各 SKU 月均用量（简化：总量/6）
        sku_total_qty: Dict[str, float] = {}
        for o in orders:
            sid = o.get("sku_id", "")
            sku_total_qty[sid] = sku_total_qty.get(sid, 0) + float(o.get("quantity", 0))
        sku_daily_avg = {sid: qty / 180 for sid, qty in sku_total_qty.items()}  # 上半年180天

        price_anomalies = []
        overstock_anomalies = []
        urgent_orders = []

        for o in orders:
            oid = o.get("order_id", "")
            sid = o.get("sku_id", "")
            price = float(o.get("unit_price", 0))
            qty = float(o.get("quantity", 0))
            is_urgent = o.get("is_urgent", False)

            # 价格异常
            avg_price = sku_avg_price.get(sid, 0)
            if avg_price > 0 and price > 0:
                dev_pct = abs(price - avg_price) / avg_price * 100
                if dev_pct > price_deviation_pct:
                    price_anomalies.append({
                        "order_id": oid,
                        "sku_id": sid,
                        "sku_name": o.get("sku_name", ""),
                        "unit_price": price,
                        "avg_price": round(avg_price, 2),
                        "deviation_pct": round(dev_pct, 1),
                        "order_date": o.get("order_date", ""),
                    })

            # 超量采购
            daily_avg = sku_daily_avg.get(sid, 0)
            if daily_avg > 0:
                stock_days_covered = qty / daily_avg
                if stock_days_covered > overstock_days:
                    overstock_anomalies.append({
                        "order_id": oid,
                        "sku_id": sid,
                        "sku_name": o.get("sku_name", ""),
                        "order_qty": qty,
                        "daily_avg_usage": round(daily_avg, 1),
                        "stock_days_covered": round(stock_days_covered, 0),
                        "order_date": o.get("order_date", ""),
                    })

            # 紧急采购
            if is_urgent:
                urgent_orders.append({
                    "order_id": oid,
                    "sku_id": sid,
                    "sku_name": o.get("sku_name", ""),
                    "quantity": qty,
                    "order_date": o.get("order_date", ""),
                    "supplier_id": o.get("supplier_id", ""),
                })

        # 紧急采购集中月分析
        urgent_by_month: Dict[str, int] = {}
        for uo in urgent_orders:
            raw = uo.get("order_date", "")
            try:
                m = str(datetime.strptime(raw[:10], "%Y-%m-%d").month) + "月"
            except Exception:
                m = "未知"
            urgent_by_month[m] = urgent_by_month.get(m, 0) + 1

        logger.info(
            f"[异常识别] 价格异常={len(price_anomalies)}, "
            f"超量={len(overstock_anomalies)}, 紧急={len(urgent_orders)}"
        )
        return {
            "status": "ok",
            "summary": {
                "total_orders_checked": len(orders),
                "price_anomaly_count": len(price_anomalies),
                "overstock_anomaly_count": len(overstock_anomalies),
                "urgent_order_count": len(urgent_orders),
                "urgent_pct": round(len(urgent_orders) / len(orders) * 100, 1),
            },
            "price_anomalies": price_anomalies,
            "overstock_anomalies": overstock_anomalies,
            "urgent_orders": urgent_orders,
            "urgent_by_month": urgent_by_month,
        }

    # ── 工具调度 ─────────────────────────────────────────────────

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """统一工具调度入口"""
        tool_map = {
            "aggregate_purchase_orders": self.aggregate_purchase_orders,
            "analyze_purchase_trend": self.analyze_purchase_trend,
            "forecast_goods_demand": self.forecast_goods_demand,
            "evaluate_supplier_h1": self.evaluate_supplier_h1,
            "generate_replenishment_plan": self.generate_replenishment_plan,
            "detect_purchase_anomalies": self.detect_purchase_anomalies,
        }
        func = tool_map.get(tool_name)
        if not func:
            return {"status": "error", "message": f"未知工具: {tool_name}"}
        try:
            result = func(**args)
            logger.info(f"[采购分析工具] 执行成功: {tool_name}")
            return result
        except Exception as e:
            logger.error(f"[采购分析工具] 执行失败: {tool_name}, 错误: {e}")
            return {"status": "error", "message": str(e), "tool": tool_name}


# ─── 全局单例 ────────────────────────────────────────────────────

_purchase_toolkit: Optional[PurchaseAnalysisToolkit] = None


def get_purchase_analysis_toolkit() -> PurchaseAnalysisToolkit:
    global _purchase_toolkit
    if _purchase_toolkit is None:
        _purchase_toolkit = PurchaseAnalysisToolkit()
    return _purchase_toolkit

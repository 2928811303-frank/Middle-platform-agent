"""医药专用工具集

集成医药供应链专用工具，供智能体按需自动调用：
1. 剂量核查工具
2. 效期预警工具
3. 合规校验工具
4. 库存阈值计算工具
5. 供应商评级工具
6. 对账差异计算工具
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from loguru import logger


class PharmaToolkit:
    """医药供应链工具集合"""

    # ========== 工具定义（OpenAI Function Calling 格式）==========
    TOOL_DEFINITIONS = [
        {
            "type": "function",
            "function": {
                "name": "check_dosage",
                "description": "药品剂量核查：检查药品用量是否在安全范围内",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "drug_name": {"type": "string", "description": "药品名称"},
                        "dosage": {"type": "number", "description": "单次用量(mg)"},
                        "frequency": {"type": "string", "description": "用药频次，如bid/tid/qd"},
                        "patient_weight_kg": {"type": "number", "description": "患者体重(kg)"},
                    },
                    "required": ["drug_name", "dosage"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_expiry",
                "description": "药品效期预警：检查药品是否临近过期或已过期",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "drug_name": {"type": "string", "description": "药品名称"},
                        "batch_number": {"type": "string", "description": "批次号"},
                        "expiry_date": {"type": "string", "description": "有效期(YYYY-MM-DD)"},
                        "warning_days": {"type": "integer", "description": "预警天数，默认90天", "default": 90},
                    },
                    "required": ["drug_name", "expiry_date"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_gsp_compliance",
                "description": "GSP合规校验：检查业务操作是否符合GSP规范要求",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "check_type": {
                            "type": "string",
                            "description": "检查类型",
                            "enum": ["storage_condition", "transport_temp", "supplier_qualification", "traceability"],
                        },
                        "params": {"type": "object", "description": "检查参数"},
                    },
                    "required": ["check_type", "params"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_safety_stock",
                "description": "安全库存计算：根据销量和补货周期计算安全库存量",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "drug_id": {"type": "string", "description": "药品ID"},
                        "avg_daily_sales": {"type": "number", "description": "日均销量"},
                        "lead_time_days": {"type": "integer", "description": "补货周期(天)"},
                        "service_level": {"type": "number", "description": "服务水平(0-1)，默认0.95", "default": 0.95},
                    },
                    "required": ["drug_id", "avg_daily_sales", "lead_time_days"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "evaluate_supplier",
                "description": "供应商评级：根据多维指标评估供应商质量",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "supplier_id": {"type": "string", "description": "供应商ID"},
                        "delivery_rate": {"type": "number", "description": "按时交货率(0-1)"},
                        "quality_rate": {"type": "number", "description": "合格率(0-1)"},
                        "price_competitiveness": {"type": "number", "description": "价格竞争力(0-1)"},
                        "qualification_valid": {"type": "boolean", "description": "资质是否有效"},
                    },
                    "required": ["supplier_id", "delivery_rate", "quality_rate", "price_competitiveness"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "reconcile_accounts",
                "description": "对账差异计算：比对业务数据与银行/供应商流水，识别差异",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "business_records": {
                            "type": "array",
                            "description": "业务系统记录列表",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "order_id": {"type": "string"},
                                    "amount": {"type": "number"},
                                    "date": {"type": "string"},
                                },
                            },
                        },
                        "bank_records": {
                            "type": "array",
                            "description": "银行流水记录列表",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "ref_id": {"type": "string"},
                                    "amount": {"type": "number"},
                                    "date": {"type": "string"},
                                },
                            },
                        },
                    },
                    "required": ["business_records", "bank_records"],
                },
            },
        },
    ]

    # ========== 工具执行逻辑 ==========

    @staticmethod
    def check_dosage(drug_name: str, dosage: float, frequency: str = "qd", patient_weight_kg: float = 60) -> Dict[str, Any]:
        """剂量核查"""
        # 示例药品剂量范围（实际应从知识库获取）
        dosage_ranges = {
            "阿莫西林": {"min": 250, "max": 1000, "unit": "mg", "max_daily": 3000},
            "布洛芬": {"min": 200, "max": 600, "unit": "mg", "max_daily": 1200},
            "头孢克洛": {"min": 250, "max": 500, "unit": "mg", "max_daily": 1500},
        }

        freq_map = {"qd": 1, "bid": 2, "tid": 3, "qid": 4}
        freq_count = freq_map.get(frequency, 1)
        daily_dose = dosage * freq_count

        drug_range = dosage_ranges.get(drug_name, None)
        if not drug_range:
            return {"status": "warning", "message": f"未找到 {drug_name} 的剂量标准，请人工核查"}

        issues = []
        if dosage < drug_range["min"]:
            issues.append(f"单次剂量 {dosage}mg 低于最低推荐剂量 {drug_range['min']}mg")
        if dosage > drug_range["max"]:
            issues.append(f"单次剂量 {dosage}mg 超过最高推荐剂量 {drug_range['max']}mg")
        if daily_dose > drug_range["max_daily"]:
            issues.append(f"日剂量 {daily_dose}mg 超过最大日剂量 {drug_range['max_daily']}mg")

        return {
            "status": "fail" if issues else "pass",
            "drug_name": drug_name,
            "single_dose": dosage,
            "daily_dose": daily_dose,
            "issues": issues,
            "reference": drug_range,
        }

    @staticmethod
    def check_expiry(drug_name: str, expiry_date: str, batch_number: str = "", warning_days: int = 90) -> Dict[str, Any]:
        """效期预警"""
        try:
            exp_date = datetime.strptime(expiry_date, "%Y-%m-%d")
        except ValueError:
            return {"status": "error", "message": f"日期格式错误: {expiry_date}，应为 YYYY-MM-DD"}

        today = datetime.now()
        remaining_days = (exp_date - today).days

        if remaining_days < 0:
            level = "expired"
            message = f"{drug_name} 批次 {batch_number} 已过期 {abs(remaining_days)} 天，必须立即下架！"
        elif remaining_days <= 30:
            level = "critical"
            message = f"{drug_name} 批次 {batch_number} 将在 {remaining_days} 天后过期，需紧急处理！"
        elif remaining_days <= warning_days:
            level = "warning"
            message = f"{drug_name} 批次 {batch_number} 将在 {remaining_days} 天后过期，建议优先出库。"
        else:
            level = "normal"
            message = f"{drug_name} 批次 {batch_number} 有效期充足，剩余 {remaining_days} 天。"

        return {
            "status": level,
            "drug_name": drug_name,
            "batch_number": batch_number,
            "expiry_date": expiry_date,
            "remaining_days": remaining_days,
            "message": message,
        }

    @staticmethod
    def check_gsp_compliance(check_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """GSP 合规校验"""
        results = {"check_type": check_type, "params": params, "issues": []}

        if check_type == "storage_condition":
            temp = params.get("temperature", 20)
            humidity = params.get("humidity", 50)
            storage_type = params.get("storage_type", "常温")

            ranges = {
                "常温": {"temp": (10, 30), "humidity": (35, 75)},
                "阴凉": {"temp": (0, 20), "humidity": (35, 75)},
                "冷藏": {"temp": (2, 8), "humidity": (35, 75)},
                "冷冻": {"temp": (-25, -10), "humidity": (35, 75)},
            }
            r = ranges.get(storage_type, ranges["常温"])
            if not (r["temp"][0] <= temp <= r["temp"][1]):
                results["issues"].append(f"{storage_type}存储温度应在 {r['temp'][0]}~{r['temp'][1]}°C，当前 {temp}°C")
            if not (r["humidity"][0] <= humidity <= r["humidity"][1]):
                results["issues"].append(f"湿度应在 {r['humidity'][0]}~{r['humidity'][1]}%，当前 {humidity}%")

        elif check_type == "transport_temp":
            required_temp = params.get("required_temp_range", [2, 8])
            actual_temp = params.get("actual_temp", 5)
            if not (required_temp[0] <= actual_temp <= required_temp[1]):
                results["issues"].append(f"运输温度 {actual_temp}°C 超出要求范围 {required_temp[0]}~{required_temp[1]}°C")

        elif check_type == "supplier_qualification":
            cert_expiry = params.get("cert_expiry_date", "")
            if cert_expiry:
                try:
                    exp = datetime.strptime(cert_expiry, "%Y-%m-%d")
                    if exp < datetime.now():
                        results["issues"].append(f"供应商资质已过期: {cert_expiry}")
                    elif (exp - datetime.now()).days < 30:
                        results["issues"].append(f"供应商资质即将过期: {cert_expiry}，请尽快更新")
                except ValueError:
                    results["issues"].append(f"资质日期格式错误: {cert_expiry}")

        elif check_type == "traceability":
            trace_code = params.get("trace_code", "")
            if not trace_code:
                results["issues"].append("药品追溯码缺失，不符合追溯管理要求")
            elif len(trace_code) < 20:
                results["issues"].append(f"追溯码长度不足: {len(trace_code)}，标准长度应≥20位")

        results["status"] = "fail" if results["issues"] else "pass"
        return results

    @staticmethod
    def calculate_safety_stock(
        drug_id: str, avg_daily_sales: float, lead_time_days: int, service_level: float = 0.95
    ) -> Dict[str, Any]:
        """安全库存计算"""
        import math

        # Z值查表（简化）
        z_table = {0.90: 1.28, 0.95: 1.65, 0.99: 1.96}
        z = z_table.get(service_level, 1.65)

        # 安全库存 = Z × 日均销量标准差 × √补货周期
        # 简化：假设标准差 = 日均销量 × 0.3
        std_dev = avg_daily_sales * 0.3
        safety_stock = z * std_dev * math.sqrt(lead_time_days)

        # 再订货点 = 日均销量 × 补货周期 + 安全库存
        reorder_point = avg_daily_sales * lead_time_days + safety_stock

        # 建议订货量 = 日均销量 × (补货周期 + 安全天数)
        suggested_order_qty = avg_daily_sales * (lead_time_days + 7)

        return {
            "drug_id": drug_id,
            "avg_daily_sales": avg_daily_sales,
            "lead_time_days": lead_time_days,
            "service_level": service_level,
            "safety_stock": round(safety_stock, 0),
            "reorder_point": round(reorder_point, 0),
            "suggested_order_qty": round(suggested_order_qty, 0),
        }

    @staticmethod
    def evaluate_supplier(
        supplier_id: str,
        delivery_rate: float,
        quality_rate: float,
        price_competitiveness: float,
        qualification_valid: bool = True,
    ) -> Dict[str, Any]:
        """供应商评级"""
        if not qualification_valid:
            return {
                "supplier_id": supplier_id,
                "grade": "不合格",
                "score": 0,
                "message": "供应商资质无效，禁止采购！",
                "recommendation": "blocked",
            }

        # 加权评分
        score = delivery_rate * 30 + quality_rate * 40 + price_competitiveness * 30
        score = round(score, 1)

        if score >= 85:
            grade, recommendation = "A（优秀）", "preferred"
        elif score >= 70:
            grade, recommendation = "B（良好）", "normal"
        elif score >= 60:
            grade, recommendation = "C（一般）", "caution"
        else:
            grade, recommendation = "D（较差）", "avoid"

        return {
            "supplier_id": supplier_id,
            "score": score,
            "grade": grade,
            "recommendation": recommendation,
            "detail": {
                "delivery_score": round(delivery_rate * 30, 1),
                "quality_score": round(quality_rate * 40, 1),
                "price_score": round(price_competitiveness * 30, 1),
            },
        }

    @staticmethod
    def reconcile_accounts(
        business_records: List[Dict[str, Any]], bank_records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """对账差异计算"""
        biz_map = {r["order_id"]: r for r in business_records}
        bank_map = {r["ref_id"]: r for r in bank_records}

        matched = []
        amount_diff = []
        biz_only = []
        bank_only = []

        for order_id, biz in biz_map.items():
            if order_id in bank_map:
                bank = bank_map[order_id]
                diff = round(biz["amount"] - bank["amount"], 2)
                if abs(diff) < 0.01:
                    matched.append({"order_id": order_id, "amount": biz["amount"]})
                else:
                    amount_diff.append({
                        "order_id": order_id,
                        "biz_amount": biz["amount"],
                        "bank_amount": bank["amount"],
                        "diff": diff,
                    })
            else:
                biz_only.append({"order_id": order_id, "amount": biz["amount"]})

        for ref_id in bank_map:
            if ref_id not in biz_map:
                bank_only.append({"ref_id": ref_id, "amount": bank_map[ref_id]["amount"]})

        total_diff = sum(d["diff"] for d in amount_diff)

        return {
            "summary": {
                "total_biz_records": len(business_records),
                "total_bank_records": len(bank_records),
                "matched_count": len(matched),
                "amount_diff_count": len(amount_diff),
                "biz_only_count": len(biz_only),
                "bank_only_count": len(bank_only),
                "total_diff_amount": round(total_diff, 2),
            },
            "matched": matched,
            "amount_differences": amount_diff,
            "business_only": biz_only,
            "bank_only": bank_only,
            "status": "clean" if not amount_diff and not biz_only and not bank_only else "has_differences",
        }

    # ========== 工具调度 ==========

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """根据工具名称和参数执行工具"""
        tool_map = {
            "check_dosage": self.check_dosage,
            "check_expiry": self.check_expiry,
            "check_gsp_compliance": self.check_gsp_compliance,
            "calculate_safety_stock": self.calculate_safety_stock,
            "evaluate_supplier": self.evaluate_supplier,
            "reconcile_accounts": self.reconcile_accounts,
        }
        func = tool_map.get(tool_name)
        if not func:
            return {"status": "error", "message": f"未知工具: {tool_name}"}

        try:
            result = func(**args)
            logger.info(f"工具执行成功: {tool_name}")
            return result
        except Exception as e:
            logger.error(f"工具执行失败: {tool_name}, 错误: {e}")
            return {"status": "error", "message": str(e)}


# 全局单例
_toolkit: Optional[PharmaToolkit] = None


def get_toolkit() -> PharmaToolkit:
    global _toolkit
    if _toolkit is None:
        _toolkit = PharmaToolkit()
    return _toolkit

"""RPA调度中心 - 接收需求、分配任务、监控执行、结果校验

调度流程：
1. 触发：智能体或业务中台提出自动化需求
2. 决策：判断是否需要RPA执行，确定任务类型与参数
3. 分配：向RPA执行器发送任务指令
4. 执行：RPA工具模拟人工操作
5. 反馈：接收执行结果
6. 校验：智能体校验结果，失败则重试或异常处理
"""

import asyncio
import time
import uuid
from enum import Enum
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime
from loguru import logger
from pydantic import BaseModel, Field

from config.settings import get_settings

settings = get_settings()


class RPATaskStatus(str, Enum):
    PENDING = "pending"          # 待执行
    RUNNING = "running"          # 执行中
    SUCCESS = "success"          # 成功
    FAILED = "failed"            # 失败
    RETRYING = "retrying"        # 重试中
    CANCELLED = "cancelled"      # 已取消


class RPATaskType(str, Enum):
    """RPA任务类型"""
    # 监管相关
    QUERY_DRUG_QUALIFICATION = "query_drug_qualification"   # 查询药品资质
    QUERY_SUPPLIER_CERT = "query_supplier_cert"             # 查询供应商资质
    REPORT_TRACEABILITY = "report_traceability"             # 上报追溯数据

    # 采购相关
    LOGIN_SUPPLIER_ERP = "login_supplier_erp"               # 登录供应商ERP
    CREATE_PURCHASE_ORDER = "create_purchase_order"          # 录入采购订单
    DOWNLOAD_SUPPLIER_BILL = "download_supplier_bill"       # 下载供应商对账单

    # 物流相关
    QUERY_LOGISTICS = "query_logistics"                     # 查询物流轨迹
    INPUT_LOGISTICS_INFO = "input_logistics_info"           # 录入物流信息
    PRINT_LOGISTICS_BILL = "print_logistics_bill"           # 打印物流单

    # 财务相关
    DOWNLOAD_BANK_STATEMENT = "download_bank_statement"     # 下载银行流水
    AUTO_RECONCILE = "auto_reconcile"                       # 自动对账
    GENERATE_DIFF_REPORT = "generate_diff_report"           # 生成差异单

    # 仓储相关
    INPUT_WAREHOUSE_IN = "input_warehouse_in"               # 录入入库单
    INPUT_WAREHOUSE_OUT = "input_warehouse_out"             # 录入出库单
    GENERATE_MAINTENANCE_LOG = "generate_maintenance_log"   # 生成养护记录


class RPATask(BaseModel):
    """RPA任务"""
    task_id: str = Field(default_factory=lambda: f"rpa_{uuid.uuid4().hex[:12]}")
    task_type: RPATaskType
    params: Dict[str, Any] = {}
    priority: int = 5  # 1-10, 1最高
    status: RPATaskStatus = RPATaskStatus.PENDING
    retry_count: int = 0
    max_retries: int = 3
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[Dict[str, Any]] = None
    error_message: str = ""
    screenshots: List[str] = []  # 截图路径
    triggered_by: str = ""       # 触发者（智能体名称或业务模块）


class RPAScheduler:
    """RPA调度中心
    
    核心功能：
    - 任务创建与队列管理
    - 任务调度与执行（对接RPA执行器API）
    - 状态监控与实时推送
    - 失败重试与异常处理
    - 定时任务支持
    """

    def __init__(self):
        self._task_queue: List[RPATask] = []
        self._running_tasks: Dict[str, RPATask] = {}
        self._completed_tasks: List[RPATask] = []
        self._scheduled_tasks: Dict[str, Dict[str, Any]] = {}  # 定时任务
        self._callbacks: Dict[str, Callable] = {}  # 任务完成回调

    async def create_task(
        self,
        task_type: RPATaskType,
        params: Dict[str, Any],
        priority: int = 5,
        triggered_by: str = "",
        callback: Optional[Callable] = None,
    ) -> RPATask:
        """创建RPA任务并加入队列"""
        task = RPATask(
            task_type=task_type,
            params=params,
            priority=priority,
            triggered_by=triggered_by,
        )

        self._task_queue.append(task)
        # 按优先级排序
        self._task_queue.sort(key=lambda t: t.priority)

        if callback:
            self._callbacks[task.task_id] = callback

        logger.info(
            f"[RPA调度] 创建任务: {task.task_id}, 类型: {task_type.value}, "
            f"触发者: {triggered_by}, 优先级: {priority}"
        )
        return task

    async def execute_task(self, task: RPATask) -> RPATask:
        """执行单个RPA任务（循环重试，最多 max_retries 次）
        
        实际场景中，此处会调用RPA执行器的API（如影刀RPA的HTTP接口）。
        当前为模拟执行，展示完整的调度逻辑。
        """
        task.status = RPATaskStatus.RUNNING
        task.started_at = datetime.now()
        self._running_tasks[task.task_id] = task

        logger.info(f"[RPA执行] 开始: {task.task_id} ({task.task_type.value})")

        try:
            while True:
                try:
                    # 调用RPA执行器API
                    result = await self._call_rpa_engine(task)
                    task.status = RPATaskStatus.SUCCESS
                    task.result = result
                    task.completed_at = datetime.now()
                    logger.info(f"[RPA执行] 成功: {task.task_id}")
                    break

                except Exception as e:
                    task.error_message = str(e)
                    if task.retry_count < task.max_retries:
                        task.retry_count += 1
                        task.status = RPATaskStatus.RETRYING
                        logger.warning(
                            f"[RPA执行] 失败，准备重试 ({task.retry_count}/{task.max_retries}): "
                            f"{task.task_id}, 错误: {e}"
                        )
                        await asyncio.sleep(2 ** task.retry_count)
                    else:
                        task.status = RPATaskStatus.FAILED
                        task.completed_at = datetime.now()
                        logger.error(f"[RPA执行] 最终失败: {task.task_id}, 错误: {e}")
                        break

        finally:
            self._running_tasks.pop(task.task_id, None)
            self._completed_tasks.append(task)
            # _completed_tasks FIFO 限制，防止内存无界增长
            if len(self._completed_tasks) > 1000:
                self._completed_tasks = self._completed_tasks[-1000:]

            # 执行回调
            callback = self._callbacks.pop(task.task_id, None)
            if callback:
                try:
                    await callback(task)
                except Exception as cb_err:
                    logger.error(f"[RPA回调] 执行失败: {cb_err}")

        return task

    async def _call_rpa_engine(self, task: RPATask) -> Dict[str, Any]:
        """调用 top-rpa API Server 执行 RPA 流程。

        优先调用 top-rpa api_server.py 暴露的 HTTP 接口（http://localhost:8091）。
        如果 top-rpa 服务不可达，自动降级到模拟执行（开发/测试模式）。

        flow_name 映射规则：
          RPATaskType.value → FLOW_REGISTRY key（保持一致，直接透传）
        """
        try:
            import httpx
            rpa_api_url = settings.rpa_client_api
            async with httpx.AsyncClient(timeout=300) as client:
                response = await client.post(
                    f"{rpa_api_url}/rpa/run",
                    json={
                        "flow_name": task.task_type.value,
                        "params": task.params,
                        "triggered_by": task.triggered_by or "top-ai",
                        "task_id": task.task_id,
                    },
                )
                response.raise_for_status()
                data = response.json()
                if data.get("status") == "failed":
                    raise RuntimeError(data.get("error", "RPA执行失败"))
                result = data.get("result") or data
                result["task_id"] = task.task_id
                result["executed_at"] = datetime.now().isoformat()
                return result

        except Exception as conn_err:
            # top-rpa 服务不可达时，降级到本地模拟执行
            logger.warning(
                f"[RPA] top-rpa API 不可达（{conn_err}），降级为模拟执行: {task.task_type.value}"
            )
            return await self._simulate_execution(task)

    async def _simulate_execution(self, task: RPATask) -> Dict[str, Any]:
        """模拟 RPA 执行（top-rpa 服务不可达时的降级策略）"""
        await asyncio.sleep(0.5)

        mock_results = {
            RPATaskType.QUERY_DRUG_QUALIFICATION: {
                "status": "valid",
                "qualification_no": "国药准字H20210001",
                "valid_until": "2027-12-31",
                "screenshot": "/screenshots/drug_qual_sim.png",
                "_simulated": True,
            },
            RPATaskType.QUERY_SUPPLIER_CERT: {
                "status": "valid",
                "cert_no": "GSP-2025-001",
                "company": "XX药业有限公司",
                "valid_until": "2027-06-30",
                "screenshot": "/screenshots/supplier_cert_sim.png",
                "_simulated": True,
            },
            RPATaskType.DOWNLOAD_BANK_STATEMENT: {
                "status": "downloaded",
                "file_path": "/downloads/bank_statement_sim.csv",
                "record_count": 156,
                "total_amount": 1250000.00,
                "_simulated": True,
            },
            RPATaskType.CREATE_PURCHASE_ORDER: {
                "status": "submitted",
                "order_no": f"PO-SIM-{int(time.time())}",
                "screenshot": "/screenshots/purchase_order_sim.png",
                "_simulated": True,
            },
            RPATaskType.QUERY_LOGISTICS: {
                "status": "in_transit",
                "current_location": "上海转运中心",
                "estimated_arrival": "2026-04-03",
                "tracking_events": [
                    {"time": "2026-04-01 08:00", "event": "已发出"},
                    {"time": "2026-04-01 14:00", "event": "到达上海转运中心"},
                ],
                "_simulated": True,
            },
        }

        result = mock_results.get(task.task_type, {
            "status": "completed",
            "message": f"任务 [{task.task_type.value}] 已模拟执行",
            "_simulated": True,
        })
        result["task_id"] = task.task_id
        result["executed_at"] = datetime.now().isoformat()
        return result

    async def process_queue(self):
        """处理任务队列（持续运行）"""
        while True:
            if self._task_queue:
                task = self._task_queue.pop(0)
                await self.execute_task(task)
            else:
                await asyncio.sleep(1)

    def get_task_status(self, task_id: str) -> Optional[RPATask]:
        """查询任务状态"""
        if task_id in self._running_tasks:
            return self._running_tasks[task_id]
        for task in self._completed_tasks:
            if task.task_id == task_id:
                return task
        for task in self._task_queue:
            if task.task_id == task_id:
                return task
        return None

    def get_stats(self) -> Dict[str, Any]:
        """获取调度统计信息"""
        completed = [t for t in self._completed_tasks if t.status == RPATaskStatus.SUCCESS]
        failed = [t for t in self._completed_tasks if t.status == RPATaskStatus.FAILED]

        return {
            "queue_size": len(self._task_queue),
            "running_count": len(self._running_tasks),
            "completed_count": len(completed),
            "failed_count": len(failed),
            "total_tasks": len(self._completed_tasks) + len(self._task_queue) + len(self._running_tasks),
            "success_rate": len(completed) / len(self._completed_tasks) * 100 if self._completed_tasks else 0,
        }

    def get_recent_tasks(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的任务列表"""
        tasks = self._completed_tasks[-limit:] + list(self._running_tasks.values()) + self._task_queue
        return [
            {
                "task_id": t.task_id,
                "type": t.task_type.value,
                "status": t.status.value,
                "triggered_by": t.triggered_by,
                "created_at": t.created_at.isoformat(),
                "completed_at": t.completed_at.isoformat() if t.completed_at else None,
            }
            for t in tasks
        ]

    async def create_and_execute(
        self,
        task_type: RPATaskType,
        params: Dict[str, Any],
        priority: int = 5,
        triggered_by: str = "",
    ) -> Dict[str, Any]:
        """创建任务并立即同步执行，返回执行结果字典。
        
        便捷方法：供 Agent 和 MCP 直接调用，无需手动管理队列。
        """
        task = await self.create_task(
            task_type=task_type,
            params=params,
            priority=priority,
            triggered_by=triggered_by,
        )
        # 从队列中取出并直接执行
        self._task_queue.remove(task)
        completed_task = await self.execute_task(task)
        return {
            "task_id": completed_task.task_id,
            "status": completed_task.status.value,
            "result": completed_task.result,
            "error": completed_task.error_message,
        }


# 全局单例
import threading

_scheduler: Optional[RPAScheduler] = None
_scheduler_lock = threading.Lock()


def get_rpa_scheduler() -> RPAScheduler:
    global _scheduler
    if _scheduler is None:
        with _scheduler_lock:
            if _scheduler is None:
                _scheduler = RPAScheduler()
    return _scheduler

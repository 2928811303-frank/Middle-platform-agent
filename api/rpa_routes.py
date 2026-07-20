"""API 路由 - RPA 任务管理接口"""

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

from rpa.scheduler import get_rpa_scheduler, RPATaskType

router = APIRouter(prefix="/rpa", tags=["RPA调度"])


class CreateRPATaskRequest(BaseModel):
    """创建RPA任务请求"""
    task_type: str = Field(..., description="RPA任务类型")
    params: dict = Field(default={}, description="任务参数")
    priority: int = Field(default=5, ge=1, le=10, description="优先级(1最高)")
    triggered_by: str = Field(default="manual", description="触发来源")


@router.post("/tasks")
async def create_task(request: CreateRPATaskRequest):
    """创建RPA任务"""
    try:
        task_type = RPATaskType(request.task_type)
    except ValueError:
        valid_types = [t.value for t in RPATaskType]
        raise HTTPException(400, f"无效任务类型: {request.task_type}，可选: {valid_types}")

    scheduler = get_rpa_scheduler()
    task = await scheduler.create_task(
        task_type=task_type,
        params=request.params,
        priority=request.priority,
        triggered_by=request.triggered_by,
    )

    # 立即执行
    task = await scheduler.execute_task(task)

    return {
        "task_id": task.task_id,
        "status": task.status.value,
        "result": task.result,
        "error": task.error_message if task.error_message else None,
    }


@router.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """查询任务状态"""
    scheduler = get_rpa_scheduler()
    task = scheduler.get_task_status(task_id)
    if not task:
        raise HTTPException(404, f"任务不存在: {task_id}")
    return task.model_dump()


@router.get("/tasks")
async def list_recent_tasks(limit: int = 20):
    """获取最近任务列表"""
    scheduler = get_rpa_scheduler()
    return {"tasks": scheduler.get_recent_tasks(limit)}


@router.get("/stats")
async def get_rpa_stats():
    """获取RPA调度统计"""
    scheduler = get_rpa_scheduler()
    return scheduler.get_stats()


@router.get("/task-types")
async def list_task_types():
    """获取所有RPA任务类型"""
    return {
        "task_types": [
            {"value": t.value, "name": t.name} for t in RPATaskType
        ]
    }

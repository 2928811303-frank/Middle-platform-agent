"""工具基类 - 统一工具接口、异步执行、标准化结果

所有自定义工具应继承 BaseTool，实现 execute() 方法。
PharmaToolkit 中的工具函数可通过 FunctionTool 包装为标准工具。
"""

import time
import asyncio
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from loguru import logger


class ToolResult:
    """工具执行结果"""

    def __init__(
        self,
        tool_name: str,
        success: bool,
        data: Any = None,
        error: str = "",
        elapsed_ms: float = 0,
    ):
        self.tool_name = tool_name
        self.success = success
        self.data = data
        self.error = error
        self.elapsed_ms = elapsed_ms

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool_name,
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }

    def __repr__(self):
        status = "OK" if self.success else f"ERR({self.error})"
        return f"ToolResult(tool={self.tool_name}, status={status}, elapsed={self.elapsed_ms:.0f}ms)"


class BaseTool(ABC):
    """工具基类

    子类实现 execute() 同步方法即可，BaseTool 自动提供：
    - 异步包装（run_async）
    - 超时控制
    - 统一错误捕获和结果封装
    - 执行耗时统计
    """

    # 默认超时（秒），子类可覆盖
    timeout: float = 10.0

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称（与 tool_definitions 中 function.name 一致）"""
        ...

    @property
    def description(self) -> str:
        """工具描述"""
        return ""

    @abstractmethod
    def execute(self, **kwargs) -> Any:
        """同步执行工具逻辑，返回任意可序列化对象"""
        ...

    def safe_execute(self, **kwargs) -> ToolResult:
        """同步执行，统一捕获异常"""
        start = time.time()
        try:
            data = self.execute(**kwargs)
            return ToolResult(
                tool_name=self.name,
                success=True,
                data=data,
                elapsed_ms=(time.time() - start) * 1000,
            )
        except Exception as e:
            logger.error(f"[Tool:{self.name}] 执行失败: {e}")
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=str(e),
                elapsed_ms=(time.time() - start) * 1000,
            )

    async def run_async(self, **kwargs) -> ToolResult:
        """异步执行（带超时保护，在线程池中运行同步代码）"""
        try:
            loop = asyncio.get_event_loop()
            result = await asyncio.wait_for(
                loop.run_in_executor(None, lambda: self.safe_execute(**kwargs)),
                timeout=self.timeout,
            )
            return result
        except asyncio.TimeoutError:
            logger.error(f"[Tool:{self.name}] 执行超时 (>{self.timeout}s)")
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=f"工具 {self.name} 执行超时（>{self.timeout}s）",
                elapsed_ms=self.timeout * 1000,
            )


class FunctionTool(BaseTool):
    """将普通函数包装为 BaseTool

    用法：
        tool = FunctionTool(
            name="check_expiry",
            description="检查效期",
            func=lambda drug_id, **kw: {"status": "ok"},
        )
    """

    def __init__(self, name: str, func, description: str = "", timeout: float = 10.0):
        self._name = name
        self._description = description
        self._func = func
        self.timeout = timeout

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    def execute(self, **kwargs) -> Any:
        return self._func(**kwargs)


class ToolRegistry:
    """工具注册表，支持按名称查找和批量执行"""

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool
        logger.debug(f"[ToolRegistry] 注册工具: {tool.name}")

    def get(self, name: str) -> Optional[BaseTool]:
        return self._tools.get(name)

    def list_names(self):
        return list(self._tools.keys())

    def execute_sync(self, name: str, kwargs: Dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(tool_name=name, success=False, error=f"工具 {name} 未注册")
        return tool.safe_execute(**kwargs)

    async def execute_async(self, name: str, kwargs: Dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(tool_name=name, success=False, error=f"工具 {name} 未注册")
        return await tool.run_async(**kwargs)

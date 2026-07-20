"""记忆管理模块 - 智能体对话历史与业务上下文管理

功能：
1. 存储智能体对话历史（含超出轮次的滑动窗口）
2. 管理业务上下文（KV型）
3. 支持多轮对话与决策连贯性
4. 智能体间记忆共享（带描述的共享池）
5. 会话 TTL 自动过期清理
6. 长对话摘要压缩（超阈值时保留摘要 + 最近N轮）
"""

import time
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict
from loguru import logger

from models.schemas import ChatMessage

# 会话最大空闲时间（秒），超过后自动清理
SESSION_TTL_SECONDS = 60 * 60 * 2  # 2小时
# 共享记忆池最大条目数（FIFO）
SHARED_MEMORY_MAX = 200
# 对话历史压缩阈值：超过此条数时进行摘要压缩
COMPRESS_THRESHOLD = 40
# 压缩后保留的最近消息条数
COMPRESS_KEEP_RECENT = 10


class ConversationMemory:
    """单个会话的记忆"""

    def __init__(self, session_id: str, max_turns: int = 20):
        self.session_id = session_id
        self.max_turns = max_turns
        self.messages: List[ChatMessage] = []
        self.context: Dict[str, Any] = {}       # 业务上下文
        self.summary: str = ""                  # 历史对话摘要（压缩后）
        self.created_at: float = time.time()
        self.updated_at: float = time.time()

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.updated_at) > SESSION_TTL_SECONDS

    def touch(self):
        """刷新最后活跃时间"""
        self.updated_at = time.time()

    def add_message(self, role: str, content: str, **kwargs):
        """添加消息，自动触发滑动窗口裁剪"""
        msg = ChatMessage(role=role, content=content, **kwargs)
        self.messages.append(msg)
        self.touch()

        # 超出最大轮次：保留 system 消息 + 最近 max_turns*2 条
        non_system = [m for m in self.messages if m.role != "system"]
        if len(non_system) > self.max_turns * 2:
            system_msgs = [m for m in self.messages if m.role == "system"]
            recent_msgs = non_system[-(self.max_turns * 2):]
            self.messages = system_msgs + recent_msgs

    def set_context(self, key: str, value: Any):
        """设置业务上下文"""
        self.context[key] = value
        self.touch()

    def get_context(self, key: str, default: Any = None) -> Any:
        return self.context.get(key, default)

    def get_messages(self) -> List[ChatMessage]:
        """获取历史消息（不含 system 消息，由 BaseAgent 自行拼接）"""
        return [m for m in self.messages if m.role != "system"]

    def get_messages_with_summary(self) -> List[ChatMessage]:
        """获取历史消息，若有摘要则在最前面插入摘要 user/assistant 轮次"""
        msgs = self.get_messages()
        if self.summary and msgs:
            summary_msg = ChatMessage(
                role="user",
                content=f"[历史对话摘要]\n{self.summary}",
            )
            return [summary_msg] + msgs
        return msgs

    def clear(self):
        self.messages.clear()
        self.context.clear()
        self.summary = ""
        self.touch()

    def stats(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "message_count": len(self.messages),
            "has_summary": bool(self.summary),
            "context_keys": list(self.context.keys()),
            "idle_seconds": int(time.time() - self.updated_at),
        }


class MemoryManager:
    """记忆管理器

    管理所有智能体的对话记忆和业务上下文：
    - 多会话并发支持
    - TTL 自动过期清理（懒清理策略）
    - 跨智能体共享记忆池（FIFO限制）
    - 统计接口
    """

    def __init__(self):
        # session_id -> ConversationMemory
        self._memories: Dict[str, ConversationMemory] = {}
        # agent_name -> [session_ids]
        self._agent_sessions: Dict[str, List[str]] = defaultdict(list)
        # 共享记忆池（有序字典，按写入顺序 FIFO）
        self._shared_memory: Dict[str, Any] = {}
        self._shared_log: List[Dict[str, Any]] = []
        self._last_cleanup: float = time.time()

    # ─── 会话管理 ──────────────────────────────────────────────

    def get_or_create(
        self, session_id: str, agent_name: Optional[str] = None
    ) -> ConversationMemory:
        """获取或创建会话记忆（同时触发过期清理）"""
        self._maybe_cleanup()

        if session_id not in self._memories:
            self._memories[session_id] = ConversationMemory(session_id=session_id)
            logger.debug(f"[记忆] 创建新会话: {session_id}")

        mem = self._memories[session_id]
        mem.touch()

        if agent_name and session_id not in self._agent_sessions[agent_name]:
            self._agent_sessions[agent_name].append(session_id)

        return mem

    def delete_session(self, session_id: str):
        """删除指定会话"""
        if session_id in self._memories:
            del self._memories[session_id]
            logger.debug(f"[记忆] 删除会话: {session_id}")

    def list_sessions(self) -> List[str]:
        return list(self._memories.keys())

    def get_session_stats(self) -> List[Dict[str, Any]]:
        """返回所有会话统计信息"""
        return [mem.stats() for mem in self._memories.values()]

    # ─── 跨 Agent 共享记忆 ─────────────────────────────────────

    def share_info(
        self,
        from_agent: str,
        key: str,
        value: Any,
        description: str = "",
        tenant_id: Optional[str] = None,
        structured_data: Optional[Dict[str, Any]] = None,
    ):
        """智能体间共享信息（FIFO，超出上限时淘汰最旧的）。

        Args:
            from_agent:      来源智能体名称
            key:             共享键名
            value:           共享文本摘要（供 LLM 阅读的自然语言描述）
            description:     描述
            tenant_id:       租户ID，用于隔离不同租户的共享信息（None=全局）
            structured_data: 结构化业务对象（可被后续 Agent 直接程序化读取）
                             示例：{"low_stock_skus": [{"sku_id":"S001","qty":5}]}
        """
        # 将 tenant_id 嵌入 key，实现多租户隔离
        scoped_key = f"{tenant_id}:{key}" if tenant_id else key

        if len(self._shared_memory) >= SHARED_MEMORY_MAX:
            oldest_key = next(iter(self._shared_memory))
            del self._shared_memory[oldest_key]
            logger.debug(f"[记忆] 共享池已满，淘汰最旧条目: {oldest_key}")

        self._shared_memory[scoped_key] = {
            "value": value,
            "from_agent": from_agent,
            "time": datetime.now().isoformat(),
            "description": description,
            "tenant_id": tenant_id,
            # 结构化数据存储（可选），供后续 Agent 程序化读取
            "structured_data": structured_data,
        }
        self._shared_log.append({
            "action": "share",
            "from_agent": from_agent,
            "key": scoped_key,
            "description": description,
            "tenant_id": tenant_id,
            "time": datetime.now().isoformat(),
        })
        # 共享日志 FIFO 限制，防止内存无界增长
        if len(self._shared_log) > 500:
            self._shared_log = self._shared_log[-500:]
        logger.info(
            f"[记忆共享] {from_agent} -> '{scoped_key}': {description}"
            + (f", structured_keys={list(structured_data.keys())}" if structured_data else "")
        )

    def get_shared_info(
        self, key: str, tenant_id: Optional[str] = None
    ) -> Optional[Any]:
        """获取指定共享信息的文本摘要。"""
        scoped_key = f"{tenant_id}:{key}" if tenant_id else key
        item = self._shared_memory.get(scoped_key) or self._shared_memory.get(key)
        return item["value"] if item else None

    def get_shared_structured(
        self, key: str, tenant_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """获取指定共享信息的结构化数据对象（供程序化读取）。"""
        scoped_key = f"{tenant_id}:{key}" if tenant_id else key
        item = self._shared_memory.get(scoped_key) or self._shared_memory.get(key)
        return item.get("structured_data") if item else None

    def get_all_shared(
        self, tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """获取共享信息（value only），按租户过滤。"""
        result = {}
        for k, v in self._shared_memory.items():
            item_tenant = v.get("tenant_id")
            if tenant_id is None or item_tenant is None or item_tenant == tenant_id:
                result[k] = v["value"]
        return result

    def get_agent_context_summary(
        self, agent_name: str, tenant_id: Optional[str] = None
    ) -> str:
        """获取智能体相关上下文摘要（注入到 system prompt）。

        仅返回同租户或全局（tenant_id=None）的共享信息，避免租户间数据泄露。
        """
        parts = []

        # 该智能体最近一次会话的业务上下文
        sessions = self._agent_sessions.get(agent_name, [])
        if sessions:
            latest = self._memories.get(sessions[-1])
            if latest and latest.context:
                ctx_text = "; ".join(f"{k}={v}" for k, v in latest.context.items())
                parts.append(f"[历史业务上下文] {ctx_text}")

        # 相关共享信息（租户隔离过滤）
        visible_items = []
        for k, v in self._shared_memory.items():
            item_tenant = v.get("tenant_id")
            # 只显示：同租户 或 全局（item_tenant=None）
            if tenant_id and item_tenant and item_tenant != tenant_id:
                continue
            desc = v.get("description", "")
            from_a = v.get("from_agent", "")
            struct_hint = " [含结构化数据]" if v.get("structured_data") else ""
            visible_items.append(f"- {k}: {desc} (来自 {from_a}){struct_hint}")

        if visible_items:
            parts.append("[跨智能体共享信息]\n" + "\n".join(visible_items))

        return "\n\n".join(parts) if parts else ""

    # ─── 全局统计 ──────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        return {
            "total_sessions": len(self._memories),
            "total_shared_keys": len(self._shared_memory),
            "total_share_logs": len(self._shared_log),
            "agent_session_map": {k: len(v) for k, v in self._agent_sessions.items()},
        }

    # ─── TTL 清理（懒清理，每30分钟触发一次） ─────────────────

    def _maybe_cleanup(self):
        """懒清理：每30分钟检查一次过期会话"""
        now = time.time()
        if now - self._last_cleanup < 1800:
            return
        self._last_cleanup = now
        expired = [sid for sid, mem in self._memories.items() if mem.is_expired]
        for sid in expired:
            del self._memories[sid]
        if expired:
            logger.info(f"[记忆] 清理过期会话 {len(expired)} 个: {expired}")

    def force_cleanup(self):
        """强制立即清理所有过期会话"""
        expired = [sid for sid, mem in self._memories.items() if mem.is_expired]
        for sid in expired:
            del self._memories[sid]
        logger.info(f"[记忆] 强制清理过期会话 {len(expired)} 个")
        return expired


# ─── 全局单例 ────────────────────────────────────────────────────

import threading

_memory_manager: Optional[MemoryManager] = None
_memory_manager_lock = threading.Lock()


def get_memory_manager() -> MemoryManager:
    global _memory_manager
    if _memory_manager is None:
        with _memory_manager_lock:
            if _memory_manager is None:
                _memory_manager = MemoryManager()
    return _memory_manager

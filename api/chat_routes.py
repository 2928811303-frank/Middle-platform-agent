"""API 路由 - 聊天会话接口（流式 + 会话管理）

功能：
1. POST /chat/stream    - SSE 流式对话（支持指定模型/智能体）
2. POST /chat/send      - 普通对话
3. GET  /chat/sessions  - 会话列表（按当前用户隔离）
4. POST /chat/sessions  - 新建会话
5. PUT  /chat/sessions/{id}/rename  - 重命名会话
6. DELETE /chat/sessions/{id}       - 删除会话
7. GET  /chat/sessions/{id}/messages - 获取会话消息历史
8. GET  /chat/models    - 可用模型列表

会话数据持久化存储在 data/sessions/ 目录下，按用户隔离。
"""

import os
import json
import asyncio
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from loguru import logger

from models.schemas import ChatMessage, ChatRequest, SceneType, ModelProvider
from models.model_manager import get_model_manager
from memory.memory_manager import get_memory_manager
from agents.coordinator import get_coordinator

router = APIRouter(prefix="/chat", tags=["聊天会话"])

# ─── 持久化目录 ─────────────────────────────────────────────────
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_SESSIONS_DIR = os.path.join(_DATA_DIR, "sessions")
_MESSAGES_DIR = os.path.join(_DATA_DIR, "messages")
os.makedirs(_SESSIONS_DIR, exist_ok=True)
os.makedirs(_MESSAGES_DIR, exist_ok=True)


# ─── 会话持久化工具 ────────────────────────────────────────────

def _user_sessions_file(username: str) -> str:
    """每个用户一个 sessions JSON 文件"""
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in username)
    return os.path.join(_SESSIONS_DIR, f"{safe_name}.json")


def _session_messages_file(session_id: str) -> str:
    """每个会话一个消息文件"""
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
    return os.path.join(_MESSAGES_DIR, f"{safe_id}.json")


def _load_messages_from_file(session_id: str) -> list:
    """从文件读取会话消息"""
    fpath = _session_messages_file(session_id)
    if not os.path.exists(fpath):
        return []
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_messages_to_file(session_id: str, messages: list):
    """将消息列表保存到文件"""
    fpath = _session_messages_file(session_id)
    os.makedirs(_MESSAGES_DIR, exist_ok=True)
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)


def _append_messages_to_file(session_id: str, user_msg: str, assistant_msg: str):
    """追加一轮对话到消息文件"""
    msgs = _load_messages_from_file(session_id)
    msgs.append({"role": "user", "content": user_msg})
    msgs.append({"role": "assistant", "content": assistant_msg})
    _save_messages_to_file(session_id, msgs)


def _load_user_sessions(username: str) -> Dict[str, Dict]:
    """加载用户的所有会话元数据"""
    fpath = _user_sessions_file(username)
    if not os.path.exists(fpath):
        return {}
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_user_sessions(username: str, sessions: Dict[str, Dict]):
    """保存用户的所有会话元数据"""
    fpath = _user_sessions_file(username)
    os.makedirs(_SESSIONS_DIR, exist_ok=True)
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)


def _get_username(request: Request) -> str:
    """从 JWT payload 中获取用户名（中间件已注入 scope['user']）"""
    user = request.scope.get("user", {})
    return user.get("sub", "anonymous")


def _get_user_info(request: Request) -> dict:
    """从 JWT payload 中获取完整用户信息（角色、客户ID等）"""
    user = request.scope.get("user", {})
    return {
        "user_id":     user.get("sub", "anonymous"),
        "role":        user.get("role", ""),         # customer / salesrep / admin / warehouse
        "customer_id": user.get("customer_id", ""),  # 客户账号专属
        "username":    user.get("username", ""),
        "tenant_id":   user.get("tenant_id", ""),
    }


def _get_or_create_session(username: str, session_id: str, title: str = "") -> Dict[str, Any]:
    sessions = _load_user_sessions(username)
    if session_id not in sessions:
        sessions[session_id] = {
            "id": session_id,
            "title": title or "新对话",
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "model": "auto",
            "agent": "",
            "message_count": 0,
            "owner": username,
        }
        _save_user_sessions(username, sessions)
    return sessions[session_id]


def _update_session(username: str, session: Dict[str, Any]):
    sessions = _load_user_sessions(username)
    sessions[session["id"]] = session
    _save_user_sessions(username, sessions)


# ─── Pydantic 模型 ─────────────────────────────────────────────

class SendRequest(BaseModel):
    message: str = Field(..., description="用户消息")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="会话ID")
    model: Optional[str] = Field(None, description="模型：auto/minimax/qwen/local")
    agent: Optional[str] = Field(None, description="智能体名称，为空则直接调用模型")
    title: Optional[str] = Field(None, description="首次创建时的会话名称")
    prompt_variables: Optional[Dict[str, Any]] = Field(None, description="提示词变量（公司名、时间范围等）")


class RenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=50)


class CreateSessionRequest(BaseModel):
    title: str = Field(default="新对话")
    model: str = Field(default="auto")
    agent: Optional[str] = None


# ─── 模型列表接口 ──────────────────────────────────────────────

@router.get("/models", summary="获取可用模型和智能体列表")
async def get_models():
    """返回前端选择器所需的模型和智能体列表"""
    model_manager = get_model_manager()
    coordinator = get_coordinator()

    available_models = []

    # 自动路由选项
    available_models.append({
        "value": "auto",
        "label": "🤖 自动路由（推荐）",
        "group": "模型",
        "description": "根据场景自动选择最优模型",
    })

    # 各模型状态
    model_info = [
        {"value": "minimax", "label": "MiniMax-M2.7", "provider": ModelProvider.MINIMAX},
        {"value": "qwen",    "label": "通义千问",      "provider": ModelProvider.QWEN},
        {"value": "local",   "label": "本地模型 (Ollama)", "provider": ModelProvider.LOCAL},
    ]
    for m in model_info:
        available = m["provider"] in model_manager._clients
        available_models.append({
            "value": m["value"],
            "label": m["label"] + ("" if available else " ⚠️ 未配置"),
            "group": "模型",
            "available": available,
        })

    # 智能体列表
    agents = coordinator.list_agents()
    for a in agents:
        available_models.append({
            "value": f"agent:{a['name']}",
            "label": f"🧠 {a['name']}",
            "group": "智能体",
            "description": a["description"],
        })

    return {"models": available_models}


# ─── 普通对话接口 ──────────────────────────────────────────────

@router.post("/send", summary="发送消息（非流式）")
async def send_message(req: SendRequest, request: Request):
    username = _get_username(request)
    user_info = _get_user_info(request)
    session = _get_or_create_session(username, req.session_id, req.title or "")
    memory_manager = get_memory_manager()

    if req.model:
        session["model"] = req.model
    if req.agent:
        session["agent"] = req.agent
    session["updated_at"] = datetime.now().isoformat()
    session["message_count"] += 1

    try:
        if req.agent or (req.model and req.model.startswith("agent:")):
            agent_name_raw = req.agent or req.model.replace("agent:", "")
            coordinator = get_coordinator()
            # 支持按 agent_key（如 'purchase'）或中文名（如 '采购Agent'）查找
            resolved_agent = coordinator.resolve_agent_name(agent_name_raw)
            result = await coordinator.dispatch(
                user_input=req.message,
                session_id=req.session_id,
                target_agent=resolved_agent,
                extra_context={"user_info": user_info, "prompt_variables": req.prompt_variables or {}},
            )
            reply = result.get("summary", "")
            model_used = result.get("results", [{}])[0].get("model_used", "agent")
        else:
            provider = _parse_provider(req.model)
            memory = memory_manager.get_or_create(req.session_id)

            messages = [ChatMessage(role="system", content=_default_system_prompt())]
            for msg in memory.get_messages():
                messages.append(msg)
            messages.append(ChatMessage(role="user", content=req.message))

            chat_req = ChatRequest(
                messages=messages,
                scene=SceneType.SIMPLE_QA,
                provider=provider,
            )
            response = await get_model_manager().chat(chat_req)
            reply = response.content
            model_used = response.provider.value

        memory.add_message("user", req.message)
        memory.add_message("assistant", reply)

        if session["message_count"] == 1 and session["title"] in ("新对话", ""):
            session["title"] = req.message[:20].strip() + ("..." if len(req.message) > 20 else "")

        _update_session(username, session)
        if reply:
            _append_messages_to_file(req.session_id, req.message, reply)

        return {
            "session_id": req.session_id,
            "reply": reply,
            "model_used": model_used,
            "session": session,
        }

    except Exception as e:
        logger.error(f"[chat/send] 错误: {e}")
        raise HTTPException(500, str(e))


# ─── 流式对话接口（SSE）────────────────────────────────────────

@router.post("/stream", summary="发送消息（SSE 流式输出）")
async def stream_message(req: SendRequest, request: Request):
    username = _get_username(request)
    user_info = _get_user_info(request)
    session = _get_or_create_session(username, req.session_id, req.title or "")
    memory_manager = get_memory_manager()

    if req.model:
        session["model"] = req.model
    session["updated_at"] = datetime.now().isoformat()
    session["message_count"] += 1

    async def event_generator():
        full_reply = ""
        model_used = "unknown"

        try:
            if req.agent or (req.model and req.model.startswith("agent:")):
                agent_name_raw = req.agent or req.model.replace("agent:", "")
                coordinator = get_coordinator()
                # 支持按 agent_key（如 'purchase'）或中文名（如 '采购Agent'）查找
                agent_name = coordinator.resolve_agent_name(agent_name_raw) or agent_name_raw

                yield _sse({"type": "thinking", "agent": agent_name, "content": ""})

                # ── SSE 事件队列（用于跨 async 边界推送 Agent 内部步骤）────
                import asyncio as _asyncio
                _sse_queue: asyncio.Queue = asyncio.Queue()
                _agent_done = asyncio.Event()

                async def _sse_callback(event_type: str, label: str, body: str):
                    await _sse_queue.put((event_type, label, body))

                # 尝试向 Agent 注入 SSE 回调（支持 set_sse_callback 接口的 Agent）
                # 同时向"操作Agent"注入，因为采购/业务操作会被路由到 OperationAgent
                _agent_obj = coordinator.get_agent(agent_name)
                if _agent_obj and hasattr(_agent_obj, "set_sse_callback"):
                    _agent_obj.set_sse_callback(_sse_callback)
                _op_agent_obj = coordinator.get_agent("操作Agent")
                if _op_agent_obj and _op_agent_obj is not _agent_obj and hasattr(_op_agent_obj, "set_sse_callback"):
                    _op_agent_obj.set_sse_callback(_sse_callback)

                # 并发：Agent 执行 + SSE 事件实时推送
                async def _run_agent():
                    try:
                        res = await coordinator.dispatch(
                            user_input=req.message,
                            session_id=req.session_id,
                            target_agent=coordinator.resolve_agent_name(agent_name),
                            extra_context={"user_info": user_info, "prompt_variables": req.prompt_variables or {}},
                        )
                        await _sse_queue.put(("__result__", "", res))
                    except Exception as exc:
                        await _sse_queue.put(("__error__", "", str(exc)))
                    finally:
                        _agent_done.set()

                # 先恢复历史消息到 memory，再启动 Agent，确保 Agent 能读到历史上下文
                memory = memory_manager.get_or_create(req.session_id, agent_name)
                if not [m for m in memory.get_messages() if m.role in ("user", "assistant")]:
                    for m in _load_messages_from_file(req.session_id):
                        memory.add_message(m["role"], m["content"])

                asyncio.create_task(_run_agent())

                result = None
                while not (_agent_done.is_set() and _sse_queue.empty()):
                    try:
                        item = await asyncio.wait_for(_sse_queue.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    evt_type, label, body = item
                    if evt_type == "__result__":
                        result = body
                    elif evt_type == "__error__":
                        yield _sse({"type": "error", "message": body})
                        return
                    else:
                        # 实时推送 Agent 内部流程步骤
                        # tool_call / tool_result 使用 tool + input/output 字段，前端可正确渲染
                        if evt_type == "tool_call":
                            yield _sse({
                                "type": "tool_call",
                                "agent": agent_name,
                                "tool": label,
                                "name": label,
                                "input": body,
                                "content": label,
                            })
                        elif evt_type == "tool_result":
                            yield _sse({
                                "type": "tool_result",
                                "agent": agent_name,
                                "tool": label,
                                "name": label,
                                "output": body,
                                "content": label,
                            })
                        else:
                            yield _sse({
                                "type": evt_type,
                                "agent": agent_name,
                                "content": label + (f"\n{body}" if body else ""),
                            })

                if not result:
                    result = {}

                # 优先取 results[0].response（单 Agent 直接回复），再取 summary，再取 response
                _agent_results = result.get("results", [])
                _first_response = _agent_results[0].get("response", "") if _agent_results else ""
                full_reply = (
                    _first_response
                    or result.get("summary", "")
                    or result.get("response", "")
                )
                model_used = (
                    (_agent_results[0].get("model_used", "") if _agent_results else "")
                    or result.get("model_used", "agent")
                )
                logger.info(f"[chat/stream] Agent={agent_name} reply_len={len(full_reply)} model={model_used}")

                memory = memory_manager.get_or_create(req.session_id, agent_name)
                if full_reply:
                    memory.add_message("user", req.message)
                    memory.add_message("assistant", full_reply)

                chunk_size = 30
                for i in range(0, len(full_reply), chunk_size):
                    chunk = full_reply[i:i + chunk_size]
                    yield _sse({"type": "delta", "content": chunk})
                    await asyncio.sleep(0.02)

            else:
                provider = _parse_provider(req.model)
                memory = memory_manager.get_or_create(req.session_id)

                messages = [ChatMessage(role="system", content=_default_system_prompt())]
                for msg in memory.get_messages():
                    messages.append(msg)
                messages.append(ChatMessage(role="user", content=req.message))

                chat_req = ChatRequest(
                    messages=messages,
                    scene=SceneType.SIMPLE_QA,
                    provider=provider,
                    stream=True,
                )

                model_manager = get_model_manager()
                model_used = model_manager.route_model(SceneType.SIMPLE_QA, provider).value

                async for chunk in model_manager.chat_stream(chat_req):
                    full_reply += chunk
                    yield _sse({"type": "delta", "content": chunk})

                memory.add_message("user", req.message)
                memory.add_message("assistant", full_reply)

            if session["message_count"] == 1 and session["title"] in ("新对话", ""):
                session["title"] = req.message[:20].strip() + ("..." if len(req.message) > 20 else "")

            _update_session(username, session)
            # 只有 full_reply 非空时才持久化（避免 Agent 回复为空时写入空消息）
            if full_reply:
                _append_messages_to_file(req.session_id, req.message, full_reply)

            yield _sse({
                "type": "done",
                "model_used": model_used,
                "session": session,
            })

        except Exception as e:
            logger.error(f"[chat/stream] 错误: {e}")
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _parse_provider(model: Optional[str]) -> Optional[ModelProvider]:
    if not model or model == "auto":
        return None
    mapping = {
        "minimax": ModelProvider.MINIMAX,
        "qwen": ModelProvider.QWEN,
        "local": ModelProvider.LOCAL,
    }
    return mapping.get(model)


def _default_system_prompt() -> str:
    return (
        "你是医药供应链智能助手，专注于医药采购、库存管理、物流配送、合规审查、风险管控和财务对账等领域。\n"
        "回答简洁专业，使用 Markdown 格式，重要内容加粗，列表用 - 符号。\n"
        "当前日期：" + datetime.now().strftime("%Y年%m月%d日")
    )


# ─── 会话管理接口 ──────────────────────────────────────────────

@router.get("/sessions", summary="获取会话列表（当前用户）")
async def list_sessions(request: Request):
    username = _get_username(request)
    sessions_dict = _load_user_sessions(username)
    sessions = sorted(
        sessions_dict.values(),
        key=lambda x: x.get("updated_at", ""),
        reverse=True,
    )
    return {"sessions": sessions}


@router.post("/sessions", summary="新建会话")
async def create_session(req: CreateSessionRequest, request: Request):
    username = _get_username(request)
    session_id = str(uuid.uuid4())
    session = _get_or_create_session(username, session_id, req.title)
    session["model"] = req.model
    session["agent"] = req.agent or ""
    _update_session(username, session)
    return {"session": session}


@router.put("/sessions/{session_id}/rename", summary="重命名会话")
async def rename_session(session_id: str, req: RenameRequest, request: Request):
    username = _get_username(request)
    sessions = _load_user_sessions(username)
    if session_id not in sessions:
        raise HTTPException(404, "会话不存在")
    sessions[session_id]["title"] = req.title
    sessions[session_id]["updated_at"] = datetime.now().isoformat()
    _save_user_sessions(username, sessions)
    return {"session": sessions[session_id]}


@router.delete("/sessions/{session_id}", summary="删除会话")
async def delete_session(session_id: str, request: Request):
    username = _get_username(request)
    sessions = _load_user_sessions(username)
    sessions.pop(session_id, None)
    _save_user_sessions(username, sessions)
    get_memory_manager().delete_session(session_id)
    # 删除消息文件
    fpath = _session_messages_file(session_id)
    if os.path.exists(fpath):
        os.remove(fpath)
    return {"status": "ok"}


@router.get("/sessions/{session_id}/messages", summary="获取会话消息历史")
async def get_session_messages(session_id: str, request: Request):
    username = _get_username(request)
    sessions = _load_user_sessions(username)
    # 允许访问：会话存在且属于当前用户，或会话不存在（新会话）
    if session_id in sessions and sessions[session_id].get("owner", username) != username:
        raise HTTPException(403, "无权访问该会话")

    memory = get_memory_manager().get_or_create(session_id)

    # 若内存中无消息，尝试从文件恢复
    in_memory = [m for m in memory.get_messages() if m.role in ("user", "assistant")]
    if not in_memory:
        file_msgs = _load_messages_from_file(session_id)
        for m in file_msgs:
            memory.add_message(m["role"], m["content"])
        # 过滤空内容消息
        messages = [m for m in file_msgs if m.get("content", "").strip()]
    else:
        messages = [
            {"role": m.role, "content": m.content}
            for m in memory.get_messages()
            if m.role in ("user", "assistant") and m.content and m.content.strip()
        ]

    session = sessions.get(session_id, {"id": session_id, "title": "新对话"})
    return {"session": session, "messages": messages}


@router.delete("/sessions/{session_id}/messages", summary="清空会话消息")
async def clear_session_messages(session_id: str, request: Request):
    username = _get_username(request)
    memory = get_memory_manager().get_or_create(session_id)
    memory.clear()
    # 同步清空消息文件
    fpath = _session_messages_file(session_id)
    if os.path.exists(fpath):
        os.remove(fpath)
    sessions = _load_user_sessions(username)
    if session_id in sessions:
        sessions[session_id]["message_count"] = 0
        sessions[session_id]["updated_at"] = datetime.now().isoformat()
        _save_user_sessions(username, sessions)
    return {"status": "ok"}

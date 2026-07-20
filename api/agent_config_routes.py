"""Agent 配置管理接口

支持为每个 Agent 独立配置使用的模型，配置持久化到 data/agent_configs.json。
"""

import os
import json
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from loguru import logger

from agents.coordinator import get_coordinator
from api.auth import get_current_user
from api.tenant_routes import get_user_tenant_id

router = APIRouter(prefix="/agent-configs", tags=["Agent配置管理"])

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
AGENT_CONFIG_FILE = os.path.join(_DATA_DIR, "agent_configs.json")

# Agent 可用的模型选项（与 chat_routes 保持一致）
AVAILABLE_MODELS = [
    {"value": "auto",     "label": "🤖 自动路由（推荐）"},
    {"value": "minimax",  "label": "MiniMax-M2.7"},
    {"value": "qwen",     "label": "通义千问"},
    {"value": "deepseek", "label": "DeepSeek"},
    {"value": "local",    "label": "本地模型 (Ollama)"},
]

# Agent 图标映射
AGENT_ICONS = {
    "采购Agent":     {"icon": "🛒", "color": "#dbeafe", "desc": "负责药品采购决策、供应商选择与评估"},
    "数据分析Agent": {"icon": "📊", "color": "#dbeafe", "desc": "负责全品类经营分析、需求预测与补货计划"},
    "仓储Agent":     {"icon": "🏭", "color": "#ede9fe", "desc": "负责库位管理、温湿度监控、盘点与WMS对接"},
    "质管Agent":     {"icon": "🔬", "color": "#fce7f3", "desc": "负责首营资质审核、入库验收与不合格品处置"},
    "物流Agent":     {"icon": "🚚", "color": "#fef3c7", "desc": "负责配送路线规划、冷链监控与签收管理"},
    "合规Agent":     {"icon": "✅", "color": "#f0fdf4", "desc": "负责GSP合规检查、资质审核与追溯管理"},
    "风控Agent":     {"icon": "⚠️", "color": "#fff7ed", "desc": "负责供应商风险评估、价格异常分析与预警"},
    "文档Agent":     {"icon": "📄", "color": "#f0f9ff", "desc": "负责OCR识别、随货同行单解析与GSP台账生成"},
    "操作Agent":     {"icon": "⚙️", "color": "#f7f7f7", "desc": "负责FSM多轮对话引导与RPA业务操作执行"},
}


# ── 持久化工具 ─────────────────────────────────────────────────

def _invalidate_agent_config_cache():
    """主动使 base_agent 中的配置缓存立即失效（保存后调用）"""
    try:
        import agents.base_agent as _ba
        _ba._config_cache_ts = 0.0
    except Exception:
        pass


def _get_mcp_tools_list(tenant_id: str = "default") -> List[Dict]:
    """从 MySQL sys_datasource 动态获取指定租户的数据源列表，失败时返回空列表"""
    try:
        from tools.purchase_data_source import get_datasource_manager
        manager = get_datasource_manager()
        sources = manager.list_by_tenant(tenant_id)
        return [
            {
                "name": s.ds_id,
                "label": s.name or s.ds_id,
                "description": s.description or "",
                "ds_type": s.ds_type or "",
                "is_active": bool(s.is_active),
            }
            for s in sources
        ]
    except Exception as e:
        logger.warning(f"获取 MCP 数据源列表失败: {e}")
        return []


def _load_configs() -> Dict[str, Dict]:
    os.makedirs(_DATA_DIR, exist_ok=True)
    if not os.path.exists(AGENT_CONFIG_FILE):
        return {}
    try:
        with open(AGENT_CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_configs(configs: Dict[str, Dict]):
    os.makedirs(_DATA_DIR, exist_ok=True)
    with open(AGENT_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(configs, f, ensure_ascii=False, indent=2)


# ── Pydantic 模型 ──────────────────────────────────────────────

class AgentConfigUpdate(BaseModel):
    model: Optional[str] = None          # 绑定的模型
    enabled: Optional[bool] = None       # 是否启用
    max_tokens: Optional[int] = None     # 最大 Token 数
    temperature: Optional[float] = None  # 温度
    system_prompt_extra: Optional[str] = None  # 附加系统提示词
    remark: Optional[str] = None
    skill_industry: Optional[str] = None       # 技能库行业标签（兼容旧单值）
    skill_industries: Optional[List[str]] = None  # 技能库行业标签（多选，优先级高于 skill_industry）
    prompt_agent_type: Optional[str] = None    # 提示词库智能体类型
    mcp_sources: Optional[List[str]] = None    # 关联的 MCP 数据源 ID 列表


# ── 接口 ───────────────────────────────────────────────────────

@router.get("/", summary="获取所有 Agent 配置列表")
async def list_agent_configs(current_user: dict = Depends(get_current_user)):
    """返回所有 Agent 的配置信息（含未配置的默认值）"""
    tenant_id = get_user_tenant_id(current_user)
    coordinator = get_coordinator()
    saved = _load_configs()

    agents = coordinator.list_agents()
    result = []
    for a in agents:
        name = a["name"]
        meta = AGENT_ICONS.get(name, {"icon": "🧠", "color": "#f1f5f9", "desc": a["description"]})
        cfg = saved.get(name, {})
        # skill_industries 优先，兼容旧 skill_industry 单值
        skill_industries = cfg.get("skill_industries")
        if not skill_industries:
            old_si = cfg.get("skill_industry", "")
            skill_industries = [old_si] if old_si else []
        result.append({
            "name": name,
            "description": a["description"],
            "icon": meta["icon"],
            "color": meta["color"],
            "model": cfg.get("model", "auto"),
            "enabled": cfg.get("enabled", True),
            "max_tokens": cfg.get("max_tokens", None),
            "temperature": cfg.get("temperature", None),
            "system_prompt_extra": cfg.get("system_prompt_extra", ""),
            "remark": cfg.get("remark", ""),
            "skill_industry": cfg.get("skill_industry", ""),
            "skill_industries": skill_industries,
            "prompt_agent_type": cfg.get("prompt_agent_type", ""),
            "mcp_sources": cfg.get("mcp_sources", []),
        })
    return {
        "agents": result,
        "available_models": AVAILABLE_MODELS,
        "mcp_tools": _get_mcp_tools_list(tenant_id),
    }


@router.get("/meta/mcp-tools", summary="获取可用 MCP 工具列表（供前端选择）")
async def list_mcp_tools_for_select(current_user: dict = Depends(get_current_user)):
    """返回当前租户所有数据源，供 Agent 配置时选择关联"""
    tenant_id = get_user_tenant_id(current_user)
    tools = _get_mcp_tools_list(tenant_id)
    return {"tools": tools, "total": len(tools)}


@router.get("/stats/summary", summary="获取 Agent 使用统计摘要")
async def get_agent_stats():
    """返回每个 Agent 当前绑定的模型配置摘要"""
    coordinator = get_coordinator()
    saved = _load_configs()
    agents = coordinator.list_agents()
    summary = []
    for a in agents:
        name = a["name"]
        cfg = saved.get(name, {})
        meta = AGENT_ICONS.get(name, {"icon": "🧠", "color": "#f1f5f9"})
        summary.append({
            "name": name,
            "icon": meta["icon"],
            "model": cfg.get("model", "auto"),
            "enabled": cfg.get("enabled", True),
        })
    return {"summary": summary}


@router.get("/{agent_name}", summary="获取单个 Agent 配置")
async def get_agent_config(agent_name: str):
    coordinator = get_coordinator()
    agent_names = [a["name"] for a in coordinator.list_agents()]
    if agent_name not in agent_names:
        raise HTTPException(404, f"Agent '{agent_name}' 不存在")
    saved = _load_configs()
    cfg = saved.get(agent_name, {})
    meta = AGENT_ICONS.get(agent_name, {"icon": "🧠", "color": "#f1f5f9"})
    return {
        "name": agent_name,
        "icon": meta["icon"],
        "model": cfg.get("model", "auto"),
        "enabled": cfg.get("enabled", True),
        "max_tokens": cfg.get("max_tokens", None),
        "temperature": cfg.get("temperature", None),
        "system_prompt_extra": cfg.get("system_prompt_extra", ""),
        "remark": cfg.get("remark", ""),
    }


@router.put("/{agent_name}", summary="更新 Agent 配置")
async def update_agent_config(agent_name: str, req: AgentConfigUpdate):
    coordinator = get_coordinator()
    agent_names = [a["name"] for a in coordinator.list_agents()]
    if agent_name not in agent_names:
        raise HTTPException(404, f"Agent '{agent_name}' 不存在")

    configs = _load_configs()
    cfg = configs.get(agent_name, {})

    if req.model is not None:
        cfg["model"] = req.model
    if req.enabled is not None:
        cfg["enabled"] = req.enabled
    if req.max_tokens is not None:
        cfg["max_tokens"] = req.max_tokens
    if req.temperature is not None:
        cfg["temperature"] = req.temperature
    if req.system_prompt_extra is not None:
        cfg["system_prompt_extra"] = req.system_prompt_extra
    if req.remark is not None:
        cfg["remark"] = req.remark
    # skill_industries 优先；兼容旧 skill_industry 单值
    if req.skill_industries is not None:
        cfg["skill_industries"] = req.skill_industries
        # 同步更新旧字段（向后兼容）
        cfg["skill_industry"] = req.skill_industries[0] if req.skill_industries else ""
    elif req.skill_industry is not None:
        cfg["skill_industry"] = req.skill_industry
        cfg["skill_industries"] = [req.skill_industry] if req.skill_industry else []
    if req.prompt_agent_type is not None:
        cfg["prompt_agent_type"] = req.prompt_agent_type
    if req.mcp_sources is not None:
        cfg["mcp_sources"] = req.mcp_sources

    configs[agent_name] = cfg
    _save_configs(configs)
    _invalidate_agent_config_cache()
    logger.info(f"更新 Agent 配置: {agent_name} -> model={cfg.get('model', 'auto')}")
    return {"status": "success", "message": f"{agent_name} 配置已更新", "config": cfg}


@router.post("/reset/{agent_name}", summary="重置 Agent 配置为默认值")
async def reset_agent_config(agent_name: str):
    configs = _load_configs()
    if agent_name in configs:
        del configs[agent_name]
        _save_configs(configs)
        _invalidate_agent_config_cache()
    return {"status": "success", "message": f"{agent_name} 配置已重置为默认"}

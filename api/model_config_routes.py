"""模型配置管理接口

支持多厂商模型的增删改查，配置持久化到 data/models_config.json。
内置厂商：MiniMax、通义千问(Qwen)、DeepSeek、本地模型(Ollama)、自定义。
"""

import os
import json
import uuid
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger

router = APIRouter(prefix="/model-configs", tags=["模型配置管理"])

# 持久化文件路径
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
MODEL_CONFIG_FILE = os.path.join(_DATA_DIR, "models_config.json")

# ── 内置厂商元信息 ─────────────────────────────────────────────
BUILTIN_PROVIDERS = [
    {
        "id": "minimax",
        "name": "MiniMax",
        "icon": "🤖",
        "description": "MiniMax 大模型平台，主力推理模型",
        "api_base_placeholder": "https://api.minimax.chat/v1",
        "api_key_help": "访问 <a href='https://platform.minimaxi.com/' target='_blank'>MiniMax 开放平台</a> 获取",
        "default_models": ["MiniMax-M2.7", "abab6.5s-chat", "abab5.5-chat"],
        "has_api_key": True,
    },
    {
        "id": "qwen",
        "name": "通义千问",
        "icon": "💬",
        "description": "阿里云百炼平台，支持对话与 Embedding",
        "api_base_placeholder": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_help": "访问 <a href='https://bailian.console.aliyun.com/' target='_blank'>阿里云百炼控制台</a> 获取",
        "default_models": ["qwen-plus", "qwen-max", "qwen-turbo", "qwen-long", "qwen-max-latest"],
        "has_api_key": True,
    },
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "icon": "🔍",
        "description": "DeepSeek 深度求索，强推理能力模型",
        "api_base_placeholder": "https://api.deepseek.com/v1",
        "api_key_help": "访问 <a href='https://platform.deepseek.com/' target='_blank'>DeepSeek 开放平台</a> 获取",
        "default_models": ["deepseek-chat", "deepseek-reasoner", "deepseek-coder"],
        "has_api_key": True,
    },
    {
        "id": "openai",
        "name": "OpenAI",
        "icon": "🌐",
        "description": "OpenAI GPT 系列模型",
        "api_base_placeholder": "https://api.openai.com/v1",
        "api_key_help": "访问 <a href='https://platform.openai.com/' target='_blank'>OpenAI 平台</a> 获取",
        "default_models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
        "has_api_key": True,
    },
    {
        "id": "ollama",
        "name": "本地模型 (Ollama)",
        "icon": "🖥️",
        "description": "本地部署模型，隐私敏感场景使用，数据不出本机",
        "api_base_placeholder": "http://localhost:11434/v1",
        "api_key_help": "本地模型无需 API Key，保持空白即可",
        "default_models": ["qwen2.5:7b", "qwen2.5:14b", "deepseek-r1:7b", "llama3.2:3b"],
        "has_api_key": False,
    },
    {
        "id": "custom",
        "name": "自定义",
        "icon": "⚙️",
        "description": "兼容 OpenAI 接口的自定义模型服务",
        "api_base_placeholder": "http://your-server/v1",
        "api_key_help": "填写您的自定义服务 API Key（如无则留空）",
        "default_models": [],
        "has_api_key": True,
    },
]


# ── 数据结构 ──────────────────────────────────────────────────

class ModelConfigItem(BaseModel):
    """单个模型配置"""
    id: Optional[str] = None          # 唯一ID，新建时自动生成
    provider: str                      # 厂商 ID
    name: str                          # 显示名称，如 "DeepSeek-V3"
    api_base: str                      # API 地址
    api_key: Optional[str] = ""       # API Key（本地模型可留空）
    model_name: str                    # 实际模型名，如 "deepseek-chat"
    enabled: bool = True               # 是否启用
    is_default: bool = False           # 是否为默认模型
    remark: Optional[str] = ""        # 备注
    embedding_model: Optional[str] = ""  # Embedding 模型（仅千问等支持）


class CreateModelConfigRequest(BaseModel):
    provider: str
    name: str
    api_base: str
    api_key: Optional[str] = ""
    model_name: str
    enabled: bool = True
    is_default: bool = False
    remark: Optional[str] = ""
    embedding_model: Optional[str] = ""


class UpdateModelConfigRequest(BaseModel):
    name: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    model_name: Optional[str] = None
    enabled: Optional[bool] = None
    is_default: Optional[bool] = None
    remark: Optional[str] = None
    embedding_model: Optional[str] = None


# ── 持久化工具 ────────────────────────────────────────────────

def _load_configs() -> List[Dict]:
    os.makedirs(_DATA_DIR, exist_ok=True)
    if not os.path.exists(MODEL_CONFIG_FILE):
        return _get_default_configs()
    try:
        with open(MODEL_CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return _get_default_configs()


def _save_configs(configs: List[Dict]):
    os.makedirs(_DATA_DIR, exist_ok=True)
    with open(MODEL_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(configs, f, ensure_ascii=False, indent=2)


def _get_default_configs() -> List[Dict]:
    """返回默认预置配置（从 .env 读取现有配置作为初始值）"""
    env_data = _read_env()
    configs = []

    # MiniMax
    configs.append({
        "id": str(uuid.uuid4()),
        "provider": "minimax",
        "name": "MiniMax-M2.7",
        "api_base": env_data.get("MINIMAX_API_BASE", "https://api.minimax.chat/v1"),
        "api_key": env_data.get("MINIMAX_API_KEY", ""),
        "model_name": env_data.get("MINIMAX_MODEL", "MiniMax-M2.7"),
        "enabled": True,
        "is_default": True,
        "remark": "主力推理模型",
        "embedding_model": "",
    })

    # 通义千问
    configs.append({
        "id": str(uuid.uuid4()),
        "provider": "qwen",
        "name": "通义千问 Plus",
        "api_base": env_data.get("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        "api_key": env_data.get("QWEN_API_KEY", ""),
        "model_name": env_data.get("QWEN_MODEL", "qwen-plus"),
        "enabled": True,
        "is_default": False,
        "remark": "轻量问答、简单指令",
        "embedding_model": env_data.get("QWEN_EMBEDDING_MODEL", "text-embedding-v3"),
    })

    # 本地模型
    configs.append({
        "id": str(uuid.uuid4()),
        "provider": "ollama",
        "name": "本地 Qwen2.5",
        "api_base": env_data.get("LOCAL_MODEL_API_BASE", "http://localhost:11434/v1"),
        "api_key": "",
        "model_name": env_data.get("LOCAL_MODEL_NAME", "qwen2.5:7b"),
        "enabled": False,
        "is_default": False,
        "remark": "隐私敏感场景，需先启动 Ollama",
        "embedding_model": "",
    })

    _save_configs(configs)
    return configs


def _read_env() -> Dict[str, str]:
    """读取 .env 文件"""
    env_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    result = {}
    if not os.path.exists(env_file):
        return result
    with open(env_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            result[k.strip()] = v.strip()
    return result


def _mask_key(value: str) -> str:
    """API Key 脱敏"""
    if not value or value.startswith("your_") or len(value) <= 8:
        return value
    return value[:4] + "*" * min(len(value) - 8, 20) + value[-4:]


# ── 接口 ─────────────────────────────────────────────────────

@router.get("/providers")
async def list_providers():
    """获取内置厂商元信息列表"""
    return {"providers": BUILTIN_PROVIDERS}


@router.get("/")
async def list_model_configs():
    """获取所有模型配置（API Key 脱敏）"""
    configs = _load_configs()
    result = []
    for c in configs:
        item = dict(c)
        item["api_key_masked"] = _mask_key(c.get("api_key", ""))
        item["api_key"] = ""  # 不下发明文
        result.append(item)
    return {"configs": result, "total": len(result)}


@router.post("/")
async def create_model_config(req: CreateModelConfigRequest):
    """新增模型配置"""
    configs = _load_configs()

    # 若设为默认，其他同厂商取消默认
    if req.is_default:
        for c in configs:
            if c.get("provider") == req.provider:
                c["is_default"] = False

    new_cfg = {
        "id": str(uuid.uuid4()),
        "provider": req.provider,
        "name": req.name,
        "api_base": req.api_base,
        "api_key": req.api_key or "",
        "model_name": req.model_name,
        "enabled": req.enabled,
        "is_default": req.is_default,
        "remark": req.remark or "",
        "embedding_model": req.embedding_model or "",
    }
    configs.append(new_cfg)
    _save_configs(configs)
    logger.info(f"新增模型配置: {new_cfg['name']} ({new_cfg['provider']})")

    result = dict(new_cfg)
    result["api_key_masked"] = _mask_key(new_cfg["api_key"])
    result["api_key"] = ""
    return {"status": "success", "message": "模型配置已添加", "config": result}


@router.put("/{config_id}")
async def update_model_config(config_id: str, req: UpdateModelConfigRequest):
    """更新模型配置"""
    configs = _load_configs()
    target = next((c for c in configs if c["id"] == config_id), None)
    if not target:
        raise HTTPException(404, "配置不存在")

    if req.name is not None:
        target["name"] = req.name
    if req.api_base is not None:
        target["api_base"] = req.api_base
    if req.api_key is not None and req.api_key.strip():
        # 非空才更新（防止前端空值覆盖）
        # 若是脱敏值（包含***）则跳过
        if "***" not in req.api_key and "****" not in req.api_key:
            target["api_key"] = req.api_key
    if req.model_name is not None:
        target["model_name"] = req.model_name
    if req.enabled is not None:
        target["enabled"] = req.enabled
    if req.remark is not None:
        target["remark"] = req.remark
    if req.embedding_model is not None:
        target["embedding_model"] = req.embedding_model

    # 设为默认时，取消同厂商其他默认
    if req.is_default is True:
        for c in configs:
            if c.get("provider") == target["provider"]:
                c["is_default"] = False
        target["is_default"] = True
    elif req.is_default is False:
        target["is_default"] = False

    _save_configs(configs)
    logger.info(f"更新模型配置: {config_id}")

    result = dict(target)
    result["api_key_masked"] = _mask_key(target["api_key"])
    result["api_key"] = ""
    return {"status": "success", "message": "配置已更新", "config": result}


@router.delete("/{config_id}")
async def delete_model_config(config_id: str):
    """删除模型配置"""
    configs = _load_configs()
    original_len = len(configs)
    configs = [c for c in configs if c["id"] != config_id]
    if len(configs) == original_len:
        raise HTTPException(404, "配置不存在")
    _save_configs(configs)
    logger.info(f"删除模型配置: {config_id}")
    return {"status": "success", "message": "配置已删除"}


@router.post("/{config_id}/toggle")
async def toggle_model_config(config_id: str):
    """切换启用/禁用"""
    configs = _load_configs()
    target = next((c for c in configs if c["id"] == config_id), None)
    if not target:
        raise HTTPException(404, "配置不存在")
    target["enabled"] = not target["enabled"]
    _save_configs(configs)
    status_text = "已启用" if target["enabled"] else "已禁用"
    return {"status": "success", "message": f"{target['name']} {status_text}", "enabled": target["enabled"]}


@router.post("/{config_id}/set-default")
async def set_default_model(config_id: str):
    """设为默认模型（同厂商互斥）"""
    configs = _load_configs()
    target = next((c for c in configs if c["id"] == config_id), None)
    if not target:
        raise HTTPException(404, "配置不存在")
    for c in configs:
        if c.get("provider") == target["provider"]:
            c["is_default"] = False
    target["is_default"] = True
    _save_configs(configs)
    return {"status": "success", "message": f"{target['name']} 已设为默认"}


@router.post("/{config_id}/test")
async def test_model_config(config_id: str):
    """测试模型连通性"""
    configs = _load_configs()
    target = next((c for c in configs if c["id"] == config_id), None)
    if not target:
        raise HTTPException(404, "配置不存在")

    api_key = target.get("api_key", "")
    api_base = target.get("api_base", "")
    model_name = target.get("model_name", "")

    if not api_base:
        raise HTTPException(400, "API 地址未配置")

    try:
        import httpx
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
        }

        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                f"{api_base.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
            )
            if resp.status_code == 200:
                return {"status": "success", "message": "连接成功", "http_status": 200}
            elif resp.status_code == 401:
                raise HTTPException(400, "API Key 无效或已过期")
            else:
                raise HTTPException(400, f"服务返回 HTTP {resp.status_code}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"连接失败: {str(e)}")

"""API 路由 - 系统配置管理接口

支持在线读取/更新 .env 配置，无需重启服务即可修改 API Key 等参数。
"""

import os
import re
from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from loguru import logger

router = APIRouter(prefix="/config", tags=["系统配置"])

ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")

# 敏感字段（读取时遮码，写入时原样保存）
SENSITIVE_KEYS = {"MINIMAX_API_KEY", "QWEN_API_KEY", "RPA_API_KEY", "JAVA_API_TOKEN", "API_SECRET_KEY"}


def _read_env() -> Dict[str, str]:
    """读取 .env 文件，返回 key→value 字典"""
    result = {}
    if not os.path.exists(ENV_FILE):
        return result
    with open(ENV_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, _, v = line.partition("=")
                result[k.strip()] = v.strip()
    return result


def _write_env(data: Dict[str, str]):
    """将字典写回 .env 文件，保留注释行"""
    if not os.path.exists(ENV_FILE):
        lines = []
    else:
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()

    written_keys = set()
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") or not stripped:
            new_lines.append(line)
            continue
        if "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in data:
                new_lines.append(f"{k}={data[k]}\n")
                written_keys.add(k)
                continue
        new_lines.append(line)

    # 追加新增的 key
    for k, v in data.items():
        if k not in written_keys:
            new_lines.append(f"{k}={v}\n")

    with open(ENV_FILE, "w", encoding="utf-8") as f:
        f.writelines(new_lines)


def _mask(key: str, value: str) -> str:
    """敏感字段遮码：保留前4位和后4位"""
    if key not in SENSITIVE_KEYS:
        return value
    if not value or value.startswith("your_") or len(value) <= 8:
        return value  # 占位值直接显示
    return value[:4] + "*" * (len(value) - 8) + value[-4:]


# ─── 分组配置结构 ────────────────────────────────────────────

CONFIG_GROUPS = [
    {
        "group": "MiniMax 模型",
        "icon": "🤖",
        "description": "MiniMax-M2.7 主力推理模型配置",
        "keys": [
            {"key": "MINIMAX_API_KEY", "label": "API Key", "type": "password",
             "placeholder": "sk-xxxxxxxx", "sensitive": True,
             "help": "从 <a href='https://platform.minimaxi.com/' target='_blank'>MiniMax 开放平台</a> 获取"},
            {"key": "MINIMAX_API_BASE", "label": "API 地址", "type": "text",
             "placeholder": "https://api.minimax.chat/v1"},
            {"key": "MINIMAX_MODEL", "label": "模型名称", "type": "select",
             "options": ["MiniMax-M2.7", "abab6.5s-chat", "abab5.5-chat"],
             "placeholder": "MiniMax-M2.7"},
        ],
    },
    {
        "group": "通义千问",
        "icon": "💬",
        "description": "阿里云百炼平台，同时用于对话模型和 Embedding 向量化",
        "keys": [
            {"key": "QWEN_API_KEY", "label": "API Key", "type": "password",
             "placeholder": "sk-xxxxxxxx", "sensitive": True,
             "help": "从 <a href='https://bailian.console.aliyun.com/' target='_blank'>阿里云百炼控制台</a> → 右上角「API Key 管理」获取"},
            {"key": "QWEN_API_BASE", "label": "API 地址", "type": "text",
             "placeholder": "https://dashscope.aliyuncs.com/compatible-mode/v1"},
            {"key": "QWEN_MODEL", "label": "对话模型", "type": "select",
             "options": ["qwen-plus", "qwen-max", "qwen-turbo", "qwen-long"],
             "placeholder": "qwen-plus",
             "help": "qwen-plus 性价比最高；qwen-max 效果最好"},
            {"key": "QWEN_EMBEDDING_MODEL", "label": "Embedding 模型", "type": "select",
             "options": ["text-embedding-v3", "text-embedding-v2", "text-embedding-async-v3"],
             "placeholder": "text-embedding-v3",
             "help": "用于 RAG 知识库向量化，推荐 text-embedding-v3（1024维，支持中文）"},
        ],
    },
    {
        "group": "本地模型 (Ollama)",
        "icon": "🖥️",
        "description": "隐私敏感场景使用本地模型，需提前安装 Ollama",
        "keys": [
            {"key": "LOCAL_MODEL_API_BASE", "label": "Ollama 地址", "type": "text",
             "placeholder": "http://localhost:11434/v1"},
            {"key": "LOCAL_MODEL_NAME", "label": "模型名称", "type": "text",
             "placeholder": "qwen2.5:7b",
             "help": "运行 <code>ollama pull qwen2.5:7b</code> 下载模型"},
        ],
    },
    {
        "group": "RPA 引擎",
        "icon": "🤖",
        "description": "RPA 自动化引擎配置（影刀/艺赛旗/UiPath）",
        "keys": [
            {"key": "RPA_ENGINE", "label": "引擎类型", "type": "select",
             "options": ["yingdao", "aisaiq", "uipath"],
             "placeholder": "yingdao"},
            {"key": "RPA_API_BASE", "label": "引擎地址", "type": "text",
             "placeholder": "http://localhost:8090/api"},
            {"key": "RPA_API_KEY", "label": "API Key", "type": "password",
             "placeholder": "your_rpa_api_key", "sensitive": True},
        ],
    },
    {
        "group": "Java 业务中台",
        "icon": "☕",
        "description": "与 Java 中台服务的对接配置",
        "keys": [
            {"key": "JAVA_API_BASE", "label": "中台地址", "type": "text",
             "placeholder": "http://localhost:9090/api"},
            {"key": "JAVA_API_TOKEN", "label": "访问 Token", "type": "password",
             "placeholder": "your_token", "sensitive": True},
        ],
    },
    {
        "group": "服务设置",
        "icon": "⚙️",
        "description": "AI 层服务端口与 JWT 签名密钥",
        "keys": [
            {"key": "API_HOST", "label": "监听地址", "type": "text", "placeholder": "0.0.0.0"},
            {"key": "API_PORT", "label": "端口", "type": "text", "placeholder": "8001"},
            {"key": "API_SECRET_KEY", "label": "JWT 密钥", "type": "password",
             "placeholder": "强随机字符串", "sensitive": True,
             "help": "生产环境务必替换为至少32位随机字符串"},
            {"key": "CHROMA_PERSIST_DIR", "label": "向量库目录", "type": "text",
             "placeholder": "./data/chroma_db"},
        ],
    },
]


# ─── 接口 ────────────────────────────────────────────────────

@router.get("/")
async def get_config():
    """读取当前配置（敏感字段遮码）"""
    env_data = _read_env()
    groups = []
    for group in CONFIG_GROUPS:
        items = []
        for field in group["keys"]:
            k = field["key"]
            raw_val = env_data.get(k, "")
            items.append({
                **field,
                "value": _mask(k, raw_val),
                "is_set": bool(raw_val and not raw_val.startswith("your_")),
            })
        groups.append({
            "group": group["group"],
            "icon": group["icon"],
            "description": group["description"],
            "fields": items,
        })
    return {"groups": groups}


class UpdateConfigRequest(BaseModel):
    updates: Dict[str, str]


@router.post("/")
async def update_config(req: UpdateConfigRequest):
    """更新配置并写回 .env 文件"""
    # 过滤空值（不覆盖已有配置）
    valid_all_keys = {f["key"] for g in CONFIG_GROUPS for f in g["keys"]}
    filtered = {
        k.upper(): v
        for k, v in req.updates.items()
        if k.upper() in valid_all_keys and v.strip()
    }

    if not filtered:
        raise HTTPException(400, "没有有效的配置项需要更新")

    try:
        _write_env(filtered)
        logger.info(f"配置已更新: {list(filtered.keys())}")

        # 热更新：若涉及模型相关配置，立即重载模型管理器（无需重启服务）
        model_keys = {"MINIMAX_API_KEY", "MINIMAX_API_BASE", "MINIMAX_MODEL",
                      "QWEN_API_KEY", "QWEN_API_BASE", "QWEN_MODEL",
                      "LOCAL_MODEL_API_BASE", "LOCAL_MODEL_NAME"}
        if filtered.keys() & model_keys:
            try:
                from models.model_manager import get_model_manager
                get_model_manager().reload()
                logger.info("模型管理器已热更新")
            except Exception as reload_err:
                logger.warning(f"模型热更新失败（配置已保存）: {reload_err}")

        return {
            "status": "success",
            "updated_keys": list(filtered.keys()),
            "message": "配置已保存并立即生效，无需重启服务",
        }
    except Exception as e:
        logger.error(f"配置写入失败: {e}")
        raise HTTPException(500, f"配置写入失败: {e}")


@router.post("/test-embedding")
async def test_embedding():
    """测试 Embedding API 连通性"""
    from rag.knowledge_base import get_rag_kb
    # 强制重新初始化（读取最新配置）
    import rag.knowledge_base as kb_module
    kb_module._rag_kb = None

    try:
        kb = get_rag_kb()
        kb._ensure_init()
        # 用一个简单句子测试
        vec = kb._embeddings.embed_query("测试连通性")
        return {
            "status": "success",
            "message": "Embedding API 连接正常",
            "vector_dim": len(vec),
            "model": kb._embeddings.model,
        }
    except Exception as e:
        raise HTTPException(500, f"连接失败: {e}")


@router.get("/embedding-guide")
async def embedding_guide():
    """返回通义千问 Embedding 配置说明"""
    return {
        "title": "通义千问 Embedding 配置说明",
        "steps": [
            {
                "step": 1,
                "title": "注册阿里云账号",
                "url": "https://account.aliyun.com/register",
                "desc": "使用手机号或邮箱注册（已有账号跳过此步）"
            },
            {
                "step": 2,
                "title": "开通百炼服务",
                "url": "https://bailian.console.aliyun.com/",
                "desc": "进入百炼控制台，首次使用点击「立即开通」，新用户有免费额度"
            },
            {
                "step": 3,
                "title": "获取 API Key",
                "url": "https://bailian.console.aliyun.com/",
                "desc": "进入控制台右上角 → 「API Key 管理」→ 点击「创建 API Key」→ 复制"
            },
            {
                "step": 4,
                "title": "选择 Embedding 模型",
                "desc": "推荐使用 text-embedding-v3（免费额度500万Token，1024维，中文效果最佳）"
            },
            {
                "step": 5,
                "title": "填入配置页面",
                "desc": "将 API Key 粘贴到下方「QWEN_API_KEY」输入框，Embedding 模型选择 text-embedding-v3，点击保存"
            },
        ],
        "models": [
            {
                "name": "text-embedding-v3",
                "dims": 1024,
                "max_tokens": 8192,
                "free_quota": "500万 Token/月",
                "recommend": True,
                "desc": "最新版本，中英文效果最佳，推荐使用"
            },
            {
                "name": "text-embedding-v2",
                "dims": 1536,
                "max_tokens": 2048,
                "free_quota": "500万 Token/月",
                "recommend": False,
                "desc": "上一代版本，兼容性好"
            },
        ]
    }

"""医药供应链多智能体平台 - 全局配置"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
from functools import lru_cache


class Settings(BaseSettings):
    """全局配置，从 .env 文件或环境变量加载"""

    # --- 大模型配置 ---
    minimax_api_key: str = Field(default="", description="MiniMax API Key")
    minimax_api_base: str = Field(default="https://api.minimax.chat/v1")
    minimax_model: str = Field(default="MiniMax-M2.7")

    qwen_api_key: str = Field(default="", description="通义千问 API Key")
    qwen_api_base: str = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    qwen_model: str = Field(default="qwen-plus")
    qwen_embedding_model: str = Field(default="text-embedding-v3", description="通义千问 Embedding 模型")

    local_model_api_base: str = Field(default="http://localhost:11434/v1")
    local_model_name: str = Field(default="qwen2.5:7b")

    # --- MySQL ---
    mysql_host: str = Field(default="localhost", description="MySQL 主机地址")
    mysql_port: int = Field(default=3306, description="MySQL 端口")
    mysql_user: str = Field(default="root", description="MySQL 用户名")
    mysql_password: str = Field(default="", description="MySQL 密码")
    mysql_db: str = Field(default="ds_ai", description="MySQL 数据库名")

    # --- 其他数据库 ---
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379)
    redis_password: str = Field(default="")
    redis_db: int = Field(default=0)

    mongodb_uri: str = Field(default="mongodb://localhost:27017")
    mongodb_db: str = Field(default="pharma_ai")

    # --- 向量数据库 ---
    chroma_persist_dir: str = Field(default="./data/chroma_db")

    # --- RPA ---
    rpa_engine: str = Field(default="yingdao")
    rpa_api_base: str = Field(default="http://localhost:8090/api")
    rpa_api_key: str = Field(default="")
    rpa_client_api: str = Field(default="http://localhost:8091", description="top-rpa HTTP Server 地址")

    # --- 服务 ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8001)
    api_secret_key: str = Field(default="pharma-ai-secret", description="JWT 签名密钥，生产环境必须替换")
    # 外网开放接口全局兜底密钥（每个租户应配置自己的 open_api_key，此项作为 default 租户的兜底）
    open_api_key: str = Field(default="", description="外网开放接口全局密钥，为空时仅依赖租户级 key")
    # CORS：逗号分隔的允许来源列表，"*" 表示允许所有（仅开发环境使用）
    cors_origins: str = Field(default="*", description="允许的 CORS 来源，生产环境改为具体域名")

    # --- Java 业务中台 ---
    java_api_base: str = Field(default="http://localhost:9090/api")
    java_api_token: str = Field(default="")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()

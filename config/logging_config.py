"""日志配置模块

统一配置 loguru 日志：
- 控制台：彩色输出，INFO 级别
- 文件：按天轮转，保留 30 天，DEBUG 级别
- 错误文件：单独记录 ERROR 及以上日志
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logging(log_dir: str = "./logs"):
    """初始化日志配置

    Args:
        log_dir: 日志文件目录，默认 ./logs
    """
    # 清除默认 sink
    logger.remove()

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # ── 控制台输出（INFO+，带颜色）──────────────────────────────
    logger.add(
        sys.stdout,
        level="INFO",
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    # ── 全量日志文件（DEBUG+，按天轮转）────────────────────────
    logger.add(
        log_path / "pharma_ai_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="00:00",        # 每天午夜轮转
        retention="30 days",     # 保留30天
        compression="zip",       # 压缩旧日志
        encoding="utf-8",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}"
        ),
        enqueue=True,            # 异步写入，不阻塞主线程
    )

    # ── 错误日志单独文件（ERROR+，按周轮转）────────────────────
    logger.add(
        log_path / "error_{time:YYYY-MM-DD}.log",
        level="ERROR",
        rotation="1 week",
        retention="90 days",
        compression="zip",
        encoding="utf-8",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
            "{level: <8} | "
            "{name}:{function}:{line} | "
            "{message}\n{exception}"
        ),
        backtrace=True,          # 记录完整堆栈
        diagnose=True,
        enqueue=True,
    )

    logger.info("日志系统初始化完成，日志目录: {}", log_path.resolve())

"""RAG 知识库初始化脚本

将 data/docs/ 下的示例文档批量导入向量知识库。
运行方式：python scripts/init_rag.py

目录结构：
    data/docs/
    ├── compliance/        → KnowledgeCategory.COMPLIANCE
    ├── drug_info/         → KnowledgeCategory.DRUG_INFO
    ├── supply_chain/      → KnowledgeCategory.SUPPLY_CHAIN
    └── business/          → KnowledgeCategory.BUSINESS
"""

import sys
import os

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
from pathlib import Path
from loguru import logger

from rag.knowledge_base import get_rag_kb, KnowledgeCategory


# 文档目录 → 知识分类映射
CATEGORY_MAP = {
    "compliance":   KnowledgeCategory.COMPLIANCE,
    "drug_info":    KnowledgeCategory.DRUG_INFO,
    "supply_chain": KnowledgeCategory.SUPPLY_CHAIN,
    "business":     KnowledgeCategory.BUSINESS,
}

DOCS_BASE = Path(__file__).parent.parent / "data" / "docs"


async def init_knowledge_base():
    """遍历文档目录，批量导入知识库"""
    kb = get_rag_kb()

    total_success = 0
    total_skip = 0
    total_fail = 0

    for dir_name, category in CATEGORY_MAP.items():
        docs_dir = DOCS_BASE / dir_name

        if not docs_dir.exists():
            logger.warning(f"目录不存在，跳过: {docs_dir}")
            continue

        doc_files = list(docs_dir.glob("*"))
        doc_files = [f for f in doc_files if f.is_file() and f.suffix in
                     (".pdf", ".docx", ".txt", ".md", ".xlsx", ".xls")]

        if not doc_files:
            logger.warning(f"[{category}] 目录为空，跳过")
            continue

        logger.info(f"\n{'=' * 50}")
        logger.info(f"导入分类: {category}（共 {len(doc_files)} 个文件）")
        logger.info(f"{'=' * 50}")

        for doc_path in doc_files:
            try:
                result = await kb.add_document(str(doc_path), category)

                # add_document 返回 DocumentMeta 对象（status: active / duplicate）
                if result.status == "duplicate":
                    logger.info(f"  ⊙ 跳过（重复）: {doc_path.name}")
                    total_skip += 1
                else:
                    logger.info(f"  ✓ 导入成功: {doc_path.name}（{result.chunk_count} 个分块）")
                    total_success += 1

            except Exception as e:
                logger.error(f"  ✗ 导入失败: {doc_path.name} → {e}")
                total_fail += 1

    logger.info(f"\n{'=' * 50}")
    logger.info(f"知识库初始化完成")
    logger.info(f"  成功: {total_success} 个文件")
    logger.info(f"  跳过: {total_skip} 个文件（已存在）")
    logger.info(f"  失败: {total_fail} 个文件")
    logger.info(f"{'=' * 50}")

    # 验证检索效果
    logger.info("\n验证检索效果...")
    test_queries = [
        ("GSP仓储温湿度要求", KnowledgeCategory.COMPLIANCE),
        ("阿莫西林用法用量", KnowledgeCategory.DRUG_INFO),
        ("安全库存计算方法", KnowledgeCategory.SUPPLY_CHAIN),
        ("对账差异处理规则", KnowledgeCategory.BUSINESS),
    ]

    for query, cat in test_queries:
        results = await kb.search(query, category=cat, top_k=1)
        if results:
            logger.info(f"  ✓ [{cat}] 查询「{query}」→ 相似度: {results[0].score:.3f}")
        else:
            logger.warning(f"  ✗ [{cat}] 查询「{query}」→ 无结果")


if __name__ == "__main__":
    asyncio.run(init_knowledge_base())

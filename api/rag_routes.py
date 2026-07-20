"""API 路由 - RAG 知识库接口"""

import os
import shutil
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from loguru import logger

from rag.knowledge_base import get_rag_kb, KnowledgeCategory

router = APIRouter(prefix="/rag", tags=["RAG知识库"])

UPLOAD_DIR = "./data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    category: str = Form(..., description="知识分类: compliance/drug_info/supply_chain/business"),
    tenant_id: Optional[str] = Form(None, description="租户ID，留空则归属公共知识库"),
):
    """上传文档到知识库"""
    valid_categories = [
        KnowledgeCategory.COMPLIANCE,
        KnowledgeCategory.DRUG_INFO,
        KnowledgeCategory.SUPPLY_CHAIN,
        KnowledgeCategory.BUSINESS,
    ]
    if category not in valid_categories:
        raise HTTPException(400, f"无效分类: {category}，可选: {valid_categories}")

    # 保存文件
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        kb = get_rag_kb()
        doc_meta = await kb.add_document(
            file_path, category,
            tenant_id=tenant_id.strip() if tenant_id and tenant_id.strip() else None,
        )
        return {
            "status": "success",
            "document": doc_meta.model_dump(),
        }
    except Exception as e:
        logger.error(f"文档上传失败: {e}")
        raise HTTPException(500, str(e))


@router.post("/search")
async def search_knowledge(
    query: str,
    category: Optional[str] = None,
    top_k: int = 5,
    tenant_id: Optional[str] = None,
):
    """知识检索"""
    kb = get_rag_kb()
    results = await kb.search(
        query, category=category, top_k=top_k,
        tenant_id=tenant_id.strip() if tenant_id and tenant_id.strip() else None,
    )
    return {
        "query": query,
        "count": len(results),
        "results": [r.model_dump() for r in results],
    }


@router.get("/documents")
async def list_documents(category: Optional[str] = None):
    """列出知识库文档"""
    kb = get_rag_kb()
    docs = kb.list_documents(category=category)
    return {"count": len(docs), "documents": [d.model_dump() for d in docs]}


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除文档"""
    kb = get_rag_kb()
    success = await kb.delete_document(doc_id)
    if not success:
        raise HTTPException(404, f"文档不存在: {doc_id}")
    return {"status": "deleted", "doc_id": doc_id}


@router.get("/logs")
async def get_update_logs(limit: int = 50):
    """获取知识库更新日志"""
    kb = get_rag_kb()
    return {"logs": kb.get_update_logs(limit)}


@router.post("/init")
async def init_knowledge_base():
    """初始化入库：扫描 data/docs/ 目录，将未入库的预置文档批量导入向量库"""
    kb = get_rag_kb()
    results = await kb.init_from_docs_dir()
    return {
        "status": "success",
        "added": len(results["added"]),
        "skipped": len(results["skipped"]),
        "errors": len(results["errors"]),
        "details": results,
    }


@router.get("/stats")
async def get_stats():
    """获取各分类文档数量统计"""
    from rag.knowledge_base import KnowledgeCategory
    kb = get_rag_kb()
    stats = {}
    for cat in KnowledgeCategory.ALL:
        docs = kb.list_documents(category=cat)
        stats[cat] = {
            "count": len(docs),
            "chunks": sum(d.chunk_count for d in docs),
        }
    total_docs = kb.list_documents()
    stats["total"] = {
        "count": len(total_docs),
        "chunks": sum(d.chunk_count for d in total_docs),
    }
    return stats

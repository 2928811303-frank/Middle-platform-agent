"""RAG 医药供应链知识库模块

功能：
1. 文档上传与处理（PDF、Word、Excel）
2. 文本分词与向量化
3. 知识精准检索
4. 知识库更新维护与日志追溯

知识库分类：
- 合规类：GSP规范、医药行业政策、药品监管要求、追溯管理规定
- 药品类：药品说明书、禁忌、效期要求、储存条件、批次管理规则
- 供应链类：采购流程、仓储养护规范、物流温控要求、供应商管理规则
- 业务类：对账规则、价格标准、异常处理流程、审批流程
"""

import os
import json
import hashlib
from typing import List, Optional, Dict, Any
from datetime import datetime
from loguru import logger
from pydantic import BaseModel, Field

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from config.settings import get_settings

settings = get_settings()


class KnowledgeCategory:
    """知识库分类常量"""
    COMPLIANCE = "compliance"      # 合规类：GSP规范、政策法规
    DRUG_INFO = "drug_info"        # 药品类：说明书、禁忌、效期
    SUPPLY_CHAIN = "supply_chain"  # 供应链类：采购、仓储、物流
    BUSINESS = "business"          # 业务类：对账、审批
    ALL = ["compliance", "drug_info", "supply_chain", "business"]


class DocumentMeta(BaseModel):
    """文档元数据"""
    doc_id: str
    filename: str
    category: str
    file_hash: str
    upload_time: datetime = Field(default_factory=datetime.now)
    chunk_count: int = 0
    status: str = "active"
    # 扩展元数据（含 tenant_id、自定义字段等）
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """检索结果"""
    content: str
    source: str
    category: str
    score: float
    metadata: Dict[str, Any] = {}


class RAGKnowledgeBase:
    """医药供应链 RAG 知识库
    
    核心能力：
    - 文档上传：支持 PDF、Word、Excel、TXT 格式的医药文档
    - 自动处理：文档分词、向量化，生成可检索的知识片段
    - 精准检索：根据智能体需求，检索相关知识片段作为决策依据
    - 更新维护：支持知识库增删改查，记录更新日志
    """

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".txt", ".md"}
    DOCS_BASE_DIR = "./data/docs"      # 预置文档目录
    META_FILE = "./data/documents_meta.json"  # 元数据持久化路径

    def __init__(self):
        self._embeddings = None
        self._vectorstore = None
        self._documents_meta: Dict[str, DocumentMeta] = {}
        self._update_logs: List[Dict[str, Any]] = []
        self._initialized = False

    def _ensure_init(self):
        """延迟初始化，确保 embedding 模型和向量库就绪"""
        if self._initialized:
            return

        logger.info("初始化 RAG 知识库...")

        # 使用通义千问 Embedding API（OpenAI 兼容接口，无需本地 torch）
        # check_embedding_ctx_length=False + tiktoken_enabled=False：
        # 禁止将文本 tokenize 为 token id 列表，通义千问 API 只接受字符串
        self._embeddings = OpenAIEmbeddings(
            model=settings.qwen_embedding_model,
            openai_api_key=settings.qwen_api_key,
            openai_api_base=settings.qwen_api_base,
            check_embedding_ctx_length=False,
            tiktoken_enabled=False,
        )

        persist_dir = settings.chroma_persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        self._vectorstore = Chroma(
            collection_name="pharma_knowledge",
            embedding_function=self._embeddings,
            persist_directory=persist_dir,
        )

        self._initialized = True
        # 恢复元数据
        self._load_meta()
        logger.info(f"RAG 知识库初始化完成，持久化目录: {persist_dir}，已加载文档: {len(self._documents_meta)}")

    def _load_meta(self):
        """从 JSON 文件加载元数据，不存在时从 ChromaDB 恢复"""
        if not os.path.exists(self.META_FILE):
            logger.info("未找到元数据文件，尝试从 ChromaDB 恢复")
            self._recover_meta_from_chroma()
            return
        try:
            with open(self.META_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self._documents_meta = {k: DocumentMeta(**v) for k, v in raw.items()}
            logger.info(f"已从 JSON 恢复 {len(self._documents_meta)} 条文档元数据")
        except Exception as e:
            logger.warning(f"元数据加载失败，尝试从 ChromaDB 恢复: {e}")
            self._recover_meta_from_chroma()

    def _save_meta(self):
        """将元数据持久化到 JSON"""
        try:
            os.makedirs(os.path.dirname(self.META_FILE), exist_ok=True)
            data = {k: v.model_dump(mode="json") for k, v in self._documents_meta.items()}
            with open(self.META_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        except Exception as e:
            logger.error(f"元数据保存失败: {e}")

    def _recover_meta_from_chroma(self):
        """从 ChromaDB 现有向量数据中恢复文档元数据"""
        if self._vectorstore is None:
            return
        try:
            result = self._vectorstore._collection.get(include=["metadatas"])
            metadatas = result.get("metadatas") or []
            doc_map: Dict[str, Dict] = {}
            for meta in metadatas:
                if not meta:
                    continue
                doc_id = meta.get("doc_id", "")
                if not doc_id:
                    continue
                if doc_id not in doc_map:
                    doc_map[doc_id] = {
                        "doc_id": doc_id,
                        "filename": meta.get("source", "unknown"),
                        "category": meta.get("category", "compliance"),
                        "file_hash": doc_id.replace("doc_", "").split("_")[0],
                        "chunk_count": 0,
                        "status": "active",
                        "upload_time": datetime.now().isoformat(),
                    }
                doc_map[doc_id]["chunk_count"] += 1
            for doc_id, info in doc_map.items():
                self._documents_meta[doc_id] = DocumentMeta(**info)
            logger.info(f"从 ChromaDB 恢复了 {len(doc_map)} 个文档的元数据")
            if doc_map:
                self._save_meta()
        except Exception as e:
            logger.warning(f"从 ChromaDB 恢复元数据失败: {e}")

    async def init_from_docs_dir(self) -> Dict[str, Any]:
        """扫描 data/docs/{category}/ 目录，将未入库文档自动批量入库"""
        self._ensure_init()
        results: Dict[str, Any] = {"added": [], "skipped": [], "errors": []}
        for category in KnowledgeCategory.ALL:
            cat_dir = os.path.join(self.DOCS_BASE_DIR, category)
            if not os.path.isdir(cat_dir):
                continue
            for fname in os.listdir(cat_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in self.SUPPORTED_EXTENSIONS:
                    continue
                fpath = os.path.join(cat_dir, fname)
                try:
                    meta = await self.add_document(fpath, category)
                    if meta.status == "duplicate":
                        results["skipped"].append(fname)
                    else:
                        results["added"].append({"filename": fname, "category": category, "chunks": meta.chunk_count})
                except Exception as e:
                    results["errors"].append({"filename": fname, "error": str(e)})
                    logger.error(f"初始化入库失败 {fname}: {e}")
        return results

    def _get_loader(self, file_path: str):
        """根据文件扩展名获取文档加载器"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext in (".xlsx", ".xls"):
            return self._excel_loader(file_path)
        loaders = {
            ".pdf": PyPDFLoader,
            ".docx": Docx2txtLoader,
            ".doc": Docx2txtLoader,
            ".txt": lambda p: TextLoader(p, encoding="utf-8"),
            ".md":  lambda p: TextLoader(p, encoding="utf-8"),
        }
        loader_cls = loaders.get(ext)
        if not loader_cls:
            raise ValueError(f"不支持的文件格式: {ext}，支持: {self.SUPPORTED_EXTENSIONS}")
        return loader_cls(file_path)

    class _excel_loader:
        """基于 openpyxl 的 Excel 加载器（替代 UnstructuredExcelLoader）"""
        def __init__(self, file_path: str):
            self.file_path = file_path

        def load(self):
            import openpyxl
            from langchain_core.documents import Document

            wb = openpyxl.load_workbook(self.file_path, data_only=True)
            docs = []
            for sheet in wb.worksheets:
                rows_text = []
                for row in sheet.iter_rows(values_only=True):
                    row_str = "\t".join(str(c) if c is not None else "" for c in row)
                    if row_str.strip():
                        rows_text.append(row_str)
                content = f"【工作表: {sheet.title}】\n" + "\n".join(rows_text)
                docs.append(Document(
                    page_content=content,
                    metadata={"source": os.path.basename(self.file_path), "sheet": sheet.title},
                ))
            return docs

    def _compute_hash(self, file_path: str) -> str:
        """计算文件 hash，用于去重"""
        h = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    async def add_document(
        self,
        file_path: str,
        category: str,
        metadata: Optional[Dict[str, Any]] = None,
        tenant_id: Optional[str] = None,
    ) -> DocumentMeta:
        """上传并处理单个文档

        Args:
            file_path: 文档路径
            category:  知识分类 (compliance/drug_info/supply_chain/business)
            metadata:  额外元数据
            tenant_id: 租户ID（写入向量元数据，检索时可按租户过滤）

        Returns:
            DocumentMeta 文档元信息
        """
        self._ensure_init()

        filename = os.path.basename(file_path)
        file_hash = self._compute_hash(file_path)

        # 去重检查（同租户内去重）
        for meta in self._documents_meta.values():
            if (
                meta.file_hash == file_hash
                and meta.status == "active"
                and meta.metadata.get("tenant_id") == tenant_id
            ):
                logger.warning(f"文档已存在（hash 相同, tenant={tenant_id}）: {filename}")
                dup = meta.model_copy()
                dup.status = "duplicate"
                return dup

        # 加载文档
        loader = self._get_loader(file_path)
        documents = loader.load()

        # 分词
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", "，", " "],
        )
        chunks = splitter.split_documents(documents)

        # 添加元数据（含 tenant_id）
        doc_id = f"doc_{file_hash[:12]}_{int(datetime.now().timestamp())}"
        chunk_meta = {
            "doc_id": doc_id,
            "category": category,
            "source": filename,
            **(metadata or {}),
        }
        if tenant_id:
            chunk_meta["tenant_id"] = tenant_id
        for chunk in chunks:
            chunk.metadata.update(chunk_meta)

        # 向量化存储（通义千问 embedding API 每批最多 10 条）
        batch_size = 10
        for i in range(0, len(chunks), batch_size):
            self._vectorstore.add_documents(chunks[i:i + batch_size])

        # 记录文档元信息
        doc_meta = DocumentMeta(
            doc_id=doc_id,
            filename=filename,
            category=category,
            file_hash=file_hash,
            chunk_count=len(chunks),
        )
        # 将 tenant_id 存入 metadata 字段（DocumentMeta.metadata 为 Dict）
        if tenant_id:
            doc_meta.metadata["tenant_id"] = tenant_id
        self._documents_meta[doc_id] = doc_meta
        self._save_meta()

        # 更新日志
        self._update_logs.append({
            "action": "add",
            "doc_id": doc_id,
            "filename": filename,
            "category": category,
            "chunk_count": len(chunks),
            "tenant_id": tenant_id,
            "time": datetime.now().isoformat(),
        })

        logger.info(
            f"文档入库成功: {filename}, 分类: {category}"
            f", 片段数: {len(chunks)}, tenant={tenant_id}"
        )
        return doc_meta

    async def search(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5,
        score_threshold: float = 0.3,
        tenant_id: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """知识检索

        Args:
            query:           查询文本
            category:        限定分类检索（可选）
            top_k:           返回结果数量
            score_threshold: 相似度阈值
            tenant_id:       租户ID，若不为 None 则只返回该租户的文档；
                             None 时返回全局文档（tenant_id 字段为空）

        Returns:
            List[RetrievalResult] 检索结果列表
        """
        self._ensure_init()

        # 构建 ChromaDB where 过滤条件
        filter_conditions = []
        if category:
            filter_conditions.append({"category": {"$eq": category}})
        if tenant_id:
            filter_conditions.append({"tenant_id": {"$eq": tenant_id}})

        if len(filter_conditions) == 1:
            filter_dict = filter_conditions[0]
        elif len(filter_conditions) > 1:
            filter_dict = {"$and": filter_conditions}
        else:
            filter_dict = None

        results = self._vectorstore.similarity_search_with_relevance_scores(
            query, k=top_k, filter=filter_dict
        )

        retrieval_results = []
        for doc, score in results:
            if score >= score_threshold:
                retrieval_results.append(RetrievalResult(
                    content=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    category=doc.metadata.get("category", "unknown"),
                    score=score,
                    metadata=doc.metadata,
                ))

        logger.info(
            f"RAG检索: query='{query[:50]}...', 分类={category}"
            f", tenant={tenant_id}, 命中={len(retrieval_results)}"
        )
        return retrieval_results

    async def search_for_agent(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 3,
        tenant_id: Optional[str] = None,
    ) -> str:
        """为智能体提供的简化检索接口，直接返回拼接后的知识文本"""
        results = await self.search(
            query, category=category, top_k=top_k, tenant_id=tenant_id
        )
        if not results:
            return "未检索到相关知识。"

        parts = []
        for i, r in enumerate(results, 1):
            parts.append(f"[知识片段{i}] (来源: {r.source}, 相关度: {r.score:.2f})\n{r.content}")
        return "\n\n".join(parts)

    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        self._ensure_init()

        if doc_id not in self._documents_meta:
            logger.warning(f"文档不存在: {doc_id}")
            return False

        meta = self._documents_meta[doc_id]
        # 标记为已删除
        meta.status = "deleted"

        # 从向量库中删除
        self._vectorstore._collection.delete(where={"doc_id": doc_id})
        self._save_meta()  # 持久化删除状态

        self._update_logs.append({
            "action": "delete",
            "doc_id": doc_id,
            "filename": meta.filename,
            "time": datetime.now().isoformat(),
        })

        logger.info(f"文档已删除: {meta.filename}")
        return True

    def list_documents(self, category: Optional[str] = None) -> List[DocumentMeta]:
        """列出知识库中的文档"""
        docs = [m for m in self._documents_meta.values() if m.status == "active"]
        if category:
            docs = [d for d in docs if d.category == category]
        return docs

    def get_update_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取知识库更新日志（合规追溯）"""
        return self._update_logs[-limit:]


# 全局单例
_rag_kb: Optional[RAGKnowledgeBase] = None


def get_rag_kb() -> RAGKnowledgeBase:
    global _rag_kb
    if _rag_kb is None:
        _rag_kb = RAGKnowledgeBase()
    return _rag_kb

# rag_engine.py - Moteur RAG complet

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import hashlib

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from .config import rag_config
from .embeddings import embedding_manager
from .document_processor import DocumentProcessor
from .vector_store import VectorStoreManager
from .llm_manager import llm_manager
import logging

logger = logging.getLogger(__name__)

class RAGEngine:
    """
    Complete RAG Engine for multi-vendor network documentation.
    Handles document ingestion, retrieval, and generation.
    """
    
    def __init__(self):
        self.config = rag_config
        self.embedding_manager = embedding_manager
        self.document_processor = DocumentProcessor(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=self.config.chunk_separators
        )
        
        # Vector stores per vendor
        self.vector_stores: Dict[str, VectorStoreManager] = {}
        self._load_all_indices()
        
        # Stats
        self.stats = {
            "total_documents": 0,
            "total_chunks": 0,
            "vendors": {}
        }
    
    def _load_all_indices(self):
        """Load all vendor indices."""
        for vendor in self.config.vendors:
            index_path = self.config.indices_path / vendor
            self.vector_stores[vendor] = VectorStoreManager(
                embeddings=self.embedding_manager.model,
                index_path=index_path,
                index_name="index"
            )
            self.vector_stores[vendor].load()
    
    def get_index(self, vendor: str) -> VectorStoreManager:
        """Get the vector store for a vendor."""
        if vendor not in self.vector_stores:
            raise ValueError(f"Vendor {vendor} not supported")
        return self.vector_stores[vendor]
    
    # ============================================
    # INGESTION
    # ============================================
    
    def ingest_document(
        self,
        file_path: str,
        vendor: str,
        category: str = None,
        force: bool = False
    ) -> int:
        """
        Ingest a single document.
        
        Args:
            file_path: Path to the document
            vendor: Vendor name
            category: Document category
            force: Force re-ingestion
            
        Returns:
            Number of chunks ingested
        """
        # Check if already processed
        file_path = Path(file_path)
        hash_path = self.config.processed_path / vendor / f"{file_path.stem}.hash"
        
        if not force and hash_path.exists():
            with open(hash_path, "r") as f:
                cached_hash = f.read().strip()
            current_hash = hashlib.md5(file_path.read_bytes()).hexdigest()
            if cached_hash == current_hash:
                logger.info(f"Document {file_path.name} already processed, skipping")
                return 0
        
        # Process document
        chunks = self.document_processor.process_document(
            str(file_path),
            vendor=vendor,
            category=category
        )
        
        if not chunks:
            logger.warning(f"No chunks extracted from {file_path}")
            return 0
        
        # Add to vector store
        vector_store = self.get_index(vendor)
        vector_store.add_documents(chunks)
        
        # Save chunks for caching
        chunks_path = self.config.processed_path / vendor / f"{file_path.stem}.json"
        self.document_processor.save_chunks(chunks, str(chunks_path))
        
        # Save hash
        hash_path.parent.mkdir(parents=True, exist_ok=True)
        with open(hash_path, "w") as f:
            f.write(hashlib.md5(file_path.read_bytes()).hexdigest())
        
        # Update stats
        self.stats["total_chunks"] += len(chunks)
        if vendor not in self.stats["vendors"]:
            self.stats["vendors"][vendor] = {"chunks": 0, "documents": 0}
        self.stats["vendors"][vendor]["chunks"] += len(chunks)
        self.stats["vendors"][vendor]["documents"] += 1
        
        logger.info(f"Ingested {len(chunks)} chunks from {file_path.name}")
        return len(chunks)
    
    def ingest_directory(self, directory_path: str, vendor: str):
        """
        Ingest all documents from a directory.
        
        Args:
            directory_path: Path to directory
            vendor: Vendor name
        """
        directory = Path(directory_path)
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return
        
        total_chunks = 0
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix in [".pdf", ".txt", ".md"]:
                chunks = self.ingest_document(str(file_path), vendor, file_path.parent.name)
                total_chunks += chunks
        
        logger.info(f"Ingested {total_chunks} chunks from {directory_path}")
        self._save_stats()
    
    def ingest_all_vendors(self):
        """Ingest all vendor documents from configured paths."""
        for vendor in self.config.vendors:
            vendor_path = self.config.docs_path / vendor
            if vendor_path.exists():
                logger.info(f"Ingesting {vendor} documents")
                self.ingest_directory(str(vendor_path), vendor)
            else:
                logger.warning(f"Path for {vendor} not found: {vendor_path}")
    
    # ============================================
    # RETRIEVAL
    # ============================================
    
    def search(
        self,
        vendor: str,
        query: str,
        k: int = None,
        search_type: str = None
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            vendor: Vendor name
            query: Search query
            k: Number of results
            search_type: "mmr" or "similarity"
            
        Returns:
            List of documents with content and metadata
        """
        k = k or self.config.top_k
        search_type = search_type or self.config.search_type
        
        vector_store = self.get_index(vendor)
        results = vector_store.search(query, k=k, search_type=search_type)
        
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            })
        
        return formatted_results
    
    def search_multi_vendor(
        self,
        query: str,
        vendors: List[str] = None,
        k: int = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Search across multiple vendors.
        
        Args:
            query: Search query
            vendors: List of vendors to search
            k: Results per vendor
            
        Returns:
            Dictionary mapping vendor to results
        """
        vendors = vendors or self.config.vendors
        k = k or self.config.top_k
        
        results = {}
        for vendor in vendors:
            try:
                results[vendor] = self.search(vendor, query, k)
            except Exception as e:
                logger.error(f"Error searching {vendor}: {e}")
                results[vendor] = []
        
        return results
    
    # ============================================
    # RETRIEVAL AUGMENTED GENERATION
    # ============================================
    
    def generate(
        self,
        query: str,
        vendor: str = None,
        context: str = None,
        k: int = None
    ) -> Dict[str, Any]:
        """
        Generate a response using RAG.
        
        Args:
            query: User query
            vendor: Vendor to use
            context: Additional context
            k: Number of documents to retrieve
            
        Returns:
            Dictionary with response and sources
        """
        k = k or self.config.top_k
        
        # 1. Determine vendor if not specified
        if not vendor or vendor == "auto":
            vendor = self._detect_vendor(query)
        
        # 2. Retrieve relevant documents
        retrieved_docs = self.search(vendor, query, k)
        
        # 3. Build context
        rag_context = "\n\n".join([
            f"Source: {doc['metadata'].get('source', 'unknown')}\n{doc['content']}"
            for doc in retrieved_docs
        ])
        
        if context:
            rag_context = f"{context}\n\n{rag_context}"
        
        # 4. Generate response using LLM
        prompt = f"""
        Contexte documentaire (extrait de la documentation {vendor}) :
        {rag_context}
        
        Question de l'utilisateur :
        {query}
        
        Réponse (en tant qu'expert réseau) :
        """
        
        response = llm_manager.generate(
            prompt=prompt,
            system_prompt=llm_manager.config.system_prompt
        )
        
        return {
            "response": response,
            "sources": [
                {
                    "content": doc["content"],
                    "metadata": doc["metadata"],
                    "score": doc["score"]
                }
                for doc in retrieved_docs[:3]  # Top 3 sources
            ],
            "vendor": vendor,
            "query": query
        }
    
    # ============================================
    # UTILITY METHODS
    # ============================================
    
    def _detect_vendor(self, query: str) -> str:
        """
        Detect vendor from query.
        
        Args:
            query: User query
            
        Returns:
            Detected vendor
        """
        query_lower = query.lower()
        
        vendor_keywords = {
            "cisco": ["cisco", "ios", "nx-os", "catalyst", "nexus"],
            "huawei": ["huawei", "vrp", "cloudengine", "ne"],
            "nokia": ["nokia", "sros", "sr os", "alcatel-lucent"]
        }
        
        for vendor, keywords in vendor_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                return vendor
        
        # Default to cisco
        return "cisco"
    
    def _save_stats(self):
        """Save statistics to disk."""
        stats_path = self.config.indices_path / "stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(stats_path, "w") as f:
            json.dump(self.stats, f, indent=2)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get ingestion statistics."""
        # Update vector counts
        for vendor in self.config.vendors:
            vector_store = self.get_index(vendor)
            info = vector_store.get_info()
            if vendor not in self.stats["vendors"]:
                self.stats["vendors"][vendor] = {}
            self.stats["vendors"][vendor]["vectors"] = info.get("vector_count", 0)
        
        return self.stats
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check.
        
        Returns:
            Health status
        """
        health = {
            "status": "healthy",
            "vendors": {},
            "total_chunks": self.stats["total_chunks"]
        }
        
        for vendor in self.config.vendors:
            try:
                vector_store = self.get_index(vendor)
                info = vector_store.get_info()
                health["vendors"][vendor] = {
                    "status": "ok",
                    "vectors": info.get("vector_count", 0),
                    "exists": info["exists"]
                }
            except Exception as e:
                health["vendors"][vendor] = {
                    "status": "error",
                    "error": str(e)
                }
                health["status"] = "degraded"
        
        return health

# Singleton
rag_engine = RAGEngine()
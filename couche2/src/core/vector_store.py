# vector_store.py - Gestion des index FAISS

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from langchain_community.vectorstores import FAISS  #permet les recherches vectorielles rapides
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
import logging

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """
    Manager for FAISS vector stores.
    Handles creation, saving, loading, and searching.
    """
    
    def __init__(
        self,
        embeddings: Embeddings,
        index_path: Path,
        index_name: str = "index"
    ):
        """
        Initialize the vector store manager.
        
        Args:
            embeddings: Embedding model instance
            index_path: Path where the index is stored
            index_name: Name of the index (for multi-vendor)
        """
        self.embeddings = embeddings
        self.index_path = Path(index_path)
        self.index_name = index_name        #Permet d'avoir plusieurs index
        self._vector_store = None
        
        # Create directory if it doesn't exist
        self.index_path.mkdir(parents=True, exist_ok=True)
    
    @property
    def vector_store(self) -> Optional[FAISS]:
        """Lazy load the vector store."""
        if self._vector_store is None:
            self.load()
        return self._vector_store
    
    def create_from_documents(self, documents: List[Document]) -> FAISS:
        """
        Create a new vector store from documents./Crée un nouvel index FAISS à partir d'une liste de documents.
        
        Args:
            documents: List of documents to index
            
        Returns:
            FAISS vector store
        """
        logger.info(f"Creating vector store with {len(documents)} documents")
        
        #Crée l'index vectoriel
        self._vector_store = FAISS.from_documents(
            documents,
            self.embeddings
        )
        
        # Save the index
        self.save()
        
        return self._vector_store
    
    def add_documents(self, documents: List[Document]):
        """
        Add documents to existing vector store. La base de connaissances peut évoluer
        
        Args:
            documents: Documents to add
        """
        if self._vector_store is None:
            self.create_from_documents(documents)
            return
        
        logger.info(f"Adding {len(documents)} documents to vector store")
        self._vector_store.add_documents(documents)
        self.save()
    
    def save(self):
        """Save the vector store to disk."""
        if self._vector_store is None:
            logger.warning("No vector store to save")
            return
        
        # FAISS save
        save_path = self.index_path / self.index_name
        self._vector_store.save_local(str(save_path))
        
        logger.info(f"Saved vector store to {save_path}")
    
    def load(self) -> Optional[FAISS]:
        """
        Load the vector store from disk.
        
        Returns:
            Loaded FAISS vector store or None
        """
        save_path = self.index_path / self.index_name
        
        if not (save_path / "index.faiss").exists():
            logger.info(f"No existing index found at {save_path}")
            return None
        
        try:
            logger.info(f"Loading vector store from {save_path}")
            self._vector_store = FAISS.load_local(
                str(save_path),
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"Loaded vector store with {self._vector_store.index.ntotal} vectors")
            return self._vector_store
            
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            return None
    
    def search(
        self,
        query: str,
        k: int = 5,
        fetch_k: int = 20,
        search_type: str = "mmr"
    ) -> List[Tuple[Document, float]]:
        """
        Search the vector store.
        
        Args:
            query: Search query
            k: Number of results
            fetch_k: Number to fetch for MMR
            search_type: "mmr" or "similarity"
            
        Returns:
            List of (document, score) tuples
        """
        if self._vector_store is None:
            logger.warning("Vector store not loaded")
            return []
        
        try:
            if search_type == "mmr":
                results = self._vector_store.max_marginal_relevance_search(
                    query,
                    k=k,
                    fetch_k=fetch_k
                )
                # FAISS MMR doesn't return scores
                scores = [0.0] * len(results)
                
            else:  # similarity
                results_with_scores = self._vector_store.similarity_search_with_score(
                    query,
                    k=k
                )
                results = [doc for doc, _ in results_with_scores]
                scores = [score for _, score in results_with_scores]
            
            return list(zip(results, scores))
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
            return []
    
    def delete(self):
        """Delete the vector store from disk."""
        import shutil
        save_path = self.index_path / self.index_name
        if save_path.exists():
            shutil.rmtree(save_path)
            logger.info(f"Deleted vector store at {save_path}")
        
        self._vector_store = None
    
    def get_info(self) -> Dict[str, Any]:
        """Get information about the vector store."""
        info = {
            "index_path": str(self.index_path),
            "index_name": self.index_name,
            "exists": (self.index_path / self.index_name / "index.faiss").exists()
        }
        
        if self._vector_store:
            info["vector_count"] = self._vector_store.index.ntotal
            info["dimension"] = self._vector_store.index.d
        
        return info
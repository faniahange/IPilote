# document_processor.py - Traitement des documents

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import hashlib
import logging

# Imports corrigés
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Process documents for the RAG pipeline.
    Handles loading, chunking, and metadata extraction.
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: list = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]
        
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            keep_separator=False
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document from file.
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of Document objects
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Determine loader based on file type
        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif file_path.suffix.lower() in [".txt", ".log"]:
            loader = TextLoader(str(file_path), encoding="utf-8")
        else:
            # Try generic text loader
            loader = TextLoader(str(file_path), encoding="utf-8")
        
        try:
            docs = loader.load()
            logger.info(f"Loaded {len(docs)} documents from {file_path.name}")
            
            # Add source metadata
            for doc in docs:
                doc.metadata["source"] = str(file_path)
                doc.metadata["file_name"] = file_path.name
                doc.metadata["file_type"] = file_path.suffix[1:]
                
            return docs
            
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return []
    
    def load_directory(self, directory_path: str, vendor: str = None) -> List[Document]:
        """
        Load all documents from a directory.
        
        Args:
            directory_path: Path to directory
            vendor: Vendor name for metadata
            
        Returns:
            List of all Document objects
        """
        directory = Path(directory_path)
        if not directory.exists():
            logger.warning(f"Directory not found: {directory}")
            return []
        
        all_docs = []
        file_extensions = [".pdf", ".txt", ".md", ".docx", ".log"]
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in file_extensions:
                docs = self.load_document(str(file_path))
                
                # Add vendor metadata
                for doc in docs:
                    if vendor:
                        doc.metadata["vendor"] = vendor
                    doc.metadata["category"] = directory.name
                
                all_docs.extend(docs)
        
        logger.info(f"Loaded {len(all_docs)} documents from {directory_path}")
        return all_docs
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of documents to split
            
        Returns:
            List of chunked documents
        """
        chunks = self.splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_size"] = len(chunk.page_content)
            chunk.metadata["content_hash"] = hashlib.md5(
                chunk.page_content.encode()
            ).hexdigest()[:8]
        
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks
    
    def process_document(
        self,
        file_path: str,
        vendor: str = None,
        category: str = None
    ) -> List[Document]:
        """
        Process a single document: load, split, add metadata.
        
        Args:
            file_path: Path to document
            vendor: Vendor name
            category: Document category
            
        Returns:
            List of chunked documents
        """
        docs = self.load_document(file_path)
        
        # Add metadata
        for doc in docs:
            if vendor:
                doc.metadata["vendor"] = vendor
            if category:
                doc.metadata["category"] = category
        
        chunks = self.split_documents(docs)
        return chunks
    
    def save_chunks(self, chunks: List[Document], output_path: str):
        """
        Save chunks to a JSON file for caching.
        
        Args:
            chunks: List of chunked documents
            output_path: Path to save JSON
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = []
        for chunk in chunks:
            data.append({
                "content": chunk.page_content,
                "metadata": chunk.metadata
            })
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(chunks)} chunks to {output_path}")
    
    def load_chunks(self, input_path: str) -> List[Document]:
        """
        Load chunks from a JSON file.
        
        Args:
            input_path: Path to JSON file
            
        Returns:
            List of Document objects
        """
        input_path = Path(input_path)
        if not input_path.exists():
            logger.warning(f"Chunks file not found: {input_path}")
            return []
        
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        chunks = []
        for item in data:
            doc = Document(
                page_content=item["content"],
                metadata=item["metadata"]
            )
            chunks.append(doc)
        
        logger.info(f"Loaded {len(chunks)} chunks from {input_path}")
        return chunks


# ============================================
# TEST RAPIDE (si exécuté directement)
# ============================================

if __name__ == "__main__":
    # Configuration du logging
    logging.basicConfig(level=logging.INFO)
    
    # Création du processeur
    processor = DocumentProcessor(
        chunk_size=500,
        chunk_overlap=50
    )

    listdoc = processor.load_document("D:\M2 TCO\MEMOIRE\projet\couche2\src\core\LearnFirewallswithDrWoW.pdf")
    #print(listdoc)

    chunckdoc = processor.split_documents(listdoc)
    print(chunckdoc)
    
# embeddings.py - Modèles d'embedding

from sentence_transformers import SentenceTransformer   #Modèle d'embedding Transforme le texte en vecteurs numériques
import numpy as np
from typing import List, Union, Optional
import torch                                            #Framework PyTorch Gère les calculs GPU pour les embeddings
import logging

logger = logging.getLogger(__name__)

class EmbeddingManager:
    """
    Manager for embedding models.
    Handles loading, caching, and inference.
    """
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._device = self._get_device()
        
    def _get_device(self) -> str:
        """Determine the best available device."""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            self._model.to(self._device)
            logger.info(f"Model loaded on: {self._device}")
        return self._model
    
    def encode(self, texts: Union[str, List[str]], batch_size: int = 32) -> np.ndarray:
        """
        Encode texts into embeddings.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a query for search.
        
        Args:
            query: Search query
            
        Returns:
            Query embedding
        """
        return self.encode([query])[0]
    
    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        # Encode a dummy text to get dimension
        dummy = self.encode("test")
        return dummy.shape[-1]  #retourne la dimension des vecteurs générés par le modèle

# Singleton
embedding_manager = EmbeddingManager()
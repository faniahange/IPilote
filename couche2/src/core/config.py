# config.py - Configuration de la Couche 2

import os
from pathlib import Path
from typing import Dict, Any
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()   #charge les variables d'environnement depuis le fichier .env situé à la racine du projet.

class RAGConfig(BaseModel):
    """Configuration for RAG Engine."""
    
    # Paths
    base_path: Path = Path("./")
    docs_path: Path = Path("./docs/raw")
    processed_path: Path = Path("./docs/processed")
    indices_path: Path = Path("./indices")
    
    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50
    chunk_separators: list = ["\n\n", "\n", " ", ""]
    
    # Embeddings : définit le modèle utilisé pour transformer le texte en vecteurs numériques.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    
    # Retrieval
    top_k: int = 5
    fetch_k: int = 20
    search_type: str = "mmr"  # "mmr" or "similarity"
    
    # Vendors
    vendors: list = ["cisco", "huawei", "nokia"]
    
    # FAISS
    faiss_index_type: str = "FlatIP"  # or "IVF" for larger datasets

class LLMConfig(BaseModel):
    """Configuration for LLM Manager."""
    
    model_config = {"protected_namespaces": ()} #Désactiver la Protection

    # Model
    model_name: str = "phi3:mini"  # Ollama model name
    model_size: str = "3.8B"
    quantization: str = "Q4_K_M"
    
    # Generation : définit les paramètres de génération de texte du LLM
    temperature: float = 0.3
    max_tokens: int = 2048
    top_p: float = 0.95         #Sélectionne les mots dont la probabilité cumulée dépasse 95%
    repeat_penalty: float = 1.1 #réduit les répétitions de mots
    
    # Context : définit la taille maximale du contexte que le modèle peut traiter.
    context_window: int = 4096
    
    # Ollama : configure la connexion au serveur Ollama qui héberge le modèle.
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_timeout: int = 120
    
    # System Prompt : définit le prompt système qui sera envoyé au LLM pour chaque requête.
    system_prompt: str = """Tu es PERSPECTIVE, un expert en ingénierie réseau multi-fournisseurs.
    Tu maîtrises Cisco IOS-XE, Huawei VRP, et Nokia SR OS.
    
    RÈGLES:
    1. Utilise TOUJOURS le contexte fourni pour répondre
    2. Explique ton raisonnement étape par étape
    3. Cite tes sources
    4. N'invente JAMAIS de commandes
    5. Propose des rollbacks si nécessaire
    """

# Singleton configs
rag_config = RAGConfig()
llm_config = LLMConfig()
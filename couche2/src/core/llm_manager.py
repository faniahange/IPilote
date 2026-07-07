# llm_manager.py - Gestionnaire LLM

import json
import time
from typing import List, Dict, Any, Optional, Generator
import requests

import ollama
import logging

from .config import llm_config, LLMConfig

logger = logging.getLogger(__name__)

class LLMManager:
    """
    Manager for LLM interactions using Ollama.
    Handles model loading, inference, and response generation.
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or llm_config
        self._client = None
        self._model_loaded = False
        
        # Stats
        self.stats = {
            "total_tokens": 0,
            "total_requests": 0,
            "average_latency": 0
        }
    
    @property
    def client(self):
        """Get Ollama client."""
        if self._client is None:
            self._client = ollama.Client(
                host=self.config.ollama_host,
                timeout=self.config.ollama_timeout
            )
        return self._client
    
    def load_model(self) -> bool:
        """
        Ensure the model is loaded.
        
        Returns:
            True if model is loaded
        """
        if self._model_loaded:
            return True
        
        try:
            # Check if model exists
            models = self.client.list()
            model_names = [m["name"] for m in models["models"]]
            
            if self.config.model_name not in model_names:
                logger.info(f"Model {self.config.model_name} not found, pulling...")
                self.client.pull(self.config.model_name)
            
            self._model_loaded = True
            logger.info(f"Model {self.config.model_name} ready")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None,
        stream: bool = False
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: System instructions
            temperature: Temperature (0.0-1.0)
            max_tokens: Maximum tokens to generate
            stream: Stream the response
            
        Returns:
            Generated response
        """
        self.load_model()
        
        # Use config defaults if not provided
        temperature = temperature or self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens
        system_prompt = system_prompt or self.config.system_prompt
        
        # Build messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        start_time = time.time()
        
        try:
            response = self.client.chat(
                model=self.config.model_name,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "top_p": self.config.top_p,
                    "repeat_penalty": self.config.repeat_penalty
                },
                stream=stream
            )
            
            latency = time.time() - start_time
            
            if not stream:
                # Update stats
                self.stats["total_requests"] += 1
                self.stats["total_tokens"] += len(response["message"]["content"].split())
                self.stats["average_latency"] = (
                    (self.stats["average_latency"] * (self.stats["total_requests"] - 1) + latency)
                    / self.stats["total_requests"]
                )
                
                return response["message"]["content"]
            else:
                # Return generator for streaming
                return self._stream_response(response)
                
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"Error: {str(e)}"
    
    def generate_config(
        self,
        vendor: str,
        intent: str,
        context: str = None
    ) -> str:
        """
        Generate a network configuration.
        
        Args:
            vendor: Vendor name
            intent: Configuration intent
            context: Additional context from RAG
            
        Returns:
            Generated configuration
        """
        self.load_model()
        
        # Build prompt
        prompt = f"""
        Génère une configuration pour un équipement {vendor.upper()}.
        
        Intention : {intent}
        
        Contexte documentaire :
        {context if context else "Aucun contexte fourni"}
        
        Règles de génération :
        1. Utilise UNIQUEMENT les commandes valides pour {vendor.upper()}
        2. Inclut les commandes nécessaires uniquement
        3. Ajoute des commentaires pour expliquer chaque section
        4. Structure la configuration de manière cohérente
        5. Inclut un rollback si applicable
        
        Configuration :
        """
        
        system_prompt = f"""
        Tu es un expert en configuration réseau {vendor.upper()}.
        Tu génères des configurations précises, documentées et validées.
        Tu connais parfaitement la syntaxe et les bonnes pratiques pour {vendor.upper()}.
        """
        
        response = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.2  # Lower temperature for deterministic configs
        )
        
        return response
    
    def diagnose(
        self,
        logs: str,
        vendor: str = None,
        context: str = None
    ) -> Dict[str, Any]:
        """
        Diagnose network issues from logs.
        
        Args:
            logs: CLI logs or error messages
            vendor: Vendor name
            context: Additional context from RAG
            
        Returns:
            Diagnosis with root cause and recommendations
        """
        self.load_model()
        
        prompt = f"""
        Analyse les logs réseau suivants :
        
        {logs}
        
        Contexte : {context if context else "Aucun contexte fourni"}
        
        Fournis un diagnostic structuré avec :
        1. Les symptômes observés
        2. La cause racine probable
        3. Les commandes de diagnostic à exécuter
        4. Les solutions proposées
        5. Les risques associés
        """
        
        system_prompt = """
        Tu es un expert en diagnostic réseau.
        Tu analyses les logs et identifies la cause racine des problèmes.
        Tu proposes des solutions structurées et des plans d'action.
        """
        
        response = self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3
        )
        
        # Parse response into structured format
        diagnosis = {
            "raw_diagnosis": response,
            "symptoms": self._extract_sections(response, "symptômes"),
            "root_cause": self._extract_sections(response, "cause"),
            "commands": self._extract_commands(response),
            "solutions": self._extract_sections(response, "solutions"),
            "risks": self._extract_sections(response, "risques")
        }
        
        return diagnosis
    
    def stream_response(self, prompt: str, system_prompt: str = None) -> Generator:
        """
        Stream a response token by token.
        
        Args:
            prompt: User prompt
            system_prompt: System instructions
            
        Yields:
            Tokens as they are generated
        """
        self.load_model()
        
        system_prompt = system_prompt or self.config.system_prompt
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]
        
        try:
            response = self.client.chat(
                model=self.config.model_name,
                messages=messages,
                options={
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                    "top_p": self.config.top_p
                },
                stream=True
            )
            
            for chunk in response:
                if "message" in chunk and "content" in chunk["message"]:
                    yield chunk["message"]["content"]
                    
        except Exception as e:
            logger.error(f"Error in streaming: {e}")
            yield f"Error: {str(e)}"
    
    # ============================================
    # UTILITY METHODS
    # ============================================
    
    def _extract_sections(self, text: str, section_name: str) -> List[str]:
        """Extract sections from diagnosis text."""
        import re
        patterns = [
            rf"(?:{section_name}[:]?)(.*?)(?:\n\n|\n-|\Z)",
            rf"(?:{section_name}\s*[:]\s*)(.*?)(?:\n\n|\n-|\Z)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                return [line.strip() for line in match.group(1).split('\n') if line.strip()]
        
        return []
    
    def _extract_commands(self, text: str) -> List[str]:
        """Extract commands from text."""
        import re
        # Look for lines starting with common commands
        command_patterns = [
            r'(?:show|display|ping|traceroute|debug|configure|router|ip|bgp|ospf)[^\n]*'
        ]
        
        commands = []
        for pattern in command_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            commands.extend([m.strip() for m in matches if m.strip()])
        
        return commands
    
    def get_stats(self) -> Dict[str, Any]:
        """Get LLM statistics."""
        return {
            **self.stats,
            "model": self.config.model_name,
            "loaded": self._model_loaded
        }

# Singleton
llm_manager = LLMManager()
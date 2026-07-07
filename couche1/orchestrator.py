# orchestrator.py - LangGraph Orchestrator

import asyncio
from typing import Dict, List, Any, TypedDict, Optional
from datetime import datetime
import json
import re

from langgraph.graph import StateGraph, END
from langgraph.checkpoint import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from tools import (
    classify_intent_tool,
    detect_vendor_tool,
    search_knowledge_base_tool,
    generate_cisco_config_tool,
    generate_huawei_config_tool,
    generate_nokia_config_tool,
    diagnose_network_tool,
    validate_config_tool,
    get_network_topology_tool,
    parse_cli_logs_tool
)
from rag_engine import RAGEngine
from llm_manager import LLMManager
from ndt_manager import NDTManager

# ============================================
# STATE DEFINITION
# ============================================
"""
structure de données qui représente l'état complet de l'agent à chaque étape du workflow
"""

class AgentState(TypedDict):
    """State for the PERSPECTIVE agent."""
    messages: List[Dict[str, Any]]
    intent: str
    vendor: str
    task: str
    plan: List[str]
    current_step: int
    config: str
    validation: Dict
    final_answer: str
    confidence: float
    sources: List[str]
    context: Dict
    session_id: str

# ============================================
# ORCHESTRATOR CLASS
# ============================================

class PERSPECTIVEOrchestrator:
    """Main orchestrator using LangGraph."""
    
    def __init__(self):
        self.rag_engine = RAGEngine()                               #Permet à l'agent d'accéder aux connaissances techniques
        self.llm_manager = LLMManager()                             #Centralise les appels au LLM générer les réponses
        self.ndt_manager = NDTManager()
        self.workflow = self._build_workflow()
        self.memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=self.memory)  #Rend le workflow exécutable avec capacité de reprise
        self.active_sessions: Dict[str, Dict] = {}
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes : chaque node est une étape du traitement
        workflow.add_node("classify_intent", self.classify_intent)
        workflow.add_node("plan_tasks", self.plan_tasks)
        workflow.add_node("execute_config", self.execute_config)
        workflow.add_node("execute_diagnose", self.execute_diagnose)
        workflow.add_node("validate_config", self.validate_config)
        workflow.add_node("synthesize", self.synthesize)
        
        # Set entry point
        workflow.set_entry_point("classify_intent")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "classify_intent",
            self.route_intent,
            {
                "config": "plan_tasks",
                "diagnose": "plan_tasks",
                "supervise": "plan_tasks",
                "general": "synthesize"
            }
        )
        
        workflow.add_conditional_edges(
            "plan_tasks",
            self.route_task,
            {
                "config": "execute_config",
                "diagnose": "execute_diagnose",
                "validate": "validate_config"
            }
        )
        
        workflow.add_edge("execute_config", "validate_config")
        workflow.add_edge("execute_diagnose", "synthesize")
        workflow.add_edge("validate_config", "synthesize")
        workflow.add_edge("synthesize", END)
        
        return workflow
    
    # ============================================
    # NODE FUNCTIONS
    # ============================================
    
    async def classify_intent(self, state: AgentState) -> AgentState:
        """Classify user intent and vendor."""
        last_message = state["messages"][-1]["content"]
        
        # Use LLM to classify
        prompt = f"""
        Classify the following network engineering request:
        
        Request: {last_message}
        
        Return ONLY a JSON object with:
        - intent: "config" | "diagnose" | "supervise" | "general"
        - vendor: "cisco" | "huawei" | "nokia" | "unknown"
        - confidence: 0-100
        
        Example: {{"intent": "config", "vendor": "cisco", "confidence": 95}}
        """
        
        response = await self.llm_manager.generate(prompt)
        try:
            result = json.loads(response)
            state["intent"] = result.get("intent", "general")
            state["vendor"] = result.get("vendor", "unknown")
            state["confidence"] = result.get("confidence", 50)
        except:
            state["intent"] = "general"
            state["vendor"] = "unknown"
            state["confidence"] = 30
        
        return state
    
    async def plan_tasks(self, state: AgentState) -> AgentState:
        """Plan tasks based on intent and vendor."""
        intent = state["intent"]
        vendor = state["vendor"]
        message = state["messages"][-1]["content"]
        
        if intent == "config":
            state["plan"] = [
                "generate_config",
                "validate_config",
                "synthesize"
            ]
            state["task"] = "configuration"
        elif intent == "diagnose":
            state["plan"] = [
                "parse_logs",
                "search_knowledge",
                "diagnose",
                "synthesize"
            ]
            state["task"] = "diagnostic"
        elif intent == "supervise":
            state["plan"] = [
                "get_topology",
                "check_metrics",
                "generate_report",
                "synthesize"
            ]
            state["task"] = "supervision"
        else:
            state["plan"] = ["synthesize"]
            state["task"] = "general"
        
        state["current_step"] = 0
        return state
    
    async def execute_config(self, state: AgentState) -> AgentState:
        """Generate configuration for the specified vendor."""
        message = state["messages"][-1]["content"]
        vendor = state["vendor"]
        
        # Search knowledge base
        docs = await self.rag_engine.search(vendor, message, k=5)
        state["sources"] = [d["source"] for d in docs]
        
        # Build context
        context = "\n\n".join([d["content"] for d in docs])
        
        # Generate configuration
        if vendor == "cisco":
            config = await generate_cisco_config_tool(message, context)
        elif vendor == "huawei":
            config = await generate_huawei_config_tool(message, context)
        elif vendor == "nokia":
            config = await generate_nokia_config_tool(message, context)
        else:
            # Try all vendors
            config = await self._generate_multi_vendor_config(message, context)
        
        state["config"] = config
        return state
    
    async def execute_diagnose(self, state: AgentState) -> AgentState:
        """Diagnose network problem."""
        message = state["messages"][-1]["content"]
        vendor = state["vendor"]
        
        # Parse logs if present
        logs = await parse_cli_logs_tool(message)
        
        # Search knowledge base
        docs = await self.rag_engine.search(vendor, message, k=5)
        state["sources"] = [d["source"] for d in docs]
        
        # Diagnose
        diagnosis = await diagnose_network_tool(
            logs=logs,
            context=docs,
            vendor=vendor
        )
        
        state["config"] = diagnosis.get("config", "")
        state["context"] = diagnosis.get("context", {})
        return state
    
    async def validate_config(self, state: AgentState) -> AgentState:
        """Validate generated configuration."""
        config = state.get("config", "")
        if not config:
            return state
        
        # Use NDT for validation
        validation_result = await self.ndt_manager.validate_config(
            config=config,
            vendor=state["vendor"],
            topology=state.get("context", {}).get("topology")
        )
        
        state["validation"] = validation_result
        state["confidence"] = validation_result.get("confidence", 50)
        return state
    
    async def synthesize(self, state: AgentState) -> AgentState:
        """Synthesize final answer."""
        intent = state["intent"]
        config = state.get("config", "")
        validation = state.get("validation", {})  # validation est un Dict
        sources = state.get("sources", [])
        session_id = state.get("session_id", "unknown")
        
        # Header
        header = f"""
    <!-- Réponse générée par PERSPECTIVE AI -->
    <!-- Session: {session_id} -->
    <!-- Timestamp: {datetime.now().isoformat()} -->
    """
        
        if intent == "config":
            # ICI : validation.get('errors', []) retourne une liste
            errors_count = len(validation.get('errors', []))
            warnings_count = len(validation.get('warnings', []))
            is_valid = validation.get('is_valid', False)
            
            if is_valid and errors_count == 0:
                status_emoji = "✅"
                status_text = "VALIDÉE"
            elif errors_count == 0:
                status_emoji = "⚠️"
                status_text = "À REVOIR"
            else:
                status_emoji = "❌"
                status_text = "INVALIDE"
            
            sections = []
            sections.append("## Configuration Générée")
            sections.append("")
            sections.append("```bash")
            sections.append(config or "# Aucune configuration générée")
            sections.append("```")
            sections.append("")
            
            if config and validation:
                sections.append("### Rapport de Validation")
                sections.append(f"- **Statut**: {status_emoji} {status_text}")
                sections.append(f"- **Confiance**: {validation.get('confidence', 0)}%")
                sections.append(f"- **Erreurs**: {errors_count}")
                sections.append(f"- **Avertissements**: {warnings_count}")
                sections.append("")
                
                # ICI : validation.get('errors', []) est utilisé
                if errors_count > 0:
                    sections.append("**Erreurs détectées:**")
                    for error in validation.get('errors', [])[:5]:
                        sections.append(f"  - {error}")
                    sections.append("")
                
                # ICI : validation.get('warnings', []) est utilisé
                if warnings_count > 0:
                    sections.append("**Avertissements:**")
                    for warning in validation.get('warnings', [])[:5]:
                        sections.append(f"  - {warning}")
                    sections.append("")
                
                # ICI : validation.get('suggestions', []) est utilisé
                if validation.get('suggestions'):
                    sections.append("**Suggestions:**")
                    for suggestion in validation.get('suggestions', [])[:3]:
                        sections.append(f"  - {suggestion}")
                    sections.append("")
            
            if sources:
                sections.append("### Sources")
                for source in sources[:3]:
                    if isinstance(source, dict):
                        title = source.get('title', 'Document')
                        vendor = source.get('vendor', '')
                        source_str = f"- {title}"
                        if vendor:
                            source_str += f" ({vendor})"
                        sections.append(source_str)
                    else:
                        sections.append(f"- {source}")
                if len(sources) > 3:
                    sections.append(f"- *... et {len(sources) - 3} autres sources*")
                sections.append("")
            
            final = header + "\n" + "\n".join(sections)
        
        elif intent == "diagnose":
            sections = []
            sections.append("## Diagnostic")
            sections.append("")
            sections.append("### Analyse")
            sections.append(config or "Aucun diagnostic disponible")
            sections.append("")
            sections.append("### Prochaines Étapes")
            sections.append("1. Vérifier la configuration")
            sections.append("2. Tester la connectivité")
            sections.append("3. Appliquer les corrections si validées")
            final = header + "\n" + "\n".join(sections)
        
        elif intent == "supervise":
            sections = []
            sections.append("## Supervision Réseau")
            sections.append("")
            sections.append(config if config else "Aucune donnée de supervision disponible")
            final = header + "\n" + "\n".join(sections)
        
        else:
            final = f"""
    ## Réponse

    {config if config else "Je n'ai pas pu traiter votre demande."}
    """
        
        state["final_answer"] = final
        return state

        # ============================================
        # ROUTER FUNCTIONS
        # ============================================
    """Routage Principal"""

    def route_intent(self, state: AgentState) -> str:
        """Route based on intent."""
        intent = state.get("intent", "general")
        
        if intent in ["config", "diagnose", "supervise"]:
            return intent
        return "general"

    """Routage Secondaire"""
    def route_task(self, state: AgentState) -> str:
        """Route based on first task in plan."""
        plan = state.get("plan", [])
        if not plan:
            return "synthesize"
        
        first_task = plan[0]
        if "config" in first_task:
            return "config"
        elif "diagnose" in first_task or "parse" in first_task:
            return "diagnose"
        elif "validate" in first_task:
            return "validate"
        return "synthesize"

    # ============================================
    # PUBLIC METHODS
    # ============================================
    """process_chat - Traitement Synchrone"""
    async def process_chat(self, message: str, session_id: str = None, settings: Dict = None) -> Dict:
        """Process a chat message."""
        if not session_id:
            session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        
        # Initialize state
        initial_state = {
            "messages": [{"role": "user", "content": message}],
            "intent": "",
            "vendor": "",
            "task": "",
            "plan": [],
            "current_step": 0,
            "config": "",
            "validation": {},
            "final_answer": "",
            "confidence": 0.0,
            "sources": [],
            "context": {},
            "session_id": session_id
        }
        
        # Run workflow
        config = {"configurable": {"thread_id": session_id}}
        result = await self.app.ainvoke(initial_state, config)
        
        # Store session
        self.active_sessions[session_id] = result
        
        return {
            "reply": result.get("final_answer", "Je n'ai pas pu traiter votre demande."),
            "config": result.get("config"),
            "validation": result.get("validation"),
            "topology": result.get("context", {}).get("topology"),
            "confidence": result.get("confidence", 0.0),
            "sources": result.get("sources", []),
            "session_id": session_id
        }
    
    """process_streaming - Version avec Streaming de Tokens
       traite un message et retourne la réponse morceau par morceau (token par token) 
       pour une expérience utilisateur en temps réel.
    """
    async def process_streaming(self, message: str, session_id: str = None, settings: Dict = None):
        """Process a chat message with streaming."""
        
        # In production, you would use LangGraph's streaming capabilities
        result = await self.process_chat(message, session_id, settings)
        
        # Stream events
        yield {"type": "start", "data": {"session_id": session_id}}
        
        if result.get("config"):
            yield {"type": "config", "data": {"content": result["config"]}}
        
        if result.get("validation"):
            yield {"type": "validation", "data": result["validation"]}
        
        # Stream the final answer token by token
        final_answer = result.get("reply", "")
        for token in final_answer.split():
            yield {"type": "token", "data": {"content": token + " "}}
            await asyncio.sleep(0.05)
        
        yield {"type": "end", "data": {"session_id": session_id}}

    """generate_config - Génération Directe
       génère une configuration réseau sans passer par le chat complet. 
       Utile pour les appels API directs.
    """
    async def generate_config(self, intent: str, vendor: str = "auto", context: Dict = None) -> Dict:
        """Generate a configuration directly."""
        state = {
            "messages": [{"role": "user", "content": intent}],
            "intent": "config",
            "vendor": vendor,
            "task": "configuration",
            "plan": ["generate_config", "validate_config", "synthesize"],
            "current_step": 0,
            "config": "",
            "validation": {},
            "final_answer": "",
            "confidence": 0.0,
            "sources": [],
            "context": context or {},
            "session_id": f"config_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }
        
        # Run through the graph
        result = await self.app.ainvoke(state)
        
        return {
            "config": result.get("config", ""),
            "validated": result.get("validation", {}).get("is_valid", False),
            "confidence": result.get("confidence", 0.0),
            "vendor": result.get("vendor", "unknown")
        }
    
    """diagnose - Diagnostic Direct
       effectue un diagnostic réseau sans passer par le chat complet. 
       Utile pour les appels API directs de diagnostic.
    """
    async def diagnose(self, logs: str, context: Dict = None) -> Dict:
        """Diagnose a network issue."""
        state = {
            "messages": [{"role": "user", "content": logs}],
            "intent": "diagnose",
            "vendor": "auto",
            "task": "diagnostic",
            "plan": ["parse_logs", "search_knowledge", "diagnose", "synthesize"],
            "current_step": 0,
            "config": "",
            "validation": {},
            "final_answer": "",
            "confidence": 0.0,
            "sources": [],
            "context": context or {},
            "session_id": f"diag_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }
        
        result = await self.app.ainvoke(state)
        
        return {
            "diagnosis": result.get("config", ""),
            "context": result.get("context", {}),
            "confidence": result.get("confidence", 0.0)
        }
    
    """validate_config - Validation de Configuration
       valide une configuration existante sans génération, 
       en utilisant le Jumeau Numérique (NDT).
    """
    async def validate_config(self, config: str, vendor: str) -> Dict:
        """Validate a configuration."""
        return await self.ndt_manager.validate_config(config, vendor)   #Simule la config dans un environnement sûr
    
    """get_topology - Récupération de Topologie
    récupère la topologie réseau d'une session précédente.
    """
    async def get_topology(self, session_id: str) -> Dict:
        """Get network topology for a session."""
        if session_id in self.active_sessions:
            return self.active_sessions[session_id].get("context", {}).get("topology", {})
        return {}
    
    """Génération Multi-Fournisseurs
       génère des configurations pour plusieurs fournisseurs
    """
    async def _generate_multi_vendor_config(self, intent: str, context: str) -> str:
        """Generate configuration for multiple vendors."""
        
        # Detect the most appropriate vendor from the intent
        vendors = ["cisco", "huawei", "nokia"]
        best_config = ""
        best_score = 0
        
        for vendor in vendors:
            try:
                if vendor == "cisco":
                    config = await generate_cisco_config_tool(intent, context)
                elif vendor == "huawei":
                    config = await generate_huawei_config_tool(intent, context)
                else:
                    config = await generate_nokia_config_tool(intent, context)
                
                # Score the config
                score = len(config.split('\n'))
                if score > best_score:
                    best_score = score
                    best_config = config
            except:
                continue
        
        return best_config
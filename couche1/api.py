# api.py - FastAPI Application

from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
import structlog
import json
import asyncio


# ============================================
# LOGGING
# ============================================
"""
Fournit un journal structuré facilitant la supervision, le débogage, 
la traçabilité des requêtes et l'analyse des performances de l'application
"""
logger = structlog.get_logger()

# ============================================
# FASTAPI APP
# ============================================
"""
crée l'application FastAPI qui va servir de serveur HTTP pour l'API REST
"""
app = FastAPI(
    title="PERSPECTIVE API",
    description="API for PERSPECTIVE AI Network Engineer",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# ============================================
# MIDDLEWARE
# ============================================
"""
ajouter de middleware CORS a l'ap FastAPI qui 
permet à des applications web hébergées sur d'autres domaines de faire des requêtes vers l'API.
streamli → API
"""
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    #Autorise toutes les origines
    allow_credentials=True, #Autorise l'envoi de cookies et d'en-têtes d'authentification
    allow_methods=["*"],    #Autorise toutes les méthodes HTTP
    allow_headers=["*"],    #Autorise tous les en-têtes HTTP
)

# ============================================
# PYDANTIC MODELS
# ============================================

# Request Models
class Settings(BaseModel):
    vendor: str = "auto"
    model: str = "phi3-mini"
    temperature: float = 0.3

class ChatRequest(BaseModel):
    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID")
    settings: Optional[Settings] = Field(default_factory=Settings)

class ConfigRequest(BaseModel):
    intent: str = Field(..., description="Configuration intent")
    vendor: Optional[str] = Field("auto", description="Vendor")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)

class DiagRequest(BaseModel):
    logs: str = Field(..., description="Logs or error messages")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict)

class ValidateRequest(BaseModel):
    config: str = Field(..., description="Configuration to validate")
    vendor: str = Field(..., description="Vendor")

# Response Models
class ValidationResult(BaseModel):
    is_valid: bool
    confidence: float
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)

class ChatResponse(BaseModel):
    reply: str
    config: Optional[str] = None
    validation: Optional[ValidationResult] = None
    topology: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    sources: List[str] = Field(default_factory=list)
    session_id: str

class ConfigResponse(BaseModel):
    config: str
    validated: bool
    confidence: float
    vendor: str

# ============================================
# DEPENDENCIES
# ============================================
"""
orchestrateur est le cerveau central de PERSPECTIVE
Il doit être partagé entre toutes les requêtes
Une seule instance = économie de mémoire et de ressources
Évite les conflits entre sessions
"""
class Orchestrator:
    """Singleton orchestrator instance."""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            from orchestrator import PERSPECTIVEOrchestrator
            cls._instance = PERSPECTIVEOrchestrator()
        return cls._instance

def get_orchestrator() -> Orchestrator:
    return Orchestrator()

def get_session_id() -> str:
    return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

# ============================================
# ENDPOINTS
# ============================================

@app.get("/")
async def root():
    return {
        "name": "PERSPECTIVE API",
        "version": "1.0.0",
        "status": "operational"
    }

@app.get("/api/v1/health")
async def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "orchestrator": "ok",
            "llm": "ok",
            "rag": "ok"
        }
    }

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    orchestrator = Depends(get_orchestrator)
):
    """
    Main chat endpoint.
    """
    logger.info("chat_request", session_id=request.session_id, message=request.message[:100])
    
    try:
        # Process through orchestrator
        result = await orchestrator.process_chat(
            message=request.message,
            session_id=request.session_id,
            settings=request.settings.dict()
        )
        
        return ChatResponse(
            reply=result["reply"],
            config=result.get("config"),
            validation=result.get("validation"),
            topology=result.get("topology"),
            confidence=result.get("confidence", 0.0),
            sources=result.get("sources", []),
            session_id=result["session_id"]
        )
    except Exception as e:
        logger.error("chat_error", error=str(e), session_id=request.session_id)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/config/generate", response_model=ConfigResponse)
async def generate_config(
    request: ConfigRequest,
    orchestrator = Depends(get_orchestrator)
):
    """
    Generate configuration for a specific vendor.
    """
    result = await orchestrator.generate_config(
        intent=request.intent,
        vendor=request.vendor,
        context=request.context
    )
    return ConfigResponse(
        config=result["config"],
        validated=result.get("validated", False),
        confidence=result.get("confidence", 0.0),
        vendor=result.get("vendor", "auto")
    )

@app.post("/api/v1/diagnose")
async def diagnose(
    request: DiagRequest,
    orchestrator = Depends(get_orchestrator)
):
    """
    Diagnose network issues from logs.
    """
    result = await orchestrator.diagnose(
        logs=request.logs,
        context=request.context
    )
    return result

@app.post("/api/v1/validate", response_model=ValidationResult)
async def validate_config(
    request: ValidateRequest,
    orchestrator = Depends(get_orchestrator)
):
    """
    Validate a configuration.
    """
    result = await orchestrator.validate_config(
        config=request.config,
        vendor=request.vendor
    )
    return ValidationResult(
        is_valid=result["is_valid"],
        confidence=result["confidence"],
        errors=result.get("errors", []),
        warnings=result.get("warnings", []),
        suggestions=result.get("suggestions", [])
    )

@app.get("/api/v1/topology/{session_id}")
async def get_topology(
    session_id: str,
    orchestrator = Depends(get_orchestrator)
):
    """
    Get network topology for a session.
    """
    result = await orchestrator.get_topology(session_id)
    return result

# ============================================
# WEB SOCKET
# ============================================
"""
Essentiel pour les interactions en temps réel avec votre agent PERSPECTIVE
Chat en temps réel, streaming de logs, monitoring en direct...
"""
@app.websocket("/ws/{session_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
    orchestrator = Depends(get_orchestrator)
):
    await websocket.accept()
    logger.info("websocket_connected", session_id=session_id)
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            try:
                message_data = json.loads(data)
            except:
                message_data = {"message": data}
            
            # Process through orchestrator with streaming
            async for event in orchestrator.process_streaming(
                message=message_data.get("message"),
                session_id=session_id,
                settings=message_data.get("settings", {})
            ):
                await websocket.send_text(json.dumps(event))
                
    except WebSocketDisconnect:
        logger.info("websocket_disconnected", session_id=session_id)

# ============================================
# EXCEPTION HANDLERS
# ============================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
# app.py - Streamlit Application

import streamlit as st
import requests
import json
from datetime import datetime
import plotly.graph_objects as go

import os

# ============================================
# CONFIGURATION DE LA PAGE
# ============================================
st.set_page_config(
    page_title="PERSPECTIVE - AI Network Engineer",
    #page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# STYLES CSS PERSONNALISÉS
# ============================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .config-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
        white-space: pre-wrap;
    }
    .validation-box {
        background-color: #e8f5e9;
        padding: 0.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
    }
    .chat-message-user {
        background-color: #010509;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .chat-message-assistant {
        background-color: #f5f5f5;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# SESSION STATE INITIALIZATION
# ============================================
def init_session_state():
    """Initialise les variables de session."""
    defaults = {
        "messages": [],
        "session_id": f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "config_history": [],
        "current_config": None,
        "validation_report": None,
        "topology": None,
        "settings": {
            "vendor": "auto",
            "model": "phi3-mini",
            "temperature": 0.3
        }
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# ============================================
# SIDEBAR
# ============================================

# Obtenir le chemin du répertoire où se trouve app.py
script_dir = os.path.dirname(os.path.abspath(__file__))

# Concaténer avec logo.jpg
logo_path = os.path.join(script_dir, "logo.jpg")

with st.sidebar:
    # Header
    st.image(logo_path, width="stretch")   
    st.markdown("---")
    
    # Session Info
    st.subheader("📊 Session")
    st.caption(f"ID: {st.session_state.session_id}")
    st.caption(f"Messages: {len(st.session_state.messages)}")
    
    # Settings
    st.markdown("---")
    st.subheader("⚙️ Paramètres")
    
    vendor = st.selectbox(
        "Fournisseur",
        ["auto", "cisco", "huawei", "nokia"],
        index=0
    )
    st.session_state.settings["vendor"] = vendor
    
    model = st.selectbox(
        "Modèle IA",
        ["phi3-mini", "qwen-2.5", "llama3"],
        index=0
    )
    st.session_state.settings["model"] = model
    
    temperature = st.slider(
        "Température",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05
    )
    st.session_state.settings["temperature"] = temperature
    
    # Upload Section
    st.markdown("---")
    st.subheader("📁 Import")
    
    uploaded_file = st.file_uploader(
        "Télécharger un fichier",
        type=["txt", "log", "pdf", "json"]
    )
    if uploaded_file is not None:
        content = uploaded_file.read().decode("utf-8")
        st.session_state.uploaded_content = content
        st.success(f"✅ Fichier chargé: {uploaded_file.name}")
    
    # Export Section
    st.markdown("---")
    st.subheader("📋 Export")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📥 PDF"):
            # Logique d'export PDF
            st.info("Export PDF en cours...")
    with col2:
        if st.button("📥 JSON"):
            # Logique d'export JSON
            st.download_button(
                label="Télécharger JSON",
                data=json.dumps(st.session_state.messages),
                file_name="conversation.json",
                mime="application/json"
            )
    
    # Metrics
    st.markdown("---")
    st.subheader("📊 Métriques")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Latence", "1.2s", "-0.3s")
        st.metric("Confiance", "94%", "+2%")
    with col2:
        st.metric("Tokens", "1,234", "+456")
        st.metric("Coût", "$0.00", "---")

# ============================================
# FUNCTIONS
# ============================================
def create_topology_graph(topology_data: dict):
    """Crée un graphique Plotly pour la topologie."""
    fig = go.Figure()
    
    # Ajouter les nœuds
    for node in topology_data.get("nodes", []):
        fig.add_trace(go.Scatter(
            x=[node.get("x", 0)],
            y=[node.get("y", 0)],
            mode="markers+text",
            marker=dict(size=30, color="lightblue"),
            text=node.get("name", ""),
            textposition="bottom center",
            name=node.get("name", "")
        ))
    
    # Ajouter les liens
    for link in topology_data.get("links", []):
        fig.add_annotation(
            x=link.get("x_mid", 0),
            y=link.get("y_mid", 0),
            text=link.get("label", ""),
            showarrow=False,
            font=dict(size=10)
        )
    
    fig.update_layout(
        showlegend=False,
        height=300,
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False)
    )
    return fig

# ============================================
# MAIN CHAT AREA
# ============================================
st.markdown('<h1 class="main-header"> PERSPECTIVE - AI Network Engineer</h1>', unsafe_allow_html=True)
st.caption("Expert en réseaux IP multi-fournisseurs - Cisco, Huawei, Nokia...")

# Display chat messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-message-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        content = msg["content"]
        st.markdown(f'<div class="chat-message-assistant">🤖 {content}</div>', unsafe_allow_html=True)
        
        # Display config if present
        if "config" in msg and msg["config"]:
            st.markdown("### 📋 Configuration Générée")
            st.markdown(f'<div class="config-box">{msg["config"]}</div>', unsafe_allow_html=True)
        
        # Display validation if present
        if "validation" in msg and msg["validation"]:
            val = msg["validation"]
            score = val.get("confidence", 0)
            color = "green" if score > 80 else "orange" if score > 50 else "red"
            st.markdown(f'<div class="validation-box" style="border-left-color: {color};">'
                       f'✅ Validation: {score}% de confiance</div>', unsafe_allow_html=True)
        
        # Display topology if present
        if "topology" in msg and msg["topology"]:
            st.markdown("### 🌐 Topologie Réseau")
            # Plotly graph
            fig = create_topology_graph(msg["topology"])
            st.plotly_chart(fig, use_container_width=True)

# Chat input
st.markdown("---")
with st.container():
    col1, col2 = st.columns([10, 1])
    with col1:
        prompt = st.chat_input("Décrivez votre problème réseau ou demandez une configuration...")
    with col2:
        if st.button("🔄", help="Nouvelle conversation"):
            st.session_state.messages = []
            st.session_state.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            st.rerun()

# ============================================
# API CALL HANDLER
# ============================================
def send_message_to_api(message: str):
    """Envoie un message à l'API PERSPECTIVE."""
    try:
        response = requests.post(
            "http://localhost:8000/api/v1/chat",
            json={
                "message": message,
                "session_id": st.session_state.session_id,
                "settings": st.session_state.settings
            }
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"API Error: {response.status_code}"}
    except Exception as e:
        return {"error": str(e)}
    
# ============================================
# MESSAGE HANDLING
# ============================================
if prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Get AI response
    with st.spinner("🤔 PERSPECTIVE réfléchit..."):
        response = send_message_to_api(prompt)
    
    # Process response
    if "error" in response:
        st.error(f"❌ Erreur: {response['error']}")
    else:
        ai_message = {
            "role": "assistant",
            "content": response.get("reply", ""),
            "config": response.get("config"),
            "validation": response.get("validation"),
            "topology": response.get("topology")
        }
        st.session_state.messages.append(ai_message)
    
    st.rerun()
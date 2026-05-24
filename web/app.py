"""
JIIT Chatbot Web Interface - COMPLETE FIXED VERSION
No vertical text - proper horizontal streaming
"""

import streamlit as st
import sys
import os
import time
from PIL import Image

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chatbot import JIITChatbot

# ============================================
# PAGE CONFIGURATION - MUST BE FIRST STREAMLIT COMMAND
# ============================================

st.set_page_config(
    page_title="JIIT Assistant",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# INITIALIZE SESSION STATE (AFTER set_page_config)
# ============================================

def init_session_state():
    """Initialize all session state variables"""
    if 'chatbot' not in st.session_state:
        with st.spinner("🤖 Loading JIIT database made by Parth,Prapti,Chirag (850+ Q&As)..."):
            st.session_state.chatbot = JIITChatbot()
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'last_processed_query' not in st.session_state:
        st.session_state.last_processed_query = None

init_session_state()

# ============================================
# GITHUB DARK THEME CSS (WITH INLINE FIX)
# ============================================

st.markdown("""
<style>
/* ========== FORCE DARK BACKGROUND ========== */
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
    background-color: #0d1117 !important;
}
.stApp, section.main > div, .block-container {
    background-color: #0d1117 !important;
}

/* ========== FORCE TEXT COLORS ========== */
p, span, div, label, .stMarkdown, .stCaption, .stText, .stTitle {
    color: #c9d1d9 !important;
}
h1, h2, h3, h4, h5, h6 {
    color: #e6edf3 !important;
}

/* ========== CHAT MESSAGES ========== */
[data-testid="stChatMessage"] {
    background-color: transparent !important;
    max-width: 800px;
    margin-left: auto;
    margin-right: auto;
}

[data-testid="stChatMessage"][data-testid="user"] {
    background: #1f6feb !important;
    color: white !important;
    border-radius: 16px !important;
    padding: 12px 16px !important;
    margin: 8px auto !important;
}

[data-testid="stChatMessage"][data-testid="assistant"] {
    background: #161b22 !important;
    color: #c9d1d9 !important;
    border: 1px solid #30363d !important;
    border-radius: 16px !important;
    padding: 12px 16px !important;
    margin: 8px auto !important;
}

/* Force inline text - CRITICAL FIX */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] div,
[data-testid="stChatMessage"] span {
    white-space: normal !important;
    word-wrap: break-word !important;
    display: inline !important;
}

/* ========== SIDEBAR ========== */
section[data-testid="stSidebar"] {
    background: #010409 !important;
    border-right: 1px solid #30363d !important;
}
section[data-testid="stSidebar"] * {
    color: #c9d1d9 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #30363d !important;
}

/* ========== BUTTONS ========== */
.stButton button {
    background: #21262d !important;
    color: #c9d1d9 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}
.stButton button:hover {
    background: #30363d !important;
    border-color: #58a6ff !important;
    transform: translateY(-1px) !important;
}

/* ========== HEADER ========== */
.main-header {
    background: #161b22;
    border: 1px solid #30363d;
    padding: 1.5rem;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 2rem;
    max-width: 800px;
    margin-left: auto;
    margin-right: auto;
}
.main-header h1 {
    color: #e6edf3 !important;
    margin: 0;
    font-size: 2rem;
}
.main-header p {
    color: #8b949e !important;
    margin: 0.5rem 0 0;
}

/* ========== INPUT BOX ========== */
[data-testid="stChatInput"] {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 10px !important;
}
[data-testid="stChatInput"] textarea {
    background-color: #0d1117 !important;
    color: #c9d1d9 !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #58a6ff !important;
    outline: none !important;
}

/* ========== METRICS ========== */
[data-testid="stMetric"] {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    padding: 10px !important;
}
[data-testid="stMetric"] label {
    color: #8b949e !important;
}
[data-testid="stMetric"] .stMetricValue {
    color: #e6edf3 !important;
}

/* ========== REMOVE DEFAULT ELEMENTS ========== */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* ========== SCROLLBAR ========== */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: #0d1117;
}
::-webkit-scrollbar-thumb {
    background: #30363d;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #58a6ff;
}

/* ========== TYPING CURSOR ========== */
.typing-cursor {
    display: inline-block;
    width: 2px;
    height: 1.2em;
    background-color: #58a6ff;
    margin-left: 2px;
    animation: blink 1s infinite;
    vertical-align: middle;
}
@keyframes blink {
    0%, 50% { opacity: 1; }
    51%, 100% { opacity: 0; }
}
</style>
""", unsafe_allow_html=True)

# ============================================
# HEADER
# ============================================

st.markdown("""
<div class="main-header">
    <h1>JIIT AI Assistant</h1>
    <p> Smart Search | Real-time Streaming</p>
</div>
""", unsafe_allow_html=True)

# ============================================
# SIDEBAR
# ============================================

with st.sidebar:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("web/static/logo.png", width=100)
        st.markdown("JIIT CHATBOT")
    st.markdown("Features")
    st.markdown("""
    - ✅ Q&A pairs in database
    - ✅ Exact & Keyword search
    - ✅ FAISS semantic search
    - ✅ Smart caching** for speed
    - ✅ 100% Local & Private
    """)
    
    st.divider()
    
    # Show metrics
    if 'chatbot' in st.session_state:
        try:
            metrics = st.session_state.chatbot.get_metrics()
            st.markdown("### 📊 Stats")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total", metrics.get('total_queries', 0))
                st.metric("Cache Hit %", metrics.get('cache_hit_rate', 0))
            with col2:
                st.metric("Avg Time", f"{metrics.get('avg_response_time', 0)}s")
        except:
            pass
    
    st.divider()
    
    # Quick question buttons
    st.markdown("### 💡 Quick Questions")
    
    quick_questions = [
        ("📍 Address", "What is the address of JIIT?"),
        ("💰 Fee", "What is the BTech fee for CSE?"),
        ("🏠 Hostel", "Is hostel compulsory at JIIT?"),
        ("💼 Placement", "What is the average placement package?"),
        ("📊 Cutoff", "What is the JEE cutoff for CSE?"),
        ("📚 Courses", "What courses are available?"),
        ("🔒 Security", "Is JIIT safe for girls?"),
        ("📋 Eligibility", "What is the eligibility for BTech?"),
    ]
    
    for label, query in quick_questions:
        if st.button(label, key=f"btn_{label}", use_container_width=True):
            st.session_state.pending_query = query
    
    st.divider()
    
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        if "pending_query" in st.session_state:
            del st.session_state.pending_query
        if "last_processed_query" in st.session_state:
            del st.session_state.last_processed_query
        st.rerun()

# ============================================
# DISPLAY CHAT HISTORY
# ============================================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ============================================
# STREAMING FUNCTION - FIXED (NO VERTICAL TEXT)
# ============================================

def process_and_stream(query, chat_history, placeholder):
    """
    Process query and stream response - accumulates chunks
    with proper sanitization to prevent vertical text
    """
    full_response = ""
    
    # Get the stream generator from chatbot
    stream = st.session_state.chatbot.get_answer_stream(query, chat_history)
    
    # Process each chunk
    for raw_chunk in stream:
        if raw_chunk:
            # FIX 2: Sanitize chunk - replace newlines with spaces
            chunk = raw_chunk.replace('\n', ' ').replace('\r', ' ')
            
            full_response += chunk
            
            # FIX 1 & 3: Use HTML div with proper white-space styling
            # This prevents markdown from interpreting newlines
            display_text = full_response.replace('\n', ' ').replace('\r', ' ')
            
            # Update the SAME placeholder with accumulated text
            placeholder.markdown(
                f'<div style="white-space: pre-wrap; word-wrap: break-word; display: inline;">{display_text}<span class="typing-cursor"></span></div>',
                unsafe_allow_html=True
            )
    
    # Final update without cursor
    final_text = full_response.replace('\n', ' ').replace('\r', ' ')
    placeholder.markdown(
        f'<div style="white-space: pre-wrap; word-wrap: break-word;">{final_text}</div>',
        unsafe_allow_html=True
    )
    
    return full_response

# ============================================
# HANDLE PENDING QUERY (from sidebar buttons)
# ============================================

if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")
    
    # Prevent duplicate processing
    if st.session_state.last_processed_query != query:
        st.session_state.last_processed_query = query
        
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": query})
        
        # Process and stream response
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = process_and_stream(query, st.session_state.messages[:-1], placeholder)
        
        # Add assistant message to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # Rerun to update UI
        st.rerun()

# ============================================
# CHAT INPUT HANDLER
# ============================================

prompt = st.chat_input("Ask about JIIT...")

if prompt and prompt.strip():
    # Check for immediate duplicate (Streamlit rerun protection)
    is_duplicate = False
    
    if st.session_state.messages:
        last_msg = st.session_state.messages[-1]
        if last_msg.get("role") == "user" and last_msg.get("content") == prompt:
            is_duplicate = True
    
    if not is_duplicate and st.session_state.last_processed_query == prompt:
        is_duplicate = True
    
    if not is_duplicate:
        st.session_state.last_processed_query = prompt
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Process and stream response
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = process_and_stream(prompt, st.session_state.messages[:-1], placeholder)
        
        # Add assistant message to history
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # Rerun to update UI
        st.rerun()

# ============================================
# FOOTER
# ============================================

st.divider()
st.caption("🏫 Jaypee Institute of Information Technology (JIIT) | 🤖 AI Assistant | 850+ Q&A Database")
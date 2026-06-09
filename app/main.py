"""
FastAPI Main Application — the HTTP layer connecting the chat UI to LangGraph.

This file:
1. Creates the FastAPI app with CORS middleware
2. Initializes the database and LangGraph on startup
3. Exposes endpoints: /chat, /history, /reset, / (UI)
4. Serves the static HTML chat interface

KEY CONCEPT — Connecting FastAPI to LangGraph:
    Each /chat request sends a user message + thread_id to the LangGraph graph.
    The graph uses the thread_id to load previous conversation state from the
    checkpointer, processes the message through the agent nodes, and returns
    the final AI response. This is a stateless HTTP API backed by a stateful graph.
"""
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage

from app.config import APP_TITLE, APP_VERSION, GROQ_API_KEY
from app.database import init_db, is_db_seeded
from app.models import ChatRequest, ChatResponse
from app.graph.graph_builder import build_graph

import os

# ──────────────────────────────────────────────────────────────────────
# Application lifespan — runs on startup and shutdown
# ──────────────────────────────────────────────────────────────────────

# Global reference to the compiled LangGraph
agent_graph = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler — runs initialization on startup.
    
    KEY CONCEPT — Graph Initialization:
        We build and compile the LangGraph graph ONCE at startup,
        then reuse it for all requests. The graph itself is stateless;
        state is stored in the checkpointer (keyed by thread_id).
    """
    global agent_graph

    # Validate that Groq API key is configured
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        print("⚠️  WARNING: GROQ_API_KEY is not set!")
        print("   Copy .env.example to .env and add your Groq API key.")
        print("   Get a free key at: https://console.groq.com/keys")

    # Initialize the SQLite database (create tables if needed)
    print("🔧 Initializing database...")
    init_db()

    # Auto-seed if database is empty
    if not is_db_seeded():
        print("🌱 Database is empty — running seed script...")
        from seed_data import seed_database
        seed_database()

    # Build and compile the LangGraph multi-agent graph
    print("🤖 Building LangGraph agent graph...")
    agent_graph = build_graph()
    print(f"✅ {APP_TITLE} v{APP_VERSION} is ready!")
    print("   Open http://localhost:8000 in your browser to start chatting.\n")

    yield  # App is running

    # Cleanup (if needed) runs here on shutdown
    print("👋 Shutting down...")


# ──────────────────────────────────────────────────────────────────────
# FastAPI App Setup
# ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description="A multi-agent LangGraph chatbot for e-commerce customer care (POC)",
    lifespan=lifespan,
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (chat UI)
static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ──────────────────────────────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────────────────────────────

@app.get("/")
async def serve_ui():
    """Serve the chat UI HTML page."""
    html_path = os.path.join(static_dir, "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return {"message": f"{APP_TITLE} API is running. Use /docs for Swagger UI."}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint — sends a message to the LangGraph multi-agent system.
    
    KEY CONCEPT — Thread-based Conversations:
        Each conversation has a unique thread_id. When we invoke the graph
        with a config containing the thread_id, LangGraph's checkpointer
        loads the previous state (messages, customer_id, etc.) and continues
        the conversation from where it left off.
    
    Args:
        request: ChatRequest with message and optional thread_id
    
    Returns:
        ChatResponse with the AI's response, thread_id, and which agent handled it
    """
    global agent_graph

    if agent_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialized")

    # Generate a new thread_id if not provided (new conversation)
    thread_id = request.thread_id or str(uuid.uuid4())

    # LangGraph config — the thread_id is used by the checkpointer to
    # store and retrieve conversation state
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Invoke the graph with the user's message
        # The graph will:
        # 1. Load previous state from checkpointer (if thread_id exists)
        # 2. Run through nodes: greeter → intent_router → specialist agent
        # 3. Save updated state back to checkpointer
        # 4. Return the final state
        
        # IMPORTANT: Only pass messages in the input, NOT other state fields.
        # LangGraph will load the rest of the state from the checkpointer automatically.
        # If we pass customer_id=None, it will OVERRIDE the checkpointed customer_id!
        graph_input = {
            "messages": [HumanMessage(content=request.message)],
        }
        
        print(f"\n{'='*60}")
        print(f"📥 Chat Request - Thread: {thread_id}")
        print(f"   User: {request.message[:50]}...")
        print(f"{'='*60}")
        
        result = agent_graph.invoke(graph_input, config)

        print(f"\n📊 Final State:")
        print(f"   customer_id: {result.get('customer_id')}")
        print(f"   customer_name: {result.get('customer_name')}")
        print(f"   intent: {result.get('intent')}")
        print(f"   current_agent: {result.get('current_agent')}")
        print(f"   messages count: {len(result.get('messages', []))}")

        # Extract ONLY new AI messages generated in THIS turn
        # (not messages from previous turns in the conversation history)
        ai_messages = [m for m in result["messages"] if hasattr(m, "type") and m.type == "ai"]
        
        # Find the last AI message that isn't just current_agent updates
        response_text = "I'm sorry, I couldn't process your request."
        if ai_messages:
            # Get the most recent AI message
            response_text = ai_messages[-1].content
        
        print(f"\n📤 Response: agent={result.get('current_agent')}")
        print(f"   text={response_text[:100]}...")
        print(f"{'='*60}\n")

        # Get which agent handled the request
        agent_name = result.get("current_agent", "unknown")

        return ChatResponse(
            response=response_text,
            thread_id=thread_id,
            agent_name=agent_name,
        )

    except Exception as e:
        # Log the error for debugging
        print(f"❌ Error processing chat: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Error processing your message. Please try again. ({type(e).__name__})"
        )


@app.get("/history/{thread_id}")
async def get_history(thread_id: str):
    """
    Get conversation history for a thread.
    
    KEY CONCEPT — State Snapshots:
        LangGraph's checkpointer lets us inspect the full state at any point.
        graph.get_state() returns the latest state snapshot for a thread_id,
        including all messages, customer info, and the current intent.
    """
    global agent_graph

    if agent_graph is None:
        raise HTTPException(status_code=503, detail="Agent graph not initialized")

    config = {"configurable": {"thread_id": thread_id}}

    try:
        state = agent_graph.get_state(config)
        messages = []
        for msg in state.values.get("messages", []):
            messages.append({
                "role": "user" if msg.type == "human" else "assistant",
                "content": msg.content,
            })
        return {
            "thread_id": thread_id,
            "messages": messages,
            "customer_name": state.values.get("customer_name"),
            "customer_id": state.values.get("customer_id"),
        }
    except Exception:
        return {"thread_id": thread_id, "messages": []}


@app.post("/reset")
async def reset_conversation(request: ChatRequest):
    """
    Reset a conversation by starting a new thread.
    Since MemorySaver is in-memory, we simply return a new thread_id.
    The old thread's state will be garbage collected eventually.
    """
    new_thread_id = str(uuid.uuid4())
    return {"thread_id": new_thread_id, "message": "Conversation reset. New session started."}

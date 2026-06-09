# 🤖 Multi-Agent Customer Care Chatbot

A demo-ready multi-agent chatbot built with **LangGraph**, **FastAPI**, **Groq API**, and **SQLite** for e-commerce customer support. This POC demonstrates core LangGraph concepts including state management, conditional routing, multi-agent orchestration, and tool calling.

## Architecture

```
User (Chat UI) → FastAPI → LangGraph StateGraph
                                ├── Greeter Agent       (customer identification)
                                ├── Intent Router       (query classification)
                                ├── Order Lookup Agent  (order status from DB)
                                ├── Return/Refund Agent (eligibility + processing)
                                ├── HR Policy Agent     (policy Q&A)
                                └── Human Handoff Agent (escalation with summary)
                            ↕
                        SQLite DB (customers, orders, returns, policies)
```

### Agent Flow

```
START → Greeter → (customer identified?)
    → YES → Intent Router → [order_status | return_refund | hr_policy | human_handoff | goodbye]
        → Specialist Agent → END (user sends next message to continue)
    → NO  → END (asks user to re-enter credentials)
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI + Uvicorn |
| Agent Framework | LangGraph (StateGraph) |
| LLM | Groq API - (free tier) |
| Database | SQLite (via Python stdlib sqlite3) |
| Frontend | Vanilla HTML + CSS + JavaScript |
| State Management | LangGraph MemorySaver (in-memory checkpointer) |

## Setup & Run

### 1. Clone & Create Virtual Environment

```bash
cd multiagent-chatbot
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Groq API Key

Get a free API key from [https://console.groq.com/keys](https://console.groq.com/keys)

```bash
# Copy the example env file
copy .env.example .env    # Windows
cp .env.example .env      # macOS/Linux

# Edit .env and add your Groq API key
GROQ_API_KEY=gsk_your_actual_key_here
```

### 4. Seed the Database

```bash
python seed_data.py
```

This creates `ecommerce.db` with 5 customers, 10 orders, and store policies.

### 5. Start the Server

```bash
uvicorn app.main:app --reload
```

### 6. Open the Chat UI

Navigate to [http://localhost:8000](http://localhost:8000)

Swagger docs available at [http://localhost:8000/docs](http://localhost:8000/docs)

## Sample Conversation

1. **Identify yourself**: `My name is John Doe, phone 555-0101`
2. **Check orders**: `What's my order status?`
3. **Return an item**: `I want to return order #1`
4. **Ask about policy**: `What's your refund policy?`
5. **Escalate**: `Connect me to a human agent`
6. **End**: `Goodbye, thanks!`

### Test Customers

| Name | Phone | Orders |
|------|-------|--------|
| John Doe | 555-0101 | 2 orders (1 recent, 1 old) |
| Jane Smith | 555-0102 | 2 orders (1 shipped, 1 delivered) |
| Bob Wilson | 555-0103 | 2 orders (1 cancelled, 1 delivered) |
| Alice Brown | 555-0104 | 2 orders (both delivered) |
| Charlie Davis | 555-0105 | 2 orders (1 pending, 1 delivered) |

## Project Structure

```
multiagent-chatbot/
├── app/
│   ├── main.py              # FastAPI app, endpoints, serves chat UI
│   ├── config.py            # Settings (API key, DB path, model name)
│   ├── database.py          # SQLite setup and connection management
│   ├── models.py            # Pydantic request/response models
│   ├── graph/
│   │   ├── state.py         # AgentState TypedDict (shared state definition)
│   │   ├── graph_builder.py # LangGraph StateGraph construction ⭐
│   │   └── nodes/
│   │       ├── greeter.py       # Customer identification via structured output
│   │       ├── intent_router.py # LLM-based intent classification + routing
│   │       ├── order_lookup.py  # Order status lookup with tool calling
│   │       ├── return_refund.py # Multi-step return eligibility + processing
│   │       ├── hr_policy.py     # Policy Q&A (retrieve-then-generate pattern)
│   │       └── human_handoff.py # Conversation summary + escalation
│   └── tools/
│       └── db_tools.py      # LangChain @tool functions wrapping DB queries
├── static/
│   └── index.html           # Chat UI (single-file HTML + JS + CSS)
├── seed_data.py             # Database population script
├── requirements.txt         # Python dependencies
├── .env.example             # API key template
└── README.md                # This file
```

## LangGraph Concepts Demonstrated

| Concept | Where | Description |
|---------|-------|-------------|
| **StateGraph** | `graph_builder.py` | Graph where nodes share a typed state dict |
| **State & Reducers** | `state.py` | `add_messages` reducer appends messages instead of replacing |
| **Conditional Edges** | `graph_builder.py` | Route to different nodes based on state values |
| **Structured Output** | `greeter.py`, `intent_router.py` | LLM returns Pydantic models instead of raw text |
| **Tool Calling** | `db_tools.py`, `order_lookup.py` | Agents call predefined functions to interact with DB |
| **Checkpointer** | `graph_builder.py` | `MemorySaver` preserves state across HTTP requests |
| **Multi-Agent Routing** | `intent_router.py` | Router node classifies intent, routing function maps to specialist |
| **Human-in-the-Loop** | `human_handoff.py` | Escalation pattern with conversation summary |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves the chat UI |
| `POST` | `/chat` | Send a message (returns AI response + agent name) |
| `GET` | `/history/{thread_id}` | Get conversation history |
| `POST` | `/reset` | Reset conversation (new thread_id) |
| `GET` | `/docs` | Swagger UI (auto-generated) |

## Notes

- **Groq free tier**: ~30 requests/minute rate limit. If you hit it, wait a moment and retry.
- **MemorySaver**: Conversation state is in-memory only — lost on server restart. For production, use `SqliteSaver`.
- **No authentication**: This is a POC. Add auth before any real deployment.

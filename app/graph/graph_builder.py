"""
Graph Builder — constructs and compiles the LangGraph multi-agent StateGraph.

THIS IS THE HEART OF THE APPLICATION.

KEY LANGGRAPH CONCEPTS DEMONSTRATED HERE:
    1. StateGraph:       A graph where nodes share and update a common state dict
    2. Nodes:            Functions that process state and return updates
    3. Edges:            Direct connections between nodes (A always goes to B)
    4. Conditional Edges: Branching logic (A goes to B or C depending on state)
    5. Checkpointer:     Saves state between invocations (conversation memory)
    6. Entry/Finish:     Where the graph starts and ends

GRAPH ARCHITECTURE:
    ┌─────────┐     ┌──────────────┐     ┌──────────────┐
    │  START   │────▶│   Greeter    │────▶│ Intent Router│
    └─────────┘     │  (identify)  │     │ (classify)   │
                    └──────┬───────┘     └──────┬───────┘
                           │ not found           │
                           └──── loop ◀──────────┤
                                                 │ classified
                                    ┌────────────┼────────────┐────────────┐
                                    ▼            ▼            ▼            ▼
                             ┌────────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
                             │Order Lookup│ │Return/   │ │HR Policy │ │Human     │
                             │            │ │Refund    │ │          │ │Handoff   │
                             └─────┬──────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘
                                   │              │            │            │
                                   ▼              ▼            ▼            ▼
                             ┌──────────────────────────┐  ┌─────────┐
                             │ Back to Intent Router    │  │   END   │
                             │ (for follow-up questions)│  │         │
                             └──────────────────────────┘  └─────────┘
"""
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.graph.state import AgentState
from app.graph.nodes.greeter import greeter_node
from app.graph.nodes.intent_router import intent_router_node, route_by_intent
from app.graph.nodes.order_lookup import order_lookup_node
from app.graph.nodes.return_refund import return_refund_node
from app.graph.nodes.hr_policy import hr_policy_node
from app.graph.nodes.human_handoff import human_handoff_node


# ──────────────────────────────────────────────────────────────────────
# Helper nodes for simple responses (goodbye, general queries)
# ──────────────────────────────────────────────────────────────────────

def goodbye_node(state: AgentState) -> dict:
    """Farewell node — ends the conversation gracefully."""
    customer_name = state.get("customer_name", "")
    name_part = f", {customer_name}" if customer_name else ""
    return {
        "messages": [AIMessage(content=(
            f"👋 Thank you for contacting us{name_part}! "
            "Have a great day! If you need help in the future, don't hesitate to reach out. 😊"
        ))],
        "current_agent": "goodbye",
    }


def general_query_node(state: AgentState) -> dict:
    """Handles unclassified or general queries."""
    return {
        "messages": [AIMessage(content=(
            "I'm not quite sure what you need help with. I can assist you with:\n\n"
            "• 📦 **Order status** — \"What's my order status?\"\n"
            "• 🔄 **Returns & refunds** — \"I want to return order #1\"\n"
            "• 📋 **Store policies** — \"What's your return policy?\"\n"
            "• 👤 **Human agent** — \"Connect me to a human\"\n\n"
            "Could you please rephrase your question?"
        ))],
        "current_agent": "general_query",
    }


# ──────────────────────────────────────────────────────────────────────
# Routing functions used by conditional edges
# ──────────────────────────────────────────────────────────────────────

def route_after_greeter(state: AgentState) -> str:
    """
    Conditional routing after the greeter node.
    
    KEY CONCEPT — Conditional Edges:
        After the greeter runs, we check if a customer was identified.
        If yes → move to intent_router (the customer can now ask questions).
        If no → go to END (the greeter already asked them to try again;
                the next user message will re-enter at START → greeter).
    """
    customer_id = state.get("customer_id")
    print(f"\n🔀 route_after_greeter: customer_id={customer_id}")
    
    if customer_id:
        # Customer identified successfully → route to intent classification
        print(f"   ✅ Customer identified → routing to intent_router")
        return "intent_router"
    else:
        # Customer not found → end this turn (greeter already sent a retry message)
        print(f"   ❌ No customer identified → going to END")
        return END


# ──────────────────────────────────────────────────────────────────────
# Graph Construction — the main build function
# ──────────────────────────────────────────────────────────────────────

def build_graph():
    """
    Build and compile the multi-agent LangGraph StateGraph.

    KEY CONCEPT — Graph as Code:
        The entire agent routing logic is defined declaratively as a graph.
        This makes it easy to visualize, debug, and modify the flow.
        Compare this to traditional if/else chains — the graph approach is
        cleaner and more maintainable for complex multi-agent systems.
    
    Returns:
        A compiled LangGraph graph ready to be invoked with .invoke() or .stream()
    """
    # Step 1: Create the StateGraph with our state schema
    # AgentState defines what data flows between nodes
    graph = StateGraph(AgentState)

    # ──────────────────────────────────────────────────────────────
    # Step 2: Add nodes — each node is a function that processes state
    # ──────────────────────────────────────────────────────────────
    graph.add_node("greeter", greeter_node)              # Customer identification
    graph.add_node("intent_router", intent_router_node)  # Intent classification
    graph.add_node("order_lookup", order_lookup_node)     # Order status queries
    graph.add_node("return_refund", return_refund_node)   # Return/refund processing
    graph.add_node("hr_policy", hr_policy_node)           # Policy Q&A
    graph.add_node("human_handoff", human_handoff_node)   # Escalation to human
    graph.add_node("goodbye", goodbye_node)               # End conversation
    graph.add_node("general_query", general_query_node)   # Catch-all

    # ──────────────────────────────────────────────────────────────
    # Step 3: Define edges — how nodes connect to each other
    # ──────────────────────────────────────────────────────────────

    # START → greeter: Every conversation begins with the greeter
    graph.add_edge(START, "greeter")

    # greeter → (conditional): Route based on whether customer was identified
    # This is a CONDITIONAL EDGE — the next node depends on the state
    graph.add_conditional_edges(
        "greeter",                  # Source node
        route_after_greeter,        # Routing function
        {                           # Map of return values → node names
            "intent_router": "intent_router",
            END: END,
        }
    )

    # intent_router → (conditional): Route based on classified intent
    # This is the core routing logic of our multi-agent system
    graph.add_conditional_edges(
        "intent_router",            # Source node
        route_by_intent,            # Routing function (from intent_router.py)
        {                           # Map of intents → node names
            "order_lookup": "order_lookup",
            "return_refund": "return_refund",
            "hr_policy": "hr_policy",
            "human_handoff": "human_handoff",
            "goodbye": "goodbye",
            "general_query": "general_query",
        }
    )

    # After specialist agents respond, end the turn (user sends next message)
    # The conversation continues because the checkpointer preserves state,
    # and the next message re-enters at START → greeter (which skips if already identified)
    graph.add_edge("order_lookup", END)
    graph.add_edge("return_refund", END)
    graph.add_edge("hr_policy", END)
    graph.add_edge("human_handoff", END)
    graph.add_edge("goodbye", END)
    graph.add_edge("general_query", END)

    # ──────────────────────────────────────────────────────────────
    # Step 4: Compile the graph with a checkpointer for memory
    # ──────────────────────────────────────────────────────────────
    
    # KEY CONCEPT — Checkpointer:
    #   MemorySaver stores the state after each node execution.
    #   When the user sends a new message, LangGraph loads the previous state
    #   from the checkpointer using the thread_id. This is how the chatbot
    #   "remembers" the conversation across multiple HTTP requests.
    #
    #   MemorySaver is in-memory only (lost on restart). For production,
    #   use SqliteSaver or PostgresSaver for persistence.
    checkpointer = MemorySaver()
    compiled_graph = graph.compile(checkpointer=checkpointer)

    return compiled_graph

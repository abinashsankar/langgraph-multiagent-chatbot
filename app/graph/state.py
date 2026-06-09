"""
AgentState — the central state definition for our LangGraph multi-agent system.

KEY LANGGRAPH CONCEPT:
    State is a TypedDict that flows through every node in the graph.
    Each node reads from state, performs its work, and returns a partial update.
    LangGraph merges the update back into state automatically.

    The `Annotated[list, add_messages]` pattern uses a "reducer" function.
    Instead of replacing the messages list, `add_messages` *appends* new messages
    and deduplicates by message ID. This is how conversation history accumulates.
"""
from typing import Annotated, TypedDict, Optional
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """
    Shared state that all agent nodes can read and write to.
    Using total=False makes all fields optional with defaults.

    Fields:
        messages:       The full conversation history (human + AI messages).
                        Uses `add_messages` reducer to append rather than replace.
        customer_id:    The identified customer's DB ID (None until greeter finds them).
        customer_name:  The identified customer's name (for personalized responses).
        intent:         The classified user intent (set by intent_router node).
                        Values: "order_status", "return_refund", "hr_policy",
                                "human_handoff", "goodbye", "general_query"
        current_agent:  Name of the agent currently handling the request (for UI display).
    """
    # add_messages reducer: new messages are appended, not replaced
    messages: Annotated[list, add_messages]

    # Customer identification (set by greeter agent)
    customer_id: Optional[int]
    customer_name: str

    # Intent classification (set by intent_router agent)
    intent: Optional[str]

    # Tracks which agent is active (displayed in the chat UI)
    current_agent: str

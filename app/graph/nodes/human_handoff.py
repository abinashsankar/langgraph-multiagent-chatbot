"""
Human Handoff Agent — escalates the conversation to a human agent with a context summary.

KEY LANGGRAPH CONCEPT — Human-in-the-Loop:
    In production LangGraph apps, you'd use `interrupt()` to pause the graph
    and wait for a real human to take over. In this POC, we simulate the handoff
    by summarizing the conversation and providing a "ticket" for the human agent.

    The concept is important: not every customer query can be solved by AI.
    A well-designed multi-agent system knows when to escalate.
"""
from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.graph.state import AgentState


def human_handoff_node(state: AgentState) -> dict:
    """
    Human Handoff node — summarizes conversation and creates a handoff ticket.
    
    Flow:
    1. Use LLM to summarize the conversation so far
    2. Generate a handoff message with the summary for the human agent
    3. Tell the customer they'll be connected to a human

    KEY CONCEPT — Context Preservation:
        When handing off to a human, it's crucial to provide a summary of what
        has already been discussed. The human agent shouldn't ask the customer
        to repeat themselves. The LLM generates this summary automatically.
    """
    messages = state["messages"]
    customer_name = state.get("customer_name", "Customer")
    customer_id = state.get("customer_id", "Unknown")

    # Use LLM to summarize the conversation for the human agent
    llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0.3)

    summary_response = llm.invoke([
        SystemMessage(content=(
            "Summarize this customer service conversation in 2-3 bullet points. "
            "Focus on: who the customer is, what they need, and what has been attempted. "
            "This summary will be given to a human agent taking over the conversation."
        )),
        *messages,
    ])

    summary = summary_response.content

    return {
        "messages": [AIMessage(content=(
            f"🤝 **Connecting you to a human agent, {customer_name}!**\n\n"
            "I've prepared a summary of our conversation so the agent is up to speed:\n\n"
            f"---\n"
            f"**Handoff Ticket**\n"
            f"• Customer: {customer_name} (ID: #{customer_id})\n"
            f"• Summary: {summary}\n"
            f"---\n\n"
            "A human agent will be with you shortly. "
            "Thank you for your patience! 🙏\n\n"
            "*[In a real system, this would transfer to a live agent queue]*"
        ))],
        "current_agent": "human_handoff",
    }

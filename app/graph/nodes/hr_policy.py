"""
HR Policy Agent — answers questions about store policies using a retrieve-then-generate pattern.

KEY LANGGRAPH CONCEPT — RAG-like Pattern (Retrieve-then-Generate):
    This agent demonstrates a simplified RAG workflow:
    1. RETRIEVE: Fetch relevant policy text from the database
    2. GENERATE: Use the LLM to answer the user's question using the retrieved context

    This is simpler than full RAG (no embeddings/vector DB), but demonstrates
    the core concept: ground the LLM's response in real data to prevent hallucination.
"""
from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.graph.state import AgentState
from app.tools.db_tools import get_policy


# Map common keywords to policy types for better matching
POLICY_KEYWORDS = {
    "return": "return",
    "send back": "return",
    "refund": "refund",
    "money back": "refund",
    "reimburse": "refund",
    "ship": "shipping",
    "delivery": "shipping",
    "deliver": "shipping",
    "tracking": "shipping",
    "warranty": "warranty",
    "guarantee": "warranty",
    "defective": "warranty",
    "broken": "warranty",
}


def hr_policy_node(state: AgentState) -> dict:
    """
    HR Policy node — retrieves relevant policy and generates an answer.
    
    Flow:
    1. Detect which policy type the user is asking about
    2. Retrieve the policy text from the database
    3. Use the LLM to answer the specific question using the policy as context

    KEY CONCEPT — Grounded Responses:
        By providing the actual policy text to the LLM as context,
        we ensure the response is accurate and based on real data.
        Without this, the LLM might hallucinate policy details.
    """
    messages = state["messages"]
    last_message = messages[-1].content.lower() if messages else ""
    customer_name = state.get("customer_name", "Customer")

    # Step 1: Detect which policy the user is asking about
    detected_policy = None
    for keyword, policy_type in POLICY_KEYWORDS.items():
        if keyword in last_message:
            detected_policy = policy_type
            break

    # If we can't detect the policy type, fetch all policies
    if detected_policy:
        policy_text = get_policy.invoke({"policy_type": detected_policy})
    else:
        # Fetch all policies and let the LLM pick the relevant one
        all_policies = []
        for ptype in ["return", "refund", "shipping", "warranty"]:
            all_policies.append(get_policy.invoke({"policy_type": ptype}))
        policy_text = "\n\n".join(all_policies)

    # Step 2: Use LLM to generate a contextual answer
    llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0.3)

    response = llm.invoke([
        SystemMessage(content=(
            f"You are a helpful customer service agent. The customer's name is {customer_name}. "
            "Answer the customer's question using ONLY the policy information provided below. "
            "Do not make up any policy details. If the question isn't covered by the policies, "
            "say so and suggest connecting with a human agent.\n\n"
            f"STORE POLICIES:\n{policy_text}"
        )),
        *messages,
    ])

    return {
        "messages": [AIMessage(content=response.content)],
        "current_agent": "hr_policy",
    }

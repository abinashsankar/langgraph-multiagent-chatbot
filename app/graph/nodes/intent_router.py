"""
Intent Router Agent — classifies the user's intent to route to the right specialist agent.

KEY LANGGRAPH CONCEPT — Conditional Edges:
    After this node runs, LangGraph uses a routing function to decide which
    node to execute next. The routing function reads the `intent` field from
    state and returns the name of the next node. This is how we implement
    branching logic in the graph without if/else spaghetti code.
"""
import json
import re
from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.graph.state import AgentState


def simple_intent_detection(text: str) -> str:
    """
    Simple intent detection using keywords.
    Useful as a fallback when LLM fails.
    """
    text_lower = text.lower()
    
    goodbye_keywords = ["goodbye", "bye", "thanks for the help", "thank you", "that's all", "all set"]
    if any(keyword in text_lower for keyword in goodbye_keywords):
        return "goodbye"
    
    order_keywords = ["order", "status", "track", "delivery", "when will", "where is", "shipping"]
    if any(keyword in text_lower for keyword in order_keywords):
        return "order_status"
    
    return_keywords = ["return", "refund", "exchange", "send back", "wrong", "broken", "damaged"]
    if any(keyword in text_lower for keyword in return_keywords):
        return "return_refund"
    
    human_keywords = ["human", "agent", "talk to", "speak to", "person", "representative", "support team"]
    if any(keyword in text_lower for keyword in human_keywords):
        return "human_handoff"
    
    policy_keywords = ["policy", "policies", "return", "warranty", "shipping", "refund", "how long"]
    if any(keyword in text_lower for keyword in policy_keywords):
        return "hr_policy"
    
    return "general_query"


def intent_router_node(state: AgentState) -> dict:
    """
    Intent Router node — classifies user intent.
    
    This node doesn't generate a user-facing response. Instead, it sets the
    `intent` field in state, which LangGraph's conditional edge uses to route
    to the appropriate specialist agent.
    
    KEY CONCEPT — Router Nodes:
        Some nodes in a LangGraph graph don't produce output for the user.
        They exist solely to make routing decisions. The intent_router is
        a classic example: it reads the user's message, classifies it,
        and updates state so the graph knows where to go next.
    """
    messages = state["messages"]
    customer_name = state.get("customer_name", "Customer")
    last_message = messages[-1].content if messages else ""

    print(f"🎯 Intent Router: Processing message from {customer_name}")
    print(f"   Message: {last_message}")

    # First try simple keyword-based detection
    intent = simple_intent_detection(last_message)
    print(f"   Simple detection result: {intent}")
    
    # If simple detection returns general_query, try LLM
    if intent == "general_query":
        try:
            print(f"   Simple detection inconclusive, trying LLM...")
            llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)
            response = llm.invoke([
                SystemMessage(content=(
                    f"You are an intent classifier. The customer is {customer_name}.\n"
                    "Classify the message into ONE of these intents:\n"
                    "- 'order_status': checking order/delivery status\n"
                    "- 'return_refund': returns, refunds, exchanges\n"
                    "- 'hr_policy': store policies (return/refund/shipping/warranty)\n"
                    "- 'human_handoff': talk to a real person\n"
                    "- 'goodbye': ending conversation\n"
                    "- 'general_query': unclear or other\n\n"
                    "Respond with ONLY the intent name, nothing else."
                )),
                messages[-1],
            ])
            
            response_text = response.content.strip().lower().strip('"')
            print(f"   LLM response: {response_text}")
            valid_intents = ["order_status", "return_refund", "hr_policy", "human_handoff", "goodbye", "general_query"]
            if response_text in valid_intents:
                intent = response_text
                print(f"   LLM classification: {intent}")
        except Exception as e:
            print(f"   ❌ LLM error in intent_router: {e}")
            pass

    print(f"   Final intent: {intent}")
    return {
        "intent": intent,
        "current_agent": "intent_router",
    }


def route_by_intent(state: AgentState) -> str:
    """
    Routing function used by LangGraph's add_conditional_edges.
    
    KEY CONCEPT — Routing Functions:
        This function is NOT a node. It's a pure function that LangGraph calls
        after the intent_router node finishes. It reads state and returns a
        string matching one of the node names in the graph. LangGraph then
        executes that node next.
    
    Returns the name of the next node to execute based on the classified intent.
    """
    intent = state.get("intent", "general_query")

    # Map intents to node names in the graph
    intent_to_node = {
        "order_status": "order_lookup",
        "return_refund": "return_refund",
        "hr_policy": "hr_policy",
        "human_handoff": "human_handoff",
        "goodbye": "goodbye",
        "general_query": "general_query",
    }

    # Default to general_query if intent is unknown
    next_node = intent_to_node.get(intent, "general_query")
    print(f"\n🔀 route_by_intent: intent={intent} → routing to {next_node}")
    return next_node

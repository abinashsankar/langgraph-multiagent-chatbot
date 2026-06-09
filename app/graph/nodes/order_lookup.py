"""
Order Lookup Agent — retrieves and presents order information from the database.

KEY LANGGRAPH CONCEPT — Tool Calling:
    This node demonstrates the pattern of an agent calling tools (DB queries)
    to fetch data, then using the LLM to format a user-friendly response.
    The LLM doesn't access the DB directly — it calls our predefined tools.
"""
from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.graph.state import AgentState
from app.tools.db_tools import get_customer_orders, get_order_details


def order_lookup_node(state: AgentState) -> dict:
    """
    Order Lookup node — fetches orders from DB and formats a friendly response.
    
    Flow:
    1. Get the customer_id from state (set by greeter)
    2. Call get_customer_orders tool to fetch all orders
    3. Use the LLM to format the data into a readable response

    KEY CONCEPT — Separating Data Fetching from Response Generation:
        We don't let the LLM write SQL or access the DB directly.
        Instead, we fetch data with our tool functions (which are safe and controlled),
        then pass the data to the LLM to format a human-friendly response.
    """
    customer_id = state.get("customer_id")
    customer_name = state.get("customer_name", "Customer")
    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    if not customer_id:
        return {
            "messages": [AIMessage(content="I need to verify your identity first. Please provide your name and phone number.")],
            "current_agent": "order_lookup",
        }

    # Fetch orders from the database using our tool
    orders = get_customer_orders.invoke({"customer_id": customer_id})

    if not orders:
        return {
            "messages": [AIMessage(content=f"You don't have any orders yet, {customer_name}. Start shopping! 🛒")],
            "current_agent": "order_lookup",
        }

    # Check if the user is asking about a specific order
    # If they mention an order number, get detailed info for that order
    specific_order_detail = None
    for order in orders:
        if str(order["order_id"]) in last_message:
            specific_order_detail = get_order_details.invoke({"order_id": order["order_id"]})
            break

    # Use the LLM to format a friendly response with the order data
    llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0.3)

    order_data = specific_order_detail if specific_order_detail else orders
    response = llm.invoke([
        SystemMessage(content=(
            f"You are a helpful customer service agent. The customer's name is {customer_name}. "
            "Format the following order data into a clear, friendly response. "
            "Use emojis for status: 📦 pending, 🚚 shipped, ✅ delivered, ❌ cancelled, 🔄 returned. "
            "Include order ID, date, products, total amount, and status. "
            "If there's a delivery date, mention it. Keep the response concise but informative."
        )),
        AIMessage(content=f"Here is the order data to present:\n{order_data}"),
        messages[-1],  # Include the user's question for context
    ])

    return {
        "messages": [AIMessage(content=response.content)],
        "current_agent": "order_lookup",
    }

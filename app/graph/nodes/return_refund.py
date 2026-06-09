"""
Return/Refund Agent — handles return eligibility checks and creates return requests.

KEY LANGGRAPH CONCEPT — Multi-Step Agent Logic:
    This node demonstrates a more complex agent that:
    1. First checks if a return is eligible (30-day window, order status)
    2. If eligible, creates the return request in the database
    3. If not eligible, explains why and suggests alternatives
    
    This is a common pattern: validate → act → respond.
"""
from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.graph.state import AgentState
from app.tools.db_tools import (
    get_customer_orders,
    check_return_eligibility,
    create_return_request,
)


def return_refund_node(state: AgentState) -> dict:
    """
    Return/Refund node — processes return requests with eligibility validation.
    
    Flow:
    1. Parse which order the customer wants to return
    2. Check eligibility (30-day window, order status, existing returns)
    3. If eligible: create the return request and confirm
    4. If not eligible: explain why and provide alternatives

    KEY CONCEPT — Agent Decision Making:
        The LLM acts as a "brain" that interprets the user's request,
        while the tools act as "hands" that perform the actual operations.
        The agent coordinates between understanding intent and executing actions.
    """
    customer_id = state.get("customer_id")
    customer_name = state.get("customer_name", "Customer")
    messages = state["messages"]
    last_message = messages[-1].content if messages else ""

    if not customer_id:
        return {
            "messages": [AIMessage(content="I need to verify your identity first. Please provide your name and phone number.")],
            "current_agent": "return_refund",
        }

    # First, get the customer's orders so we can identify which one to return
    orders = get_customer_orders.invoke({"customer_id": customer_id})

    if not orders:
        return {
            "messages": [AIMessage(content=f"You don't have any orders to return, {customer_name}.")],
            "current_agent": "return_refund",
        }

    # Use LLM to extract the order ID from the user's message
    llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)

    # Try to find an order ID mentioned in the message
    order_id = None
    for order in orders:
        if str(order["order_id"]) in last_message:
            order_id = order["order_id"]
            break

    # If no specific order mentioned, show their orders and ask which one
    if order_id is None:
        order_list = "\n".join(
            f"  • **Order #{o['order_id']}** — {o['products']} (${o['total_amount']:.2f}, {o['status']})"
            for o in orders
        )
        return {
            "messages": [AIMessage(content=(
                f"I can help you with a return, {customer_name}! 🔄\n\n"
                f"Here are your orders:\n{order_list}\n\n"
                "Which order would you like to return? Please mention the **order number**."
            ))],
            "current_agent": "return_refund",
        }

    # Check return eligibility using our tool
    eligibility = check_return_eligibility.invoke({"order_id": order_id})

    if eligibility["eligible"]:
        # Create the return request
        # Use LLM to extract a reason from the user's message
        reason_response = llm.invoke([
            SystemMessage(content=(
                "Extract the return reason from the customer's message. "
                "If no specific reason is given, use 'Customer requested return'. "
                "Return ONLY the reason text, nothing else."
            )),
            messages[-1],
        ])
        reason = reason_response.content.strip()

        # Create the return in the database
        result = create_return_request.invoke({
            "order_id": order_id,
            "customer_id": customer_id,
            "reason": reason,
        })

        return {
            "messages": [AIMessage(content=(
                f"✅ **Return Request Created!**\n\n"
                f"• Return ID: **#{result['return_id']}**\n"
                f"• Order: **#{order_id}**\n"
                f"• Reason: {reason}\n\n"
                f"{result['message']}\n\n"
                "Is there anything else I can help you with?"
            ))],
            "current_agent": "return_refund",
        }
    else:
        # Not eligible — explain why
        return {
            "messages": [AIMessage(content=(
                f"⚠️ **Return Not Eligible**\n\n"
                f"Order #{order_id} cannot be returned:\n"
                f"• {eligibility['reason']}\n\n"
                "**Alternatives:**\n"
                "• 📋 Check our return policy for exceptions\n"
                "• 👤 Connect with a human agent for special cases\n"
                "• 📧 Contact warranty support if the item is defective\n\n"
                "Would you like to try any of these options?"
            ))],
            "current_agent": "return_refund",
        }

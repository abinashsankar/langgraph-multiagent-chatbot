"""
Greeter Agent — identifies the customer by name and phone number.

KEY LANGGRAPH CONCEPT — Structured Output:
    We use the LLM's JSON output to extract structured data
    (name, phone) from free-form user text.
"""
import json
import re
from langchain_core.messages import AIMessage, SystemMessage
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.graph.state import AgentState
from app.tools.db_tools import lookup_customer


def extract_name_phone_simple(text: str) -> tuple[str | None, str | None]:
    """
    Simple extraction of name and phone from user text.
    Looks for patterns like:
    - "My name is John Doe, phone 555-0101"
    - "John Doe 555-0101"
    - Name followed by phone pattern
    """
    # Pattern for phone: XXX-XXXX or (XXX) XXX-XXXX or 10 digits
    phone_pattern = r'\b\d{3}-\d{4}\b|\b\(\d{3}\)\s*\d{3}-\d{4}\b|\b\d{10}\b'
    phone_match = re.search(phone_pattern, text)
    phone = phone_match.group() if phone_match else None
    
    # Extract name - look for text after "name is" or "I'm" or "I am"
    name = None
    name_patterns = [
        r"(?:my name is|name is)\s+([A-Za-z\s]+?)(?:,|phone|\.|$)",
        r"(?:I'm|I am)\s+([A-Za-z\s]+?)(?:,|phone|\.|$)",
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            name = match.group(1).strip()
            break
    
    return name, phone


def greeter_node(state: AgentState) -> dict:
    """
    Greeter node — the entry point of our multi-agent graph.
    
    This node:
    1. Checks if the customer is already identified (from a previous turn)
    2. If not, uses the LLM to extract name + phone from the user's message
    3. Looks up the customer in the database
    4. Updates state with customer_id and customer_name if found

    KEY CONCEPT — Node Return Value:
        Each node returns a dict that is a *partial update* to the state.
        LangGraph merges this into the full state. We don't need to return
        the entire state — just the fields we want to change.
    """
    # If customer is already identified from a previous message, skip identification
    if state.get("customer_id"):
        print(f"✅ Greeter: Customer already identified (ID: {state.get('customer_id')}). Skipping greeter.")
        return {"current_agent": "greeter"}

    print("🟢 Greeter: Starting identification process...")
    
    messages = state["messages"]
    last_message = messages[-1].content if messages else ""
    print(f"   Last message: {last_message}")

    # First try simple regex extraction
    name, phone = extract_name_phone_simple(last_message)
    print(f"   Regex extraction: name={name}, phone={phone}")
    
    # If simple extraction fails, use LLM
    if not name or not phone:
        print(f"   Regex failed, trying LLM...")
        try:
            llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0)
            response = llm.invoke([
                SystemMessage(content=(
                    "Extract the customer's name and phone number from the message.\n"
                    "Respond with ONLY valid JSON in this exact format (no markdown, no code blocks):\n"
                    '{"name": "John Doe", "phone": "555-0101"}\n'
                    "If you cannot extract both, return: {\"name\": null, \"phone\": null}"
                )),
                messages[-1],
            ])

            # Parse JSON response more robustly
            response_text = response.content.strip()
            print(f"   LLM response: {response_text}")
            
            # Remove markdown code blocks if present
            response_text = re.sub(r'```json\s*', '', response_text)
            response_text = re.sub(r'```\s*', '', response_text)
            response_text = response_text.strip()
            
            # Extract JSON object
            json_match = re.search(r'\{.*?\}', response_text, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                name = parsed.get("name")
                phone = parsed.get("phone")
                print(f"   LLM extraction: name={name}, phone={phone}")
        except Exception as e:
            print(f"   ❌ LLM error: {e}")
            pass

    # If we still couldn't extract both name and phone, ask the user to provide them
    if not name or not phone:
        print(f"   ❌ Could not extract name and phone. Asking user to provide.")
        return {
            "messages": [AIMessage(content=(
                "👋 Welcome to our Customer Care! I'm here to help you.\n\n"
                "To get started, could you please provide your **name** and **phone number**?\n\n"
                "For example: *My name is John Doe, phone 555-0101*"
            ))],
            "current_agent": "greeter",
        }

    print(f"   Looking up customer: name={name}, phone={phone}")
    # Look up the customer in the database using our tool
    result = lookup_customer.invoke({"name": name, "phone": phone})
    print(f"   Lookup result: {result}")

    if result["found"]:
        # Customer found — update state and greet them
        print(f"   ✅ Customer found! ID={result['customer_id']}, Name={result['name']}")
        return {
            "messages": [AIMessage(content=(
                f"✅ Welcome back, **{result['name']}**! I found your account.\n\n"
                "How can I help you today? I can assist with:\n"
                "• 📦 **Order status** — check your orders\n"
                "• 🔄 **Returns & refunds** — initiate a return\n"
                "• 📋 **Store policies** — return, refund, shipping, warranty info\n"
                "• 👤 **Talk to a human** — connect with a live agent\n\n"
                "Just tell me what you need!"
            ))],
            "customer_id": result["customer_id"],
            "customer_name": result["name"],
            "current_agent": "greeter",
        }
    else:
        # Customer not found — ask them to try again
        print(f"   ❌ Customer not found with name={name}, phone={phone}")
        return {
            "messages": [AIMessage(content=(
                "❌ I couldn't find an account with that name and phone number.\n\n"
                "Please double-check and try again. "
                "Make sure to use the phone number registered with your account.\n\n"
                "Example: *My name is John Doe, phone 555-0101*"
            ))],
            "current_agent": "greeter",
        }

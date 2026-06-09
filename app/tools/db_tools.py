"""
Database tools — LangChain @tool functions that wrap SQLite queries.

KEY LANGGRAPH CONCEPT:
    Tools are functions that agents can call to interact with external systems.
    We decorate them with @tool so LangChain can:
    1. Auto-generate a JSON schema for the LLM (so it knows what arguments to pass)
    2. Execute the function when the LLM decides to call it
    
    In this POC, our tools query the SQLite database to fetch customer data,
    orders, return eligibility, and store policies.
"""
from datetime import datetime, timedelta
from langchain_core.tools import tool
from app.database import get_connection
from app.config import RETURN_WINDOW_DAYS


@tool
def lookup_customer(name: str, phone: str) -> dict:
    """Look up a customer by their name and phone number.
    Returns customer info if found, or an error message if not found.
    """
    conn = get_connection()
    cursor = conn.cursor()
    # Use LIKE for flexible matching (case-insensitive partial match)
    cursor.execute(
        "SELECT * FROM customers WHERE LOWER(name) LIKE LOWER(?) AND phone = ?",
        (f"%{name}%", phone)
    )
    row = cursor.fetchone()
    conn.close()

    if row:
        return {
            "found": True,
            "customer_id": row["customer_id"],
            "name": row["name"],
            "phone": row["phone"],
            "email": row["email"],
        }
    return {"found": False, "message": "No customer found with that name and phone number."}


@tool
def get_customer_orders(customer_id: int) -> list[dict]:
    """Get all orders for a specific customer. Returns a list of orders with their details."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT o.order_id, o.order_date, o.total_amount, o.status, o.delivery_date,
                  GROUP_CONCAT(oi.product_name, ', ') as products
           FROM orders o
           LEFT JOIN order_items oi ON o.order_id = oi.order_id
           WHERE o.customer_id = ?
           GROUP BY o.order_id
           ORDER BY o.order_date DESC""",
        (customer_id,)
    )
    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "order_id": row["order_id"],
            "order_date": row["order_date"],
            "total_amount": row["total_amount"],
            "status": row["status"],
            "delivery_date": row["delivery_date"],
            "products": row["products"],
        }
        for row in rows
    ]


@tool
def get_order_details(order_id: int) -> dict:
    """Get detailed information about a specific order, including all items."""
    conn = get_connection()
    cursor = conn.cursor()

    # Fetch order header
    cursor.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
    order = cursor.fetchone()
    if not order:
        conn.close()
        return {"found": False, "message": f"Order #{order_id} not found."}

    # Fetch order items
    cursor.execute("SELECT * FROM order_items WHERE order_id = ?", (order_id,))
    items = cursor.fetchall()
    conn.close()

    return {
        "found": True,
        "order_id": order["order_id"],
        "customer_id": order["customer_id"],
        "order_date": order["order_date"],
        "total_amount": order["total_amount"],
        "status": order["status"],
        "delivery_date": order["delivery_date"],
        "items": [
            {
                "product_name": item["product_name"],
                "quantity": item["quantity"],
                "unit_price": item["unit_price"],
            }
            for item in items
        ],
    }


@tool
def check_return_eligibility(order_id: int) -> dict:
    """Check if an order is eligible for return based on the return window policy."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,))
    order = cursor.fetchone()
    if not order:
        conn.close()
        return {"eligible": False, "reason": f"Order #{order_id} not found."}

    # Only delivered orders can be returned
    if order["status"] != "delivered":
        conn.close()
        return {
            "eligible": False,
            "reason": f"Order #{order_id} has status '{order['status']}'. Only delivered orders can be returned."
        }

    # Check if within the return window (30 days from delivery)
    if order["delivery_date"]:
        delivery_date = datetime.strptime(order["delivery_date"], "%Y-%m-%d")
        days_since_delivery = (datetime.now() - delivery_date).days

        if days_since_delivery > RETURN_WINDOW_DAYS:
            conn.close()
            return {
                "eligible": False,
                "reason": f"Order #{order_id} was delivered {days_since_delivery} days ago. "
                          f"Our return window is {RETURN_WINDOW_DAYS} days.",
                "delivery_date": order["delivery_date"],
                "days_since_delivery": days_since_delivery,
            }

    # Check if a return already exists for this order
    cursor.execute("SELECT * FROM returns WHERE order_id = ?", (order_id,))
    existing_return = cursor.fetchone()
    conn.close()

    if existing_return:
        return {
            "eligible": False,
            "reason": f"A return request already exists for order #{order_id} (status: {existing_return['status']})."
        }

    return {
        "eligible": True,
        "order_id": order_id,
        "message": f"Order #{order_id} is eligible for return.",
        "delivery_date": order["delivery_date"],
    }


@tool
def create_return_request(order_id: int, customer_id: int, reason: str) -> dict:
    """Create a return request for an order. Only call this after confirming eligibility."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO returns (order_id, customer_id, reason, status) VALUES (?, ?, ?, 'requested')",
        (order_id, customer_id, reason)
    )
    conn.commit()
    return_id = cursor.lastrowid
    conn.close()

    return {
        "success": True,
        "return_id": return_id,
        "message": f"Return request #{return_id} created for order #{order_id}. "
                   "Our team will review it within 1-2 business days."
    }


@tool
def get_policy(policy_type: str) -> str:
    """Fetch a store policy by type. Types: 'return', 'refund', 'shipping', 'warranty'."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT title, content FROM policies WHERE policy_type = ?",
        (policy_type,)
    )
    row = cursor.fetchone()
    conn.close()

    if row:
        return f"**{row['title']}**\n{row['content']}"
    return f"No policy found for type '{policy_type}'. Available types: return, refund, shipping, warranty."

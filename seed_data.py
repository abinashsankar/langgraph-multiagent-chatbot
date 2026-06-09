"""
Seed script — populates the SQLite database with sample data for demo purposes.
Run this once before starting the server: python seed_data.py

Includes:
- 5 customers with varied profiles
- 10 orders (some delivered, some in-transit, one cancelled)
- Order items for each order
- 2 return requests (one approved, one pending)
- 4 store policies (return, refund, shipping, warranty)
"""
import sqlite3
import sys
import os

# Add project root to path so we can import app modules
sys.path.insert(0, os.path.dirname(__file__))

from app.database import init_db, get_connection, is_db_seeded


def seed_customers(cursor):
    """Insert 5 sample customers."""
    customers = [
        ("John Doe", "555-0101", "john.doe@email.com"),
        ("Jane Smith", "555-0102", "jane.smith@email.com"),
        ("Bob Wilson", "555-0103", "bob.wilson@email.com"),
        ("Alice Brown", "555-0104", "alice.brown@email.com"),
        ("Charlie Davis", "555-0105", "charlie.davis@email.com"),
    ]
    cursor.executemany(
        "INSERT INTO customers (name, phone, email) VALUES (?, ?, ?)",
        customers
    )
    print(f"  ✓ Inserted {len(customers)} customers")


def seed_orders(cursor):
    """
    Insert 10 orders with varied statuses and dates.
    Some are within the 30-day return window, some are outside it.
    """
    orders = [
        # (customer_id, order_date, total_amount, status, delivery_date)
        # John Doe's orders — one recent (returnable), one old
        (1, "2026-06-01", 129.99, "delivered", "2026-06-04"),
        (1, "2026-04-15", 59.99, "delivered", "2026-04-20"),
        # Jane Smith's orders — one in transit, one delivered
        (2, "2026-06-07", 249.99, "shipped", None),
        (2, "2026-05-20", 89.50, "delivered", "2026-05-25"),
        # Bob Wilson's orders — one cancelled, one delivered
        (3, "2026-06-05", 199.00, "cancelled", None),
        (3, "2026-05-10", 45.00, "delivered", "2026-05-14"),
        # Alice Brown's orders — two delivered
        (4, "2026-06-03", 350.00, "delivered", "2026-06-06"),
        (4, "2026-03-01", 75.00, "delivered", "2026-03-05"),
        # Charlie Davis's orders — one pending, one delivered
        (5, "2026-06-08", 150.00, "pending", None),
        (5, "2026-05-30", 99.99, "delivered", "2026-06-02"),
    ]
    cursor.executemany(
        "INSERT INTO orders (customer_id, order_date, total_amount, status, delivery_date) VALUES (?, ?, ?, ?, ?)",
        orders
    )
    print(f"  ✓ Inserted {len(orders)} orders")


def seed_order_items(cursor):
    """Insert items for each order."""
    items = [
        # Order 1 — John's recent order
        (1, "Wireless Headphones", 1, 79.99),
        (1, "Phone Case", 1, 29.99),
        (1, "Screen Protector", 1, 20.01),
        # Order 2 — John's old order
        (2, "USB-C Cable Pack", 2, 14.99),
        (2, "Laptop Stand", 1, 30.01),
        # Order 3 — Jane's shipped order
        (3, "Smart Watch", 1, 249.99),
        # Order 4 — Jane's delivered order
        (4, "Bluetooth Speaker", 1, 89.50),
        # Order 5 — Bob's cancelled order
        (5, "Gaming Mouse", 1, 79.00),
        (5, "Mouse Pad XL", 1, 30.00),
        (5, "Keyboard", 1, 90.00),
        # Order 6 — Bob's delivered order
        (6, "HDMI Cable", 1, 15.00),
        (6, "USB Hub", 1, 30.00),
        # Order 7 — Alice's recent order
        (7, "Tablet Pro 11", 1, 350.00),
        # Order 8 — Alice's old order
        (8, "Earbuds", 1, 45.00),
        (8, "Charging Pad", 1, 30.00),
        # Order 9 — Charlie's pending order
        (9, "Portable Monitor", 1, 150.00),
        # Order 10 — Charlie's delivered order
        (10, "Webcam HD", 1, 59.99),
        (10, "Ring Light", 1, 40.00),
    ]
    cursor.executemany(
        "INSERT INTO order_items (order_id, product_name, quantity, unit_price) VALUES (?, ?, ?, ?)",
        items
    )
    print(f"  ✓ Inserted {len(items)} order items")


def seed_returns(cursor):
    """Insert 2 sample return requests."""
    returns = [
        # Alice returned her old earbuds order — approved (outside window but goodwill)
        (8, 4, "Product not as described", "approved", "2026-03-15", "2026-03-18"),
        # Charlie wants to return webcam — still pending
        (10, 5, "Changed my mind", "requested", "2026-06-08", None),
    ]
    cursor.executemany(
        "INSERT INTO returns (order_id, customer_id, reason, status, requested_at, resolved_at) VALUES (?, ?, ?, ?, ?, ?)",
        returns
    )
    print(f"  ✓ Inserted {len(returns)} return requests")


def seed_policies(cursor):
    """Insert store policies that the HR Policy agent can reference."""
    policies = [
        (
            "return",
            "Return Policy",
            "Items can be returned within 30 days of delivery for a full refund. "
            "Products must be in original packaging and unused condition. "
            "Electronics must include all original accessories. "
            "To initiate a return, contact our customer service with your order number. "
            "Return shipping is free for defective items. For change-of-mind returns, "
            "a $5.99 return shipping fee applies."
        ),
        (
            "refund",
            "Refund Policy",
            "Refunds are processed within 5-7 business days after we receive the returned item. "
            "Refunds are issued to the original payment method. "
            "Orders cancelled before shipping receive an immediate full refund. "
            "Partial refunds may be issued for items returned in opened but unused condition. "
            "Gift card purchases are non-refundable."
        ),
        (
            "shipping",
            "Shipping Policy",
            "Standard shipping (5-7 business days) is free on orders over $50. "
            "Express shipping (2-3 business days) is available for $9.99. "
            "Next-day delivery is available for $19.99 in select areas. "
            "Orders are processed within 1-2 business days. "
            "Tracking information is sent via email once the order ships."
        ),
        (
            "warranty",
            "Warranty Policy",
            "All electronics come with a 1-year manufacturer warranty. "
            "Extended warranty (2 additional years) can be purchased for 15% of the product price. "
            "Warranty covers manufacturing defects but not accidental damage. "
            "To claim warranty, provide proof of purchase and describe the issue. "
            "Warranty replacements are shipped within 3-5 business days."
        ),
    ]
    cursor.executemany(
        "INSERT INTO policies (policy_type, title, content) VALUES (?, ?, ?)",
        policies
    )
    print(f"  ✓ Inserted {len(policies)} policies")


def seed_database():
    """Main seed function — creates tables and inserts all sample data."""
    print("🔧 Initializing database...")
    init_db()

    if is_db_seeded():
        print("⚠️  Database already has data. Skipping seed.")
        print("   To re-seed, delete ecommerce.db and run again.")
        return

    print("🌱 Seeding database with sample data...")
    conn = get_connection()
    cursor = conn.cursor()

    try:
        seed_customers(cursor)
        seed_orders(cursor)
        seed_order_items(cursor)
        seed_returns(cursor)
        seed_policies(cursor)
        conn.commit()
        print("✅ Database seeded successfully!")
        print("\nSample customers for testing:")
        print("  - John Doe, phone: 555-0101")
        print("  - Jane Smith, phone: 555-0102")
        print("  - Bob Wilson, phone: 555-0103")
        print("  - Alice Brown, phone: 555-0104")
        print("  - Charlie Davis, phone: 555-0105")
    except Exception as e:
        conn.rollback()
        print(f"❌ Error seeding database: {e}")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    seed_database()

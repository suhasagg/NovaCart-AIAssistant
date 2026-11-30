"""
Agent Tools — the concrete actions agents can take.

Product Discovery (1 tool):
  • search_product_catalog  – RAG semantic search

Sales Support (2 tools):
  • get_order_status        – order lookup by ID or email
  • escalate_to_human       – demo ticket in an in-memory queue
"""

from __future__ import annotations

import random
import time

from langchain_core.tools import tool

from src.data import ESCALATION_QUEUE
from src.config import get_logger
from src.data import ORDER_DATABASE
from src.rag import product_vectorstore

logger = get_logger("tools")


# ── helpers ──────────────────────────────────────────────────

def normalise_order_id(raw: str) -> str:
    """Accept 'ORD101', 'ORD-101', 'ord-101', or just '101' → 'ORD101'."""
    upper = raw.upper().strip()
    clean = upper.replace("ORD-", "").replace("ORD", "").strip()
    return f"ORD{clean}"


def lookup_order_by_email(email: str) -> dict | None:
    """Find the first order matching a customer email."""
    email_lower = email.lower().strip()
    for oid, order in ORDER_DATABASE.items():
        if order["customer_email"].lower() == email_lower:
            return {"order_id": oid, **order}
    return None


# ═══════════════════════════════════════════════════════════
#  PRODUCT DISCOVERY TOOL
# ═══════════════════════════════════════════════════════════

@tool
def search_product_catalog(query: str) -> str:
    """Search the NovaCart product catalog using semantic search (RAG).

    Args:
        query: natural-language search, e.g. "wireless headphones under 5000"
    """
    logger.info("search_product_catalog  query=%r", query)
    try:
        docs = product_vectorstore.similarity_search(query, k=3)
        if not docs:
            return "No products found matching your query."
        results = "Found the following products:\n\n"
        for i, doc in enumerate(docs, 1):
            results += f"Product {i}:\n{doc.page_content}\n\n"
        return results
    except Exception as exc:
        logger.exception("Catalog search failed")
        return f"Error searching catalog: {exc}"


# ═══════════════════════════════════════════════════════════
#  SALES SUPPORT TOOLS
# ═══════════════════════════════════════════════════════════

@tool
def get_order_status(identifier: str) -> str:
    """Look up the current status of a customer order in the demo database.

    Args:
        identifier: an order ID (e.g. "ORD101") OR a customer email address
    """
    # Demo lookup is not authentication; never connect to real orders as-is.
    if "@" in identifier:
        match = lookup_order_by_email(identifier)
        if match:
            oid = match["order_id"]
            order = {k: v for k, v in match.items() if k != "order_id"}
        else:
            return "No order found for that email."
    else:
        oid = normalise_order_id(identifier)
        order = ORDER_DATABASE.get(oid)
        if not order:
            return f"Order {oid} not found. Please verify the order ID."

    info = (
        f"Order {oid}:\n"
        f"  Product  : {order['product']}\n"
        f"  Price    : ₹{order['price']:,}\n"
        f"  Status   : {order['status']}\n"
        f"  Ordered  : {order['order_date']}\n"
        f"  ETA      : {order['estimated_delivery']}"
    )
    if order.get("delay_reason"):
        info += f"\n  Delay    : {order['delay_reason']}"
    return info


@tool
def escalate_to_human(order_id: str, issue_summary: str, priority: str = "normal") -> str:
    """Create a demo escalation ticket in an in-memory queue. No email is sent.

    Args:
        order_id:      the related order (e.g. "ORD101")
        issue_summary: brief description of the problem
        priority:      low | normal | high | urgent
    """
    order_id = normalise_order_id(order_id)
    logger.info("escalate_to_human  order_id=%s  priority=%s", order_id, priority)
    order = ORDER_DATABASE.get(order_id)
    if not order:
        return "Order not found; no escalation created."
    # Idempotent within this demo process for the same order and exact issue.
    existing = next((r for r in ESCALATION_QUEUE if r["order_id"] == order_id and r["issue_summary"] == issue_summary and r["status"] == "open"), None)
    if existing:
        return f"Existing demo escalation ticket: {existing['ticket_id']}. No email sent."
    ticket_id = f"ESC-{random.randint(10000, 99999)}"
    ESCALATION_QUEUE.append({
        "ticket_id": ticket_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "customer_name": order["customer_name"],
        "customer_email": order["customer_email"],
        "order_id": order_id,
        "issue_summary": issue_summary,
        "priority": priority,
        "status": "open",
    })

    response_times = {"urgent": "1 hour", "high": "4 hours", "normal": "24 hours", "low": "48 hours"}
    return (
        f"Demo escalation ticket created.\n"
        f"  Ticket   : {ticket_id}\n"
        f"  Priority : {priority.upper()}\n"
        f"  Target response time (demo): {response_times.get(priority, '24 hours')}\n"
        "In-memory demo queue only; no email was sent and no real follow-up is guaranteed."
    )

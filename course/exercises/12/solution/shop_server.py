"""A small shop server for lesson 12, written with the `mcp` package.

An MCP server (Model Context Protocol, a standard way to offer tools to any agent) is a program that lists tools and runs them
when a client asks. This one is started by your code as a child process and talks over its standard input and output, which
is called the stdio transport (a transport is the channel that carries the messages). Nothing here uses the network.

Never `print` in this file: standard output is the channel itself, and the client cannot read text that is not a message.
Anything you want to log goes to standard error.

You can run it by hand with `python shop_server.py`. It then waits for messages and prints nothing; stop it with Ctrl+C.
"""

from typing import Annotated

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

# The shop's orders: the item, its price in pence (hundredths of a pound) and how many days ago it was delivered (`None` while
# it is still on its way). The ids and items are made up. This server's list is its own, so it does not import lesson 11's.
ORDERS = {
    "ord-1001": {"item": "mug", "price_pence": 850, "delivered_days_ago": 12},
    "ord-1002": {"item": "kettle", "price_pence": 2499, "delivered_days_ago": None},
    "ord-1003": {"item": "lamp", "price_pence": 3200, "delivered_days_ago": 45},
}

# Orders that this server process has cancelled. It lives in memory and starts empty each time the server starts.
cancelled: set[str] = set()

OrderId = Annotated[str, Field(description="The order number, for example ord-1001.")]

# `log_level="WARNING"` keeps the server's own progress messages (one for every request) off the learner's screen.
mcp = FastMCP("shop", log_level="WARNING")


def _find(order_id: str) -> dict:
    """Return the order, or raise an error that names the orders that exist, so that a model can correct itself."""
    try:
        return ORDERS[order_id]
    except KeyError:
        raise ValueError(f"Unknown order {order_id!r}. Known orders: {', '.join(ORDERS)}.") from None


# `readOnlyHint` and `destructiveHint` are hints: the server says what a tool does. A client may show them, but nothing
# enforces them, so they are a claim, not a guarantee.
@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def lookup_order(order_id: OrderId) -> str:
    """Look up an order and say what it contains and what it cost."""
    order = _find(order_id)
    return f"Order {order_id}: 1 {order['item']}, £{order['price_pence'] / 100:.2f}."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
def delivery_status(order_id: OrderId) -> str:
    """Say where an order is: delivered, and how long ago, or still on its way."""
    order = _find(order_id)
    days = order["delivered_days_ago"]
    if order_id in cancelled:
        return f"Order {order_id} is cancelled."
    if days is None:
        return f"Order {order_id} has shipped and is on its way."
    return f"Order {order_id} was delivered {days} days ago."


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
def cancel_order(order_id: OrderId) -> str:
    """Cancel an order that has not been delivered. This cannot be undone."""
    order = _find(order_id)
    if order["delivered_days_ago"] is not None:
        raise ValueError(f"Order {order_id} has been delivered, so it cannot be cancelled.")
    cancelled.add(order_id)
    return f"Order {order_id} is cancelled."


if __name__ == "__main__":
    mcp.run("stdio")

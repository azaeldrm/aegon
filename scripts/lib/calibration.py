from __future__ import annotations

from typing import Any


def split_passes(sizes: dict[str, int], limit: int) -> list[list[str]]:
    passes: list[list[str]] = []
    used = limit + 1
    for key, size in sizes.items():
        if used + size > limit:
            passes.append([])
            used = 0
        passes[-1].append(key)
        used += size
    return passes


def _tool(name: str, description: str, **params: str) -> dict[str, Any]:
    props = {k: {"type": "string", "description": v} for k, v in params.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)[:1]},
        },
    }


TOOLS = [
    _tool("get_weather", "Get the current weather for a city.", city="City name", units="metric or imperial"),
    _tool("web_search", "Search the web and return the top results.", query="What to search for", site="Limit to one site"),
    _tool("read_file", "Read a text file from the project.", path="File path", start_line="First line"),
    _tool("create_event", "Add an event to the calendar.", title="Event title", date="YYYY-MM-DD", time="HH:MM"),
    _tool("convert_currency", "Convert an amount between currencies.", amount="Amount", from_code="Source code", to_code="Target code"),
    _tool("list_orders", "List a customer's recent orders.", customer_id="Customer number"),
    _tool("send_message", "Send a short message to a contact.", to="Contact name", text="Message"),
]
TOOL_CHATS = [
    ("What's the weather in Oslo right now?", 0, {"city": "Oslo"}),
    ("Find recent articles about tidal power.", 1, {"query": "tidal power recent articles"}),
    ("Open src/main.rs and tell me what it does.", 2, {"path": "src/main.rs"}),
    ("Put a dentist visit on 4 May at 9.", 3, {"title": "Dentist", "date": "2027-05-04", "time": "09:00"}),
    ("How much is 250 euros in yen?", 4, {"amount": "250", "from_code": "EUR", "to_code": "JPY"}),
    ("What did customer 8841 buy lately?", 5, {"customer_id": "8841"}),
    ("Tell Priya I'm running ten minutes late.", 6, {"to": "Priya", "text": "I'm running ten minutes late."}),
    ("Is it raining in Lima, and should I take a coat?", 0, {"city": "Lima"}),
    ("Look up who designed the Sydney Opera House.", 1, {"query": "Sydney Opera House architect"}),
    ("Check config/app.toml for the port number.", 2, {"path": "config/app.toml"}),
]
SYSTEM_PROMPTS = [
    "You are a helpful assistant. Use the tools when they help; never guess facts you can look up.",
    "You are an assistant inside a phone app. Look things up with a tool before you answer, and keep answers short.",
    "You help a small support team. Call one tool at a time. If a tool returns nothing, say so plainly.",
]
TOOL_RESULTS = ["12 degrees, light rain", "3 results found", "port = 8080", "done", "41,250"]

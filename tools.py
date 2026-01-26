from langchain_core.tools import tool
from datetime import datetime

@tool
def calculator(expression: str) -> str:
    """
    Useful for math calculations.
    Example input: "12500000 * 0.18"
    """
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def current_date(_: str = "") -> str:
    """Returns today's date"""
    return datetime.now().strftime("%Y-%m-%d")

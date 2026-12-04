from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "openai/gpt-oss-20b"

# ---------- Tools (Langchain @tool decorator) ----------

@tool
def get_product_price(product_name: str) -> float:
    """Get a product's price.

    Supported product names are laptop, headphone, and keyboard. Use the
    category name the user mentions; do not ask for a brand or model.
    """
    print(f"  >> Getting price for product: {product_name}")
    prices = {
        "laptop": 1299.99,
        "headphone": 149.95,
        "keyboard": 89.50
    }
    return prices.get(product_name.lower(), 0.0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final discounted price.
    Available tiers: bronze (5%), silver (12%), gold (23%)"""
    print(f"  >> Applying discount: {discount_tier}% to price: {price}")
    discount_percentages = {
        "bronze": 5,
        "silver": 12,
        "gold": 23
    }
    discount = discount_percentages.get(discount_tier.lower(), 0)
    return round(price * (1 - discount / 100), 2)

# ---------- Agent Loop ----------

@traceable(name="Langchain Agent Loop")
def run_agent(question: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}
    
    chat_model = init_chat_model(f"{MODEL}", model_provider="groq", temperature=0.0)
    llm_with_tools = chat_model.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages = [   
        SystemMessage(content=(
            "You are a helpful shopping assistant. The product catalog supports "
            "laptop, headphone, and keyboard.\n\n"
            "STRICT RULES - you must follow these exactly:\n"
            "1. NEVER guess or assume any product price. If the user mentions a "
            "supported product category, call get_product_price with that category "
            "as product_name; do not ask for a brand or model.\n"
            "2. Only call apply_discount after obtaining the price from "
            "get_product_price, and report the exact discounted price.\n"
            "3. NEVER calculate a discount yourself. Always use apply_discount "
            "to calculate the final price.\n"
            "4. If the user does not specify a discount tier, ask which tier to use; "
            "do not assume one.\n"
        )),
        HumanMessage(content=question)
    ]

    for iteration in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- Iteration {iteration} of {MAX_ITERATIONS} ---")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        # if no tool calls were made, we can assume the agent has finished its reasoning
        if not tool_calls:
            print("No tool calls made. Agent has finished reasoning.")
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Process only the first tool call - force one tool call per iteration
        tool_call = tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]

        print(f"    [Tool Selected: {tool_name} with args: {tool_args}]")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found in tools_dict.")

        observation = tool_to_use.invoke(tool_args)
        print(f"    [Tool Result: {observation}]")

        messages.append(ai_message)  # Append the AI's message to the conversation  
        messages.append(ToolMessage(content=str(observation), tool_name=tool_name, tool_call_id=tool_call_id))

    print("ERROR: Max iterations reached. Agent did not finish reasoning.")
    return None

if __name__ == "__main__":
    print("Hello Langchain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a gold discount?")

    
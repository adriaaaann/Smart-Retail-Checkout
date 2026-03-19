from llm.prompt_builder import build_checkout_prompt
from llm.ollama_client import generate_ollama_summary


def generate_checkout_summary(cart_items, model="qwen2.5:0.5b"):
    """
    Generate checkout summary using Ollama only.
    """
    prompt = build_checkout_prompt(cart_items)
    return generate_ollama_summary(prompt, model=model)
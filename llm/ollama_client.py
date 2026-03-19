from ollama import chat

DEFAULT_MODEL = "qwen2.5:0.5b"


def generate_ollama_summary(prompt: str, model: str = DEFAULT_MODEL) -> str:
    try:
        response = chat(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a supermarket checkout assistant. "
                        "Respond only with the final customer-facing checkout summary. "
                        "Never explain instructions. "
                        "Never comment on your own response. "
                        "Never say 'here is the summary'. "
                        "Do not invent items, prices, discounts, or weights."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
        )

        return response["message"]["content"].strip()

    except Exception as e:
        return f"Ollama error: {str(e)}"
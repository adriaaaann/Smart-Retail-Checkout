def build_checkout_prompt(cart_items):
    """
    Build a structured prompt for the LLM to generate a descriptive checkout summary.
    """

    if not cart_items:
        return (
            "Write a short customer-facing checkout message. "
            "The cart is empty. "
            "Do not explain anything. "
            "Do not mention instructions. "
            "Just output the final message for the customer."
        )

    lines = []
    grand_total = 0

    for item in cart_items:
        line = (
            f"- {item['display_name']} ({item['category']}): "
            f"{item['kg']:.2f} kg × LKR {item['price_per_kg_lkr']:.2f} "
            f"= LKR {item['total_lkr']:.2f}"
        )
        lines.append(line)
        grand_total += item["total_lkr"]

    prompt = (
        "You are a checkout assistant in a supermarket.\n"
        "Write a short, friendly summary for the customer.\n"
        "Only output the final customer message.\n"
        "Do not explain your reasoning.\n"
        "Do not describe the format.\n"
        "Do not say things like 'here is the summary' or 'this is customer-friendly'.\n"
        "Mention each item purchased, its weight, and the final total.\n"
        "End with a polite thank-you message.\n\n"
        "Cart items:\n"
        + "\n".join(lines)
        + f"\n\nFinal total: LKR {grand_total:.2f}"
    )

    return prompt
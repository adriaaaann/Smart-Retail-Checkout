from llm.summary_agent import generate_checkout_summary


sample_cart = [
    {
        "display_name": "Banana",
        "category": "Fruit",
        "kg": 1.5,
        "price_per_kg_lkr": 100,
        "total_lkr": 150
    },
    {
        "display_name": "Tomato",
        "category": "Vegetable",
        "kg": 0.8,
        "price_per_kg_lkr": 200,
        "total_lkr": 160
    }
]

print(generate_checkout_summary(sample_cart))
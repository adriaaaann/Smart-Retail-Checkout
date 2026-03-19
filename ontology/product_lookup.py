import json
from pathlib import Path


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_ontology():
    project_root = Path(__file__).resolve().parent.parent
    products_path = project_root / "ontology" / "products.json"
    mapping_path = project_root / "ontology" / "class_mapping.json"

    products = load_json(products_path)
    class_mapping = load_json(mapping_path)

    return products, class_mapping


def get_product_info(detected_class: str):
    products, class_mapping = load_ontology()

    canonical_name = class_mapping.get(detected_class)
    if not canonical_name:
        return None

    product_info = products.get(canonical_name)
    if not product_info:
        return None

    return {
        "detected_class": detected_class,
        "canonical_name": canonical_name,
        **product_info
    }


if __name__ == "__main__":
    sample = get_product_info("banana_wb")
    print(sample)
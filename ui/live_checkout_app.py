from pathlib import Path
import sys
import tempfile

import streamlit as st
from PIL import Image

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from inference.detect_single import detect_image
from ontology.product_lookup import get_product_info
from llm.summary_agent import generate_checkout_summary

OLLAMA_MODEL = "qwen2.5:0.5b"

st.set_page_config(page_title="Smart Retail Checkout", layout="centered")
st.title("Smart Retail Checkout Assistant")
st.caption(f"LLM backend: Ollama ({OLLAMA_MODEL})")

if "cart" not in st.session_state:
    st.session_state.cart = []

if "captured_detections" not in st.session_state:
    st.session_state.captured_detections = []

if "selected_detection_index" not in st.session_state:
    st.session_state.selected_detection_index = None

st.write("Use your camera to capture a product frame, then select a detected item and enter its weight.")

camera_image = st.camera_input("Capture product image")

if camera_image is not None:
    image = Image.open(camera_image)
    st.image(image, caption="Captured Frame", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        image.save(tmp_file.name)
        temp_path = tmp_file.name

    if st.button("Detect Items in Captured Frame"):
        with st.spinner("Running detection..."):
            detections, _ = detect_image(temp_path, conf=0.25)

        st.session_state.captured_detections = detections
        st.session_state.selected_detection_index = None

# ---------------------------
# Show detected items
# ---------------------------
st.subheader("Detected Items")

detections = st.session_state.captured_detections

if detections:
    for idx, det in enumerate(detections):
        product_info = get_product_info(det["detected_class"])

        if product_info:
            col1, col2 = st.columns([5, 1])

            with col1:
                st.write(
                    f"**{idx + 1}. {product_info['display_name']}** "
                    f"({det['detected_class']}) — Confidence: {det['confidence']:.2f}"
                )
                st.write(
                    f"Category: {product_info['category']} | "
                    f"Price/kg: LKR {product_info['price_per_kg_lkr']}"
                )

            with col2:
                if st.button(f"Add #{idx + 1}", key=f"add_det_{idx}"):
                    st.session_state.selected_detection_index = idx
        else:
            st.warning(f"Ontology missing for `{det['detected_class']}`")
else:
    st.info("No captured detections yet.")

# ---------------------------
# Weight entry for selected item
# ---------------------------
if st.session_state.selected_detection_index is not None:
    idx = st.session_state.selected_detection_index

    if 0 <= idx < len(detections):
        det = detections[idx]
        product_info = get_product_info(det["detected_class"])

        if product_info:
            st.subheader("Enter Weight")
            st.write(f"Selected: **{product_info['display_name']}**")

            kg = st.number_input(
                "Enter weight in kilograms",
                min_value=0.1,
                step=0.1,
                value=1.0,
                key="kg_input"
            )

            col1, col2 = st.columns(2)

            with col1:
                if st.button("Confirm Item"):
                    total = kg * product_info["price_per_kg_lkr"]

                    st.session_state.cart.append({
                        "display_name": product_info["display_name"],
                        "detected_class": det["detected_class"],
                        "category": product_info["category"],
                        "kg": kg,
                        "price_per_kg_lkr": product_info["price_per_kg_lkr"],
                        "total_lkr": total
                    })

                    st.session_state.selected_detection_index = None
                    st.success("Item added to cart.")

            with col2:
                if st.button("Cancel Selection"):
                    st.session_state.selected_detection_index = None

# ---------------------------
# Cart summary
# ---------------------------
st.subheader("Cart Summary")

if st.session_state.cart:
    grand_total = 0

    for i, item in enumerate(st.session_state.cart):
        col1, col2 = st.columns([5, 1])

        with col1:
            st.write(
                f"**{i + 1}. {item['display_name']}** — "
                f"{item['kg']:.2f} kg × LKR {item['price_per_kg_lkr']} "
                f"= **LKR {item['total_lkr']:.2f}**"
            )

        with col2:
            if st.button("Remove", key=f"remove_{i}"):
                st.session_state.cart.pop(i)
                st.rerun()

        grand_total += item["total_lkr"]

    st.markdown(f"### Grand Total: LKR {grand_total:.2f}")

    st.subheader("AI Checkout Summary")
    with st.spinner("Generating summary with Ollama..."):
        summary = generate_checkout_summary(
            st.session_state.cart,
            model=OLLAMA_MODEL
        )
    st.write(summary)

    if st.button("Clear Cart"):
        st.session_state.cart = []
        st.session_state.selected_detection_index = None
        st.session_state.captured_detections = []
        st.success("Cart cleared.")
else:
    st.write("Cart is empty.")
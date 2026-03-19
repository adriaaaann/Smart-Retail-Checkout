from pathlib import Path
import sys
import tempfile

import streamlit as st
from PIL import Image

# allow imports from project root
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from inference.detect_single import detect_image
from ontology.product_lookup import get_product_info


st.set_page_config(page_title="Smart Retail Checkout Assistant", layout="centered")

st.title("Smart Retail Checkout Assistant")
st.write("Upload an item image, detect the product, enter weight in kg, and calculate the total bill.")

uploaded_file = st.file_uploader("Upload product image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # save uploaded image temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        image.save(tmp_file.name)
        temp_path = tmp_file.name

    if st.button("Detect Product"):
        with st.spinner("Running detection..."):
            detections, results = detect_image(temp_path)

        if not detections:
            st.error("No product detected.")
        else:
            # choose highest confidence detection
            best_detection = max(detections, key=lambda x: x["confidence"])

            detected_class = best_detection["detected_class"]
            confidence = best_detection["confidence"]

            product_info = get_product_info(detected_class)

            if not product_info:
                st.error(f"No ontology data found for detected class: {detected_class}")
            else:
                st.success("Product detected successfully.")

                st.subheader("Detection Result")
                st.write(f"**Detected Class:** {detected_class}")
                st.write(f"**Confidence:** {confidence:.2f}")

                st.subheader("Product Information")
                st.write(f"**Product Name:** {product_info['display_name']}")
                st.write(f"**Category:** {product_info['category']}")
                st.write(f"**Price per kg:** LKR {product_info['price_per_kg_lkr']}")

                weight = st.number_input(
                    "Enter weight in kilograms",
                    min_value=0.1,
                    step=0.1,
                    value=1.0
                )

                total = weight * product_info["price_per_kg_lkr"]

                st.subheader("Checkout Summary")
                st.write(f"**Weight:** {weight:.2f} kg")
                st.write(f"**Total Price:** LKR {total:.2f}")
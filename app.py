import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Waste Detection",
    page_icon="♻️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
MODEL_PATHS = {
    "Transfer Learning": ROOT / "models" / "best_transfer.pt",
    "From Scratch": ROOT / "models" / "best_Scratch.pt",
}

@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)

st.title("♻️ Smart Waste Detection System")
st.write(
    "Upload an image and detect waste objects using your trained YOLO11 models. "
    "You can compare the predictions from the transfer-learning and from-scratch models."
)

with st.sidebar:
    st.header("Detection settings")
    selected_model = st.selectbox(
        "Choose model",
        list(MODEL_PATHS.keys()),
        index=0,
    )
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Detections below this confidence are not displayed.",
    )
    st.caption("The selected model is loaded when you run detection.")

model_path = MODEL_PATHS[selected_model]
if not model_path.exists():
    st.error(f"Model file not found: {model_path}")
    st.info(
        "Place best_transfer.pt and best_Scratch.pt inside the project's "
        "'models' folder, then restart the app."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    left, right = st.columns(2)
    with left:
        st.subheader("Original image")
        st.image(image, use_container_width=True)

    if st.button("Detect waste", type="primary", use_container_width=True):
        with st.spinner(f"Running {selected_model} model..."):
            try:
                model = load_model(str(model_path))
                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False,
                )
                result = results[0]
                annotated_bgr = result.plot()
                annotated_rgb = annotated_bgr[:, :, ::-1]
                annotated_image = Image.fromarray(annotated_rgb)

                with right:
                    st.subheader("Detection result")
                    st.image(annotated_image, use_container_width=True)

                boxes = result.boxes
                rows = []
                if boxes is not None and len(boxes) > 0:
                    names = result.names
                    for box in boxes:
                        class_id = int(box.cls.item())
                        score = float(box.conf.item())
                        xyxy = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                        rows.append({
                            "Waste class": names.get(class_id, str(class_id)),
                            "Confidence": round(score, 4),
                            "Bounding box (x1, y1, x2, y2)": str(xyxy),
                        })

                st.divider()
                st.subheader("Detection summary")
                if rows:
                    df = pd.DataFrame(rows)
                    c1, c2 = st.columns(2)
                    c1.metric("Objects detected", len(rows))
                    c2.metric("Waste classes found", df["Waste class"].nunique())
                    st.dataframe(df, use_container_width=True, hide_index=True)

                    counts = (
                        df["Waste class"]
                        .value_counts()
                        .rename_axis("Waste class")
                        .reset_index(name="Count")
                    )
                    st.subheader("Objects by class")
                    st.bar_chart(counts.set_index("Waste class"))
                else:
                    st.info(
                        "No objects were detected above the selected confidence "
                        "threshold. Try lowering the threshold or using another image."
                    )

                output = io.BytesIO()
                annotated_image.save(output, format="PNG")
                st.download_button(
                    "Download annotated image",
                    data=output.getvalue(),
                    file_name="waste_detection_result.png",
                    mime="image/png",
                    use_container_width=True,
                )
            except Exception as exc:
                st.exception(exc)

st.divider()
st.caption(
    "Project models: YOLO11 trained from scratch and YOLO11 with transfer learning. "
    "Predictions depend on the training dataset and image quality."
)

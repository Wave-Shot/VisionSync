import gradio as gr
import traceback
import time
from collections import Counter
from ultralytics import YOLO

# Load YOLOv8 model once
model = YOLO("yolov8n.pt")

def process_image(image, conf_threshold, selected_class):
    start_time = time.time()
    try:
        results = model.predict(image, conf=conf_threshold, verbose=False)
        annotated = results[0].plot()  # RGB ndarray
        labels = []

        if results[0].boxes is not None:
            for box in results[0].boxes:
                cid = int(box.cls)
                conf = float(box.conf)
                name = model.names[cid] if hasattr(model, "names") else str(cid)
                if selected_class == "All" or name == selected_class:
                    labels.append(f"{name} ({conf:.2f})")

        rows = [[lbl] for lbl in labels] if labels else []
        counts = Counter([lbl.split()[0] for lbl in labels])
        summary = ", ".join([f"{cls}: {cnt}" for cls, cnt in counts.items()]) if counts else "No objects detected."

        elapsed = round(time.time() - start_time, 3)
        status_msg = f"✅ Detection Complete in {elapsed}s\n🧠 Summary: {summary}"
        return annotated, rows, status_msg

    except Exception as e:
        tb = traceback.format_exc()
        return None, [["ERROR", str(e)]], tb


# --------------------------
# Gradio UI
# --------------------------
with gr.Blocks() as demo:
    gr.Markdown("## 🌟 VisionSync — YOLOv8 Enhanced Image Object Detection Dashboard")

    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(type="numpy", label="Upload Image")
            conf_slider = gr.Slider(0.1, 1.0, value=0.25, step=0.05, label="Confidence Threshold")
            class_dropdown = gr.Dropdown(
                choices=["All"] + list(YOLO("yolov8n.pt").names.values()),
                value="All",
                label="Filter by Class (Optional)"
            )
            img_btn = gr.Button("🚀 Run Detection")

        with gr.Column(scale=1):
            img_out = gr.Image(type="numpy", label="Annotated Output")
            img_df = gr.Dataframe(headers=["Detected Label"], label="Detected Objects")
            img_status = gr.Textbox(label="Status / Summary", lines=4)

    img_btn.click(
        fn=process_image,
        inputs=[img_in, conf_slider, class_dropdown],
        outputs=[img_out, img_df, img_status]
    )

demo.launch()

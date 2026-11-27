
import streamlit as st
import cv2
import os
import tempfile
from collections import defaultdict
from ultralytics import YOLO

st.set_page_config(
    page_title="Crowd & Traffic Monitoring",
    page_icon="🚦",
    layout="wide"
)

MODEL_PATH = "/content/drive/MyDrive/Crowd_Project_Results/crowd_monitoring_yolov8/weights/best.pt"

@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

st.title("🚦 AI-Based Crowd & Traffic Monitoring")
st.write("Upload a video to detect and monitor people and traffic.")

model = load_model()

uploaded_video = st.file_uploader(
    "Upload a traffic or crowd video",
    type=["mp4", "avi", "mov"]
)

confidence = st.slider(
    "Detection confidence",
    0.10, 0.90, 0.25, 0.05
)

if uploaded_video is not None:

    if st.button("Start Monitoring"):

        extension = os.path.splitext(uploaded_video.name)[1]

        with tempfile.NamedTemporaryFile(
            delete=False, suffix=extension
        ) as temp:
            temp.write(uploaded_video.getbuffer())
            input_path = temp.name

        output_path = "/content/dashboard_output.mp4"

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if not fps or fps <= 0:
            fps = 25

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        unique_objects = defaultdict(set)
        peak_people = 0
        peak_vehicles = 0

        vehicle_names = {
            "autorickshaw", "bicycle", "bus", "car",
            "caravan", "motorcycle", "trailer",
            "train", "truck", "vehicle fallback"
        }

        person_id = next(
            (i for i, n in model.names.items()
             if n.lower() == "person"), 7
        )

        rider_id = next(
            (i for i, n in model.names.items()
             if n.lower() == "rider"), 8
        )

        progress = st.progress(0)
        status = st.empty()

        results = model.track(
            source=input_path,
            stream=True,
            tracker="bytetrack.yaml",
            conf=confidence,
            imgsz=640,
            persist=True,
            verbose=False
        )

        total_frames = int(
            cv2.VideoCapture(input_path).get(cv2.CAP_PROP_FRAME_COUNT)
        )

        frame_number = 0

        for result in results:

            frame_number += 1

            if result.boxes is not None:
                classes = result.boxes.cls.int().cpu().tolist()

                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().cpu().tolist()

                    for class_id, track_id in zip(classes, track_ids):
                        unique_objects[class_id].add(track_id)

                current_people = sum(
                    c == person_id for c in classes
                )

                current_vehicles = sum(
                    model.names[c].lower() in vehicle_names
                    for c in classes
                )

                peak_people = max(peak_people, current_people)
                peak_vehicles = max(peak_vehicles, current_vehicles)

            annotated_frame = result.plot()
            writer.write(annotated_frame)

            if total_frames > 0:
                progress.progress(
                    min(frame_number / total_frames, 1.0)
                )

            status.write(f"Processing frame {frame_number}...")

        writer.release()
        os.remove(input_path)

        st.success("Video monitoring completed!")

        people_count = len(unique_objects[person_id])
        rider_count = len(unique_objects[rider_id])

        vehicle_count = sum(
            len(unique_objects[class_id])
            for class_id, name in model.names.items()
            if name.lower() in vehicle_names
        )

        st.subheader("Monitoring Results")

        col1, col2 = st.columns(2)

        col1.metric("Unique People Tracked", people_count)
        col2.metric("Unique Vehicles Tracked", vehicle_count)

        col3, col4 = st.columns(2)

        col3.metric("Peak People in One Frame", peak_people)
        col4.metric("Peak Vehicles in One Frame", peak_vehicles)

        st.subheader("Object Detection Report")

        report = {
            name: len(unique_objects[class_id])
            for class_id, name in model.names.items()
        }

        st.dataframe(
            {"Object Class": list(report.keys()),
             "Unique Tracked IDs": list(report.values())},
            use_container_width=True
        )

        st.subheader("Processed Video")
        st.video(output_path)

        st.download_button(
            "Download Processed Video",
            data=open(output_path, "rb").read(),
            file_name="crowd_traffic_monitoring.mp4",
            mime="video/mp4"
        )

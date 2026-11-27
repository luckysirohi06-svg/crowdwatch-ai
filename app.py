import streamlit as st
import cv2
import os
import tempfile
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

st.set_page_config(
    page_title="Crowd & Traffic Monitoring",
    page_icon="🚦",
    layout="wide"
)

# Load model from the same folder as app.py
MODEL_PATH = Path(__file__).parent / "best.pt"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("best.pt model file not found.")
    return YOLO(str(MODEL_PATH))


st.title("🚦 AI-Based Crowd & Traffic Monitoring")
st.write("Upload a video to detect and monitor people and traffic.")

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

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

        input_path = None
        output_path = None
        writer = None

        try:
            extension = Path(uploaded_video.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=extension
            ) as temp:
                temp.write(uploaded_video.getbuffer())
                input_path = temp.name

            # Create a temporary output video
            output_file = tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            )
            output_path = output_file.name
            output_file.close()

            cap = cv2.VideoCapture(input_path)

            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            cap.release()

            if width <= 0 or height <= 0:
                raise ValueError("Could not read the uploaded video.")

            if not fps or fps <= 0:
                fps = 25

            writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError("Could not create output video.")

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
                verbose=False,
                project="/tmp/yolo_tracking",
                name="dashboard",
                exist_ok=True
            )

            frame_number = 0

            for result in results:
                frame_number += 1

                if result.boxes is not None:
                    classes = result.boxes.cls.int().cpu().tolist()

                    if result.boxes.id is not None:
                        track_ids = (
                            result.boxes.id.int().cpu().tolist()
                        )

                        for class_id, track_id in zip(
                            classes, track_ids
                        ):
                            unique_objects[class_id].add(track_id)

                    current_people = sum(
                        c == person_id for c in classes
                    )

                    current_vehicles = sum(
                        model.names[c].lower() in vehicle_names
                        for c in classes
                    )

                    peak_people = max(
                        peak_people, current_people
                    )
                    peak_vehicles = max(
                        peak_vehicles, current_vehicles
                    )

                annotated_frame = result.plot()
                writer.write(annotated_frame)

                if total_frames > 0:
                    progress.progress(
                        min(frame_number / total_frames, 1.0)
                    )

                status.write(
                    f"Processing frame {frame_number}..."
                )

            writer.release()
            writer = None

            if not os.path.exists(output_path):
                raise RuntimeError("Output video was not created.")

            if os.path.getsize(output_path) == 0:
                raise RuntimeError("Output video is empty.")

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

            st.metric("Unique Riders Tracked", rider_count)

            st.subheader("Object Detection Report")

            report = {
                name: len(unique_objects[class_id])
                for class_id, name in model.names.items()
            }

            st.dataframe(
                {
                    "Object Class": list(report.keys()),
                    "Unique Tracked IDs": list(report.values())
                },
                use_container_width=True
            )

            st.subheader("Processed Video")

            with open(output_path, "rb") as video_file:
                video_bytes = video_file.read()

            st.video(video_bytes)

            st.download_button(
                "Download Processed Video",
                data=video_bytes,
                file_name="crowd_traffic_monitoring.mp4",
                mime="video/mp4"
            )

        except Exception as e:
            st.error(f"Monitoring failed: {e}")

        finally:
            if writer is not None:
                writer.release()

            if input_path and os.path.exists(input_path):
                os.remove(input_path)

            if output_path and os.path.exists(output_path):
                os.remove(output_path)

# 🎯 Object Detection and Tracking

**CodeAlpha Artificial Intelligence Internship — Task 4**

A real-time object detection and tracking application built with **Python, OpenCV, and YOLOv8** (via the `ultralytics` library). It detects 80+ everyday object classes (people, cars, phones, bottles, animals, etc.) from a live webcam feed and assigns each detected object a persistent **tracking ID**, so the same object keeps the same ID across frames even as it moves.

---

## ✨ Features

- 📷 Real-time detection from your webcam (or any video file)
- 🧠 Powered by **YOLOv8**, a state-of-the-art pre-trained object detection model — no training required
- 🆔 **Object tracking** with persistent IDs using YOLO's built-in ByteTrack tracker
- 🎨 Each tracked object gets a unique, consistent bounding-box color
- 📊 Live FPS counter and object count overlay
- ⚙️ Adjustable confidence threshold and model size
- 🖥️ Works out of the box — the model downloads automatically on first run

---

## 📁 Project Structure

```
CodeAlpha_ObjectDetectionTracking/
│
├── object_detection_tracking.py   # Main application — run this file
├── requirements.txt                # Python dependencies
└── README.md                        # This file
```

---

## 🛠️ Setup Instructions (VS Code)

### 1. Open the project folder in VS Code
File → Open Folder → select `CodeAlpha_ObjectDetectionTracking`

> ⚠️ **Important:** Make sure this folder is **not** inside OneDrive (e.g. avoid `OneDrive\Desktop`). Place it somewhere like `C:\Projects\` to avoid file sync issues.

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
```
Activate it:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** Installing `ultralytics` will also pull in PyTorch, which is a fairly large download (several hundred MB). This is normal — give it a few minutes on first install.

### 4. Run the application
```bash
python object_detection_tracking.py
```

**First run only:** the YOLOv8 model file (`yolov8n.pt`, ~6 MB) will download automatically. This requires an internet connection the first time only.

A window will open showing your webcam feed with bounding boxes, labels, confidence scores, and tracking IDs drawn live on detected objects.

**Press `q`** while the video window is focused to quit.

---

## ⚙️ Optional Command-Line Arguments

```bash
# Use a video file instead of webcam
python object_detection_tracking.py --source "path/to/video.mp4"

# Use a different/larger YOLO model (more accurate, but slower)
python object_detection_tracking.py --model yolov8s.pt

# Disable tracking IDs (plain detection only)
python object_detection_tracking.py --no-track
```

Available model sizes (larger = more accurate but slower):
`yolov8n.pt` (nano, fastest) → `yolov8s.pt` → `yolov8m.pt` → `yolov8l.pt` → `yolov8x.pt` (most accurate, slowest)

---

## 🧠 How It Works

1. **Model Loading**: A pre-trained YOLOv8 model (trained on the COCO dataset, 80 object classes) is loaded via `ultralytics.YOLO`. No training is needed — the model already knows how to detect common objects.
2. **Frame Capture**: OpenCV (`cv2.VideoCapture`) reads frames continuously from the webcam.
3. **Detection + Tracking**: Each frame is passed to `model.track(frame, persist=True)`, which:
   - Detects objects and draws bounding boxes around them
   - Uses the **ByteTrack** algorithm to match objects across frames, assigning a consistent ID to each tracked object even as it moves
4. **Visualization**: Bounding boxes, class labels, confidence scores, and tracking IDs are drawn directly onto the frame using OpenCV, along with a live FPS counter.
5. **Display Loop**: The annotated frame is shown in a window (`cv2.imshow`) in a continuous loop until the user presses `q`.

---

## 🚀 Possible Future Enhancements

- Count and log how many unique objects of each class have appeared
- Draw motion trails showing each tracked object's recent path
- Trigger alerts when a specific object class is detected (e.g. security use case)
- Export detection logs to a CSV file with timestamps

---

## 👤 Author

Built as part of the **CodeAlpha Artificial Intelligence Internship** (Task 4: Object Detection and Tracking).

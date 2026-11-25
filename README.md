# Automated Classroom Attendance System

### Smart Checkpoint-Based Verification for Universities & Schools

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Django](https://img.shields.io/badge/Django-6.0%20%7C%20REST%20Framework-green.svg)](https://www.djangoproject.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace%20ONNX-orange.svg)](https://github.com/opencv/opencv_zoo)
[![Hardware](https://img.shields.io/badge/Hardware-Tapo%20C210%20%2F%20C232%20RTSP-purple.svg)](https://www.tp-link.com)
[![Status](https://img.shields.io/badge/Verification-Passing-brightgreen.svg)]()

An automated, intelligent, and cost-effective classroom attendance verification system designed for universities and schools. Instead of wasting 10–15 minutes on manual roll calls or burning continuous GPU resources on 80-minute video streams, this system uses **Scheduled Checkpoint Verification**.

---

## 1. System Architecture & Workflow

```mermaid
flowchart TD
    subgraph Setup ["1. One-Time Setup"]
        A[Student Portrait Photo] --> B[YuNet Face Detection & Alignment]
        B --> C[SFace 128D Mathematical Embedding]
        C --> D[(SQLite / DB Vector Storage)]
    end

    subgraph ClassSession ["2. Class In-Progress"]
        E[Teacher Dashboard] -->|Configures Custom Minutes e.g. 25m, 50m, 65m| F[Dynamic Scheduler]
        F -->|Trigger Minute Reached| G[RTSP Tapo Camera / Edge Stream]
        G -->|Captures 5-Second Photo Burst| H[Burst Aggregator: 10 Frames]
    end

    subgraph AIProcessing ["3. AI Verification & Matching"]
        H --> I[YuNet Multi-Face Detection]
        I --> J[SFace Embedding Extraction]
        J --> K[Cosine Similarity vs Registered Dataset]
        K --> L[Greedy Frame-Level Bipartite Matcher]
    end

    subgraph AttendanceRules ["4. Attendance Classification & Dashboard"]
        L --> M{Checkpoints Verified}
        M -->|Present in 2 or 3 CPs| N["Marked PRESENT (Green)"]
        M -->|Present in 1 CP| O["Marked FLAGGED / PARTIAL (Amber)<br/>(Late Arrival / Early Bunk)"]
        M -->|Present in 0 CPs| P["Marked ABSENT (Red)"]
        N --> Q[Live Web Dashboard]
        O --> Q
        P --> Q
        Q --> R[Teacher Review & Manual Override]
        Q --> S[Download CSV / Excel Report]
    end
```

---

## 2. Core Features

1. **Teacher-Controlled Capture Timing:**
   - Teachers can modify capture minutes directly from the web dashboard on the fly (e.g., default `25m, 50m, 65m`, or customized to `15m, 40m, 70m` for specific lecture pacing).
2. **Anti-Proxy & Sitting-Time Verification:**
   - By verifying presence at 3 distinct moments across an 80-minute lecture, students cannot simply attend for 5 minutes of roll call and bunk early.
3. **99% Lower Compute Cost:**
   - Processes only **3 short bursts of 5 seconds** instead of decoding and running continuous deep learning over 80 minutes of video. Runs at 60+ FPS on standard CPU laptops without overheating.
4. **Multi-Frame Burst Aggregation:**
   - 5-second burst (10–15 frames) guarantees students who are momentarily writing notes, looking down, or occluded are accurately detected in neighboring burst frames.
5. **Real-Time Web Dashboard:**
   - Live checkpoint timeline, verification snapshots with green bounding boxes, color-coded student roster, one-click teacher manual overrides with reason logging, and CSV exports.

---

## 3. Working Hardware Prototype (~৳2,500 – ৳3,000 Budget)

| Component | Specification / Model | Role in Prototype |
|---|---|---|
| **Classroom Camera** | **TP-Link Tapo C210 (3MP/2K)** or **Tapo C232 (5MP)** Wi-Fi IP Camera | Wall-mounted at front-center above whiteboard; streams high-resolution video over local Wi-Fi via RTSP so distant back-row faces remain sharp. |
| **Edge PC / Laptop** | Standard Core i3/i5/i7 or AMD Laptop (CPU-only) | Runs dynamic scheduler, pulls 5s RTSP bursts on demand, executes ONNX face matching, hosts Django dashboard. |
| **Local Network** | Wi-Fi Router or Mobile 4G/5G Hotspot | Connects camera and laptop on the same local subnet without external internet streaming costs. |
| **Mounting** | Wall Bracket / Tripod Mount at 7–8 ft height | Positioned at ~15° downward angle for optimal line-of-sight across classroom rows. |

### Tapo RTSP Camera Setup:
1. Open the **Tapo App** on your phone &rarr; **Device Settings** &rarr; **Advanced Settings** &rarr; **Camera Account**.
2. Create credentials (e.g. Username: `admin`, Password: `tapo123`).
3. Find Camera Local IP (e.g. `192.168.1.100`) from router or device info.
4. Set RTSP Stream URL in Django:
   - High-Res (3MP/5MP): `rtsp://admin:tapo123@192.168.1.100:554/stream1`
   - Medium-Res (720p): `rtsp://admin:tapo123@192.168.1.100:554/stream2`

---

## 4. Attendance Classification Business Logic

| Checkpoints Detected | Attendance Status | Meaning & Teacher Action |
|---|---|---|
| **2 or 3 Checkpoints** | <span style="color:green;font-weight:bold;">PRESENT</span> | Verified student remained in classroom throughout the class duration. |
| **1 Checkpoint** | <span style="color:orange;font-weight:bold;">FLAGGED / PARTIAL</span> | Caught student who arrived very late or bunked early. Teacher can review and override if excused. |
| **0 Checkpoints** | <span style="color:red;font-weight:bold;">ABSENT</span> | Student was not detected in the classroom. |

---

## 5. Quickstart & Installation

### Prerequisites
- Python 3.10, 3.11, or 3.12
- Local Wi-Fi network or webcam / mock simulator

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/RajuAhammed01/Automated-Classroom-Attendance-System.git
cd Automated-Classroom-Attendance-System
pip install -r requirements.txt
```

### 2. Run Database Migrations
```bash
python manage.py makemigrations attendance
python manage.py migrate
```

### 3. Seed Sample Data (Courses, Students & AI Embeddings)
```bash
python manage.py seed_data
```
*This automatically downloads official YuNet and SFace ONNX models, initializes courses, registers 6 students with 128D embeddings, schedules an active class session, and generates classroom test frames.*

### 4. Run End-to-End System Test
```bash
python test_system.py
```
*Executes all 3 checkpoints, verifies detection on multi-frame bursts, applies 2-3 / 1 / 0 rule calculation, and prints color-coded audit output.*

### 5. Launch Teacher Web Dashboard
```bash
python manage.py runserver
```
Open **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** in your browser.

- **Teacher Dashboard:** `http://127.0.0.1:8000/`
- **Live Session Monitor:** `http://127.0.0.1:8000/sessions/1/`
- **Student Dataset Registration:** `http://127.0.0.1:8000/students/`
- **Hardware & RTSP Setup Guide:** `http://127.0.0.1:8000/camera-setup/`
- **Django Admin:** `http://127.0.0.1:8000/admin/` (Login: `admin` / `admin123`)

### 6. Quick Shortcut Camera Capture & AI Identifier
```bash
python capture.py 0
```
*Instantly grabs camera frames, finds the single best frame that identifies who is there, saves that ONE picture, and automatically deletes all redundant frames.*

### 7. Run Background Dynamic Scheduler Daemon (Optional)
```bash
python manage.py run_scheduler --interval 5
```

---

## 7. REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/dashboard/stats/` | Returns high-level statistics for teacher dashboard cards. |
| `POST` | `/api/camera/instant-capture/` | **Shortcut Camera Capture**: takes picture, identifies students, saves 1 picture & purges old. |
| `GET` / `POST` | `/api/sessions/` | List and schedule class sessions with custom capture times. |
| `GET` | `/api/sessions/<id>/` | Live session detail with checkpoints and attendance records. |
| `POST` | `/api/sessions/<id>/start/` | Starts session in-progress and synchronizes checkpoint timers. |
| `POST` | `/api/sessions/<id>/update-checkpoints/` | **Teacher-controlled timing**: modifies capture minutes (e.g. `15,40,70`). |
| `POST` | `/api/sessions/<id>/complete/` | Completes session and locks final attendance calculations. |
| `GET` | `/api/sessions/<id>/export-csv/` | Downloads full session attendance report as CSV spreadsheet. |
| `POST` | `/api/checkpoints/<id>/trigger/` | Manually triggers 5s burst capture & recognition immediately. |
| `POST` | `/api/attendance/<id>/override/` | Teacher manual override with status, reason, and signature. |
| `GET` / `POST` | `/api/students/` | List and register students with photo / webcam face extraction. |
| `POST` | `/api/camera/test/` | Tests RTSP IP camera or webcam connectivity. |

---

## 7. Folder Structure

```
e:\ssp\
├── dataset/                         # 100% Offline Student Dataset & Embeddings
│   ├── students/                    # Stamped student reference photos (<id>.jpg & <id>_<name>.jpg)
│   ├── students_with_id_name/       # Named reference portraits (<id> - <name>.jpg)
│   ├── raw_photos/                  # Pristine raw portrait backups
│   ├── students.json                # Complete offline student metadata
│   └── face_embeddings.json         # Pre-computed SFace 128D mathematical vectors
├── attendance/                      # Core Django App
│   ├── ai_engine.py                 # YuNet & SFace ONNX Detection + 128D Embedding Engine
│   ├── image_utils.py               # Visual ID & Name banner stamper for portraits & snapshots
│   ├── camera_service.py            # RTSP Stream / Tapo / Webcam / Burst Capture Service
│   ├── checkpoint_executor.py       # 5s Burst Processor & Attendance Rule Evaluator
│   ├── scheduler.py                 # Background Dynamic Scheduler Thread
│   ├── models.py                    # Student, Course, Session, Checkpoint, AttendanceRecord
│   ├── serializers.py               # Django REST Framework Serializers
│   ├── api_views.py                 # REST API ViewSets & Actions
│   ├── web_views.py                 # Teacher Dashboard HTML View Controllers
│   ├── urls.py                      # App URL routing
│   └── management/commands/
│       ├── run_scheduler.py         # Dedicated background scheduler worker daemon
│       ├── sync_student_photos.py   # Auto-sync & stamp dropped student photos
│       └── seed_data.py             # Automatic sample dataset generator
├── load_offline_dataset.py          # Pure offline dataset loader & embedding generator
├── models/                          # Pre-trained ONNX Models (YuNet + SFace)
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── templates/
│   ├── base.html                    # Tailwind UI Navigation, Toast container, Icons
│   └── dashboard/
│       ├── index.html               # Teacher Dashboard Home & Live Sessions Monitor
│       ├── session_detail.html      # Interactive Checkpoints, Live Roster, Manual Override
│       ├── sessions.html            # Session Timetable & Scheduling
│       ├── students.html            # Student Dataset Registration (Upload & Webcam)
│       └── camera_setup.html        # Tapo C210 Hardware Blueprint & RTSP Stream Tester
├── media/                           # Student Photos & Verification Burst Snapshots
├── smart_attendance/                # Django Configuration
│   ├── settings.py
│   └── urls.py
├── test_system.py                   # Automated End-to-End Verification Test Script
├── requirements.txt                 # Project Dependencies
└── README.md                        # Documentation
```

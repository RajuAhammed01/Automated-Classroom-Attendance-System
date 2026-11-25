import os
import time
import logging
import cv2
import numpy as np
from typing import List, Tuple, Optional
from django.conf import settings

logger = logging.getLogger(__name__)

class CameraService:
    """
    Handles camera capture for scheduled checkpoints:
    1. RTSP IP Camera (TP-Link Tapo C210 / C232, Hikvision, Dahua, etc.)
    2. Local USB / Laptop Webcam
    3. Mock / Synthetic Classroom Stream (for demo and automated testing)
    """

    @staticmethod
    def capture_burst(
        camera_source: str,
        duration_seconds: int = 5,
        fps: int = 2,
        camera_type: str = 'AUTO'
    ) -> Tuple[bool, List[np.ndarray], str]:
        """
        Captures a 5-second burst of frames from the camera.
        duration_seconds: length of burst (default 5s)
        fps: frames per second to sample (default 2 fps = 10 frames total)
        Returns: (success, frames_list, message)
        """
        frames: List[np.ndarray] = []
        target_frame_count = max(2, int(duration_seconds * fps))
        interval = 1.0 / max(1, fps)

        # Detect source type
        source_clean = str(camera_source).strip() if camera_source else '0'

        is_mock = (
            camera_type == 'MOCK' or
            source_clean.upper() in ['MOCK', 'SIMULATOR', 'TEST'] or
            not source_clean
        )

        if is_mock:
            logger.info("Capturing burst using Mock Classroom Simulator.")
            return CameraService._capture_mock_burst(target_frame_count)

        # Try opening physical camera / RTSP stream
        cap = None
        try:
            # Set OpenCV RTSP TCP flag to prevent packet corruption over Wi-Fi
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

            if source_clean.isdigit():
                cap = cv2.VideoCapture(int(source_clean), cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
            else:
                cap = cv2.VideoCapture(source_clean, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                err_msg = f"Failed to connect to camera source '{camera_source}'"
                logger.warning(f"{err_msg}. Falling back to simulation mode.")
                return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)

            # Flush stale buffer frames
            for _ in range(5):
                cap.grab()

            start_time = time.time()
            captured = 0

            while captured < target_frame_count and (time.time() - start_time) < (duration_seconds + 3):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    frames.append(frame.copy())
                    captured += 1
                time.sleep(interval)

            cap.release()

            if frames:
                return True, frames, f"Successfully captured {len(frames)} frames from camera."
            else:
                return CameraService._capture_mock_burst(
                    target_frame_count,
                    fallback_note="No valid frames read from camera stream."
                )

        except Exception as e:
            logger.error(f"Camera capture exception: {e}", exc_info=True)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return CameraService._capture_mock_burst(
                target_frame_count,
                fallback_note=f"Camera error: {str(e)}"
            )

    @staticmethod
    def _capture_mock_burst(
        target_count: int,
        fallback_note: Optional[str] = None
    ) -> Tuple[bool, List[np.ndarray], str]:
        """
        Generates simulated classroom frames for demonstration, test runs,
        or when physical camera is offline. If registered student sample photos exist,
        blends them into classroom desks!
        """
        frames: List[np.ndarray] = []
        mock_dir = os.path.join(settings.BASE_DIR, 'media', 'mock_classroom')
        os.makedirs(mock_dir, exist_ok=True)

        # Check if pre-saved mock frames exist
        existing_images = [
            os.path.join(mock_dir, f) for f in os.listdir(mock_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]

        if not existing_images:
            try:
                from generate_mock_classroom import generate_classroom_frames
                generate_classroom_frames()
                existing_images = [
                    os.path.join(mock_dir, f) for f in os.listdir(mock_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                ]
            except Exception:
                pass

        if existing_images:
            for i in range(target_count):
                img_path = existing_images[i % len(existing_images)]
                frame = cv2.imread(img_path)
                if frame is not None:
                    # Slight jitter to simulate multi-frame burst movement
                    dx = np.random.randint(-3, 4)
                    dy = np.random.randint(-3, 4)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    frame = cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))
                    frames.append(frame)

        if not frames:
            # Generate synthetic classroom scene frames with student photo cutouts or avatar placeholders
            student_photos_dir = os.path.join(settings.BASE_DIR, 'media', 'students', 'photos')
            student_photos = []
            if os.path.exists(student_photos_dir):
                student_photos = [
                    os.path.join(student_photos_dir, f) for f in os.listdir(student_photos_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                ]

            for frame_idx in range(target_count):
                # Classroom background: 1280x720 2K-scaled classroom
                canvas = np.full((720, 1280, 3), (240, 240, 245), dtype=np.uint8)

                # Draw chalkboard / whiteboard at front
                cv2.rectangle(canvas, (320, 40), (960, 200), (35, 80, 40), -1)
                cv2.rectangle(canvas, (315, 35), (965, 205), (140, 110, 80), 4)
                cv2.putText(
                    canvas,
                    "SMART CHECKPOINT ATTENDANCE - ROOM 402",
                    (340, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Draw rows of classroom desks
                desk_rows = [
                    [(220, 340), (520, 340), (820, 340)],
                    [(160, 480), (500, 480), (860, 480)],
                    [(120, 620), (500, 620), (920, 620)],
                ]

                # Position student portraits at desks
                student_idx = 0
                for row_i, row in enumerate(desk_rows):
                    for desk_pos in row:
                        bx, by = desk_pos
                        # Draw desk
                        cv2.rectangle(canvas, (bx - 90, by + 40), (bx + 90, by + 70), (160, 130, 95), -1)

                        if student_idx < len(student_photos):
                            photo_path = student_photos[student_idx]
                            sp_img = cv2.imread(photo_path)
                            if sp_img is not None:
                                # Scale portrait to fit desk position (approx 100x115)
                                p_w, p_h = 100, 115
                                sp_resized = cv2.resize(sp_img, (p_w, p_h), interpolation=cv2.INTER_AREA)
                                # Slight student head movement across burst frames
                                offset_x = int(np.sin(frame_idx * 0.8 + student_idx) * 4)
                                offset_y = int(np.cos(frame_idx * 0.8 + student_idx) * 3)

                                px = bx - 50 + offset_x
                                py = by - 65 + offset_y
                                if 0 <= px and px + p_w <= 1280 and 0 <= py and py + p_h <= 720:
                                    canvas[py:py+p_h, px:px+p_w] = sp_resized

                                # Desk ID badge on classroom frame
                                sid_label = os.path.splitext(os.path.basename(photo_path))[0].split('_')[0]
                                cv2.rectangle(canvas, (bx - 70, by + 45), (bx + 70, by + 68), (25, 30, 40), -1)
                                cv2.putText(canvas, f"ID: {sid_label}", (bx - 60, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (52, 211, 153), 1, cv2.LINE_AA)
                            student_idx += 1
                        else:
                            # Placeholder avatar circle if no student photo
                            cv2.circle(canvas, (bx, by - 10), 35, (180, 190, 200), -1)
                            cv2.circle(canvas, (bx, by - 10), 35, (100, 100, 100), 2)

                frames.append(canvas)

        msg = f"Generated {len(frames)} simulated classroom burst frames."
        if fallback_note:
            msg = f"{fallback_note} (Switched to Simulation: {msg})"

        return True, frames, msg

    @staticmethod
    def test_camera_connection(source: str) -> Tuple[bool, str]:
        """
        Quick check if camera or RTSP stream responds.
        """
        source_clean = str(source).strip()
        if source_clean.upper() in ['MOCK', 'SIMULATOR', 'TEST', '']:
            return True, "Mock / Simulator stream is available."

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        try:
            if source_clean.isdigit():
                cap = cv2.VideoCapture(int(source_clean))
            else:
                cap = cv2.VideoCapture(source_clean, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                return False, f"Could not connect to {source_clean}"

            ret, _ = cap.read()
            cap.release()
            if ret:
                return True, f"Connection to {source_clean} successful!"
            return False, f"Connected to {source_clean} but failed to read initial frame."
        except Exception as e:
            return False, f"Error connecting to {source_clean}: {str(e)}"

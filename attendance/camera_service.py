import os
import re
import time
import logging
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse
import cv2
import numpy as np
import requests
from typing import List, Tuple, Optional, Dict
from django.conf import settings

logger = logging.getLogger(__name__)

_IPV4_RE = re.compile(r'^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?$')
_SERIAL_RE = re.compile(r'^(?:SERIAL:)?(COM\d+|/dev/tty\S+)$', re.IGNORECASE)

# Direct LAN session: prevents local/system HTTP_PROXY from blocking direct ESP32 IP requests
_DIRECT_HTTP = requests.Session()
_DIRECT_HTTP.trust_env = False


class CameraService:
    """
    Handles camera capture for scheduled checkpoints and instant ESP32/webcam snapshots:
    1. ESP32-WROVER-DEV / ESP32-CAM HTTP Snapshot (/capture) & MJPEG Stream (:81/stream)
    2. RTSP IP Camera (TP-Link Tapo C210 / C232, Hikvision, Dahua, etc.)
    3. Local USB / Laptop Webcam
    4. Mock / Synthetic Classroom Stream (for demo and automated testing)
    """

    @staticmethod
    def normalize_source(camera_source: Optional[str]) -> str:
        source_clean = str(camera_source).strip() if camera_source is not None else ''
        if not source_clean:
            return ''
        if _IPV4_RE.match(source_clean):
            # Bare IP (e.g. 192.168.43.50) -> ESP32 /capture endpoint
            return f"http://{source_clean}/capture"
        if source_clean.lower().startswith(('http://', 'https://')):
            parsed = urlparse(source_clean)
            if parsed.path in ('', '/'):
                return source_clean.rstrip('/') + '/capture'
        return source_clean

    @staticmethod
    def _derive_esp32_capture_url(url: str) -> Optional[str]:
        """Given an ESP32 URL like http://192.168.43.50:81/stream, returns http://192.168.43.50/capture."""
        try:
            parsed = urlparse(url)
            if parsed.hostname:
                return f"{parsed.scheme or 'http'}://{parsed.hostname}/capture"
        except Exception:
            pass
        return None

    @staticmethod
    def _fetch_http_snapshot(url: str, timeout: float = 4.0) -> Tuple[Optional[np.ndarray], Optional[str]]:
        try:
            resp = _DIRECT_HTTP.get(url, timeout=timeout)
            if resp.status_code != 200:
                return None, f"HTTP {resp.status_code} from {url}"
            img_arr = np.frombuffer(resp.content, dtype=np.uint8)
            frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return None, f"Invalid JPEG frame received from {url}"
            return frame, None
        except requests.RequestException as exc:
            return None, f"Cannot reach {url}: {exc}"

    @staticmethod
    def discover_esp32_camera(timeout: float = 0.8) -> Optional[Dict]:
        """
        Scans local ARP neighbors and mDNS (esp32cam.local) bypassing system proxies
        to automatically find an online ESP32 camera endpoint.
        """
        candidates = ['esp32cam.local']
        try:
            arp_out = subprocess.check_output('arp -a', shell=True, text=True, timeout=3)
            for ip in re.findall(r'(\d+\.\d+\.\d+\.\d+)\s+[0-9a-f-]+', arp_out):
                if not (ip.endswith('.255') or ip.startswith(('224.', '239.', '127.', '169.254.'))):
                    if ip not in candidates:
                        candidates.append(ip)
        except Exception:
            pass

        def _probe(host: str) -> Optional[Dict]:
            for path in ('/status', '/capture'):
                url = f"http://{host}{path}"
                try:
                    resp = _DIRECT_HTTP.get(url, timeout=timeout)
                    if resp.status_code == 200:
                        if path == '/status' and 'json' in resp.headers.get('Content-Type', '').lower():
                            info = resp.json()
                            ip_val = info.get('ip') or host
                            return {
                                'ip': ip_val,
                                'capture_url': info.get('capture_url') or f"http://{ip_val}/capture",
                                'stream_url': info.get('stream_url') or f"http://{ip_val}:81/stream",
                                'board': info.get('board', 'ESP32-WROVER-DEV'),
                                'rssi': info.get('rssi'),
                            }
                        if path == '/capture' and resp.content.startswith(b'\xff\xd8'):
                            return {
                                'ip': host,
                                'capture_url': f"http://{host}/capture",
                                'stream_url': f"http://{host}:81/stream",
                                'board': 'ESP32 Camera',
                                'rssi': None,
                            }
                except Exception:
                    continue
            return None

        with ThreadPoolExecutor(max_workers=min(16, max(1, len(candidates)))) as pool:
            futures = {pool.submit(_probe, h): h for h in candidates}
            for fut in as_completed(futures):
                res = fut.result()
                if res:
                    return res
        return None

    @staticmethod
    def _capture_http_snapshots(url: str, target_count: int, interval: float = 0.2) -> Tuple[List[np.ndarray], Optional[str]]:
        frames: List[np.ndarray] = []
        last_err: Optional[str] = None
        for i in range(target_count):
            frame, err = CameraService._fetch_http_snapshot(url, timeout=4.0)
            if frame is not None:
                frames.append(frame)
            else:
                last_err = err
                if i == 0:
                    break
            if i < target_count - 1:
                time.sleep(min(0.25, interval))
        return frames, last_err

    _webcam_lock = threading.Lock()
    _webcam_caps: Dict[int, cv2.VideoCapture] = {}

    @staticmethod
    def _parse_serial_port(camera_source: Optional[str]) -> Optional[str]:
        s = str(camera_source or '').strip()
        m = _SERIAL_RE.match(s)
        return m.group(1).upper() if m and s.upper().startswith(('SERIAL:', 'COM')) else (m.group(1) if m else None)

    @staticmethod
    def _fetch_serial_snapshot(port_name: str, timeout: float = 6.0) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Captures a JPEG frame directly over USB Serial (wired ESP32) via SCAS_SNAP command."""
        try:
            import serial
        except ImportError:
            return None, "pyserial is not installed on server."

        ser = None
        try:
            ser = serial.Serial()
            ser.port = port_name
            ser.baudrate = 115200
            ser.timeout = 0.5
            ser.dtr = False
            ser.rts = False
            ser.open()
            ser.reset_input_buffer()
            ser.write(b"SCAS_SNAP\n")
            ser.flush()

            deadline = time.time() + timeout
            header_buf = b""
            expected_len = None
            marker = b"<<JPEG_START:"
            while time.time() < deadline:
                chunk = ser.read(256)
                if chunk:
                    header_buf += chunk
                    idx = header_buf.find(marker)
                    if idx != -1:
                        end_idx = header_buf.find(b">>", idx + len(marker))
                        if end_idx != -1:
                            len_str = header_buf[idx + len(marker):end_idx].decode('ascii', errors='ignore').strip()
                            if len_str.isdigit():
                                expected_len = int(len_str)
                                nl_after = header_buf.find(b"\n", end_idx)
                                data_start = (nl_after + 1) if nl_after != -1 else (end_idx + 2)
                                payload = bytearray(header_buf[data_start:])
                                break

            if expected_len is None or expected_len <= 0:
                return None, f"No SCAS_SNAP response from {port_name}. Flash v2 firmware to ESP32 or use Wi-Fi URL."

            while len(payload) < expected_len and time.time() < deadline:
                need = expected_len - len(payload)
                more = ser.read(min(4096, need))
                if more:
                    payload.extend(more)

            if len(payload) < expected_len:
                return None, f"Incomplete USB frame from {port_name} ({len(payload)}/{expected_len} bytes)."

            img_arr = np.frombuffer(bytes(payload[:expected_len]), dtype=np.uint8)
            frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return None, f"Invalid JPEG bytes received over USB Serial ({port_name})."
            return frame, None
        except Exception as exc:
            err_str = str(exc)
            if 'PermissionError' in type(exc).__name__ or 'Access is denied' in err_str:
                return None, f"{port_name} is busy (close Arduino Serial Monitor to use USB Wire capture, or use ESP32 Wi-Fi IP /capture)."
            return None, f"Serial capture failed on {port_name}: {err_str}"
        finally:
            if ser is not None and ser.is_open:
                try:
                    ser.close()
                except Exception:
                    pass

    @classmethod
    def _capture_webcam_frames(cls, cam_idx: int, target_count: int, interval: float, live_mode: bool = False) -> Tuple[List[np.ndarray], Optional[str]]:
        """Thread-safe persistent local webcam capture (avoids multi-second DirectShow cold opens during live detection)."""
        frames: List[np.ndarray] = []
        with cls._webcam_lock:
            cap = cls._webcam_caps.get(cam_idx)
            if cap is None or not cap.isOpened():
                backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
                cap = cv2.VideoCapture(cam_idx, backend)
                if not cap.isOpened():
                    return [], f"Failed to open local webcam (index {cam_idx}). Check Windows camera permissions."
                cls._webcam_caps[cam_idx] = cap
                # Warm up initial auto-exposure frame
                for _ in range(3):
                    cap.grab()

            flush_n = 1 if live_mode else 4
            for _ in range(flush_n):
                cap.grab()

            grab_count = 1 if live_mode else min(target_count, 5)
            for i in range(grab_count):
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    frames.append(frame.copy())
                elif i == 0:
                    # Stale handle recovery: reopen once
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cls._webcam_caps.pop(cam_idx, None)
                    backend = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY
                    cap = cv2.VideoCapture(cam_idx, backend)
                    if cap.isOpened():
                        cls._webcam_caps[cam_idx] = cap
                        ret, frame = cap.read()
                        if ret and frame is not None and frame.size > 0:
                            frames.append(frame.copy())
                if i < grab_count - 1 and interval > 0:
                    time.sleep(min(0.25, interval))

        if not frames:
            return [], f"Webcam (index {cam_idx}) returned empty frames."
        return frames, None

    @staticmethod
    def capture_burst(
        camera_source: str,
        duration_seconds: int = 5,
        fps: int = 2,
        camera_type: str = 'AUTO',
        allow_mock_fallback: bool = True,
        live_mode: bool = False
    ) -> Tuple[bool, List[np.ndarray], str]:
        """
        Captures a burst of frames from the camera.
        Supports ESP32 HTTP /capture, ESP32 :81/stream, SERIAL:COMx wired USB, RTSP, local webcam, and MOCK simulator.
        Returns: (success, frames_list, message)
        """
        frames: List[np.ndarray] = []
        target_frame_count = 1 if live_mode else max(2, int(duration_seconds * fps))
        interval = 1.0 / max(1, fps)

        source_clean = CameraService.normalize_source(camera_source)

        is_mock = (
            camera_type == 'MOCK' or
            source_clean.upper() in ['MOCK', 'SIMULATOR', 'TEST']
        )

        if is_mock:
            logger.info("Capturing burst using Mock Classroom Simulator.")
            return CameraService._capture_mock_burst(target_frame_count)

        # USB Serial wired ESP32 capture path (e.g. SERIAL:COM6)
        serial_port = CameraService._parse_serial_port(source_clean)
        if serial_port:
            frame, err = CameraService._fetch_serial_snapshot(serial_port)
            if frame is not None:
                return True, [frame], f"Captured wired USB frame from ESP32 ({serial_port})."
            err_msg = err or f"Failed USB Serial capture on {serial_port}"
            if allow_mock_fallback:
                return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)
            return False, [], err_msg

        # Fast path for local webcam ('0', '1', ...) using persistent thread-safe capture
        if source_clean.isdigit():
            frames, err = CameraService._capture_webcam_frames(int(source_clean), target_frame_count, interval, live_mode=live_mode)
            if frames:
                return True, frames, f"Captured {len(frames)} frame(s) from Webcam ({source_clean})."
            err_msg = err or f"Failed to capture from webcam {source_clean}"
            if allow_mock_fallback:
                return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)
            return False, [], err_msg

        # Fast path for HTTP JPEG snapshot endpoints (e.g. ESP32 http://<ip>/capture)
        lower_src = source_clean.lower()
        if lower_src.startswith(('http://', 'https://')) and '/stream' not in lower_src:
            frames, err = CameraService._capture_http_snapshots(source_clean, 1 if live_mode else min(target_frame_count, 5), interval)
            if frames:
                return True, frames, f"Captured {len(frames)} frame(s) from ESP32 camera ({source_clean})."
            err_msg = err or f"Failed to capture JPEG from {source_clean}"
            if allow_mock_fallback:
                logger.warning(f"{err_msg}. Falling back to simulation mode.")
                return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)
            return False, [], err_msg

        # Try opening physical camera / RTSP / MJPEG stream via OpenCV
        cap = None
        try:
            # Set OpenCV RTSP TCP flag to prevent packet corruption over Wi-Fi
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

            if source_clean.isdigit():
                cap = cv2.VideoCapture(int(source_clean), cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
            else:
                cap = cv2.VideoCapture(source_clean, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                # If an ESP32 :81/stream failed (e.g. already open in browser), fall back to port 80 /capture
                if lower_src.startswith(('http://', 'https://')):
                    cap_url = CameraService._derive_esp32_capture_url(source_clean)
                    if cap_url:
                        frames, _ = CameraService._capture_http_snapshots(cap_url, min(target_frame_count, 4), interval)
                        if frames:
                            return True, frames, f"Captured {len(frames)} frame(s) via ESP32 /capture ({cap_url})."

                err_msg = f"Failed to connect to camera source '{source_clean}'"
                if allow_mock_fallback:
                    logger.warning(f"{err_msg}. Falling back to simulation mode.")
                    return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)
                return False, [], err_msg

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
                err_msg = "No valid frames read from camera stream."
                if allow_mock_fallback:
                    return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)
                return False, [], err_msg

        except Exception as e:
            logger.error(f"Camera capture exception: {e}", exc_info=True)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            err_msg = f"Camera error: {str(e)}"
            if allow_mock_fallback:
                return CameraService._capture_mock_burst(target_frame_count, fallback_note=err_msg)
            return False, [], err_msg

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
        Quick check if ESP32 HTTP camera, RTSP stream, or local webcam responds.
        """
        source_clean = CameraService.normalize_source(source)
        if source_clean.upper() in ['MOCK', 'SIMULATOR', 'TEST', '']:
            return True, "Mock / Simulator stream is available."

        serial_port = CameraService._parse_serial_port(source_clean)
        if serial_port:
            frame, err = CameraService._fetch_serial_snapshot(serial_port)
            if frame is not None:
                h, w = frame.shape[:2]
                return True, f"ESP32 USB Serial online! Snapshot received ({w}x{h}) from {serial_port}."
            return False, err or f"Could not read frame from {serial_port}"

        if source_clean.isdigit():
            frames, err = CameraService._capture_webcam_frames(int(source_clean), 1, 0.0, live_mode=True)
            if frames:
                h, w = frames[0].shape[:2]
                return True, f"Local Webcam ({source_clean}) online! ({w}x{h})"
            return False, err or f"Could not access Webcam ({source_clean})"

        lower_src = source_clean.lower()
        if lower_src.startswith(('http://', 'https://')):
            # Try direct JPEG snapshot first (/capture) or derive /capture from :81/stream
            test_url = source_clean if '/stream' not in lower_src else (
                CameraService._derive_esp32_capture_url(source_clean) or source_clean
            )
            if '/stream' not in test_url.lower():
                frame, err = CameraService._fetch_http_snapshot(test_url, timeout=4.0)
                if frame is not None:
                    h, w = frame.shape[:2]
                    return True, f"ESP32 Camera online! Snapshot received ({w}x{h}) from {test_url}."
                return False, err or f"Could not fetch image from {test_url}"

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        try:
            if source_clean.isdigit():
                cap = cv2.VideoCapture(int(source_clean), cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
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

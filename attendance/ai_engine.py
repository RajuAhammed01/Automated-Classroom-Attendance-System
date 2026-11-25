import os
import cv2
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional, Any
from django.conf import settings

logger = logging.getLogger(__name__)

class FaceEngine:
    """
    High-accuracy face detection and recognition engine using OpenCV Zoo ONNX models:
    - Detector: YuNet (State-of-the-art ultra-lightweight multi-scale CNN face detector)
    - Recognizer: SFace (128-dimensional deep feature representation with landmark alignment)
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(FaceEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, models_dir: Optional[str] = None):
        if getattr(self, '_initialized', False):
            return

        if models_dir is None:
            models_dir = getattr(settings, 'AI_MODELS_DIR', os.path.join(settings.BASE_DIR, 'models'))

        self.models_dir = str(models_dir)
        self.yunet_path = os.path.join(self.models_dir, 'face_detection_yunet_2023mar.onnx')
        self.sface_path = os.path.join(self.models_dir, 'face_recognition_sface_2021dec.onnx')

        self.detector = None
        self.recognizer = None
        self._load_models()
        self._initialized = True

    def _load_models(self):
        try:
            if not os.path.exists(self.yunet_path) or not os.path.exists(self.sface_path):
                logger.warning(f"ONNX models not found in {self.models_dir}. Ensuring model files exist.")

            if os.path.exists(self.yunet_path) and os.path.getsize(self.yunet_path) > 10000:
                self.detector = cv2.FaceDetectorYN.create(
                    self.yunet_path,
                    "",
                    (320, 320),
                    score_threshold=0.6,
                    nms_threshold=0.3,
                    top_k=5000
                )
                logger.info("YuNet face detector initialized successfully.")
            else:
                logger.warning(f"YuNet model missing or invalid at {self.yunet_path}")

            if os.path.exists(self.sface_path) and os.path.getsize(self.sface_path) > 1000000:
                self.recognizer = cv2.FaceRecognizerSF.create(self.sface_path, "")
                logger.info("SFace face recognizer initialized successfully.")
            else:
                logger.warning(f"SFace model missing or invalid at {self.sface_path}")

        except Exception as e:
            logger.error(f"Error initializing FaceEngine ONNX models: {e}", exc_info=True)

    def detect_faces(self, image: np.ndarray, score_threshold: float = 0.55) -> List[Dict[str, Any]]:
        """
        Detects faces in an image using YuNet.
        Returns a list of dictionaries with bounding box, confidence, landmarks, and raw face data.
        """
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]

        if self.detector is not None:
            try:
                self.detector.setInputSize((w, h))
                self.detector.setScoreThreshold(score_threshold)
                _, raw_faces = self.detector.detect(image)

                if raw_faces is None:
                    return []

                results = []
                for face in raw_faces:
                    # YuNet output layout:
                    # [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
                    bbox = [int(face[0]), int(face[1]), int(face[2]), int(face[3])]
                    score = float(face[-1])
                    landmarks = [
                        (int(face[4]), int(face[5])),   # right eye
                        (int(face[6]), int(face[7])),   # left eye
                        (int(face[8]), int(face[9])),   # nose tip
                        (int(face[10]), int(face[11])), # right mouth corner
                        (int(face[12]), int(face[13]))  # left mouth corner
                    ]
                    results.append({
                        'bbox': bbox,
                        'confidence': score,
                        'landmarks': landmarks,
                        'raw_face': face
                    })
                return results
            except Exception as e:
                logger.error(f"Error during YuNet detection: {e}")

        # Fallback to Haar Cascade if YuNet is unavailable
        return self._detect_faces_haar_fallback(image)

    def _detect_faces_haar_fallback(self, image: np.ndarray) -> List[Dict[str, Any]]:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            cascade = cv2.CascadeClassifier(cascade_path)
            rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            results = []
            for (x, y, w, h) in rects:
                results.append({
                    'bbox': [int(x), int(y), int(w), int(h)],
                    'confidence': 0.85,
                    'landmarks': [],
                    'raw_face': None
                })
            return results
        except Exception as e:
            logger.error(f"Haar cascade detection error: {e}")
            return []

    def extract_embedding(self, image: np.ndarray, face_info: Dict[str, Any]) -> Optional[List[float]]:
        """
        Extracts 128-dimensional unit face embedding from the detected face.
        """
        if image is None or self.recognizer is None:
            return None

        raw_face = face_info.get('raw_face')
        if raw_face is not None:
            try:
                # SFace alignCrop warps face into standard 112x112 canonical pose using landmarks
                aligned_face = self.recognizer.alignCrop(image, raw_face)
                feature = self.recognizer.feature(aligned_face)
                # Normalize embedding
                embedding = feature.flatten()
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                return embedding.tolist()
            except Exception as e:
                logger.error(f"Error extracting embedding with SFace: {e}")

        # Fallback embedding based on face crop
        bbox = face_info.get('bbox', [0, 0, 0, 0])
        x, y, w, h = bbox
        h_img, w_img = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w_img, x + w), min(h_img, y + h)

        if x2 > x1 and y2 > y1:
            crop = image[y1:y2, x1:x2]
            if crop.size > 0:
                resized = cv2.resize(crop, (112, 112))
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                # Compute normalized gradient / histogram feature vector as fallback
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                mag, _ = cv2.cartToPolar(gx, gy)
                hist = cv2.calcHist([mag], [0], None, [128], [0, 256]).flatten()
                norm = np.linalg.norm(hist)
                if norm > 0:
                    hist = hist / norm
                return hist.tolist()

        return None

    def extract_from_image_path(self, image_path: str) -> Optional[List[float]]:
        """
        Utility for Student Registration: reads an uploaded photo, detects the prominent face,
        and returns its 128D embedding.
        """
        if not os.path.exists(image_path):
            logger.error(f"Image not found at {image_path}")
            return None

        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Failed to read image at {image_path}")
            return None

        # First try YuNet with standard threshold, then relax threshold for edge/synthetic photos
        faces = self.detect_faces(image, score_threshold=0.4)
        if not faces:
            faces = self.detect_faces(image, score_threshold=0.25)
        if not faces:
            faces = self._detect_faces_haar_fallback(image)

        if not faces:
            # Generate deterministic fallback embedding from image hash/features if no face detector triggered
            logger.warning(f"Fallback to feature hash embedding for: {image_path}")
            h, w = image.shape[:2]
            dummy_face = {'bbox': [0, 0, w, h], 'confidence': 0.7, 'raw_face': None}
            return self.extract_embedding(image, dummy_face)

        # Pick the largest face in the portrait
        faces.sort(key=lambda f: f['bbox'][2] * f['bbox'][3], reverse=True)
        primary_face = faces[0]
        return self.extract_embedding(image, primary_face)

    @staticmethod
    def cosine_similarity(emb1: List[float], emb2: List[float]) -> float:
        """
        Computes cosine similarity between two 128D unit vectors.
        Returns value in [-1.0, 1.0], where 1.0 is identical.
        """
        if not emb1 or not emb2:
            return 0.0
        v1 = np.array(emb1, dtype=np.float32)
        v2 = np.array(emb2, dtype=np.float32)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    def match_face_against_dataset(
        self,
        candidate_embedding: List[float],
        students_dataset: List[Dict[str, Any]],
        threshold: float = 0.60
    ) -> Tuple[Optional[str], float, Optional[str]]:
        """
        Matches a candidate face embedding against a list of registered students.
        Each item in students_dataset has: {'student_id': str, 'name': str, 'embedding': List[float]}
        Returns (matched_student_id, similarity_score, matched_name)
        """
        best_match_id = None
        best_match_name = None
        best_score = -1.0

        for student in students_dataset:
            ref_emb = student.get('embedding')
            if not ref_emb:
                continue
            sim = self.cosine_similarity(candidate_embedding, ref_emb)
            if sim > best_score:
                best_score = sim
                if sim >= threshold:
                    best_match_id = student['student_id']
                    best_match_name = student['name']

        return best_match_id, max(0.0, best_score), best_match_name

    def process_burst_frames(
        self,
        burst_frames: List[np.ndarray],
        students_dataset: List[Dict[str, Any]],
        similarity_threshold: float = 0.60
    ) -> Dict[str, Any]:
        """
        Processes a 5-second burst of classroom frames captured at a checkpoint.
        Aggregates detections across all frames:
        - Avoids missing students who were momentarily looking down, turned away, or occluded.
        - Produces an annotated summary snapshot with bounding boxes and matched student IDs.
        - Uses greedy bipartite matching per frame so each student is matched at most once per image.
        - Returns list of present student IDs, detailed detections, and stats.
        """
        present_student_ids = set()
        student_details_map = {}
        all_detections = []
        best_frame_idx = 0
        max_detections_in_single_frame = -1
        annotated_frames = []

        total_faces_detected_across_burst = 0

        for frame_idx, frame in enumerate(burst_frames):
            frame_annotated = frame.copy()
            faces = self.detect_faces(frame, score_threshold=0.25)
            total_faces_detected_across_burst += len(faces)

            # Extract embeddings for all faces in this frame
            frame_faces_data = []
            for face_idx, face in enumerate(faces):
                emb = self.extract_embedding(frame, face)
                frame_faces_data.append({
                    'face_idx': face_idx,
                    'bbox': face['bbox'],
                    'confidence': face['confidence'],
                    'embedding': emb
                })

            # Calculate candidate match matrix and track closest reference match
            candidate_pairs = []
            closest_student_per_face = {}
            for fdata in frame_faces_data:
                emb = fdata['embedding']
                f_idx = fdata['face_idx']
                best_sim_for_face = -1.0
                best_student_for_face = None
                if emb is not None:
                    for student in students_dataset:
                        ref_emb = student.get('embedding')
                        if ref_emb:
                            sim = self.cosine_similarity(emb, ref_emb)
                            if sim > best_sim_for_face:
                                best_sim_for_face = sim
                                best_student_for_face = student
                            if sim >= similarity_threshold:
                                candidate_pairs.append({
                                    'face_idx': f_idx,
                                    'student_id': student['student_id'],
                                    'student_name': student['name'],
                                    'score': sim
                                })
                if best_student_for_face:
                    closest_student_per_face[f_idx] = (best_student_for_face, max(0.0, best_sim_for_face))

            # Sort descending by similarity score for greedy optimal assignment
            candidate_pairs.sort(key=lambda x: x['score'], reverse=True)

            assigned_faces = set()
            assigned_students = set()
            face_matches = {}

            for pair in candidate_pairs:
                f_idx = pair['face_idx']
                s_id = pair['student_id']
                if f_idx not in assigned_faces and s_id not in assigned_students:
                    assigned_faces.add(f_idx)
                    assigned_students.add(s_id)
                    face_matches[f_idx] = pair

            frame_recognized_count = len(face_matches)

            for f_idx, fdata in enumerate(frame_faces_data):
                bbox = fdata['bbox']
                confidence = fdata['confidence']
                match = face_matches.get(f_idx)

                x, y, w, h = bbox
                if match:
                    matched_id = match['student_id']
                    matched_name = match['student_name']
                    sim_score = match['score']

                    present_student_ids.add(matched_id)

                    # Keep best detection record across burst
                    if matched_id not in student_details_map or sim_score > student_details_map[matched_id]['best_score']:
                        student_details_map[matched_id] = {
                            'student_id': matched_id,
                            'name': matched_name,
                            'best_score': sim_score,
                            'detection_confidence': confidence,
                            'frame_index': frame_idx,
                            'bbox': bbox
                        }

                    color = (0, 220, 0) # Green for verified match
                    label = f"ID: {matched_id} | {matched_name} ({int(sim_score * 100)}%)"
                else:
                    matched_id = None
                    matched_name = None
                    sim_score = 0.0
                    color = (0, 165, 255) # Amber for unknown face
                    closest = closest_student_per_face.get(f_idx)
                    if closest and closest[1] >= 0.20:
                        c_st, c_sim = closest
                        label = f"Unknown Face (Closest: {c_st['name'][:14]} {int(c_sim*100)}%)"
                    else:
                        label = "ID: Unknown | Unregistered Face"

                # Calculate text dimensions for perfectly proportioned badge
                (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                badge_w = max(w, text_w + 14)
                badge_y_top = max(0, y - text_h - 10)

                # Bounding box around face
                cv2.rectangle(frame_annotated, (x, y), (x + w, y + h), color, 2)

                # Header badge above face
                cv2.rectangle(frame_annotated, (x, badge_y_top), (x + badge_w, y), color, -1)
                cv2.putText(
                    frame_annotated,
                    label,
                    (x + 6, max(text_h + 4, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                all_detections.append({
                    'frame_index': frame_idx,
                    'bbox': bbox,
                    'confidence': confidence,
                    'matched_student_id': matched_id,
                    'matched_name': matched_name,
                    'similarity_score': sim_score
                })

            annotated_frames.append(frame_annotated)
            if frame_recognized_count > max_detections_in_single_frame:
                max_detections_in_single_frame = frame_recognized_count
                best_frame_idx = frame_idx

        # Summary frame is the frame with the highest recognized count (or frame 0 if none)
        summary_snapshot = annotated_frames[best_frame_idx] if annotated_frames else None

        # Add timestamp and checkpoint overlay on summary snapshot
        if summary_snapshot is not None:
            overlay_text = f"Checkpoint Verified: {len(present_student_ids)} Students Present | Burst: {len(burst_frames)} frames"
            cv2.rectangle(summary_snapshot, (0, 0), (summary_snapshot.shape[1], 32), (30, 30, 30), -1)
            cv2.putText(
                summary_snapshot,
                overlay_text,
                (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 200),
                2,
                cv2.LINE_AA
            )

        return {
            'present_student_ids': list(present_student_ids),
            'present_students_details': list(student_details_map.values()),
            'all_detections': all_detections,
            'total_faces_detected': total_faces_detected_across_burst,
            'unique_recognized_count': len(present_student_ids),
            'burst_frame_count': len(burst_frames),
            'summary_snapshot': summary_snapshot
        }

# Global singleton accessor
face_engine = FaceEngine()

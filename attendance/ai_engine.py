import os
import cv2
import numpy as np
import logging
from typing import List, Dict, Tuple, Optional, Any
from django.conf import settings

logger = logging.getLogger(__name__)

class MatchResult:
    """
    Structured outcome of matching a candidate face embedding against registered students.
    Backwards-compatible with (matched_student_id, similarity_score, matched_name) tuple unpacking.
    """
    def __init__(
        self,
        matched_student_id: Optional[str],
        similarity_score: float,
        matched_name: Optional[str],
        status: str,
        second_best_score: float = 0.0,
        second_best_student_id: Optional[str] = None,
        second_best_name: Optional[str] = None,
        margin: float = 0.0,
        rejection_reason: Optional[str] = None
    ):
        self.matched_student_id = matched_student_id
        self.similarity_score = float(similarity_score)
        self.matched_name = matched_name
        self.status = status  # 'MATCHED', 'BELOW_THRESHOLD', 'AMBIGUOUS', 'NO_EMBEDDING', 'EMPTY_DATASET'
        self.second_best_score = float(second_best_score)
        self.second_best_student_id = second_best_student_id
        self.second_best_name = second_best_name
        self.margin = float(margin)
        self.rejection_reason = rejection_reason

    def __iter__(self):
        # Allows unpacking as (matched_student_id, similarity_score, matched_name)
        return iter((self.matched_student_id, self.similarity_score, self.matched_name))

    def __getitem__(self, index):
        return (self.matched_student_id, self.similarity_score, self.matched_name)[index]

    def __repr__(self):
        return (
            f"MatchResult(id={self.matched_student_id}, score={self.similarity_score:.3f}, "
            f"name={self.matched_name}, status={self.status}, second_score={self.second_best_score:.3f}, "
            f"margin={self.margin:.3f}, reason={self.rejection_reason})"
        )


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
        Extracts 128-dimensional unit face embedding from the detected face using SFace.
        If SFace recognizer is missing or alignment/feature extraction fails, returns None (Unknown/Unverified).
        """
        if image is None or self.recognizer is None:
            return None

        raw_face = face_info.get('raw_face')
        if raw_face is not None:
            try:
                # SFace alignCrop warps face into standard 112x112 canonical pose using landmarks
                aligned_face = self.recognizer.alignCrop(image, raw_face)
                if aligned_face is None or aligned_face.size == 0:
                    logger.warning("SFace alignCrop returned empty face crop.")
                    return None

                feature = self.recognizer.feature(aligned_face)
                if feature is None or feature.size == 0:
                    logger.warning("SFace feature extraction returned empty array.")
                    return None

                # Normalize embedding
                embedding = feature.flatten()
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                    return embedding.tolist()
                else:
                    logger.warning("Zero-norm SFace feature vector encountered.")
                    return None
            except Exception as e:
                logger.error(f"Error extracting embedding with SFace: {e}")
                return None

        # Landmarks missing (e.g. Haar fallback); without landmarks, SFace alignment cannot proceed
        logger.debug("Cannot extract SFace embedding: raw_face landmarks are missing.")
        return None

    def extract_from_image_path(self, image_path: str) -> Optional[List[float]]:
        """
        Utility for Student Registration: reads an uploaded photo, detects the prominent face,
        and returns its 128D embedding. Returns None if no face or SFace extraction fails.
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
            logger.warning(f"No face detected in reference photo: {image_path}. Returning None.")
            return None

        # Pick the largest face in the portrait
        faces.sort(key=lambda f: f['bbox'][2] * f['bbox'][3], reverse=True)
        primary_face = faces[0]
        return self.extract_embedding(image, primary_face)

    @staticmethod
    def calculate_image_sharpness(image: np.ndarray) -> float:
        """
        Calculates image / face sharpness using the variance of the Laplacian.
        Sharp faces score >= 35.0-40.0; blurry faces fall below this threshold.
        """
        if image is None or image.size == 0:
            return 0.0
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def extract_enrollment_embedding(
        self,
        image: np.ndarray,
        min_face_size: Optional[int] = None,
        min_sharpness: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Validates quality and extracts a 128D SFace embedding from an enrollment reference photo.
        Strictly enforces 3 rejection rules:
        1. Face detection: Must detect a face (prefer YuNet with landmarks).
        2. Face size: Bounding box width and height must meet min_face_size (default from settings: 40px).
        3. Face sharpness: Face region Laplacian variance must meet min_sharpness (default from settings: 35.0).
        """
        if min_face_size is None:
            min_face_size = getattr(settings, 'ENROLLMENT_MIN_FACE_SIZE', 40)
        if min_sharpness is None:
            min_sharpness = getattr(settings, 'ENROLLMENT_MIN_SHARPNESS', 35.0)

        if image is None or image.size == 0:
            return {
                'success': False,
                'embedding': None,
                'error': 'Invalid or empty image provided.',
                'sharpness': 0.0,
                'bbox': [0, 0, 0, 0],
                'confidence': 0.0
            }

        # 1. Detection Check
        faces = self.detect_faces(image, score_threshold=0.4)
        if not faces:
            faces = self.detect_faces(image, score_threshold=0.25)
        if not faces:
            faces = self._detect_faces_haar_fallback(image)

        if not faces:
            return {
                'success': False,
                'embedding': None,
                'error': 'No face detected in enrollment image. Please ensure your face is clearly visible to the camera.',
                'sharpness': 0.0,
                'bbox': [0, 0, 0, 0],
                'confidence': 0.0
            }

        # Select the most prominent face
        faces.sort(key=lambda f: f['bbox'][2] * f['bbox'][3], reverse=True)
        primary_face = faces[0]
        x, y, w, h = primary_face['bbox']
        confidence = primary_face.get('confidence', 0.0)

        # 2. Face Size Check
        if w < min_face_size or h < min_face_size:
            return {
                'success': False,
                'embedding': None,
                'error': f'Detected face is too small ({w}x{h} px). Minimum required size is {min_face_size}x{min_face_size} px. Please move closer to the camera.',
                'sharpness': 0.0,
                'bbox': [x, y, w, h],
                'confidence': confidence
            }

        # 3. Blur / Sharpness Check on the face crop
        ih, iw = image.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + w), min(ih, y + h)
        face_crop = image[y1:y2, x1:x2]
        sharpness = self.calculate_image_sharpness(face_crop)

        if sharpness < min_sharpness:
            return {
                'success': False,
                'embedding': None,
                'error': f'Enrollment photo is too blurry (sharpness: {sharpness:.1f}, minimum required: {min_sharpness:.1f}). Please hold still and ensure good lighting.',
                'sharpness': sharpness,
                'bbox': [x, y, w, h],
                'confidence': confidence
            }

        # 4. SFace Feature Extraction
        embedding = self.extract_embedding(image, primary_face)
        if not embedding or len(embedding) != 128:
            return {
                'success': False,
                'embedding': None,
                'error': 'SFace failed to compute mathematical feature vector for this face angle.',
                'sharpness': sharpness,
                'bbox': [x, y, w, h],
                'confidence': confidence
            }

        return {
            'success': True,
            'embedding': embedding,
            'error': None,
            'sharpness': sharpness,
            'bbox': [x, y, w, h],
            'confidence': confidence
        }

    def extract_enrollment_embedding_from_path(
        self,
        image_path: str,
        min_face_size: Optional[int] = None,
        min_sharpness: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        File path wrapper for extract_enrollment_embedding.
        """
        if not os.path.exists(image_path):
            return {
                'success': False,
                'embedding': None,
                'error': f'File not found at {image_path}',
                'sharpness': 0.0,
                'bbox': [0, 0, 0, 0],
                'confidence': 0.0
            }
        image = cv2.imread(image_path)
        if image is None:
            return {
                'success': False,
                'embedding': None,
                'error': f'Failed to decode image from {image_path}',
                'sharpness': 0.0,
                'bbox': [0, 0, 0, 0],
                'confidence': 0.0
            }
        return self.extract_enrollment_embedding(image, min_face_size=min_face_size, min_sharpness=min_sharpness)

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
        threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None
    ) -> MatchResult:
        """
        Matches a candidate face embedding against registered students with configurable
        similarity threshold and second-best margin check.

        - If best match < threshold -> Rejected as Unknown (BELOW_THRESHOLD).
        - If (best_score - second_best_score) < margin_threshold -> Rejected as Ambiguous (AMBIGUOUS).
        - If best match >= threshold and margin >= margin_threshold -> Accepted (MATCHED).

        Returns MatchResult (compatible with (matched_student_id, similarity_score, matched_name) unpacking).
        """
        if threshold is None:
            threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.45)
        if margin_threshold is None:
            margin_threshold = getattr(settings, 'FACE_MATCH_MARGIN_THRESHOLD', 0.08)

        if not candidate_embedding:
            logger.warning("[MATCH] Candidate embedding is empty or None.")
            return MatchResult(
                matched_student_id=None,
                similarity_score=0.0,
                matched_name=None,
                status="NO_EMBEDDING",
                rejection_reason="Candidate face embedding is empty or extraction failed"
            )

        if not students_dataset:
            logger.warning("[MATCH] Registered students dataset is empty.")
            return MatchResult(
                matched_student_id=None,
                similarity_score=0.0,
                matched_name=None,
                status="EMPTY_DATASET",
                rejection_reason="No enrolled students available in dataset"
            )

        ranked = []
        for student in students_dataset:
            # Multi-image matching: check if student has a list of embeddings or a single embedding
            ref_embs = student.get('embeddings')
            if not ref_embs:
                single_emb = student.get('embedding')
                ref_embs = [single_emb] if single_emb else []
            if not ref_embs:
                continue
            # Use the highest cosine similarity across all enrolled angle samples for this student
            sim = max(self.cosine_similarity(candidate_embedding, emb) for emb in ref_embs)
            ranked.append((sim, student))

        if not ranked:
            return MatchResult(
                matched_student_id=None,
                similarity_score=0.0,
                matched_name=None,
                status="EMPTY_DATASET",
                rejection_reason="No valid reference embeddings in dataset"
            )

        ranked.sort(key=lambda x: x[0], reverse=True)

        best_score, best_student = ranked[0]
        second_score, second_student = (ranked[1][0], ranked[1][1]) if len(ranked) > 1 else (-1.0, None)
        computed_margin = (best_score - second_score) if second_student else 1.0

        second_id = second_student['student_id'] if second_student else None
        second_name = second_student['name'] if second_student else None

        # Check 1: Below similarity threshold
        if best_score < threshold:
            reason = f"Best score ({best_score:.3f}) below threshold ({threshold:.3f})"
            logger.info(
                f"[REJECTED] Unknown face. Best: {best_student['student_id']} ({best_score:.3f}), "
                f"Second: {second_id} ({second_score:.3f}), Threshold: {threshold:.3f}. Reason: {reason}"
            )
            return MatchResult(
                matched_student_id=None,
                similarity_score=max(0.0, best_score),
                matched_name=None,
                status="BELOW_THRESHOLD",
                second_best_score=max(0.0, second_score),
                second_best_student_id=second_id,
                second_best_name=second_name,
                margin=computed_margin,
                rejection_reason=reason
            )

        # Check 2: Ambiguous match within margin threshold
        if second_student is not None and computed_margin < margin_threshold:
            reason = (
                f"Ambiguous match: margin gap ({computed_margin:.3f}) between best match "
                f"'{best_student['student_id']}' ({best_score:.3f}) and runner-up '{second_id}' "
                f"({second_score:.3f}) is below required margin ({margin_threshold:.3f})"
            )
            logger.warning(
                f"[AMBIGUOUS] Match unverified. Best: {best_student['student_id']} ({best_score:.3f}), "
                f"Runner-up: {second_id} ({second_score:.3f}), Margin: {computed_margin:.3f} < {margin_threshold:.3f}. "
                f"Threshold: {threshold:.3f}. Reason: {reason}"
            )
            return MatchResult(
                matched_student_id=None,
                similarity_score=best_score,
                matched_name=None,
                status="AMBIGUOUS",
                second_best_score=max(0.0, second_score),
                second_best_student_id=second_id,
                second_best_name=second_name,
                margin=computed_margin,
                rejection_reason=reason
            )

        # Check 3: Verified match
        logger.info(
            f"[MATCHED] Verified: {best_student['student_id']} ({best_student['name']}) with score {best_score:.3f} "
            f"(threshold: {threshold:.3f}, runner-up: {second_id} at {second_score:.3f}, margin: {computed_margin:.3f} >= {margin_threshold:.3f})"
        )
        return MatchResult(
            matched_student_id=best_student['student_id'],
            similarity_score=best_score,
            matched_name=best_student['name'],
            status="MATCHED",
            second_best_score=max(0.0, second_score),
            second_best_student_id=second_id,
            second_best_name=second_name,
            margin=computed_margin,
            rejection_reason=None
        )

    def process_burst_frames(
        self,
        burst_frames: List[np.ndarray],
        students_dataset: List[Dict[str, Any]],
        similarity_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Processes a 5-second burst of classroom frames captured at a checkpoint.
        Aggregates detections across all frames:
        - Resolves similarity_threshold and margin_threshold from settings if not explicitly passed.
        - Checks each face against students_dataset for both threshold and second-best margin.
        - Flags ambiguous matches when top 2 students are too close (margin < margin_threshold).
        - Applies 1-to-1 greedy bipartite assignment per frame so no student is claimed twice.
        - Produces an annotated summary snapshot with bounding boxes and badges:
            * Green: Verified student match
            * Amber/Yellow: Ambiguous / Unverified match
            * Orange: Unknown / Unregistered face
        - Returns list of present student IDs, detailed detections, and stats.
        """
        if similarity_threshold is None:
            similarity_threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.45)
        if margin_threshold is None:
            margin_threshold = getattr(settings, 'FACE_MATCH_MARGIN_THRESHOLD', 0.08)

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

            # Evaluate each face against the dataset with margin check
            candidate_pairs = []
            face_diagnostics = {}

            for fdata in frame_faces_data:
                emb = fdata['embedding']
                f_idx = fdata['face_idx']

                if emb is None:
                    reason = "SFace landmark or embedding extraction failed"
                    logger.debug(f"Frame {frame_idx} Face {f_idx}: {reason}")
                    face_diagnostics[f_idx] = {
                        'status': 'EXTRACTION_FAILED',
                        'best_score': 0.0,
                        'best_student': None,
                        'second_score': 0.0,
                        'second_student': None,
                        'margin': 0.0,
                        'rejection_reason': reason
                    }
                    continue

                ranked = []
                for student in students_dataset:
                    ref_embs = student.get('embeddings')
                    if not ref_embs:
                        single_emb = student.get('embedding')
                        ref_embs = [single_emb] if single_emb else []
                    if not ref_embs:
                        continue
                    sim = max(self.cosine_similarity(emb, e) for e in ref_embs)
                    ranked.append((sim, student))

                if not ranked:
                    reason = "No reference student embeddings available"
                    face_diagnostics[f_idx] = {
                        'status': 'EMPTY_DATASET',
                        'best_score': 0.0,
                        'best_student': None,
                        'second_score': 0.0,
                        'second_student': None,
                        'margin': 0.0,
                        'rejection_reason': reason
                    }
                    continue

                ranked.sort(key=lambda x: x[0], reverse=True)
                best_sim, best_student = ranked[0]
                second_sim, second_student = (ranked[1][0], ranked[1][1]) if len(ranked) > 1 else (-1.0, None)
                computed_margin = (best_sim - second_sim) if second_student else 1.0

                second_id = second_student['student_id'] if second_student else None

                if best_sim < similarity_threshold:
                    reason = f"Best score ({best_sim:.3f}) below threshold ({similarity_threshold:.3f})"
                    logger.info(
                        f"Frame {frame_idx} Face {f_idx}: Unknown face. Best: {best_student['student_id']} ({best_sim:.3f}), "
                        f"Runner-up: {second_id} ({second_sim:.3f}), Threshold: {similarity_threshold:.3f}. Reason: {reason}"
                    )
                    face_diagnostics[f_idx] = {
                        'status': 'BELOW_THRESHOLD',
                        'best_score': best_sim,
                        'best_student': best_student,
                        'second_score': max(0.0, second_sim),
                        'second_student': second_student,
                        'margin': computed_margin,
                        'rejection_reason': reason
                    }
                elif second_student is not None and computed_margin < margin_threshold:
                    reason = (
                        f"Ambiguous match: margin ({computed_margin:.3f}) < required ({margin_threshold:.3f}) "
                        f"between {best_student['student_id']} ({best_sim:.3f}) and {second_id} ({second_sim:.3f})"
                    )
                    logger.warning(
                        f"Frame {frame_idx} Face {f_idx}: Ambiguous identity rejected. Best: {best_student['student_id']} ({best_sim:.3f}), "
                        f"Runner-up: {second_id} ({second_sim:.3f}), Margin: {computed_margin:.3f} < {margin_threshold:.3f}. Reason: {reason}"
                    )
                    face_diagnostics[f_idx] = {
                        'status': 'AMBIGUOUS',
                        'best_score': best_sim,
                        'best_student': best_student,
                        'second_score': max(0.0, second_sim),
                        'second_student': second_student,
                        'margin': computed_margin,
                        'rejection_reason': reason
                    }
                else:
                    # Clear winner exceeding threshold with sufficient margin above runner-up
                    face_diagnostics[f_idx] = {
                        'status': 'CANDIDATE',
                        'best_score': best_sim,
                        'best_student': best_student,
                        'second_score': max(0.0, second_sim),
                        'second_student': second_student,
                        'margin': computed_margin,
                        'rejection_reason': None
                    }
                    candidate_pairs.append({
                        'face_idx': f_idx,
                        'student_id': best_student['student_id'],
                        'student_name': best_student['name'],
                        'score': best_sim,
                        'margin': computed_margin
                    })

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
                elif s_id in assigned_students:
                    logger.warning(
                        f"Frame {frame_idx} Face {f_idx}: Student {s_id} already assigned to a higher-scoring face. "
                        f"Skipping duplicate assignment for this face to preserve 1-to-1 constraint."
                    )
                    if f_idx in face_diagnostics:
                        face_diagnostics[f_idx]['status'] = 'DUPLICATE_STUDENT_PREVENTED'
                        face_diagnostics[f_idx]['rejection_reason'] = f"Student {s_id} already assigned to another face"

            frame_recognized_count = len(face_matches)

            for f_idx, fdata in enumerate(frame_faces_data):
                bbox = fdata['bbox']
                confidence = fdata['confidence']
                match = face_matches.get(f_idx)
                diag = face_diagnostics.get(f_idx, {})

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
                    status_label = 'VERIFIED'
                    rejection_reason = None
                elif diag.get('status') == 'AMBIGUOUS':
                    matched_id = None
                    matched_name = None
                    sim_score = diag.get('best_score', 0.0)
                    status_label = 'AMBIGUOUS'
                    rejection_reason = diag.get('rejection_reason')

                    best_st = diag.get('best_student')
                    sec_st = diag.get('second_student')
                    b_name = best_st['name'][:12] if best_st else "Candidate 1"
                    s_name = sec_st['name'][:12] if sec_st else "Candidate 2"
                    b_sc = int(diag.get('best_score', 0.0) * 100)
                    s_sc = int(diag.get('second_score', 0.0) * 100)

                    color = (0, 190, 245) # Amber / Yellow for ambiguous face
                    label = f"Ambiguous ({b_name} {b_sc}% vs {s_name} {s_sc}%)"
                else:
                    matched_id = None
                    matched_name = None
                    sim_score = diag.get('best_score', 0.0)
                    status_label = diag.get('status', 'UNKNOWN')
                    rejection_reason = diag.get('rejection_reason', 'Face unrecognized or extraction failed')

                    color = (0, 140, 255) # Orange for unknown face
                    best_st = diag.get('best_student')
                    if best_st and diag.get('best_score', 0.0) >= 0.20:
                        label = f"Unknown (Closest: {best_st['name'][:14]} {int(diag['best_score']*100)}%)"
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
                    'similarity_score': sim_score,
                    'second_best_score': diag.get('second_score', 0.0),
                    'second_best_student_id': diag.get('second_student', {}).get('student_id') if diag.get('second_student') else None,
                    'status': status_label,
                    'rejection_reason': rejection_reason
                })

            annotated_frames.append(frame_annotated)
            if frame_recognized_count > max_detections_in_single_frame:
                max_detections_in_single_frame = frame_recognized_count
                best_frame_idx = frame_idx

        # Summary frame is the frame with the highest recognized count (or frame 0 if none)
        summary_snapshot = annotated_frames[best_frame_idx] if annotated_frames else None

        # Add timestamp and checkpoint overlay on summary snapshot
        if summary_snapshot is not None:
            ambiguous_total = sum(1 for d in all_detections if d.get('status') == 'AMBIGUOUS')
            overlay_text = (
                f"Checkpoint Verified: {len(present_student_ids)} Present | "
                f"Ambiguous: {ambiguous_total} | Burst: {len(burst_frames)} frames"
            )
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

        ambiguous_detections = [d for d in all_detections if d.get('status') == 'AMBIGUOUS']

        return {
            'present_student_ids': list(present_student_ids),
            'present_students_details': list(student_details_map.values()),
            'all_detections': all_detections,
            'ambiguous_detections': ambiguous_detections,
            'ambiguous_count': len(ambiguous_detections),
            'total_faces_detected': total_faces_detected_across_burst,
            'unique_recognized_count': len(present_student_ids),
            'burst_frame_count': len(burst_frames),
            'summary_snapshot': summary_snapshot
        }

# Global singleton accessor
face_engine = FaceEngine()

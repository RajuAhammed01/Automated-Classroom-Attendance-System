import numpy as np
import cv2
import tempfile
import os
from django.test import TestCase, override_settings
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient
from rest_framework import status
from attendance.ai_engine import FaceEngine, MatchResult, face_engine
from attendance.models import Student, StudentFaceSample

def make_normalized_vector(dims=128, non_zero_idx=0, val=1.0):
    """Helper to create a valid unit vector with a primary non-zero coordinate."""
    vec = np.zeros(dims, dtype=np.float32)
    vec[non_zero_idx] = val
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist()

def make_blended_unit_vector(idx1, weight1, idx2, weight2, dims=128):
    """Helper to create a linear combination unit vector."""
    vec = np.zeros(dims, dtype=np.float32)
    vec[idx1] = weight1
    vec[idx2] = weight2
    norm = np.linalg.norm(vec)
    return (vec / norm).tolist()


class FaceRecognitionPhase1Tests(TestCase):
    """
    Phase 1 Test Suite:
    - Correct identity match
    - Incorrect identity rejection (below threshold)
    - Unknown face (unregistered / visitor)
    - Ambiguous identity (runner-up margin violation)
    - Multiple faces in one image (1-to-1 bipartite assignment & collision prevention)
    - SFace extraction failure (clean None return without Sobel fallback)
    """

    def setUp(self):
        self.engine = FaceEngine()

        # Enrolled reference vectors
        self.emb_alice = make_normalized_vector(dims=128, non_zero_idx=0)
        self.emb_bob = make_normalized_vector(dims=128, non_zero_idx=1)
        self.emb_charlie = make_normalized_vector(dims=128, non_zero_idx=2)

        self.students_dataset = [
            {'student_id': 'STU-001', 'name': 'Alice Smith', 'embedding': self.emb_alice},
            {'student_id': 'STU-002', 'name': 'Bob Jones', 'embedding': self.emb_bob},
            {'student_id': 'STU-003', 'name': 'Charlie Brown', 'embedding': self.emb_charlie},
        ]

    # 1. Correct Identity Match
    def test_correct_identity_match(self):
        # Candidate vector: mostly Alice (95%) with slight noise (31%)
        candidate = make_blended_unit_vector(0, 0.95, 3, 0.31)
        sim_alice = self.engine.cosine_similarity(candidate, self.emb_alice)
        self.assertGreater(sim_alice, 0.90)

        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate,
            students_dataset=self.students_dataset,
            threshold=0.45,
            margin_threshold=0.08
        )

        self.assertEqual(result.status, 'MATCHED')
        self.assertEqual(result.matched_student_id, 'STU-001')
        self.assertEqual(result.matched_name, 'Alice Smith')
        self.assertAlmostEqual(result.similarity_score, sim_alice, places=3)
        self.assertGreater(result.margin, 0.08)

        # Verify backwards-compatible 3-element unpacking
        matched_id, score, name = result
        self.assertEqual(matched_id, 'STU-001')
        self.assertEqual(name, 'Alice Smith')

    # 2. Incorrect Identity Rejection (Below Threshold)
    def test_incorrect_identity_rejection(self):
        # Candidate vector: only 30% Alice, 95% on unrelated dimension 10
        candidate = make_blended_unit_vector(0, 0.30, 10, 0.95)
        sim_alice = self.engine.cosine_similarity(candidate, self.emb_alice)
        self.assertLess(sim_alice, 0.45)

        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate,
            students_dataset=self.students_dataset,
            threshold=0.45,
            margin_threshold=0.08
        )

        self.assertEqual(result.status, 'BELOW_THRESHOLD')
        self.assertIsNone(result.matched_student_id)
        self.assertIsNone(result.matched_name)
        self.assertIn('below threshold', result.rejection_reason.lower())

        # Unpacking should yield (None, score, None)
        matched_id, score, name = result
        self.assertIsNone(matched_id)
        self.assertIsNone(name)

    # 3. Unknown Face (Unregistered Person / Visitor)
    def test_unknown_face(self):
        # Visitor face embedding orthogonal to all enrolled students
        candidate = make_normalized_vector(dims=128, non_zero_idx=99)

        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate,
            students_dataset=self.students_dataset,
            threshold=0.45,
            margin_threshold=0.08
        )

        self.assertEqual(result.status, 'BELOW_THRESHOLD')
        self.assertIsNone(result.matched_student_id)
        self.assertAlmostEqual(result.similarity_score, 0.0, places=3)

    # 4. Ambiguous Identity (Runner-up Margin Violation)
    def test_ambiguous_identity(self):
        # Candidate vector: 0.707 Alice and 0.707 Bob (equally similar to both Alice and Bob)
        candidate = make_blended_unit_vector(0, 0.707, 1, 0.707)
        sim_alice = self.engine.cosine_similarity(candidate, self.emb_alice)
        sim_bob = self.engine.cosine_similarity(candidate, self.emb_bob)

        self.assertGreater(sim_alice, 0.45)
        self.assertGreater(sim_bob, 0.45)
        self.assertLess(abs(sim_alice - sim_bob), 0.08)

        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate,
            students_dataset=self.students_dataset,
            threshold=0.45,
            margin_threshold=0.08
        )

        # Critical: must return AMBIGUOUS and NOT assign an identity
        self.assertEqual(result.status, 'AMBIGUOUS')
        self.assertIsNone(result.matched_student_id)
        self.assertIsNone(result.matched_name)
        self.assertIn('ambiguous', result.rejection_reason.lower())

        # Now test that if margin is sufficiently wide, it does match
        candidate_alice_dominant = make_blended_unit_vector(0, 0.90, 1, 0.43)
        result_clear = self.engine.match_face_against_dataset(
            candidate_embedding=candidate_alice_dominant,
            students_dataset=self.students_dataset,
            threshold=0.45,
            margin_threshold=0.08
        )
        self.assertEqual(result_clear.status, 'MATCHED')
        self.assertEqual(result_clear.matched_student_id, 'STU-001')

    # 5. Configurable Settings Verification
    @override_settings(FACE_MATCH_SIMILARITY_THRESHOLD=0.55, FACE_MATCH_MARGIN_THRESHOLD=0.12)
    def test_configurable_settings_override(self):
        # With threshold 0.55, a score of 0.50 should now be rejected
        candidate = make_blended_unit_vector(0, 0.50, 10, 0.86)
        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate,
            students_dataset=self.students_dataset
        )
        self.assertEqual(result.status, 'BELOW_THRESHOLD')

    # 6. SFace Extraction Failure (Clean None without Sobel fallback)
    def test_sface_extraction_failure_returns_none(self):
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)

        # Face info without raw_face landmarks (e.g. Haar detector or corrupted detection)
        face_info_no_landmarks = {
            'bbox': [10, 10, 50, 50],
            'confidence': 0.85,
            'landmarks': [],
            'raw_face': None
        }

        # Must return None (NOT a 128-bin Sobel histogram!)
        embedding = self.engine.extract_embedding(dummy_image, face_info_no_landmarks)
        self.assertIsNone(embedding, "Sobel fallback must be disabled; raw_face=None must yield None.")

        # Non-existent image path must return None
        emb_from_path = self.engine.extract_from_image_path("non_existent_image_12345.jpg")
        self.assertIsNone(emb_from_path)

        # None candidate embedding in matcher must return NO_EMBEDDING status
        match_res = self.engine.match_face_against_dataset(None, self.students_dataset)
        self.assertEqual(match_res.status, 'NO_EMBEDDING')
        self.assertIsNone(match_res.matched_student_id)

    # 7. Multiple Faces in One Image (1-to-1 Bipartite Assignment & Collision Avoidance)
    def test_multiple_faces_one_to_one_assignment(self):
        # Mock burst frame containing 2 faces:
        # Face 0 is Alice (sim 0.95 to Alice, 0.0 to Bob)
        # Face 1 is Bob (sim 0.95 to Bob, 0.0 to Alice)
        emb_face0 = make_blended_unit_vector(0, 0.95, 5, 0.31)
        emb_face1 = make_blended_unit_vector(1, 0.95, 6, 0.31)

        # Mock FaceEngine methods locally for this test
        original_detect = self.engine.detect_faces
        original_extract = self.engine.extract_embedding

        try:
            self.engine.detect_faces = lambda img, score_threshold=0.25: [
                {'bbox': [50, 50, 80, 80], 'confidence': 0.9, 'landmarks': [], 'raw_face': 'f0'},
                {'bbox': [200, 50, 80, 80], 'confidence': 0.9, 'landmarks': [], 'raw_face': 'f1'},
            ]
            self.engine.extract_embedding = lambda img, face: emb_face0 if face['raw_face'] == 'f0' else emb_face1

            fake_frame = np.zeros((300, 400, 3), dtype=np.uint8)
            ai_res = self.engine.process_burst_frames(
                burst_frames=[fake_frame],
                students_dataset=self.students_dataset,
                similarity_threshold=0.45,
                margin_threshold=0.08
            )

            # Both Alice and Bob should be recognized
            self.assertIn('STU-001', ai_res['present_student_ids'])
            self.assertIn('STU-002', ai_res['present_student_ids'])
            self.assertEqual(ai_res['unique_recognized_count'], 2)

            # Verify 1-to-1: face 0 got Alice, face 1 got Bob
            dets = ai_res['all_detections']
            self.assertEqual(len(dets), 2)
            face0_match = next(d for d in dets if d['bbox'] == [50, 50, 80, 80])
            face1_match = next(d for d in dets if d['bbox'] == [200, 50, 80, 80])
            self.assertEqual(face0_match['matched_student_id'], 'STU-001')
            self.assertEqual(face1_match['matched_student_id'], 'STU-002')

        finally:
            self.engine.detect_faces = original_detect
            self.engine.extract_embedding = original_extract

    # 8. Multiple Faces Collision Prevention (Same student claimed by 2 faces)
    def test_multiple_faces_collision_prevention(self):
        # Face 0 and Face 1 both look like Alice:
        # Face 0 has 0.95 similarity to Alice
        # Face 1 has 0.70 similarity to Alice
        emb_face0 = make_blended_unit_vector(0, 0.95, 5, 0.31)
        emb_face1 = make_blended_unit_vector(0, 0.70, 7, 0.71)

        original_detect = self.engine.detect_faces
        original_extract = self.engine.extract_embedding

        try:
            self.engine.detect_faces = lambda img, score_threshold=0.25: [
                {'bbox': [50, 50, 80, 80], 'confidence': 0.9, 'landmarks': [], 'raw_face': 'f0'},
                {'bbox': [200, 50, 80, 80], 'confidence': 0.9, 'landmarks': [], 'raw_face': 'f1'},
            ]
            self.engine.extract_embedding = lambda img, face: emb_face0 if face['raw_face'] == 'f0' else emb_face1

            fake_frame = np.zeros((300, 400, 3), dtype=np.uint8)
            ai_res = self.engine.process_burst_frames(
                burst_frames=[fake_frame],
                students_dataset=self.students_dataset,
                similarity_threshold=0.45,
                margin_threshold=0.08
            )

            # Alice must be recognized exactly ONCE
            self.assertEqual(ai_res['present_student_ids'], ['STU-001'])
            self.assertEqual(ai_res['unique_recognized_count'], 1)

            # Face 0 (higher score) got Alice
            dets = ai_res['all_detections']
            face0_det = next(d for d in dets if d['bbox'] == [50, 50, 80, 80])
            face1_det = next(d for d in dets if d['bbox'] == [200, 50, 80, 80])

            self.assertEqual(face0_det['matched_student_id'], 'STU-001')
            # Face 1 must NOT claim Alice
            self.assertIsNone(face1_det['matched_student_id'])

        finally:
            self.engine.detect_faces = original_detect
            self.engine.extract_embedding = original_extract


class MultiImageEnrollmentAndMatchingTests(TestCase):
    """
    Test suite for multi-image face enrollment and recognition:
    - Enrollment quality gate: reject no face
    - Enrollment quality gate: reject small face (< 40px)
    - Enrollment quality gate: reject blurry face (Laplacian variance < 35.0)
    - Multi-embedding matching: angled sample recognized when frontal alone would fail
    - Backward compatibility: student with only single embedding functions seamlessly
    - Duplicate identity prevention with multi-embedding student
    - Database model: get_all_embeddings and total_sample_count
    - REST API: add, list, and delete face sample
    """

    def setUp(self):
        self.engine = FaceEngine()
        self.client = APIClient()

    # 1. Quality Rejection: No face detected
    def test_enrollment_rejection_no_face(self):
        blank_image = np.zeros((200, 200, 3), dtype=np.uint8)
        res = self.engine.extract_enrollment_embedding(blank_image)

        self.assertFalse(res['success'])
        self.assertIsNone(res['embedding'])
        self.assertIn('No face detected', res['error'])

    # 2. Quality Rejection: Face too small (< 40px)
    def test_enrollment_rejection_small_face(self):
        dummy_img = np.ones((200, 200, 3), dtype=np.uint8) * 128
        original_detect = self.engine.detect_faces

        try:
            # Mock a tiny 25x25 px face
            self.engine.detect_faces = lambda img, score_threshold=0.4: [
                {'bbox': [10, 10, 25, 25], 'confidence': 0.85, 'landmarks': [], 'raw_face': None}
            ]
            res = self.engine.extract_enrollment_embedding(dummy_img, min_face_size=40)

            self.assertFalse(res['success'])
            self.assertIsNone(res['embedding'])
            self.assertIn('too small', res['error'].lower())
            self.assertIn('25x25', res['error'])
        finally:
            self.engine.detect_faces = original_detect

    # 3. Quality Rejection: Face is too blurry (Laplacian variance < 35.0)
    def test_enrollment_rejection_blurry_face(self):
        # A uniform gray image has 0.0 Laplacian variance
        uniform_img = np.ones((100, 100, 3), dtype=np.uint8) * 120
        original_detect = self.engine.detect_faces

        try:
            self.engine.detect_faces = lambda img, score_threshold=0.4: [
                {'bbox': [10, 10, 60, 60], 'confidence': 0.9, 'landmarks': [], 'raw_face': None}
            ]
            res = self.engine.extract_enrollment_embedding(uniform_img, min_sharpness=35.0)

            self.assertFalse(res['success'])
            self.assertIsNone(res['embedding'])
            self.assertIn('blurry', res['error'].lower())
        finally:
            self.engine.detect_faces = original_detect

    # 4. Multi-Embedding Matching: Angled sample match
    def test_multi_image_matching_with_angle_samples(self):
        # Alice has frontal photo (dim 0) and left-angle sample (dim 10)
        alice_frontal = make_normalized_vector(dims=128, non_zero_idx=0)
        alice_left = make_normalized_vector(dims=128, non_zero_idx=10)

        # Bob has frontal photo (dim 1)
        bob_frontal = make_normalized_vector(dims=128, non_zero_idx=1)

        students_dataset = [
            {
                'student_id': 'STU-001',
                'name': 'Alice Smith',
                'embedding': alice_frontal,
                'embeddings': [alice_frontal, alice_left]
            },
            {
                'student_id': 'STU-002',
                'name': 'Bob Jones',
                'embedding': bob_frontal,
                'embeddings': [bob_frontal]
            }
        ]

        # Candidate is Alice turning left: mostly left-angle (dim 10: 92%), noise (dim 4: 39%)
        # It has ZERO similarity to Alice's frontal embedding (dim 0)
        candidate_turned_left = make_blended_unit_vector(10, 0.92, 4, 0.39)

        sim_to_frontal = self.engine.cosine_similarity(candidate_turned_left, alice_frontal)
        sim_to_left = self.engine.cosine_similarity(candidate_turned_left, alice_left)
        self.assertAlmostEqual(sim_to_frontal, 0.0, places=3)
        self.assertGreater(sim_to_left, 0.90)

        # Match using dataset with multi-embeddings
        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate_turned_left,
            students_dataset=students_dataset,
            threshold=0.45,
            margin_threshold=0.08
        )

        self.assertEqual(result.status, 'MATCHED')
        self.assertEqual(result.matched_student_id, 'STU-001')
        self.assertEqual(result.matched_name, 'Alice Smith')
        self.assertAlmostEqual(result.similarity_score, sim_to_left, places=3)

    # 5. Backward Compatibility: Single-embedding student
    def test_backward_compatibility_single_embedding(self):
        charlie_emb = make_normalized_vector(dims=128, non_zero_idx=2)
        dataset_legacy = [
            {'student_id': 'STU-003', 'name': 'Charlie', 'embedding': charlie_emb}
        ]

        candidate = make_blended_unit_vector(2, 0.95, 3, 0.31)
        result = self.engine.match_face_against_dataset(
            candidate_embedding=candidate,
            students_dataset=dataset_legacy,
            threshold=0.45
        )
        self.assertEqual(result.status, 'MATCHED')
        self.assertEqual(result.matched_student_id, 'STU-003')

    # 6. Duplicate Assignment Prevention with Multi-Embedding Student in Burst
    def test_duplicate_prevention_with_multiple_angles(self):
        alice_frontal = make_normalized_vector(dims=128, non_zero_idx=0)
        alice_left = make_normalized_vector(dims=128, non_zero_idx=10)

        students_dataset = [
            {
                'student_id': 'STU-001',
                'name': 'Alice Smith',
                'embeddings': [alice_frontal, alice_left]
            }
        ]

        # Face 0 matches Alice frontal (score 0.95)
        # Face 1 matches Alice left angle (score 0.90)
        emb_face0 = make_blended_unit_vector(0, 0.95, 3, 0.31)
        emb_face1 = make_blended_unit_vector(10, 0.90, 3, 0.43)

        original_detect = self.engine.detect_faces
        original_extract = self.engine.extract_embedding

        try:
            self.engine.detect_faces = lambda img, score_threshold=0.25: [
                {'bbox': [50, 50, 80, 80], 'confidence': 0.9, 'landmarks': [], 'raw_face': 'f0'},
                {'bbox': [200, 50, 80, 80], 'confidence': 0.9, 'landmarks': [], 'raw_face': 'f1'},
            ]
            self.engine.extract_embedding = lambda img, face: emb_face0 if face['raw_face'] == 'f0' else emb_face1

            fake_frame = np.zeros((300, 400, 3), dtype=np.uint8)
            ai_res = self.engine.process_burst_frames(
                burst_frames=[fake_frame],
                students_dataset=students_dataset,
                similarity_threshold=0.45,
                margin_threshold=0.08
            )

            # Alice must be recognized only ONCE despite two matching faces
            self.assertEqual(ai_res['present_student_ids'], ['STU-001'])
            self.assertEqual(ai_res['unique_recognized_count'], 1)
        finally:
            self.engine.detect_faces = original_detect
            self.engine.extract_embedding = original_extract

    # 7. Model Helpers: get_all_embeddings and total_sample_count
    def test_student_model_helpers(self):
        emb_primary = make_normalized_vector(dims=128, non_zero_idx=0)
        emb_sample1 = make_normalized_vector(dims=128, non_zero_idx=5)
        emb_sample2 = make_normalized_vector(dims=128, non_zero_idx=8)

        # Create dummy image for ImageField
        dummy_file = SimpleUploadedFile("test_portrait.jpg", b"\x00\x00\x00", content_type="image/jpeg")

        student = Student.objects.create(
            student_id="TEST-STU-099",
            name="Test User",
            photo=dummy_file,
            face_embedding=emb_primary
        )

        # Initially 1 embedding
        self.assertEqual(student.total_sample_count, 1)
        self.assertEqual(len(student.get_all_embeddings()), 1)

        # Add valid sample
        sample1 = StudentFaceSample.objects.create(
            student=student,
            photo=dummy_file,
            face_embedding=emb_sample1,
            angle_label="LEFT",
            is_valid=True
        )

        # Add second valid sample
        sample2 = StudentFaceSample.objects.create(
            student=student,
            photo=dummy_file,
            face_embedding=emb_sample2,
            angle_label="RIGHT",
            is_valid=True
        )

        # Total is now 3
        self.assertEqual(student.total_sample_count, 3)
        all_embs = student.get_all_embeddings()
        self.assertEqual(len(all_embs), 3)

        # Invalid samples are excluded
        sample2.is_valid = False
        sample2.save()
        self.assertEqual(student.total_sample_count, 2)
        self.assertEqual(len(student.get_all_embeddings()), 2)

    # 8. API Action: Add sample, list samples, and delete sample
    def test_api_face_samples_endpoints(self):
        emb_primary = make_normalized_vector(dims=128, non_zero_idx=0)
        dummy_file = SimpleUploadedFile("portrait.jpg", b"\x00\x00", content_type="image/jpeg")

        student = Student.objects.create(
            student_id="TEST-API-001",
            name="API Student",
            photo=dummy_file,
            face_embedding=emb_primary
        )

        # Mock add_face_sample on model
        sample_emb = make_normalized_vector(dims=128, non_zero_idx=7)
        sample = StudentFaceSample.objects.create(
            student=student,
            photo=dummy_file,
            face_embedding=sample_emb,
            angle_label="LEFT",
            sharpness_score=85.4
        )

        # GET /api/students/{id}/face-samples/
        resp = self.client.get(f'/api/students/{student.id}/face-samples/')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        data = resp.json()
        self.assertEqual(data['student_id'], 'TEST-API-001')
        self.assertEqual(data['total_samples'], 2)
        self.assertEqual(len(data['samples']), 1)
        self.assertEqual(data['samples'][0]['angle_label'], 'LEFT')

        # DELETE /api/students/{id}/delete-sample/{sample_id}/
        del_resp = self.client.delete(f'/api/students/{student.id}/delete-sample/{sample.id}/')
        self.assertEqual(del_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(student.face_samples.count(), 0)
        self.assertEqual(student.total_sample_count, 1)


class SimpleCameraAndAttendanceFlowTests(TestCase):
    """
    Verifies the simple end-to-end flow:
    1. Camera URL normalization & saving default camera config
    2. Capture -> Compare -> Auto-record PRESENT attendance in DB
    3. Direct raw JPEG POST (ESP32 upload) & multipart photo upload
    4. Unreachable explicit camera returns clear 502 error instead of silent mock fallback
    """

    def setUp(self):
        self.client = APIClient()
        self.emb_alice = make_normalized_vector(dims=128, non_zero_idx=0)
        dummy_file = SimpleUploadedFile("alice.jpg", b"\xff\xd8\xff\xe0", content_type="image/jpeg")
        from attendance.models import Course, ClassSession, AttendanceRecord, CameraConfig
        self.course = Course.objects.create(code="CSE-TEST", title="Test Course")
        self.student = Student.objects.create(
            student_id="STU-101",
            name="Alice Test",
            photo=dummy_file,
            face_embedding=self.emb_alice,
            is_active=True
        )
        self.course.students.add(self.student)
        self.ClassSession = ClassSession
        self.AttendanceRecord = AttendanceRecord
        self.CameraConfig = CameraConfig

    def test_camera_source_normalization_and_config_api(self):
        from attendance.camera_service import CameraService
        self.assertEqual(CameraService.normalize_source("192.168.43.50"), "http://192.168.43.50/capture")
        self.assertEqual(CameraService.normalize_source("http://192.168.43.50"), "http://192.168.43.50/capture")
        self.assertEqual(CameraService.normalize_source("http://192.168.43.50:81/stream"), "http://192.168.43.50:81/stream")
        self.assertEqual(CameraService.normalize_source("SERIAL:COM6"), "SERIAL:COM6")
        self.assertEqual(CameraService._parse_serial_port("SERIAL:COM6"), "COM6")
        self.assertEqual(CameraService._parse_serial_port("COM6"), "COM6")

        resp = self.client.post('/api/camera/config/', {'camera_source': '192.168.43.50'}, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.json()['camera_source'], 'http://192.168.43.50/capture')
        self.assertEqual(self.CameraConfig.objects.filter(is_default=True).count(), 1)

        get_resp = self.client.get('/api/camera/config/')
        self.assertEqual(get_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(get_resp.json()['camera_source'], 'http://192.168.43.50/capture')

    def test_instant_capture_records_attendance_in_db(self):
        # Create dummy JPEG bytes inside an isolated MEDIA_ROOT so real burst_pictures stay clean
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode('.jpg', img)
        self.assertTrue(ok)
        jpg_bytes = encoded.tobytes()

        original_detect = face_engine.detect_faces
        original_extract = face_engine.extract_embedding
        with tempfile.TemporaryDirectory() as tmp_media:
            with override_settings(MEDIA_ROOT=tmp_media):
                try:
                    face_engine.detect_faces = lambda im, score_threshold=0.25: [
                        {'bbox': [60, 40, 80, 80], 'confidence': 0.95, 'landmarks': [], 'raw_face': 'f0'}
                    ]
                    face_engine.extract_embedding = lambda im, face: make_blended_unit_vector(0, 0.98, 4, 0.19)

                    resp = self.client.post(
                        '/api/camera/instant-capture/',
                        data=jpg_bytes,
                        content_type='image/jpeg'
                    )
                    self.assertEqual(resp.status_code, status.HTTP_200_OK)
                    data = resp.json()
                    self.assertTrue(data['success'])
                    self.assertEqual(data['recognized_count'], 1)
                    self.assertEqual(data['present_student_ids'], ['STU-101'])
                    self.assertEqual(data['attendance_stats']['present_count'], 1)

                    rec = self.AttendanceRecord.objects.get(student=self.student)
                    self.assertEqual(rec.effective_status, 'PRESENT')

                    # Verify that a 'Dashboard quick toggle' -> ABSENT gets automatically reset back to PRESENT on re-detection
                    ov_resp = self.client.post(f'/api/attendance/{rec.id}/override/', {
                        'override_status': 'ABSENT',
                        'reason': 'Dashboard quick toggle'
                    }, format='json')
                    self.assertEqual(ov_resp.status_code, status.HTTP_200_OK)
                    rec.refresh_from_db()
                    self.assertEqual(rec.effective_status, 'ABSENT')

                    resp2 = self.client.post(
                        '/api/camera/instant-capture/',
                        data=jpg_bytes,
                        content_type='image/jpeg'
                    )
                    self.assertEqual(resp2.status_code, status.HTTP_200_OK)
                    rec.refresh_from_db()
                    self.assertEqual(rec.effective_status, 'PRESENT')
                    self.assertFalse(rec.is_manually_overridden)
                finally:
                    face_engine.detect_faces = original_detect
                    face_engine.extract_embedding = original_extract

    @override_settings(DEBUG=True)
    def test_unreachable_explicit_http_camera_returns_error(self):
        from attendance.camera_service import CameraService
        original_fetch = CameraService._fetch_http_snapshot
        try:
            CameraService._fetch_http_snapshot = staticmethod(lambda url, timeout=4.0: (None, f"Cannot reach {url}"))
            resp = self.client.post(
                '/api/camera/instant-capture/',
                {'camera_source': 'http://192.0.2.99/capture'},
                format='json'
            )
            self.assertEqual(resp.status_code, status.HTTP_502_BAD_GATEWAY)
            self.assertFalse(resp.json()['success'])
            self.assertIn('Cannot reach', resp.json()['message'])
        finally:
            CameraService._fetch_http_snapshot = original_fetch


class ProjectWorkflowExpansionTests(TestCase):
    """
    Covers:
    1. Max 4 capture sessions limit + HH:MM clock schedule parsing
    2. Dynamic 4-session attendance evaluation rules
    3. Simulated (dummy) RFID entry cross-verification matrix
    4. Temporary Leave excuse window, RETURNED transition, and OVERDUE transition
    5. Web routes (/leave-request/ and /sessions/<id>/) rendering HTTP 200
    """

    def setUp(self):
        from django.utils import timezone
        from attendance.models import (
            Course, ClassSession, Checkpoint, CheckpointDetection,
            AttendanceRecord, RFIDEntryRecord, TemporaryLeaveRequest
        )
        self.timezone = timezone
        self.Course = Course
        self.ClassSession = ClassSession
        self.Checkpoint = Checkpoint
        self.CheckpointDetection = CheckpointDetection
        self.AttendanceRecord = AttendanceRecord
        self.RFIDEntryRecord = RFIDEntryRecord
        self.TemporaryLeaveRequest = TemporaryLeaveRequest

        self.client = APIClient()
        self.course = Course.objects.create(code="CSE-405", title="Distributed Systems")

        self.students = []
        for idx, (sid, name) in enumerate([
            ("STU-A", "Student A"),
            ("STU-B", "Student B"),
            ("STU-C", "Student C"),
            ("STU-D", "Student D"),
            ("STU-E", "Student E"),
        ]):
            st = Student.objects.create(
                student_id=sid,
                name=name,
                roll_number=f"24-{idx+1:02d}",
                face_embedding=make_normalized_vector(dims=128, non_zero_idx=idx),
                is_active=True,
            )
            self.course.students.add(st)
            self.students.append(st)

    def test_max_4_capture_sessions_and_hhmm_parsing(self):
        # Creating a session with 5 capture sessions must be rejected with 400
        resp_5 = self.client.post('/api/sessions/', {
            'session_code': 'SESS-MAX-5',
            'course': self.course.id,
            'checkpoint_minutes': '10,25,45,60,75',
        }, format='json')
        self.assertEqual(resp_5.status_code, status.HTTP_400_BAD_REQUEST)

        # Creating a session with 4 HH:MM capture times succeeds
        start_dt = self.timezone.now().replace(hour=10, minute=0, second=0, microsecond=0)
        resp_4 = self.client.post('/api/sessions/', {
            'session_code': 'SESS-HHMM-4',
            'course': self.course.id,
            'start_time': start_dt.isoformat(),
            'checkpoint_minutes': '10:15,10:45,11:15,11:45',
        }, format='json')
        self.assertEqual(resp_4.status_code, status.HTTP_201_CREATED)
        session = self.ClassSession.objects.get(session_code='SESS-HHMM-4')
        self.assertEqual(session.checkpoints.count(), 4)
        self.assertEqual(
            list(session.checkpoints.values_list('target_minute', flat=True).order_by('checkpoint_number')),
            [15, 45, 75, 105]
        )

        # Updating checkpoints to 5 entries must fail with 400
        upd_5 = self.client.post(f'/api/sessions/{session.id}/update-checkpoints/', {
            'checkpoint_minutes': '10,20,30,40,50'
        }, format='json')
        self.assertEqual(upd_5.status_code, status.HTTP_400_BAD_REQUEST)

    def test_dynamic_4_session_evaluation_rules(self):
        session = self.ClassSession.objects.create(
            session_code='SESS-4CP',
            course=self.course,
            checkpoint_minutes='15,35,55,75',
            status='IN_PROGRESS'
        )
        session.create_or_sync_checkpoints()
        cps = list(session.checkpoints.all().order_by('checkpoint_number'))
        for cp in cps:
            cp.status = 'COMPLETED'
            cp.executed_at = cp.scheduled_time
            cp.save()

        # Student A detected in 3/4 -> PRESENT
        for cp in cps[:3]:
            self.CheckpointDetection.objects.create(checkpoint=cp, student=self.students[0], similarity_score=0.9)
        # Student B detected in 2/4 -> FLAGGED (partial under 4-session threshold >= 3)
        for cp in cps[:2]:
            self.CheckpointDetection.objects.create(checkpoint=cp, student=self.students[1], similarity_score=0.9)
        # Student C detected in 1/4 -> FLAGGED
        self.CheckpointDetection.objects.create(checkpoint=cps[0], student=self.students[2], similarity_score=0.9)
        # Student D detected in 0/4 -> ABSENT

        session.evaluate_attendance()
        rec_a = self.AttendanceRecord.objects.get(session=session, student=self.students[0])
        rec_b = self.AttendanceRecord.objects.get(session=session, student=self.students[1])
        rec_c = self.AttendanceRecord.objects.get(session=session, student=self.students[2])
        rec_d = self.AttendanceRecord.objects.get(session=session, student=self.students[3])

        self.assertEqual(rec_a.final_status, 'PRESENT')
        self.assertEqual(rec_b.final_status, 'FLAGGED')
        self.assertEqual(rec_c.final_status, 'FLAGGED')
        self.assertEqual(rec_d.final_status, 'ABSENT')

    def test_simulated_rfid_cross_verification_matrix(self):
        session = self.ClassSession.objects.create(
            session_code='SESS-RFID',
            course=self.course,
            checkpoint_minutes='25,50,65',
            status='IN_PROGRESS'
        )
        session.create_or_sync_checkpoints()
        cps = list(session.checkpoints.all().order_by('checkpoint_number'))
        for cp in cps:
            cp.status = 'COMPLETED'
            cp.executed_at = cp.scheduled_time
            cp.save()

        st_a, st_b, st_c, st_d, st_e = self.students
        # A & B: detected in 2 checkpoints -> Face=Yes
        for st in (st_a, st_b):
            self.CheckpointDetection.objects.create(checkpoint=cps[0], student=st, similarity_score=0.9)
            self.CheckpointDetection.objects.create(checkpoint=cps[1], student=st, similarity_score=0.9)
        # D: detected in 2 checkpoints (Face=Yes) WITHOUT RFID
        self.CheckpointDetection.objects.create(checkpoint=cps[0], student=st_d, similarity_score=0.9)
        self.CheckpointDetection.objects.create(checkpoint=cps[1], student=st_d, similarity_score=0.9)
        # C: NOT detected (Face=No), HAS RFID
        # E: NOT detected (Face=No), NO RFID

        resp = self.client.post(f'/api/sessions/{session.id}/simulate-rfid/', {
            'student_ids': [st_a.id, st_b.id, st_c.id]
        }, format='json')
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.json()['rfid_count'], 3)

        rec_a = self.AttendanceRecord.objects.get(session=session, student=st_a)
        rec_b = self.AttendanceRecord.objects.get(session=session, student=st_b)
        rec_c = self.AttendanceRecord.objects.get(session=session, student=st_c)
        rec_d = self.AttendanceRecord.objects.get(session=session, student=st_d)
        rec_e = self.AttendanceRecord.objects.get(session=session, student=st_e)

        self.assertEqual(rec_a.final_status, 'PRESENT')
        self.assertIn('Verified', rec_a.verification_note)
        self.assertEqual(rec_b.final_status, 'PRESENT')
        self.assertEqual(rec_c.final_status, 'FLAGGED')
        self.assertIn('Proxy', rec_c.verification_note)
        self.assertEqual(rec_d.final_status, 'FLAGGED')
        self.assertIn('without initial RFID', rec_d.verification_note)
        self.assertEqual(rec_e.final_status, 'ABSENT')

    def test_temporary_leave_excuse_return_and_overdue(self):
        base = self.timezone.now() - self.timezone.timedelta(minutes=50)
        session = self.ClassSession.objects.create(
            session_code='SESS-LEAVE',
            course=self.course,
            start_time=base,
            checkpoint_minutes='15,35,55',
            status='IN_PROGRESS'
        )
        session.create_or_sync_checkpoints()
        cps = list(session.checkpoints.all().order_by('checkpoint_number'))
        for cp in cps:
            cp.status = 'COMPLETED'
            cp.executed_at = cp.scheduled_time
            cp.save()

        st_leave = self.students[0]
        st_overdue = self.students[1]

        # Student 0: Present at CP1 (t+15m), on approved 12m leave covering CP2 (t+35m), returned at CP3 (t+55m)
        self.CheckpointDetection.objects.create(checkpoint=cps[0], student=st_leave, similarity_score=0.9)
        self.CheckpointDetection.objects.create(checkpoint=cps[2], student=st_leave, similarity_score=0.9)
        lv_ok = self.TemporaryLeaveRequest.objects.create(
            session=session,
            student=st_leave,
            reason='Medical Room',
            duration_minutes=12,
            leave_time=cps[1].scheduled_time - self.timezone.timedelta(minutes=3),
            expected_return_time=cps[1].scheduled_time + self.timezone.timedelta(minutes=9),
        )

        # Student 1: Approved 5m leave earlier that is now past expected_return_time without any later detection -> OVERDUE
        lv_late = self.TemporaryLeaveRequest.objects.create(
            session=session,
            student=st_overdue,
            reason='Restroom',
            duration_minutes=5,
            leave_time=base + self.timezone.timedelta(minutes=10),
            expected_return_time=base + self.timezone.timedelta(minutes=15),
        )

        session.evaluate_attendance()
        lv_ok.refresh_from_db()
        lv_late.refresh_from_db()
        rec_leave = self.AttendanceRecord.objects.get(session=session, student=st_leave)

        self.assertEqual(lv_ok.status, 'RETURNED')
        self.assertEqual(rec_leave.final_status, 'PRESENT')
        self.assertEqual(lv_late.status, 'OVERDUE')

    def test_leave_api_and_url_routing(self):
        from django.urls import resolve
        session = self.ClassSession.objects.create(
            session_code='SESS-WEB-200',
            course=self.course,
            checkpoint_minutes='20,40,60',
            status='IN_PROGRESS'
        )
        session.create_or_sync_checkpoints()

        # Verify URL routing & leave request REST workflow + follow-up checkpoint creation (max 4)
        self.assertEqual(resolve('/leave-request/').view_name, 'leave_request_portal')
        self.assertEqual(resolve(f'/sessions/{session.id}/').view_name, 'session_detail')

        resp = self.client.post('/api/leave-requests/', {
            'session': session.id,
            'student': self.students[0].id,
            'reason': 'Restroom',
            'duration_minutes': 10,
            'schedule_follow_up': True,
        }, format='json')
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        self.assertTrue(resp.json()['follow_up_scheduled'])
        self.assertEqual(session.checkpoints.count(), 4)

        leave_id = resp.json()['id']
        ret_resp = self.client.post(f'/api/leave-requests/{leave_id}/mark-returned/', {}, format='json')
        self.assertEqual(ret_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(ret_resp.json()['status'], 'RETURNED')

        csv_resp = self.client.get(f'/api/sessions/{session.id}/export-csv/')
        self.assertEqual(csv_resp.status_code, status.HTTP_200_OK)
        self.assertIn('RFID Entry', csv_resp.content.decode('utf-8'))

import os
import cv2
import logging
from django.utils import timezone
from django.conf import settings
from .models import Checkpoint, CheckpointDetection, Student
from .ai_engine import face_engine
from .camera_service import CameraService

logger = logging.getLogger(__name__)

def execute_checkpoint(checkpoint_id: int) -> dict:
    """
    Executes the scheduled checkpoint:
    1. Updates checkpoint status to RUNNING.
    2. Takes a 5-second photo burst from camera (RTSP Tapo / Webcam / Simulation).
    3. Runs AI face detection and feature matching against registered student embeddings.
    4. Aggregates multi-frame burst results (guarantees momentary looking down doesn't cause false absent).
    5. Stores detection records and annotated snapshot image.
    6. Automatically re-evaluates student attendance statuses:
       - Present in 2 or 3 checkpoints -> PRESENT
       - Present in 1 checkpoint -> FLAGGED / PARTIAL
       - Present in 0 checkpoints -> ABSENT
    """
    try:
        checkpoint = Checkpoint.objects.select_related('session', 'session__course').get(id=checkpoint_id)
    except Checkpoint.DoesNotExist:
        logger.error(f"Checkpoint ID {checkpoint_id} not found.")
        return {'success': False, 'error': f"Checkpoint {checkpoint_id} not found."}

    session = checkpoint.session
    course = session.course
    logger.info(f"Starting execution of Checkpoint {checkpoint.checkpoint_number} for Session {session.session_code}")

    checkpoint.status = 'RUNNING'
    checkpoint.save(update_fields=['status'])

    # 1. Capture 5-second photo burst
    success, burst_frames, cam_msg = CameraService.capture_burst(
        camera_source=session.camera_source,
        duration_seconds=session.burst_duration_seconds,
        fps=session.burst_fps,
        camera_type=session.camera_type
    )

    if not success or not burst_frames:
        checkpoint.status = 'FAILED'
        checkpoint.execution_log = f"Camera burst capture failed: {cam_msg}"
        checkpoint.save(update_fields=['status', 'execution_log'])
        return {'success': False, 'error': cam_msg}

    # 2. Prepare enrolled student embeddings dataset (including multi-angle samples)
    enrolled_students = course.students.filter(is_active=True).prefetch_related('face_samples')
    students_dataset = []
    for s in enrolled_students:
        all_embs = s.get_all_embeddings()
        if all_embs:
            students_dataset.append({
                'student_id': s.student_id,
                'name': s.name,
                'embedding': s.face_embedding,
                'embeddings': all_embs,
                'student_obj': s
            })

    # 3. Process burst frames with AI Face Engine
    threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.45)
    margin = getattr(settings, 'FACE_MATCH_MARGIN_THRESHOLD', 0.08)
    ai_results = face_engine.process_burst_frames(
        burst_frames=burst_frames,
        students_dataset=students_dataset,
        similarity_threshold=threshold,
        margin_threshold=margin
    )

    # 4. Save summary snapshot image
    snapshot_filename = None
    summary_snapshot = ai_results.get('summary_snapshot')
    if summary_snapshot is not None:
        snapshots_dir = os.path.join(settings.MEDIA_ROOT, 'checkpoints', 'snapshots')
        os.makedirs(snapshots_dir, exist_ok=True)
        fname = f"cp_{checkpoint.id}_session_{session.id}_{int(timezone.now().timestamp())}.jpg"
        fpath = os.path.join(snapshots_dir, fname)
        cv2.imwrite(fpath, summary_snapshot)
        snapshot_filename = f"checkpoints/snapshots/{fname}"

    # 5. Clear old detections for this checkpoint if any (e.g. re-run)
    checkpoint.detections.all().delete()

    # 6. Save new detection records for recognized students
    student_obj_map = {s['student_id']: s['student_obj'] for s in students_dataset}
    saved_detections = []

    for det in ai_results.get('present_students_details', []):
        sid = det['student_id']
        st_obj = student_obj_map.get(sid)
        if st_obj:
            d_obj = CheckpointDetection.objects.create(
                checkpoint=checkpoint,
                student=st_obj,
                similarity_score=det['best_score'],
                detection_confidence=det['detection_confidence'],
                box_coordinates=det['bbox'],
                frame_index=det['frame_index']
            )
            saved_detections.append(d_obj)

    # 7. Update Checkpoint metrics
    checkpoint.burst_frames_captured = ai_results['burst_frame_count']
    checkpoint.total_faces_detected = ai_results['total_faces_detected']
    checkpoint.unique_students_recognized = ai_results['unique_recognized_count']
    if snapshot_filename:
        checkpoint.summary_snapshot = snapshot_filename
    checkpoint.status = 'COMPLETED'
    checkpoint.executed_at = timezone.now()
    checkpoint.execution_log = (
        f"Capture: {cam_msg}\n"
        f"Burst frames: {ai_results['burst_frame_count']}, Total faces detected: {ai_results['total_faces_detected']}\n"
        f"Unique recognized students: {ai_results['unique_recognized_count']}, Ambiguous/Unverified: {ai_results.get('ambiguous_count', 0)}\n"
        f"Recognized IDs: {', '.join(ai_results['present_student_ids'])}"
    )
    checkpoint.save()

    # 8. Automatically recalculate overall session attendance records
    session.evaluate_attendance()

    logger.info(
        f"Checkpoint {checkpoint.checkpoint_number} completed. "
        f"{ai_results['unique_recognized_count']} students verified present."
    )

    return {
        'success': True,
        'checkpoint_id': checkpoint.id,
        'checkpoint_number': checkpoint.checkpoint_number,
        'target_minute': checkpoint.target_minute,
        'unique_recognized_count': ai_results['unique_recognized_count'],
        'present_student_ids': ai_results['present_student_ids'],
        'snapshot_url': checkpoint.summary_snapshot.url if checkpoint.summary_snapshot else None,
        'attendance_stats': session.get_attendance_statistics()
    }

import os
import sys
import time
import shutil
import cv2
import django

# Setup Django environment locally
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_attendance.settings')
django.setup()

from django.conf import settings
from django.utils import timezone
from attendance.models import Course, ClassSession, Checkpoint, CheckpointDetection, Student, AttendanceRecord
from attendance.ai_engine import face_engine
from attendance.camera_service import CameraService

def run_timed_camera_bursts(camera_source='0', camera_type='WEBCAM'):
    """
    Executes scheduled camera bursts:
    1. At 10s: captures 5-second burst from camera module.
       - Saves all individual frames taken during the 5s burst.
       - Identifies who is present.
       - Saves the annotated burst picture 1.
    2. At 15s: captures 5-second burst from camera module.
       - Saves all individual frames taken during the 5s burst.
       - Identifies who is present.
       - Saves the annotated burst picture 2.
    3. At 20s: captures 5-second burst from camera module.
       - Saves all individual frames taken during the 5s burst.
       - Identifies who is present.
       - Saves the annotated burst picture 3.
    4. Computes final attendance status based on 2-3 / 1 / 0 rules.
    """
    print("\n" + "=" * 75)
    print(" 📸 SMART CHECKPOINT ATTENDANCE - 5-SECOND BURST EXECUTION")
    print(" Checkpoint 1: at 10s (5s burst) | Checkpoint 2: at 15s (5s burst) | Checkpoint 3: at 20s (5s burst)")
    print(" All pictures taken from the 5s camera bursts will be saved.")
    print("=" * 75)

    burst_dir = os.path.join(settings.MEDIA_ROOT, 'burst_pictures')
    snapshots_dir = os.path.join(settings.MEDIA_ROOT, 'checkpoints', 'snapshots')
    os.makedirs(burst_dir, exist_ok=True)
    os.makedirs(snapshots_dir, exist_ok=True)

    # Initialize course & session
    course, _ = Course.objects.get_or_create(
        code="CSE-401",
        defaults={
            'title': "Computer Vision & Edge AI",
            'instructor_name': "Dr. Sarah Johnson",
            'room_number': "Room 402",
            'default_duration_minutes': 80,
            'default_checkpoints': "25,50,65"
        }
    )

    session_code = f"TIMED-5S-BURST-{int(time.time())}"
    session = ClassSession.objects.create(
        course=course,
        session_code=session_code,
        title="Live 5s Burst Verification (10s, 15s, 20s)",
        room="Room 402 / Camera 0",
        camera_type=camera_type,
        camera_source=camera_source,
        burst_duration_seconds=5,
        burst_fps=2,
        checkpoint_minutes="1,2,3",
        status='IN_PROGRESS'
    )

    # Initialize attendance records for all enrolled students
    for st in course.students.filter(is_active=True):
        AttendanceRecord.objects.get_or_create(session=session, student=st, defaults={'final_status': 'ABSENT'})

    # Prepare enrolled students dataset for AI matching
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

    print(f"[*] Live Session: {session.session_code}")
    print(f"[*] Camera Source: '{camera_source}' ({camera_type})")
    print(f"[*] Registered Student Dataset: {len(students_dataset)} students with 128D embeddings")
    print(f"[*] Storage: media/burst_pictures/")

    targets = [
        {'step': 1, 'target_sec': 10, 'label': '10s'},
        {'step': 2, 'target_sec': 15, 'label': '15s'},
        {'step': 3, 'target_sec': 20, 'label': '20s'},
    ]

    checkpoint_results = []
    start_time = time.time()

    print("\n" + "-" * 75)
    print("⏱️  STARTING TIMED SEQUENCE (t = 0.0s)")
    print("-" * 75)

    for item in targets:
        step = item['step']
        target_sec = item['target_sec']
        lbl = item['label']

        # Countdown wait
        while True:
            elapsed = time.time() - start_time
            remaining = target_sec - elapsed
            if remaining <= 0:
                break
            sys.stdout.write(f"\r⏳ [Timer: {elapsed:4.1f}s / Next: Checkpoint {step} ({lbl}) in {remaining:3.1f}s] Waiting...")
            sys.stdout.flush()
            time.sleep(min(0.2, remaining))

        actual_time = time.time() - start_time
        print(f"\n\n⚡ [CHECKPOINT {step} TRIGGERED AT t = {actual_time:.1f}s]")
        print(f"[*] Running camera module ({camera_source}) for a 5-second burst...")

        # Create database Checkpoint record
        cp_obj = Checkpoint.objects.create(
            session=session,
            checkpoint_number=step,
            target_minute=step,
            scheduled_time=timezone.now(),
            status='RUNNING'
        )

        # Capture 5-second burst from camera (e.g. 5 seconds at 2 fps = 10 frames)
        success, burst_frames, cam_msg = CameraService.capture_burst(
            camera_source=camera_source,
            duration_seconds=5,
            fps=2,
            camera_type=camera_type
        )

        print(f"[*] Camera Burst Captured: {cam_msg} ({len(burst_frames)} frames taken over 5 seconds)")

        if not success or not burst_frames:
            print(f"[!] Warning: Camera capture returned no frames. Generating fallback simulation frames.")
            success, burst_frames, cam_msg = CameraService._capture_mock_burst(8)

        # SAVE ALL INDIVIDUAL FRAMES TAKEN DURING THIS 5s BURST
        frames_dir = os.path.join(burst_dir, f"checkpoint_{step}_{lbl}_5s_frames")
        os.makedirs(frames_dir, exist_ok=True)
        saved_frame_paths = []
        for f_idx, frame in enumerate(burst_frames, start=1):
            frame_fname = f"frame_{f_idx:02d}.jpg"
            frame_path = os.path.join(frames_dir, frame_fname)
            cv2.imwrite(frame_path, frame)
            saved_frame_paths.append(frame_path)
        print(f"[*] Saved all {len(saved_frame_paths)} individual frames from 5s burst to: media/burst_pictures/checkpoint_{step}_{lbl}_5s_frames/")

        # AI Detection & Recognition
        threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.45)
        margin = getattr(settings, 'FACE_MATCH_MARGIN_THRESHOLD', 0.08)
        ai_res = face_engine.process_burst_frames(
            burst_frames=burst_frames,
            students_dataset=students_dataset,
            similarity_threshold=threshold,
            margin_threshold=margin
        )

        # Create informative top header banner on the 5s burst picture
        summary_snapshot = ai_res.get('summary_snapshot')
        if summary_snapshot is not None:
            banner_text = f"5s BURST CHECKPOINT {step} ({lbl}) | Verified: {len(ai_res['present_student_ids'])} Students | {len(burst_frames)} Burst Frames"
            h_snap, w_snap = summary_snapshot.shape[:2]
            cv2.rectangle(summary_snapshot, (0, 0), (w_snap, 42), (17, 24, 39), -1)
            cv2.line(summary_snapshot, (0, 42), (w_snap, 42), (16, 185, 129), 2)
            cv2.putText(
                summary_snapshot,
                banner_text,
                (14, 28),
                cv2.FONT_HERSHEY_DUPLEX,
                0.58,
                (52, 211, 153),
                1,
                cv2.LINE_AA
            )

            # 1. Save as main burst picture (e.g. burst_picture_1_10s_5s.jpg)
            burst_picture_filename = f"burst_picture_{step}_{lbl}_5s.jpg"
            burst_picture_path = os.path.join(burst_dir, burst_picture_filename)
            cv2.imwrite(burst_picture_path, summary_snapshot)

            # 2. Save into checkpoints/snapshots/ for web dashboard display
            cp_snapshot_name = f"cp_{cp_obj.id}_burst_{step}_{lbl}_5s.jpg"
            cp_snapshot_path = os.path.join(snapshots_dir, cp_snapshot_name)
            cv2.imwrite(cp_snapshot_path, summary_snapshot)
            cp_obj.summary_snapshot = f"checkpoints/snapshots/{cp_snapshot_name}"

        # Save detections to database
        student_obj_map = {s['student_id']: s['student_obj'] for s in students_dataset}
        for det in ai_res.get('present_students_details', []):
            st_obj = student_obj_map.get(det['student_id'])
            if st_obj:
                CheckpointDetection.objects.create(
                    checkpoint=cp_obj,
                    student=st_obj,
                    similarity_score=det['best_score'],
                    detection_confidence=det['detection_confidence'],
                    box_coordinates=det['bbox'],
                    frame_index=det['frame_index']
                )

        cp_obj.status = 'COMPLETED'
        cp_obj.burst_frames_captured = len(burst_frames)
        cp_obj.total_faces_detected = ai_res['total_faces_detected']
        cp_obj.unique_students_recognized = len(ai_res['present_student_ids'])
        cp_obj.executed_at = timezone.now()
        cp_obj.save()

        # Print identification result
        present_ids = ai_res['present_student_ids']
        present_details = ai_res['present_students_details']
        print(f"[*] Faces Detected across 5s Burst: {ai_res['total_faces_detected']}")
        print(f"[*] Verified Present Students ({len(present_ids)}):")
        if present_details:
            for p in present_details:
                print(f"    -> [ID: {p['student_id']}] {p['name']} (Match: {p['best_score']:.1%}, Conf: {p['detection_confidence']:.1%})")
        else:
            print(f"    -> (No registered student face matched above {threshold:.0%} threshold)")
            if ai_res['total_faces_detected'] > 0:
                print(f"    -> Detected face is an Unregistered Person in front of the camera.")

        print(f"[*] 5-Second Burst Picture Saved: media/burst_pictures/{burst_picture_filename}")

        checkpoint_results.append({
            'step': step,
            'label': lbl,
            'target_sec': target_sec,
            'actual_sec': actual_time,
            'faces_detected': ai_res['total_faces_detected'],
            'present_ids': present_ids,
            'present_details': present_details,
            'burst_picture_abs': burst_picture_path,
            'frames_dir_abs': frames_dir,
            'frame_count': len(saved_frame_paths)
        })

    # Recalculate attendance
    session.evaluate_attendance()

    print("\n" + "=" * 75)
    print(" 📋 FINAL ATTENDANCE SUMMARY (AFTER 3x 5-SECOND BURST CHECKPOINTS)")
    print("=" * 75)
    stats = session.get_attendance_statistics()
    print(f"Total Enrolled: {stats['total_enrolled']} | Present (2-3 CPs): {stats['present_count']} | Flagged (1 CP): {stats['flagged_count']} | Absent (0 CPs): {stats['absent_count']}")
    print("-" * 75)

    print("\n" + "=" * 75)
    print(" 🖼️  ALL BURST PICTURES & FRAMES SAVED (5s BURSTS):")
    for cr in checkpoint_results:
        print(f"  • Checkpoint {cr['step']} ({cr['label']}) 5s Burst Picture: file:///{cr['burst_picture_abs'].replace(os.sep, '/')}")
        print(f"    └─ Saved {cr['frame_count']} raw frames in: file:///{cr['frames_dir_abs'].replace(os.sep, '/')}")
    print("=" * 75)

    return checkpoint_results, session

if __name__ == '__main__':
    cam = sys.argv[1] if len(sys.argv) > 1 else '0'
    ctype = 'WEBCAM' if cam.isdigit() else ('MOCK' if cam.upper() == 'MOCK' else 'RTSP')
    run_timed_camera_bursts(camera_source=cam, camera_type=ctype)

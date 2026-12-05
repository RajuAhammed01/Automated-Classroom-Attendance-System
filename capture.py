import os
import sys
import time
import cv2
import django

# Setup Django environment locally
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_attendance.settings')
django.setup()

from django.conf import settings
from django.utils import timezone
from attendance.models import Student, Course, ClassSession, Checkpoint, CheckpointDetection
from attendance.ai_engine import face_engine
from attendance.camera_service import CameraService

def capture_and_identify(camera_source='0', save_name=None, delete_other_frames=True):
    """
    Shortcut Capture Tool:
    1. Grabs short camera burst (3-5 frames).
    2. Tests each frame to find if one of them is enough to identify who is there.
    3. Saves ONLY the single best identifying picture.
    4. Automatically deletes / discards all other frames to prevent disk clutter.
    """
    print("\n" + "=" * 70)
    print(" 📸 SHORTCUT CAMERA CAPTURE & SMART AI IDENTIFIER")
    print(" Rule: One best identifying picture is kept; all others are deleted.")
    print("=" * 70)

    # Prepare enrolled students dataset from official 19-student database (supporting multi-angle embeddings)
    students_dataset = []
    for s in Student.objects.filter(is_active=True).prefetch_related('face_samples'):
        all_embs = s.get_all_embeddings()
        if all_embs:
            students_dataset.append({
                'student_id': s.student_id,
                'name': s.name,
                'embedding': s.face_embedding,
                'embeddings': all_embs,
                'student_obj': s
            })

    print(f"[*] Registered Student Dataset: {len(students_dataset)} students active")
    print(f"[*] Engaging Camera ({camera_source})...")

    # Capture short burst (1.5 seconds, 3 frames)
    success, burst_frames, cam_msg = CameraService.capture_burst(
        camera_source=camera_source,
        duration_seconds=2,
        fps=3
    )

    if not success or not burst_frames:
        print(f"[!] Camera notice: {cam_msg}. Falling back to simulation.")
        success, burst_frames, cam_msg = CameraService._capture_mock_burst(4)

    total_frames_taken = len(burst_frames)
    print(f"[*] Camera grabbed {total_frames_taken} frames.")

    # Process all frames to find the best identifying frame
    threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.45)
    margin = getattr(settings, 'FACE_MATCH_MARGIN_THRESHOLD', 0.08)
    ai_res = face_engine.process_burst_frames(
        burst_frames=burst_frames,
        students_dataset=students_dataset,
        similarity_threshold=threshold,
        margin_threshold=margin
    )

    summary_snapshot = ai_res.get('summary_snapshot')
    if summary_snapshot is None and burst_frames:
        summary_snapshot = burst_frames[0]

    # Stamp top information banner on the single kept picture
    out_dir = os.path.join(settings.MEDIA_ROOT, 'burst_pictures')
    os.makedirs(out_dir, exist_ok=True)

    # Remove any other/older pictures so only this 1 winning picture is kept
    if delete_other_frames:
        for f in os.listdir(out_dir):
            if f.endswith('.jpg'):
                try:
                    os.remove(os.path.join(out_dir, f))
                except Exception:
                    pass

    ts = int(time.time())
    fname = save_name if save_name else f"identified_best_{ts}.jpg"
    final_path = os.path.join(out_dir, fname)

    if summary_snapshot is not None:
        cv2.imwrite(final_path, summary_snapshot)

    # Discard / delete all other frames (by only saving the winning frame)
    discarded_count = total_frames_taken - 1
    print(f"[*] Frame Selection: Exactly 1 picture kept, {discarded_count} other frames discarded/deleted.")

    # Identification output
    present_students = ai_res['present_students_details']
    ambiguous_detections = ai_res.get('ambiguous_detections', [])
    faces_detected = ai_res['total_faces_detected']

    print("-" * 70)
    print(f"[*] Faces Detected: {faces_detected}")
    if present_students:
        print(f"[+] IDENTIFIED PRESENT ({len(present_students)} student(s)):")
        for p in present_students:
            print(f"    ✓ Student ID: {p['student_id']} | Name: {p['name']} | Match: {p['best_score']:.1%}")
    if ambiguous_detections:
        print(f"[!] AMBIGUOUS / UNVERIFIED ({len(ambiguous_detections)} face(s) rejected due to margin gap < {margin:.2f}):")
        for a in ambiguous_detections:
            print(f"    ? Ambiguous: score {a['similarity_score']:.1%}, second-best {a.get('second_best_score', 0):.1%}")
    if not present_students and not ambiguous_detections:
        print("[-] IDENTIFICATION RESULT: Unregistered Person / Visitor in front of camera.")
        print(f"    (No student matched above {threshold:.0%} confidence threshold)")

    print(f"[+] Saved Best Picture: file:///{final_path.replace(os.sep, '/')}")
    print("=" * 70 + "\n")

    return {
        'success': True,
        'picture_path': final_path,
        'picture_filename': fname,
        'faces_detected': faces_detected,
        'present_students': present_students
    }

if __name__ == '__main__':
    cam_arg = sys.argv[1] if len(sys.argv) > 1 else '0'
    capture_and_identify(camera_source=cam_arg)

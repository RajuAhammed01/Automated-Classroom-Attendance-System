import os
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_attendance.settings')
django.setup()

from attendance.models import ClassSession, Checkpoint, AttendanceRecord, Student
from attendance.checkpoint_executor import execute_checkpoint

def run_tests():
    print("=" * 65)
    print(" Smart Checkpoint Attendance System - End-to-End Verification")
    print("=" * 65)

    session = ClassSession.objects.first()
    if not session:
        print("[!] No session found. Run seed_data first.")
        return

    print(f"[*] Testing Session: {session.session_code} ({session.course.code})")
    print(f"[*] Configured Capture Times: {session.checkpoint_minutes}")
    print(f"[*] Total Enrolled Students: {session.course.students.count()}")

    checkpoints = session.checkpoints.all().order_by('checkpoint_number')
    print(f"[*] Found {checkpoints.count()} scheduled checkpoints.")

    # Execute all 3 checkpoints
    for cp in checkpoints:
        print(f"\n--- [Triggering Checkpoint {cp.checkpoint_number} at {cp.target_minute} min] ---")
        result = execute_checkpoint(cp.id)
        if result['success']:
            print(f"  [SUCCESS] CP{cp.checkpoint_number} verified {result['unique_recognized_count']} students.")
            print(f"  [SNAPSHOT] {result['snapshot_url']}")
            print(f"  [STUDENT IDs] {result['present_student_ids']}")
        else:
            print(f"  [FAILED] {result.get('error')}")

    # Inspect Final Attendance Outcomes
    print("\n" + "=" * 65)
    print(" ATTENDANCE CLASSIFICATION RULE AUDIT")
    print(" Rule 1: Present in 2 or 3 checkpoints -> PRESENT")
    print(" Rule 2: Present in 1 checkpoint -> FLAGGED / PARTIAL")
    print(" Rule 3: Present in 0 checkpoints -> ABSENT")
    print("=" * 65)

    records = session.attendance_records.select_related('student').order_by('student__student_id')
    for rec in records:
        st = rec.student
        status_color = (
            "\033[92m" if rec.final_status == 'PRESENT'
            else ("\033[93m" if rec.final_status == 'FLAGGED' else "\033[91m")
        )
        reset_color = "\033[0m"

        print(f"Student: {st.student_id} | {st.name:<18} | CPs: {rec.checkpoints_present_count}/3 | Status: {status_color}{rec.final_status}{reset_color}")
        print(f"  Details: {rec.checkpoint_details}")

    stats = session.get_attendance_statistics()
    print("\n" + "-" * 65)
    print(f"[*] Final Attendance Stats: Total: {stats['total_enrolled']}, Present: {stats['present_count']}, Flagged: {stats['flagged_count']}, Absent: {stats['absent_count']}, Rate: {stats['attendance_rate']}%")
    print("=" * 65)

if __name__ == '__main__':
    run_tests()

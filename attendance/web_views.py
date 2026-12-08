import os
from django.conf import settings
from django.shortcuts import render, get_object_or_404, redirect
from django.utils import timezone
from .models import (
    Student, Course, ClassSession, Checkpoint, AttendanceRecord,
    CameraConfig, RFIDEntryRecord, TemporaryLeaveRequest
)

def dashboard_home(request):
    """
    Teacher Dashboard Home view with simple 1-click camera capture & attendance table.
    """
    total_students = Student.objects.filter(is_active=True).count()
    total_courses = Course.objects.count()
    active_sessions = ClassSession.objects.filter(status='IN_PROGRESS').order_by('-start_time')
    recent_sessions = ClassSession.objects.all().order_by('-start_time')[:8]
    flagged_records = AttendanceRecord.objects.filter(
        final_status='FLAGGED',
        is_manually_overridden=False
    ).select_related('student', 'session')[:10]

    default_camera = CameraConfig.objects.filter(is_default=True).first() or CameraConfig.objects.first()
    camera_source = default_camera.rtsp_url if default_camera else ''

    # Current session for quick attendance table on dashboard
    current_session = active_sessions.first() or recent_sessions.first()
    current_records = []
    current_stats = {'total_enrolled': total_students, 'present_count': 0, 'flagged_count': 0, 'absent_count': total_students, 'attendance_rate': 0.0}
    if current_session:
        status_rank = {'PRESENT': 0, 'FLAGGED': 1, 'ABSENT': 2}
        current_records = sorted(
            current_session.attendance_records.select_related('student').order_by('student__student_id'),
            key=lambda r: (status_rank.get(r.effective_status, 3), r.student.student_id)
        )
        current_stats = current_session.get_attendance_statistics()

    # Check latest saved snapshot if any
    last_snapshot_url = None
    burst_dir = os.path.join(settings.MEDIA_ROOT, 'burst_pictures')
    if os.path.exists(burst_dir):
        snaps = sorted(
            [f for f in os.listdir(burst_dir) if f.lower().endswith('.jpg')],
            key=lambda f: os.path.getmtime(os.path.join(burst_dir, f)),
            reverse=True
        )
        if snaps:
            last_snapshot_url = f"/media/burst_pictures/{snaps[0]}"

    students = Student.objects.filter(is_active=True).prefetch_related('face_samples').order_by('student_id')

    context = {
        'total_students': total_students,
        'students': students,
        'total_courses': total_courses,
        'active_sessions': active_sessions,
        'recent_sessions': recent_sessions,
        'flagged_records': flagged_records,
        'default_camera': default_camera,
        'camera_source': camera_source,
        'current_session': current_session,
        'current_records': current_records,
        'current_stats': current_stats,
        'last_snapshot_url': last_snapshot_url,
        'current_time': timezone.now()
    }
    return render(request, 'dashboard/index.html', context)


def sessions_list(request):
    """
    List of class sessions and creation form.
    """
    courses = Course.objects.all()
    sessions = ClassSession.objects.all().select_related('course').order_by('-start_time')
    return render(request, 'dashboard/sessions.html', {'courses': courses, 'sessions': sessions})


def session_detail(request, session_id):
    """
    Live Classroom Session Monitor & Attendance Sheet.
    Features:
    - Real-time Checkpoint progress timeline (e.g. 25m, 50m, 65m)
    - 5-second burst trigger for instant verification
    - Live attendance table with color-coded badges (Green: Present, Amber: Flagged, Red: Absent)
    - Manual override modal with reason logging
    - Checkpoint burst snapshots viewer
    - Capture time modification modal
    """
    session = get_object_or_404(ClassSession.objects.select_related('course'), id=session_id)
    checkpoints = session.checkpoints.all().order_by('checkpoint_number')
    records = session.attendance_records.select_related('student').order_by('student__student_id')
    stats = session.get_attendance_statistics()
    rfid_entries = session.rfid_entries.select_related('student').order_by('tap_timestamp')
    rfid_student_ids = set(rfid_entries.values_list('student_id', flat=True))
    leave_requests = session.leave_requests.select_related('student').order_by('-leave_time')

    context = {
        'session': session,
        'checkpoints': checkpoints,
        'records': records,
        'stats': stats,
        'checkpoint_minutes_list': session.get_checkpoint_minutes_list(),
        'max_checkpoints': getattr(settings, 'MAX_CHECKPOINTS_PER_SESSION', 4),
        'rfid_entries': rfid_entries,
        'rfid_student_ids': rfid_student_ids,
        'rfid_active': len(rfid_student_ids) > 0,
        'leave_requests': leave_requests,
    }
    return render(request, 'dashboard/session_detail.html', context)


def students_list(request):
    """
    Student dataset registration and embedding management.
    """
    students = Student.objects.all().prefetch_related('face_samples').order_by('-registered_at')
    courses = Course.objects.all()
    return render(request, 'dashboard/students.html', {'students': students, 'courses': courses})


def camera_setup(request):
    """
    Hardware, ESP32-WROVER-DEV, and RTSP Camera Configuration guide & live stream tester.
    """
    default_camera = CameraConfig.objects.filter(is_default=True).first() or CameraConfig.objects.first()
    return render(request, 'dashboard/camera_setup.html', {'default_camera': default_camera})


def leave_request_portal(request):
    """
    Mobile-friendly Student Temporary Leave & Emergency Absence Portal.
    Allows students to notify the system/teacher before stepping out briefly.
    """
    active_sessions = ClassSession.objects.filter(
        status__in=['IN_PROGRESS', 'SCHEDULED']
    ).select_related('course').order_by('-start_time')
    if not active_sessions.exists():
        active_sessions = ClassSession.objects.all().select_related('course').order_by('-start_time')[:8]

    students = Student.objects.filter(is_active=True).order_by('student_id')
    recent_leaves = TemporaryLeaveRequest.objects.select_related('session', 'student').order_by('-leave_time')[:12]

    return render(request, 'dashboard/leave_request.html', {
        'active_sessions': active_sessions,
        'students': students,
        'recent_leaves': recent_leaves,
        'max_checkpoints': getattr(settings, 'MAX_CHECKPOINTS_PER_SESSION', 4),
    })

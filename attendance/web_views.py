from django.shortcuts import render, get_object_or_404, redirect
from django.utils import timezone
from .models import Student, Course, ClassSession, Checkpoint, AttendanceRecord

def dashboard_home(request):
    """
    Teacher Dashboard Home view.
    """
    total_students = Student.objects.filter(is_active=True).count()
    total_courses = Course.objects.count()
    active_sessions = ClassSession.objects.filter(status='IN_PROGRESS').order_by('-start_time')
    recent_sessions = ClassSession.objects.all().order_by('-start_time')[:8]
    flagged_records = AttendanceRecord.objects.filter(
        final_status='FLAGGED',
        is_manually_overridden=False
    ).select_related('student', 'session')[:10]

    context = {
        'total_students': total_students,
        'total_courses': total_courses,
        'active_sessions': active_sessions,
        'recent_sessions': recent_sessions,
        'flagged_records': flagged_records,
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

    context = {
        'session': session,
        'checkpoints': checkpoints,
        'records': records,
        'stats': stats,
        'checkpoint_minutes_list': session.get_checkpoint_minutes_list()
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
    Hardware and RTSP Camera Configuration guide & live stream tester.
    """
    return render(request, 'dashboard/camera_setup.html')

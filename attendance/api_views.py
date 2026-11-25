import os
import csv
import cv2
from django.conf import settings
from django.http import HttpResponse
from django.utils import timezone
from django.shortcuts import get_object_or_404
from rest_framework import status, views, viewsets
from rest_framework.response import Response
from rest_framework.decorators import action

from .models import Student, Course, ClassSession, Checkpoint, AttendanceRecord, CameraConfig
from .serializers import (
    StudentSerializer, StudentRegistrationSerializer,
    CourseSerializer, ClassSessionListSerializer,
    ClassSessionDetailSerializer, AttendanceRecordSerializer,
    CheckpointSerializer, CameraConfigSerializer
)
from .checkpoint_executor import execute_checkpoint
from .camera_service import CameraService
from .ai_engine import face_engine

class DashboardStatsView(views.APIView):
    """
    Returns high-level statistics for the teacher dashboard.
    """
    def get(self, request):
        today_start = timezone.now().replace(hour=0, minute=0, second=0, microsecond=0)
        total_students = Student.objects.filter(is_active=True).count()
        total_courses = Course.objects.count()
        active_sessions = ClassSession.objects.filter(status='IN_PROGRESS').count()
        today_sessions = ClassSession.objects.filter(start_time__gte=today_start).count()

        # Count total flagged records across recent sessions
        flagged_count = AttendanceRecord.objects.filter(
            final_status='FLAGGED',
            is_manually_overridden=False
        ).count()

        # Overall present rate
        total_records = AttendanceRecord.objects.count()
        present_records = AttendanceRecord.objects.filter(final_status='PRESENT').count()
        avg_rate = round((present_records / max(1, total_records)) * 100, 1)

        return Response({
            'total_students': total_students,
            'total_courses': total_courses,
            'active_sessions': active_sessions,
            'today_sessions': today_sessions,
            'flagged_reviews_pending': flagged_count,
            'overall_attendance_rate': avg_rate
        })


class StudentViewSet(viewsets.ModelViewSet):
    """
    Student registration and management endpoint.
    Automatically generates and stores face embeddings upon photo upload.
    """
    queryset = Student.objects.all()

    def get_serializer_class(self):
        if self.action == 'create':
            return StudentRegistrationSerializer
        return StudentSerializer

    @action(detail=True, methods=['post'], url_path='regenerate-embedding')
    def regenerate_embedding(self, request, pk=None):
        student = self.get_object()
        success = student.generate_and_save_embedding()
        if success:
            return Response({'status': 'Face embedding regenerated successfully.'})
        return Response(
            {'error': 'Could not extract face from uploaded photo.'},
            status=status.HTTP_400_BAD_REQUEST
        )

    @action(detail=False, methods=['post'], url_path='sync-photos')
    def sync_photos(self, request):
        from django.core.management import call_command
        import io
        out = io.StringIO()
        call_command('sync_student_photos', stdout=out)
        return Response({'status': 'Photos synced', 'output': out.getvalue()})

    @action(detail=False, methods=['get'], url_path='export-csv')
    def export_csv(self, request):
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="students_dataset.csv"'
        writer = csv.writer(response)
        writer.writerow(['Student ID', 'Full Name', 'Gmail', 'Roll Number', 'Department', 'Has Face Embedding'])
        for s in Student.objects.all().order_by('student_id'):
            has_emb = bool(s.face_embedding and len(s.face_embedding) > 0)
            writer.writerow([s.student_id, s.name, s.email, s.roll_number, s.department, 'Yes' if has_emb else 'No'])
        return response


class CourseViewSet(viewsets.ModelViewSet):
    queryset = Course.objects.all()
    serializer_class = CourseSerializer


class ClassSessionViewSet(viewsets.ModelViewSet):
    queryset = ClassSession.objects.all()

    def get_serializer_class(self):
        if self.action in ['retrieve', 'update', 'partial_update']:
            return ClassSessionDetailSerializer
        return ClassSessionListSerializer

    def perform_create(self, serializer):
        session = serializer.save()
        session.create_or_sync_checkpoints()
        # Initialize empty attendance records for all enrolled students
        for student in session.course.students.all():
            AttendanceRecord.objects.get_or_create(session=session, student=student)

    @action(detail=True, methods=['post'], url_path='start')
    def start_session(self, request, pk=None):
        """
        Starts the session: sets status to IN_PROGRESS and adjusts checkpoint
        scheduled times relative to current moment.
        """
        session = self.get_object()
        now = timezone.now()
        session.status = 'IN_PROGRESS'
        session.start_time = now
        session.save()

        # Update checkpoints scheduled_time relative to now
        for cp in session.checkpoints.all():
            cp.scheduled_time = now + timezone.timedelta(minutes=cp.target_minute)
            if cp.status != 'COMPLETED':
                cp.status = 'PENDING'
            cp.save()

        return Response({
            'status': 'Session started',
            'session_code': session.session_code,
            'start_time': session.start_time,
            'checkpoints': CheckpointSerializer(session.checkpoints.all(), many=True).data
        })

    @action(detail=True, methods=['patch', 'post'], url_path='update-checkpoints')
    def update_checkpoints(self, request, pk=None):
        """
        Teacher-Controlled Capture Timing:
        Allows teachers to freely add, edit, or modify capture minutes (e.g. '15,40,70').
        """
        session = self.get_object()
        new_minutes_str = request.data.get('checkpoint_minutes')

        if not new_minutes_str:
            return Response(
                {'error': 'checkpoint_minutes string is required (e.g., "15,40,70")'},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Validate syntax
        try:
            minutes = [int(x.strip()) for x in new_minutes_str.split(',') if x.strip().isdigit()]
            if not minutes:
                raise ValueError()
        except Exception:
            return Response(
                {'error': 'Invalid format. Use comma-separated integers, e.g. "25,50,65"'},
                status=status.HTTP_400_BAD_REQUEST
            )

        session.checkpoint_minutes = ','.join(str(m) for m in sorted(list(set(minutes))))
        session.save(update_fields=['checkpoint_minutes'])

        # Keep completed checkpoints, recreate or adjust pending ones
        existing_completed = {cp.checkpoint_number: cp for cp in session.checkpoints.filter(status='COMPLETED')}
        session.checkpoints.filter(status='PENDING').delete()

        target_minutes = session.get_checkpoint_minutes_list()
        for idx, minute in enumerate(target_minutes, start=1):
            if idx not in existing_completed:
                scheduled_at = session.start_time + timezone.timedelta(minutes=minute)
                Checkpoint.objects.create(
                    session=session,
                    checkpoint_number=idx,
                    target_minute=minute,
                    scheduled_time=scheduled_at,
                    status='PENDING'
                )

        return Response({
            'status': 'Checkpoints updated successfully',
            'checkpoint_minutes': session.checkpoint_minutes,
            'checkpoints': CheckpointSerializer(session.checkpoints.all(), many=True).data
        })

    @action(detail=True, methods=['post'], url_path='complete')
    def complete_session(self, request, pk=None):
        session = self.get_object()
        session.status = 'COMPLETED'
        session.save(update_fields=['status'])
        session.evaluate_attendance()
        return Response({'status': 'Session completed', 'stats': session.get_attendance_statistics()})

    @action(detail=True, methods=['get'], url_path='export-csv')
    def export_csv(self, request, pk=None):
        """
        Exports the live attendance sheet to a clean downloadable CSV file.
        """
        session = self.get_object()
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = f'attachment; filename="attendance_{session.session_code}.csv"'

        writer = csv.writer(response)
        checkpoints = session.checkpoints.all().order_by('checkpoint_number')

        # Header row
        header = ['Student ID', 'Full Name', 'Roll Number', 'Department']
        for cp in checkpoints:
            header.append(f"CP{cp.checkpoint_number} ({cp.target_minute}m)")
        header.extend(['Total Checkpoints Present', 'System Status', 'Manually Overridden?', 'Effective Status', 'Teacher Remarks'])
        writer.writerow(header)

        # Student rows
        records = session.attendance_records.select_related('student').order_by('student__student_id')
        for rec in records:
            st = rec.student
            row = [st.student_id, st.name, st.roll_number, st.department]

            # Individual checkpoint columns
            for cp in checkpoints:
                is_present = cp.detections.filter(student=st).exists()
                row.append("Present" if is_present else "Absent")

            row.append(rec.checkpoints_present_count)
            row.append(rec.final_status)
            row.append("Yes" if rec.is_manually_overridden else "No")
            row.append(rec.effective_status)
            row.append(rec.override_reason if rec.is_manually_overridden else "")
            writer.writerow(row)

        return response


class CheckpointTriggerView(views.APIView):
    """
    Manually triggers a 5-second camera burst and AI matching for a specific checkpoint immediately.
    Ideal for testing, demonstrations, or teacher on-demand verification!
    """
    def post(self, request, checkpoint_id):
        checkpoint = get_object_or_404(Checkpoint, id=checkpoint_id)
        result = execute_checkpoint(checkpoint.id)
        if result.get('success'):
            return Response(result, status=status.HTTP_200_OK)
        return Response(result, status=status.HTTP_400_BAD_REQUEST)


class ManualAttendanceOverrideView(views.APIView):
    """
    Allows the teacher to review and manually override flagged or incorrect entries.
    """
    def post(self, request, record_id):
        record = get_object_or_404(AttendanceRecord, id=record_id)

        new_status = request.data.get('override_status')
        reason = request.data.get('reason', '')
        teacher_name = request.data.get('teacher_name', 'Teacher')

        if new_status not in ['PRESENT', 'FLAGGED', 'ABSENT']:
            return Response(
                {'error': 'Invalid status. Must be PRESENT, FLAGGED, or ABSENT.'},
                status=status.HTTP_400_BAD_REQUEST
            )

        record.is_manually_overridden = True
        record.override_status = new_status
        record.override_reason = reason
        record.override_by = teacher_name
        record.override_timestamp = timezone.now()
        record.save()

        return Response({
            'status': 'Override recorded successfully',
            'record': AttendanceRecordSerializer(record).data
        })


class CameraTestView(views.APIView):
    """
    Tests RTSP connection to TP-Link Tapo C210/C232 or local webcam.
    """
    def post(self, request):
        source = request.data.get('camera_source', '0')
        success, message = CameraService.test_camera_connection(source)
        return Response({'success': success, 'message': message})


class InstantCameraCaptureView(views.APIView):
    """
    On-demand camera snapshot:
    When the teacher presses the 'Take Picture' button, this view:
    1. Captures a burst / frame from the camera module immediately.
    2. Runs YuNet face detection & SFace feature matching.
    3. Saves the annotated picture to media/burst_pictures/.
    4. Returns JSON with snapshot URL, face count, and detected student details.
    """
    def post(self, request):
        camera_source = request.data.get('camera_source')
        if not camera_source:
            # Check default active session or CameraConfig, else '0'
            active_session = ClassSession.objects.filter(status='IN_PROGRESS').first()
            if active_session and active_session.camera_source:
                camera_source = active_session.camera_source
            else:
                cfg = CameraConfig.objects.filter(is_active=True).first()
                camera_source = cfg.rtsp_url if cfg and cfg.rtsp_url else '0'

        # Capture from camera (1 second burst of 3 frames)
        success, frames, msg = CameraService.capture_burst(
            camera_source=camera_source,
            duration_seconds=1,
            fps=3
        )

        if not success or not frames:
            success, frames, msg = CameraService._capture_mock_burst(4, fallback_note=msg)

        # Prepare enrolled students dataset
        students_dataset = []
        for s in Student.objects.filter(is_active=True):
            if s.face_embedding:
                students_dataset.append({
                    'student_id': s.student_id,
                    'name': s.name,
                    'embedding': s.face_embedding,
                    'student_obj': s
                })

        # Process with FaceEngine
        threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.60)
        ai_res = face_engine.process_burst_frames(
            burst_frames=frames,
            students_dataset=students_dataset,
            similarity_threshold=threshold
        )

        # Save only the single winning/best identifying picture; purge previous temporary pictures
        snapshot_url = None
        summary_snapshot = ai_res.get('summary_snapshot')
        if summary_snapshot is not None:
            burst_dir = os.path.join(settings.MEDIA_ROOT, 'burst_pictures')
            os.makedirs(burst_dir, exist_ok=True)
            # Remove old instant pictures so only the single best picture is kept
            for old_f in os.listdir(burst_dir):
                if (old_f.startswith('instant_snap_') or old_f.startswith('identified_best_')) and old_f.endswith('.jpg'):
                    try:
                        os.remove(os.path.join(burst_dir, old_f))
                    except Exception:
                        pass

            ts = int(timezone.now().timestamp())
            fname = f"instant_snap_{ts}.jpg"
            fpath = os.path.join(burst_dir, fname)

            # Draw banner on instant snapshot
            time_str = timezone.now().strftime('%H:%M:%S')
            banner_text = f"INSTANT SNAPSHOT ({time_str}) | Faces Detected: {ai_res['total_faces_detected']} | Verified: {len(ai_res['present_student_ids'])}"
            h_snap, w_snap = summary_snapshot.shape[:2]
            cv2.rectangle(summary_snapshot, (0, 0), (w_snap, 38), (17, 24, 39), -1)
            cv2.line(summary_snapshot, (0, 38), (w_snap, 38), (16, 185, 129), 2)
            cv2.putText(
                summary_snapshot,
                banner_text,
                (12, 25),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                (52, 211, 153),
                1,
                cv2.LINE_AA
            )

            cv2.imwrite(fpath, summary_snapshot)
            snapshot_url = f"/media/burst_pictures/{fname}"

        return Response({
            'success': True,
            'message': msg,
            'snapshot_url': snapshot_url,
            'total_faces': ai_res['total_faces_detected'],
            'present_students': ai_res['present_students_details'],
            'present_student_ids': ai_res['present_student_ids'],
            'timestamp': timezone.now().strftime('%b %d, %Y - %I:%M:%S %p')
        })

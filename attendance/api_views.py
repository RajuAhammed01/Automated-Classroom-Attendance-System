import os
import csv
import cv2
import numpy as np
from django.conf import settings
from django.http import HttpResponse
from django.utils import timezone
from django.shortcuts import get_object_or_404
from rest_framework import status, views, viewsets
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response
from rest_framework.decorators import action

from .models import (
    Student, StudentFaceSample, Course, ClassSession, Checkpoint,
    CheckpointDetection, AttendanceRecord, CameraConfig,
    RFIDEntryRecord, TemporaryLeaveRequest
)
from .serializers import (
    StudentSerializer, StudentRegistrationSerializer, StudentFaceSampleSerializer,
    CourseSerializer, ClassSessionListSerializer,
    ClassSessionDetailSerializer, AttendanceRecordSerializer,
    CheckpointSerializer, CameraConfigSerializer,
    RFIDEntryRecordSerializer, TemporaryLeaveRequestSerializer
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

    def create(self, request, *args, **kwargs):
        from django.core.files.base import ContentFile
        if 'photo' not in request.FILES and request.data.get('use_camera'):
            cam_src = request.data.get('camera_source')
            if not cam_src:
                cfg = CameraConfig.objects.filter(is_default=True).first() or CameraConfig.objects.first()
                cam_src = cfg.rtsp_url if cfg and cfg.rtsp_url else '0'
            ok, frames, cam_msg = CameraService.capture_burst(
                camera_source=cam_src,
                duration_seconds=1,
                fps=1,
                allow_mock_fallback=False
            )
            if not ok or not frames:
                return Response({'error': f'Camera capture failed: {cam_msg}'}, status=status.HTTP_502_BAD_GATEWAY)
            ok_enc, buf = cv2.imencode('.jpg', frames[0])
            if not ok_enc:
                return Response({'error': 'Failed to encode captured camera frame.'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            sid = request.data.get('student_id', 'student')
            data = request.data.copy()
            data['photo'] = ContentFile(buf.tobytes(), name=f"{sid}.jpg")
            serializer = self.get_serializer(data=data)
            serializer.is_valid(raise_exception=True)
            student = serializer.save()
            return Response(StudentSerializer(student).data, status=status.HTTP_201_CREATED)
        resp = super().create(request, *args, **kwargs)
        if resp.status_code == status.HTTP_201_CREATED and 'id' not in resp.data:
            st = Student.objects.filter(student_id=resp.data.get('student_id')).first()
            if st:
                resp.data['id'] = st.id
        return resp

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

    @action(detail=True, methods=['post'], url_path='add-face-sample')
    def add_face_sample(self, request, pk=None):
        """
        Enrolls a supplementary facial reference photo (different angle or lighting) for the student.
        Supports file upload ('photo'), base64 ('photo_base64'), or capturing directly from the
        connected ESP32 / webcam camera ('use_camera': true).
        """
        from django.core.files.base import ContentFile
        student = self.get_object()
        photo_file = request.FILES.get('photo')
        angle_label = request.data.get('angle_label', 'OTHER')

        if not photo_file and request.data.get('use_camera'):
            cam_src = request.data.get('camera_source')
            if not cam_src:
                cfg = CameraConfig.objects.filter(is_default=True).first() or CameraConfig.objects.first()
                cam_src = cfg.rtsp_url if cfg and cfg.rtsp_url else '0'
            ok, frames, cam_msg = CameraService.capture_burst(
                camera_source=cam_src,
                duration_seconds=1,
                fps=1,
                allow_mock_fallback=False
            )
            if not ok or not frames:
                return Response({'error': f'Camera capture failed: {cam_msg}'}, status=status.HTTP_502_BAD_GATEWAY)
            ok_enc, buf = cv2.imencode('.jpg', frames[0])
            if not ok_enc:
                return Response({'error': 'Failed to encode captured camera frame.'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            photo_file = ContentFile(buf.tobytes(), name=f"{student.student_id}_{angle_label.lower()}.jpg")

        if not photo_file and 'photo_base64' in request.data:
            import base64
            b64_data = request.data['photo_base64']
            if ',' in b64_data:
                b64_data = b64_data.split(',', 1)[1]
            try:
                decoded = base64.b64decode(b64_data)
                photo_file = ContentFile(decoded, name=f"{student.student_id}_{angle_label.lower()}.jpg")
            except Exception as e:
                return Response({'error': f'Invalid base64 image data: {e}'}, status=status.HTTP_400_BAD_REQUEST)

        if not photo_file:
            return Response({'error': 'No photo file provided.'}, status=status.HTTP_400_BAD_REQUEST)

        success, sample, error_msg = student.add_face_sample(photo_file, angle_label=angle_label)
        if not success:
            return Response({
                'error': error_msg or 'Photo rejected by quality verification.',
                'rejection_type': 'QUALITY_CHECK_FAILED'
            }, status=status.HTTP_400_BAD_REQUEST)

        return Response({
            'status': 'Face angle sample enrolled successfully.',
            'sample': StudentFaceSampleSerializer(sample).data,
            'total_samples': student.total_sample_count
        }, status=status.HTTP_201_CREATED)

    @action(detail=True, methods=['get'], url_path='face-samples')
    def list_face_samples(self, request, pk=None):
        """
        Returns all registered face samples (primary photo + supplementary angles) for this student.
        """
        student = self.get_object()
        samples = student.face_samples.all()
        return Response({
            'student_id': student.student_id,
            'student_name': student.name,
            'primary_photo_url': student.photo.url if student.photo else None,
            'has_primary_embedding': bool(student.face_embedding and len(student.face_embedding) > 0),
            'total_samples': student.total_sample_count,
            'samples': StudentFaceSampleSerializer(samples, many=True).data
        })

    @action(detail=True, methods=['delete'], url_path=r'delete-sample/(?P<sample_id>\d+)')
    def delete_sample(self, request, pk=None, sample_id=None):
        """
        Deletes a specific supplementary face angle sample.
        """
        student = self.get_object()
        sample = get_object_or_404(StudentFaceSample, id=sample_id, student=student)
        try:
            if sample.photo and os.path.exists(sample.photo.path):
                os.remove(sample.photo.path)
        except Exception:
            pass
        sample.delete()
        return Response({
            'status': f'Sample #{sample_id} deleted successfully.',
            'total_samples': student.total_sample_count
        })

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
        writer.writerow(['Student ID', 'Full Name', 'Gmail', 'Roll Number', 'Department', 'Has Face Embedding', 'Enrolled Face Angles'])
        for s in Student.objects.all().order_by('student_id'):
            has_emb = bool(s.face_embedding and len(s.face_embedding) > 0)
            writer.writerow([s.student_id, s.name, s.email, s.roll_number, s.department, 'Yes' if has_emb else 'No', s.total_sample_count])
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
        try:
            session.create_or_sync_checkpoints()
        except ValueError as exc:
            session.delete()
            raise ValidationError({'checkpoint_minutes': str(exc)})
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
        Supports relative minutes (e.g. '15,40,70,85') and exact HH:MM clock times
        (e.g. '10:15,10:45,11:15,11:45'), enforcing MAX_CHECKPOINTS_PER_SESSION (4).
        """
        session = self.get_object()
        new_minutes_str = (request.data.get('checkpoint_minutes') or '').strip()

        if not new_minutes_str:
            return Response(
                {'error': 'checkpoint_minutes string is required (e.g., "15,40,70" or "10:15,10:45,11:15")'},
                status=status.HTTP_400_BAD_REQUEST
            )

        try:
            schedule = session.parse_checkpoint_schedule(new_minutes_str)
        except ValueError as exc:
            return Response(
                {'error': str(exc)},
                status=status.HTTP_400_BAD_REQUEST
            )

        tokens = [t.strip() for t in new_minutes_str.split(',') if t.strip()]
        session.checkpoint_minutes = ','.join(tokens)
        session.save(update_fields=['checkpoint_minutes'])

        # Keep completed checkpoints untouched; replace pending/future checkpoints
        existing_completed = {cp.checkpoint_number: cp for cp in session.checkpoints.filter(status='COMPLETED')}
        session.checkpoints.exclude(status='COMPLETED').delete()

        for idx, (minute, scheduled_at) in enumerate(schedule, start=1):
            if idx not in existing_completed:
                Checkpoint.objects.create(
                    session=session,
                    checkpoint_number=idx,
                    target_minute=minute,
                    scheduled_time=scheduled_at,
                    status='PENDING'
                )

        session.evaluate_attendance()

        return Response({
            'status': 'Checkpoints updated successfully',
            'checkpoint_minutes': session.checkpoint_minutes,
            'checkpoint_minutes_list': session.get_checkpoint_minutes_list(),
            'checkpoints': CheckpointSerializer(session.checkpoints.all(), many=True).data
        })

    @action(detail=True, methods=['post'], url_path='simulate-rfid')
    def simulate_rfid(self, request, pk=None):
        """
        Simulates dummy RFID entry taps for a session (no physical RFID hardware required)
        and re-evaluates attendance using RFID + Camera cross-verification rules.
        """
        session = self.get_object()
        mode = request.data.get('mode', 'all_present')
        student_ids = request.data.get('student_ids')

        enrolled = list(session.course.students.all().order_by('student_id'))

        if mode == 'clear':
            session.rfid_entries.all().delete()
        elif isinstance(student_ids, list):
            session.rfid_entries.all().delete()
            matched_students = [
                st for st in enrolled
                if st.id in student_ids or st.student_id in student_ids
            ]
            for st in matched_students:
                RFIDEntryRecord.objects.create(
                    session=session,
                    student=st,
                    is_simulated=True
                )
        elif mode == 'proxy_demo':
            session.rfid_entries.all().delete()
            detected_ids = set(
                CheckpointDetection.objects.filter(checkpoint__session=session)
                .values_list('student_id', flat=True)
            )
            undetected = [st for st in enrolled if st.id not in detected_ids]
            detected = [st for st in enrolled if st.id in detected_ids]

            # Leave first detected student WITHOUT RFID (tests Face=Yes, RFID=No -> Flagged),
            # give remaining detected students RFID (Face=Yes, RFID=Yes -> Present),
            # and give at least one undetected student RFID (Face=No, RFID=Yes -> Possible Proxy).
            selected = []
            if detected:
                selected.extend(detected[1:] if len(detected) > 1 else detected)
                if undetected:
                    selected.append(undetected[0])
            else:
                # Before any capture, give first ~75% RFID so proxy mismatch demo is ready
                cutoff = max(1, (len(enrolled) * 3) // 4)
                selected.extend(enrolled[:cutoff])

            for st in selected:
                RFIDEntryRecord.objects.create(session=session, student=st, is_simulated=True)
        else:
            # 'all_present' or 'realistic'
            targets = enrolled if mode == 'all_present' else [
                st for i, st in enumerate(enrolled) if (i + 1) % 5 != 0
            ]
            for st in targets:
                RFIDEntryRecord.objects.get_or_create(
                    session=session,
                    student=st,
                    defaults={'is_simulated': True}
                )

        session.evaluate_attendance()
        records_qs = session.attendance_records.select_related('student').order_by('student__student_id')
        return Response({
            'status': f'RFID simulation ({mode}) applied',
            'rfid_count': session.rfid_entries.count(),
            'rfid_active': session.rfid_entries.exists(),
            'stats': session.get_attendance_statistics(),
            'rfid_entries': RFIDEntryRecordSerializer(session.rfid_entries.all(), many=True).data,
            'attendance_records': AttendanceRecordSerializer(records_qs, many=True).data,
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
        rfid_ids = set(session.rfid_entries.values_list('student_id', flat=True))

        # Header row
        header = ['Student ID', 'Full Name', 'Roll Number', 'Department', 'RFID Entry']
        for cp in checkpoints:
            header.append(f"CP{cp.checkpoint_number} ({cp.target_minute}m)")
        header.extend([
            'Total Checkpoints Present', 'System Status', 'Verification Note',
            'Manually Overridden?', 'Effective Status', 'Teacher Remarks'
        ])
        writer.writerow(header)

        # Student rows
        records = session.attendance_records.select_related('student').order_by('student__student_id')
        for rec in records:
            st = rec.student
            row = [
                st.student_id, st.name, st.roll_number, st.department,
                "Yes" if st.id in rfid_ids else "No"
            ]

            # Individual checkpoint columns
            for cp in checkpoints:
                is_present = cp.detections.filter(student=st).exists()
                row.append("Present" if is_present else "Absent")

            row.append(rec.checkpoints_present_count)
            row.append(rec.final_status)
            row.append(rec.verification_note)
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
    Tests ESP32 HTTP camera, RTSP stream, or local webcam connectivity.
    """
    def post(self, request):
        source = request.data.get('camera_source', '0')
        success, message = CameraService.test_camera_connection(source)
        normalized = CameraService.normalize_source(source)
        return Response({'success': success, 'message': message, 'normalized_source': normalized})


class CameraConfigView(views.APIView):
    """
    Simple get/save endpoint for the active default classroom camera (ESP32 URL, Webcam, or Simulator).
    """
    def get(self, request):
        cfg = CameraConfig.objects.filter(is_default=True).first() or CameraConfig.objects.first()
        if not cfg:
            return Response({
                'configured': False,
                'name': 'Default Camera',
                'camera_type': 'MOCK',
                'camera_source': 'MOCK',
                'room_number': 'Room 402',
            })
        return Response({
            'configured': True,
            'id': cfg.id,
            'name': cfg.name,
            'camera_type': cfg.camera_type,
            'camera_source': cfg.rtsp_url,
            'room_number': cfg.room_number,
            'is_default': cfg.is_default,
        })

    def post(self, request):
        raw_source = request.data.get('camera_source', '').strip()
        if not raw_source:
            return Response({'error': 'camera_source is required.'}, status=status.HTTP_400_BAD_REQUEST)

        normalized = CameraService.normalize_source(raw_source)
        upper = normalized.upper()
        if upper in ('MOCK', 'SIMULATOR', 'TEST'):
            cam_type = 'MOCK'
            cam_name = 'Classroom Simulator'
        elif normalized.isdigit():
            cam_type = 'WEBCAM'
            cam_name = f'Webcam ({normalized})'
        else:
            cam_type = 'RTSP'
            cam_name = 'ESP32 / IP Camera'

        name = request.data.get('name') or cam_name
        room_number = request.data.get('room_number', 'Room 402')

        # Optionally verify camera responds before saving if test=True
        if request.data.get('test'):
            ok, msg = CameraService.test_camera_connection(normalized)
            if not ok:
                return Response({'success': False, 'message': msg, 'camera_source': normalized}, status=status.HTTP_400_BAD_REQUEST)

        CameraConfig.objects.update(is_default=False)
        cfg = CameraConfig.objects.create(
            name=name,
            camera_type=cam_type,
            rtsp_url=normalized,
            room_number=room_number,
            is_default=True,
        )

        # Keep active IN_PROGRESS sessions synced with the saved camera
        ClassSession.objects.filter(status='IN_PROGRESS').update(
            camera_type=cam_type,
            camera_source=normalized,
        )

        return Response({
            'success': True,
            'id': cfg.id,
            'name': cfg.name,
            'camera_type': cfg.camera_type,
            'camera_source': cfg.rtsp_url,
            'message': f'Saved active camera: {normalized}'
        })


class CameraDiscoverView(views.APIView):
    """
    Scans the local Wi-Fi/hotspot ARP table & mDNS to automatically locate an online ESP32 camera.
    Optionally saves the discovered ESP32 URL as the default CameraConfig.
    """
    def post(self, request):
        found = CameraService.discover_esp32_camera()
        if not found:
            return Response({
                'success': False,
                'message': 'No ESP32 camera found on local Wi-Fi/hotspot. Make sure ESP32 and PC share the same Wi-Fi, or enter its IP manually.'
            }, status=status.HTTP_404_NOT_FOUND)

        save_default = request.data.get('save', True)
        if save_default:
            CameraConfig.objects.filter(is_default=True).update(is_default=False)
            cfg, _ = CameraConfig.objects.update_or_create(
                name='ESP32-WROVER-DEV Camera',
                defaults={
                    'camera_type': 'RTSP',
                    'rtsp_url': found['capture_url'],
                    'ip_address': found['ip'] if not found['ip'].endswith('.local') else None,
                    'is_default': True,
                }
            )
            found['config_id'] = cfg.id

        return Response({'success': True, **found})

    def get(self, request):
        found = CameraService.discover_esp32_camera()
        if not found:
            return Response({'success': False, 'message': 'No ESP32 found.'}, status=status.HTTP_404_NOT_FOUND)
        return Response({'success': True, **found})


class InstantCameraCaptureView(views.APIView):
    """
    Simple 1-Click Capture -> Compare -> Take Attendance endpoint.
    Supports:
    - ESP32 HTTP snapshot/stream URL (from request or saved default CameraConfig)
    - Raw JPEG upload from ESP32 firmware (Content-Type: image/jpeg)
    - Uploaded image file (multipart 'image' or 'photo')
    - Local webcam ('0') or Simulator ('MOCK')
    Automatically compares faces against enrolled student embeddings and records PRESENT attendance in DB.
    """

    @staticmethod
    def _get_or_create_active_session(session_id=None, camera_type='RTSP', camera_source=''):
        if session_id:
            session = get_object_or_404(ClassSession, id=session_id)
        else:
            session = ClassSession.objects.filter(status='IN_PROGRESS').order_by('-start_time').first()

        if session is None:
            course = Course.objects.first()
            if course is None:
                course = Course.objects.create(
                    code="CSE-401",
                    title="Computer Vision & Edge AI",
                    instructor_name="Instructor",
                    room_number="Room 402",
                    default_duration_minutes=80,
                    default_checkpoints="1",
                )
            for st in Student.objects.filter(is_active=True):
                course.students.add(st)

            now = timezone.now()
            session_code = f"{course.code}-{now.strftime('%Y%m%d-%H%M%S')}"
            session = ClassSession.objects.create(
                course=course,
                session_code=session_code,
                title=f"Attendance Session ({now.strftime('%b %d, %Y')})",
                room=course.room_number,
                start_time=now,
                duration_minutes=course.default_duration_minutes,
                status='IN_PROGRESS',
                camera_type=camera_type,
                camera_source=camera_source or 'MOCK',
                checkpoint_minutes="1",
            )
            session.create_or_sync_checkpoints()

        # Ensure all active students enrolled in course have an AttendanceRecord
        active_students = Student.objects.filter(is_active=True)
        for st in active_students:
            if not session.course.students.filter(id=st.id).exists():
                session.course.students.add(st)
            AttendanceRecord.objects.get_or_create(
                session=session,
                student=st,
                defaults={'final_status': 'ABSENT'},
            )
        return session

    def post(self, request):
        frames = []
        msg = ""
        is_simulation = False
        camera_source = None
        is_raw_binary = bool(request.content_type and request.content_type.startswith('image/'))
        params = request.query_params if is_raw_binary else request.data

        # 1. Check if image bytes or uploaded file were sent directly (e.g. ESP32 raw JPEG or Upload)
        if is_raw_binary:
            img_arr = np.frombuffer(request.body, dtype=np.uint8)
            frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return Response({'success': False, 'message': 'Invalid raw JPEG body from camera.'}, status=status.HTTP_400_BAD_REQUEST)
            frames = [frame]
            msg = "Received direct JPEG frame from ESP32 camera."
            camera_source = 'ESP32_DIRECT'
        elif request.FILES.get('image') or request.FILES.get('photo'):
            uploaded_file = request.FILES.get('image') or request.FILES.get('photo')
            img_arr = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
            frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                return Response({'success': False, 'message': 'Invalid uploaded image file.'}, status=status.HTTP_400_BAD_REQUEST)
            frames = [frame]
            msg = f"Processed uploaded image ({uploaded_file.name})."
            camera_source = 'UPLOAD'
        else:
            camera_source = params.get('camera_source')
            if not camera_source:
                cfg = CameraConfig.objects.filter(is_default=True).first() or CameraConfig.objects.first()
                if cfg and cfg.rtsp_url:
                    camera_source = cfg.rtsp_url
                else:
                    active_session = ClassSession.objects.filter(status='IN_PROGRESS').first()
                    if active_session and active_session.camera_source and active_session.camera_type != 'MOCK':
                        camera_source = active_session.camera_source
                    else:
                        camera_source = 'MOCK'

            allow_mock = bool(params.get('allow_mock_fallback', False))
            live_mode = bool(params.get('live_mode', False))
            if str(camera_source).strip().upper() in ('MOCK', 'SIMULATOR', 'TEST'):
                is_simulation = True

            success, frames, msg = CameraService.capture_burst(
                camera_source=camera_source,
                duration_seconds=1,
                fps=2 if live_mode else 3,
                allow_mock_fallback=allow_mock,
                live_mode=live_mode
            )

            if not success or not frames:
                return Response({
                    'success': False,
                    'message': msg,
                    'camera_source': CameraService.normalize_source(camera_source),
                }, status=status.HTTP_502_BAD_GATEWAY)

            if 'Simulation' in msg or 'simulated' in msg:
                is_simulation = True

        # 2. Prepare enrolled students dataset (supporting multi-angle embeddings)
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

        # 3. Process with FaceEngine (YuNet detection + SFace 128D cosine comparison)
        threshold = getattr(settings, 'FACE_MATCH_SIMILARITY_THRESHOLD', 0.45)
        margin = getattr(settings, 'FACE_MATCH_MARGIN_THRESHOLD', 0.08)
        ai_res = face_engine.process_burst_frames(
            burst_frames=frames,
            students_dataset=students_dataset,
            similarity_threshold=threshold,
            margin_threshold=margin
        )

        # 4. Save single annotated snapshot to media/burst_pictures/
        snapshot_url = None
        snapshot_rel_path = None
        summary_snapshot = ai_res.get('summary_snapshot')
        if summary_snapshot is not None:
            burst_dir = os.path.join(settings.MEDIA_ROOT, 'burst_pictures')
            os.makedirs(burst_dir, exist_ok=True)
            for old_f in os.listdir(burst_dir):
                if (old_f.startswith('instant_snap_') or old_f.startswith('identified_best_')) and old_f.endswith('.jpg'):
                    try:
                        os.remove(os.path.join(burst_dir, old_f))
                    except Exception:
                        pass

            ts = int(timezone.now().timestamp() * 1000)
            fname = f"instant_snap_{ts}.jpg"
            fpath = os.path.join(burst_dir, fname)

            time_str = timezone.now().strftime('%H:%M:%S')
            banner_text = f"ATTENDANCE CAPTURE ({time_str}) | Faces: {ai_res['total_faces_detected']} | Matched: {len(ai_res['present_student_ids'])}"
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
            snapshot_rel_path = f"burst_pictures/{fname}"

        # 5. Record attendance in the database
        take_attendance = params.get('take_attendance', True)
        if isinstance(take_attendance, str):
            take_attendance = take_attendance.lower() not in ('false', '0', 'no')

        session_data = None
        if take_attendance:
            cam_type = 'MOCK' if is_simulation else ('WEBCAM' if str(camera_source).isdigit() else 'RTSP')
            session = self._get_or_create_active_session(
                session_id=params.get('session_id'),
                camera_type=cam_type,
                camera_source=str(camera_source or '')
            )

            student_obj_map = {s['student_id']: s['student_obj'] for s in students_dataset}
            now_str = timezone.now().strftime('%H:%M:%S')

            # Record on first pending checkpoint if present so session_detail stays synced
            cp = session.checkpoints.filter(status='PENDING').first() or session.checkpoints.first()
            if cp is not None:
                for det in ai_res.get('present_students_details', []):
                    st_obj = student_obj_map.get(det['student_id'])
                    if st_obj:
                        CheckpointDetection.objects.update_or_create(
                            checkpoint=cp,
                            student=st_obj,
                            defaults={
                                'similarity_score': det['best_score'],
                                'detection_confidence': det['detection_confidence'],
                                'box_coordinates': det['bbox'],
                                'frame_index': det['frame_index'],
                            }
                        )
                cp.burst_frames_captured = ai_res['burst_frame_count']
                cp.total_faces_detected = ai_res['total_faces_detected']
                cp.unique_students_recognized = cp.detections.values('student').distinct().count()
                if snapshot_rel_path:
                    cp.summary_snapshot = snapshot_rel_path
                cp.status = 'COMPLETED'
                cp.executed_at = timezone.now()
                cp.save()

            # Mark recognized students PRESENT in AttendanceRecord immediately
            for det in ai_res.get('present_students_details', []):
                st_obj = student_obj_map.get(det['student_id'])
                if not st_obj:
                    continue
                rec, _ = AttendanceRecord.objects.get_or_create(session=session, student=st_obj)
                details = dict(rec.checkpoint_details or {})
                details['last_capture_time'] = now_str
                details['last_match_score'] = round(det['best_score'] * 100, 1)
                if cp is not None:
                    details[f"CP{cp.checkpoint_number}_{cp.target_minute}m"] = True
                rec.checkpoint_details = details
                rec.checkpoints_present_count = max(rec.checkpoints_present_count, 1)
                rec.final_status = 'PRESENT'
                rec.verification_note = f"Camera verified ({round(det['best_score'] * 100, 1)}% match)"
                # Clear dashboard quick toggles so live face recognition automatically marks student PRESENT
                if rec.is_manually_overridden and rec.override_reason in ('', 'Dashboard quick toggle'):
                    rec.is_manually_overridden = False
                    rec.override_status = None
                    rec.override_reason = ''
                    rec.override_by = ''
                    rec.override_timestamp = None
                rec.save()

            status_rank = {'PRESENT': 0, 'FLAGGED': 1, 'ABSENT': 2}
            records_qs = sorted(
                session.attendance_records.select_related('student').order_by('student__student_id'),
                key=lambda r: (status_rank.get(r.effective_status, 3), r.student.student_id)
            )
            session_data = {
                'session_id': session.id,
                'session_code': session.session_code,
                'attendance_stats': session.get_attendance_statistics(),
                'attendance_records': AttendanceRecordSerializer(records_qs, many=True).data,
            }

        resp_payload = {
            'success': True,
            'message': msg,
            'is_simulation': is_simulation,
            'camera_source': str(camera_source),
            'snapshot_url': snapshot_url,
            'total_faces': ai_res['total_faces_detected'],
            'recognized_count': len(ai_res['present_student_ids']),
            'present_students': ai_res['present_students_details'],
            'present_student_ids': ai_res['present_student_ids'],
            'timestamp': timezone.now().strftime('%b %d, %Y - %I:%M:%S %p')
        }
        if session_data:
            resp_payload.update(session_data)

        return Response(resp_payload)


class TemporaryLeaveRequestViewSet(viewsets.ModelViewSet):
    """
    Manages temporary classroom leave / emergency absence requests and return verification.
    """
    queryset = TemporaryLeaveRequest.objects.select_related('session', 'student').all()
    serializer_class = TemporaryLeaveRequestSerializer

    def get_queryset(self):
        qs = super().get_queryset()
        session_id = self.request.query_params.get('session')
        status_filter = self.request.query_params.get('status')
        if session_id:
            qs = qs.filter(session_id=session_id)
        if status_filter:
            qs = qs.filter(status=status_filter)
        return qs

    def perform_create(self, serializer):
        leave_time = serializer.validated_data.get('leave_time') or timezone.now()
        duration = serializer.validated_data.get('duration_minutes') or 10
        expected_return = leave_time + timezone.timedelta(minutes=duration)
        leave = serializer.save(
            leave_time=leave_time,
            expected_return_time=expected_return,
            status='ACTIVE'
        )

        # Ensure AttendanceRecord exists for this student in this session
        session = leave.session
        AttendanceRecord.objects.get_or_create(session=session, student=leave.student)

        # Optional follow-up return checkpoint (respecting MAX_CHECKPOINTS_PER_SESSION = 4)
        schedule_follow_up = self.request.data.get('schedule_follow_up', False)
        if isinstance(schedule_follow_up, str):
            schedule_follow_up = schedule_follow_up.lower() in ('true', '1', 'yes')

        max_cps = getattr(settings, 'MAX_CHECKPOINTS_PER_SESSION', 4)
        current_count = session.checkpoints.count()
        if schedule_follow_up and current_count < max_cps:
            target_minute = max(
                1,
                int(round((expected_return - session.start_time).total_seconds() / 60.0))
            )
            next_num = current_count + 1
            Checkpoint.objects.create(
                session=session,
                checkpoint_number=next_num,
                target_minute=target_minute,
                scheduled_time=expected_return,
                status='PENDING'
            )
            existing_mins = [str(m) for m in session.get_checkpoint_minutes_list()]
            if len(existing_mins) < max_cps:
                existing_mins.append(str(target_minute))
                session.checkpoint_minutes = ','.join(existing_mins)
                session.save(update_fields=['checkpoint_minutes'])
            leave.follow_up_scheduled = True
            leave.save(update_fields=['follow_up_scheduled'])

        session.evaluate_attendance()

    @action(detail=True, methods=['post'], url_path='mark-returned')
    def mark_returned(self, request, pk=None):
        leave = self.get_object()
        leave.status = 'RETURNED'
        leave.actual_return_time = timezone.now()
        leave.save(update_fields=['status', 'actual_return_time'])
        leave.session.evaluate_attendance()
        return Response(TemporaryLeaveRequestSerializer(leave).data)

    @action(detail=True, methods=['post'], url_path='reject')
    def reject(self, request, pk=None):
        leave = self.get_object()
        leave.status = 'REJECTED'
        leave.save(update_fields=['status'])
        leave.session.evaluate_attendance()
        return Response(TemporaryLeaveRequestSerializer(leave).data)

import os
import cv2
import numpy as np
from django.core.management.base import BaseCommand
from django.utils import timezone
from django.conf import settings
from attendance.models import Student, Course, ClassSession, Checkpoint, AttendanceRecord, CameraConfig

class Command(BaseCommand):
    help = "Seeds sample courses, students with face embeddings, and an active class session."

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS("=" * 60))
        self.stdout.write(self.style.SUCCESS(" Seeding Smart Checkpoint Attendance System Data"))
        self.stdout.write(self.style.SUCCESS("=" * 60))

        # 0. Ensure Admin Superuser Exists
        from django.contrib.auth.models import User
        if not User.objects.filter(username="admin").exists():
            User.objects.create_superuser("admin", "admin@example.com", "admin123")
            self.stdout.write(self.style.SUCCESS("[+] Superuser 'admin' created (password: admin123)."))
        else:
            self.stdout.write("[+] Superuser 'admin' already exists.")

        # 1. Create Courses
        course_cv, _ = Course.objects.get_or_create(
            code="CSE-401",
            defaults={
                'title': "Computer Vision & Edge AI",
                'instructor_name': "Dr. Sarah Johnson",
                'room_number': "Room 402",
                'default_duration_minutes': 80,
                'default_checkpoints': "25,50,65"
            }
        )
        course_ds, _ = Course.objects.get_or_create(
            code="CSE-405",
            defaults={
                'title': "Distributed Systems & Cloud Computing",
                'instructor_name': "Prof. Michael Vance",
                'room_number': "Room 403",
                'default_duration_minutes': 80,
                'default_checkpoints': "25,50,65"
            }
        )
        self.stdout.write(f"[+] Courses verified: {course_cv.code}, {course_ds.code}")

        # 2. Camera Profiles
        cam_tapo, _ = CameraConfig.objects.get_or_create(
            name="TP-Link Tapo C210 (Front Wall)",
            defaults={
                'camera_type': 'RTSP',
                'rtsp_url': "rtsp://admin:tapo123@192.168.1.100:554/stream1",
                'ip_address': "192.168.1.100",
                'room_number': "Room 402",
                'is_default': True
            }
        )
        cam_webcam, _ = CameraConfig.objects.get_or_create(
            name="Laptop Local Webcam",
            defaults={
                'camera_type': 'WEBCAM',
                'rtsp_url': "0",
                'room_number': "Lab 1",
                'is_default': False
            }
        )
        self.stdout.write("[+] Camera profiles registered.")

        # 3. Create Sample Students with Real Facial Embeddings
        photos_dir = os.path.join(settings.MEDIA_ROOT, 'students', 'photos')
        os.makedirs(photos_dir, exist_ok=True)

        students_data = [
            ("STU-2026-001", "Sarah Jenkins", "2026-CS-001", (200, 215, 240), (45, 30, 20), (120, 80, 40)),
            ("STU-2026-002", "David Chen", "2026-CS-002", (210, 225, 245), (30, 25, 20), (80, 50, 30)),
            ("STU-2026-003", "Priya Sharma", "2026-CS-003", (170, 190, 220), (20, 20, 20), (60, 40, 25)),
            ("STU-2026-004", "Marcus Aurelius", "2026-CS-004", (195, 210, 235), (40, 35, 30), (100, 70, 45)),
            ("STU-2026-005", "Aisha Al-Mansoor", "2026-CS-005", (175, 195, 225), (25, 20, 20), (70, 45, 30)),
            ("STU-2026-006", "Liam O'Connor", "2026-CS-006", (215, 230, 250), (40, 60, 160), (110, 80, 50)),
        ]

        created_students = []
        for sid, name, roll, skin_tone, hair_color, eye_color in students_data:
            photo_filename = f"{sid}.jpg"
            photo_full_path = os.path.join(photos_dir, photo_filename)

            # Generate synthetic portrait image if not present
            if not os.path.exists(photo_full_path):
                img = np.full((320, 320, 3), (235, 235, 240), dtype=np.uint8)
                # Face oval
                cv2.ellipse(img, (160, 160), (75, 100), 0, 0, 360, skin_tone, -1)
                # Hair
                cv2.ellipse(img, (160, 105), (80, 50), 0, 180, 360, hair_color, -1)
                # Eyes
                cv2.circle(img, (130, 145), 11, (255, 255, 255), -1)
                cv2.circle(img, (190, 145), 11, (255, 255, 255), -1)
                cv2.circle(img, (130, 145), 6, eye_color, -1)
                cv2.circle(img, (190, 145), 6, eye_color, -1)
                # Nose
                cv2.line(img, (160, 150), (155, 180), (140, 160, 190), 2)
                cv2.line(img, (155, 180), (165, 180), (140, 160, 190), 2)
                # Mouth
                cv2.ellipse(img, (160, 210), (28, 14), 0, 0, 180, (110, 110, 210), -1)
                cv2.imwrite(photo_full_path, img)

            student, created = Student.objects.get_or_create(
                student_id=sid,
                defaults={
                    'name': name,
                    'roll_number': roll,
                    'department': "Computer Science & Engineering",
                    'photo': f"students/photos/{photo_filename}",
                }
            )

            # Generate and store embedding
            if not student.face_embedding or len(student.face_embedding) == 0:
                student.generate_and_save_embedding()

            # Enroll in courses
            course_cv.students.add(student)
            course_ds.students.add(student)
            created_students.append(student)

        self.stdout.write(f"[+] {len(created_students)} students registered with 128D face embeddings.")

        # 4. Create Active Class Session
        now = timezone.now()
        session_code = f"CSE401-{now.strftime('%Y%m%d')}-01"
        session, s_created = ClassSession.objects.get_or_create(
            session_code=session_code,
            defaults={
                'course': course_cv,
                'title': "Lecture 14: Deep CNN Face Detection & Verification",
                'room': "Room 402",
                'start_time': now,
                'duration_minutes': 80,
                'status': 'IN_PROGRESS',
                'camera_type': 'MOCK',
                'checkpoint_minutes': "25,50,65",
                'burst_duration_seconds': 5,
                'burst_fps': 2
            }
        )

        session.create_or_sync_checkpoints()

        # Initialize empty attendance records
        for st in created_students:
            AttendanceRecord.objects.get_or_create(
                session=session,
                student=st,
                defaults={
                    'final_status': 'ABSENT'
                }
            )

        self.stdout.write(f"[+] Active Class Session ready: {session.session_code} in {session.room}")
        self.stdout.write(f"[+] Checkpoints scheduled: {session.checkpoint_minutes} minutes")

        # 5. Generate mock classroom frames in media/mock_classroom
        mock_dir = os.path.join(settings.MEDIA_ROOT, 'mock_classroom')
        os.makedirs(mock_dir, exist_ok=True)
        # Create 1 sample classroom frame with student cutouts
        canvas = np.full((720, 1280, 3), (240, 240, 245), dtype=np.uint8)
        cv2.rectangle(canvas, (320, 30), (960, 190), (35, 80, 40), -1)
        cv2.rectangle(canvas, (315, 25), (965, 195), (140, 110, 80), 4)
        cv2.putText(canvas, "SMART CHECKPOINT ATTENDANCE - ROOM 402", (340, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        desk_coords = [
            (250, 330), (520, 330), (800, 330),
            (180, 470), (490, 470), (840, 470),
        ]
        for idx, (bx, by) in enumerate(desk_coords):
            cv2.rectangle(canvas, (bx - 90, by + 40), (bx + 90, by + 70), (160, 130, 95), -1)
            if idx < len(created_students):
                st_photo_path = created_students[idx].photo.path
                if os.path.exists(st_photo_path):
                    sp = cv2.imread(st_photo_path)
                    if sp is not None:
                        sp_res = cv2.resize(sp, (85, 85))
                        px, py = bx - 42, by - 45
                        canvas[py:py+85, px:px+85] = sp_res

        cv2.imwrite(os.path.join(mock_dir, "classroom_frame_01.jpg"), canvas)
        self.stdout.write(f"[+] Simulated classroom verification frames created in {mock_dir}")

        self.stdout.write(self.style.SUCCESS("=" * 60))
        self.stdout.write(self.style.SUCCESS(" Seed Complete! Dashboard URL: http://127.0.0.1:8000/"))
        self.stdout.write(self.style.SUCCESS("=" * 60))

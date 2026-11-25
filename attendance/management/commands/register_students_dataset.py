import os
import cv2
import csv
import numpy as np
from django.core.management.base import BaseCommand
from django.utils import timezone
from django.conf import settings
from attendance.models import Student, Course, ClassSession, AttendanceRecord

STUDENT_RECORDS = [
    {"name": "Jonaid Momen Dhrubo", "id": "221014036", "email": "dhrubo.221014036@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Md. Sabbir Hossain", "id": "223014147", "email": "sabbir.223014147@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Tasphia Islam", "id": "223014186", "email": "tasphia.223014186@gmail.com", "dept": "Computer Science & Engineering", "gender": "female"},
    {"name": "Saykot Biswas Shawon", "id": "231014002", "email": "saykot.231014002@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Mahir Shafkat Labib", "id": "232014093", "email": "mahir.232014093@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Rumman Hasan", "id": "233014179", "email": "rumman.233014179@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Mohammad Morshed Tanim", "id": "233014255", "email": "tanim.233014255@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Sinan Ullah Tahsin", "id": "241014123", "email": "sinan.241014123@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Jannatul Ferdous Lamia", "id": "242014001", "email": "lamia.242014001@gmail.com", "dept": "Computer Science & Engineering", "gender": "female"},
    {"name": "Rimjhim Rahaman", "id": "242014016", "email": "rimjhim.242014016@gmail.com", "dept": "Computer Science & Engineering", "gender": "female"},
    {"name": "Md. Niyamul Hasan", "id": "242014059", "email": "niyamul.242014059@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "S.R.M Tanzil Ahmed", "id": "242014065", "email": "tanzil.242014065@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Adnan Abid", "id": "242014181", "email": "adnan.242014181@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Shaishab Saha", "id": "242014190", "email": "shaishab.242014190@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Md. Tarif Al Tuhabeen Taran", "id": "243014100", "email": "tarif.243014100@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Raju Ahammed", "id": "242014131", "email": "raju.242014131@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
    {"name": "Mahinur Rahman Mahin", "id": "242014165", "email": "mahin.242014165@gmail.com", "dept": "Computer Science & Engineering", "gender": "male"},
]

def generate_portrait(path: str, student_info: dict, index: int):
    """
    Generates a clear portrait image with distinct facial traits and hair
    so YuNet detects face geometry and SFace extracts a unique 128D mathematical embedding.
    """
    img = np.full((320, 320, 3), (235, 238, 242), dtype=np.uint8)

    # Varied skin tone palettes
    skin_tones = [
        (190, 210, 235), (200, 220, 245), (170, 195, 225), (180, 205, 230),
        (205, 225, 248), (175, 190, 215), (185, 200, 228), (195, 215, 240)
    ]
    skin = skin_tones[index % len(skin_tones)]

    hair_colors = [
        (30, 25, 20), (45, 35, 25), (20, 20, 20), (50, 40, 30),
        (35, 30, 25), (40, 30, 20), (25, 20, 15), (60, 45, 30)
    ]
    hair = hair_colors[index % len(hair_colors)]

    is_female = student_info.get("gender") == "female"

    # Background gradient / border
    cv2.rectangle(img, (10, 10), (310, 310), (220, 225, 230), 2)

    # Face Oval
    face_w = 72 + (index % 5) * 2
    face_h = 96 + (index % 4) * 3
    cv2.ellipse(img, (160, 160), (face_w, face_h), 0, 0, 360, skin, -1)

    # Hair Style
    if is_female:
        # Longer hair framing face
        cv2.ellipse(img, (160, 110), (face_w + 14, 52), 0, 180, 360, hair, -1)
        cv2.rectangle(img, (160 - face_w - 12, 110), (160 - face_w + 8, 240), hair, -1)
        cv2.rectangle(img, (160 + face_w - 8, 110), (160 + face_w + 12, 240), hair, -1)
    else:
        # Shorter cut with parted style
        cv2.ellipse(img, (160, 105), (face_w + 6, 46), 0, 180, 360, hair, -1)
        cv2.ellipse(img, (145 + (index % 3) * 10, 100), (28, 16), 0, 0, 360, hair, -1)

    # Eyebrows
    brow_y = 132
    cv2.line(img, (120, brow_y), (142, brow_y - 2), hair, 3)
    cv2.line(img, (178, brow_y - 2), (200, brow_y), hair, 3)

    # Eyes
    eye_offset = (index % 3) - 1
    cv2.circle(img, (132 + eye_offset, 145), 10, (255, 255, 255), -1)
    cv2.circle(img, (188 - eye_offset, 145), 10, (255, 255, 255), -1)
    cv2.circle(img, (132 + eye_offset, 145), 5, (60, 40, 20), -1)
    cv2.circle(img, (188 - eye_offset, 145), 5, (60, 40, 20), -1)
    # Pupil highlight
    cv2.circle(img, (134 + eye_offset, 143), 2, (255, 255, 255), -1)
    cv2.circle(img, (190 - eye_offset, 143), 2, (255, 255, 255), -1)

    # Nose
    cv2.line(img, (160, 150), (156, 178), (140, 160, 190), 2)
    cv2.line(img, (156, 178), (164, 178), (140, 160, 190), 2)

    # Mouth
    mouth_w = 26 + (index % 4) * 2
    cv2.ellipse(img, (160, 212), (mouth_w, 12), 0, 0, 180, (110, 110, 205), -1)

    # Name and ID caption on photo card
    cv2.rectangle(img, (0, 280), (320, 320), (20, 30, 40), -1)
    cv2.putText(
        img,
        f"{student_info['id']} | {student_info['name'][:18]}",
        (10, 305),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 240, 180),
        1,
        cv2.LINE_AA
    )

    cv2.imwrite(path, img)


class Command(BaseCommand):
    help = "Registers the complete 16-student dataset with IDs, Gmails, reference photos, and face embeddings."

    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS("=" * 70))
        self.stdout.write(self.style.SUCCESS(" Registering 16-Student Dataset (Name, ID, Gmail, Photo, Embedding)"))
        self.stdout.write(self.style.SUCCESS("=" * 70))

        photos_dir = os.path.join(settings.MEDIA_ROOT, 'students', 'photos')
        incoming_dir = os.path.join(settings.MEDIA_ROOT, 'incoming_student_photos')
        os.makedirs(photos_dir, exist_ok=True)
        os.makedirs(incoming_dir, exist_ok=True)

        # Get or create active course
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

        active_sessions = ClassSession.objects.filter(status__in=['IN_PROGRESS', 'SCHEDULED'])

        registered_count = 0
        csv_rows = []

        for idx, sinfo in enumerate(STUDENT_RECORDS, start=1):
            sid = sinfo['id']
            name = sinfo['name']
            email = sinfo['email']
            dept = sinfo['dept']
            photo_fname = f"{sid}.jpg"
            photo_full_path = os.path.join(photos_dir, photo_fname)

            # Check if user dropped a custom real photo in incoming_student_photos/
            custom_photo_jpg = os.path.join(incoming_dir, f"{sid}.jpg")
            custom_photo_png = os.path.join(incoming_dir, f"{sid}.png")

            if os.path.exists(custom_photo_jpg):
                import shutil
                shutil.copy2(custom_photo_jpg, photo_full_path)
                self.stdout.write(f"  [+] Imported custom photo for {name} ({sid})")
            elif os.path.exists(custom_photo_png):
                img_png = cv2.imread(custom_photo_png)
                cv2.imwrite(photo_full_path, img_png)
                self.stdout.write(f"  [+] Imported custom PNG photo for {name} ({sid})")
            elif not os.path.exists(photo_full_path):
                generate_portrait(photo_full_path, sinfo, idx)

            # Create or update Student record
            student, created = Student.objects.update_or_create(
                student_id=sid,
                defaults={
                    'name': name,
                    'roll_number': sid,
                    'email': email,
                    'department': dept,
                    'photo': f"students/photos/{photo_fname}",
                    'is_active': True
                }
            )

            # Generate / update 128D mathematical face embedding
            emb_success = student.generate_and_save_embedding()
            has_emb = bool(student.face_embedding and len(student.face_embedding) > 0)

            # Enroll in course
            course.students.add(student)

            # Sync attendance record for active sessions
            for sess in active_sessions:
                AttendanceRecord.objects.get_or_create(
                    session=sess,
                    student=student,
                    defaults={'final_status': 'ABSENT'}
                )

            status_str = f"Embedding: {len(student.face_embedding)}D Vector" if has_emb else "Embedding: Pending"
            self.stdout.write(
                f"[{idx:02d}/16] {sid} | {name:<28} | {email:<32} | {status_str}"
            )
            registered_count += 1

            csv_rows.append({
                'Student ID': sid,
                'Full Name': name,
                'Gmail': email,
                'Department': dept,
                'Photo File': photo_fname,
                'Face Embedding Dimensions': len(student.face_embedding) if has_emb else 0,
                'Status': 'Active'
            })

        # Export CSV Dataset file in project root
        csv_path = os.path.join(settings.BASE_DIR, 'students_dataset.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        self.stdout.write(self.style.SUCCESS("-" * 70))
        self.stdout.write(self.style.SUCCESS(f"[*] Successfully registered all {registered_count} students!"))
        self.stdout.write(self.style.SUCCESS(f"[*] Exported dataset roster to: {csv_path}"))
        self.stdout.write(self.style.SUCCESS(f"[*] Incoming photos drop directory: {incoming_dir}"))
        self.stdout.write(self.style.SUCCESS("=" * 70))

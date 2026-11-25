import os
import json
import shutil
import cv2
import numpy as np
import django

# Setup Django environment locally
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_attendance.settings')
django.setup()

from django.conf import settings
from attendance.models import Student, Course, ClassSession, AttendanceRecord
from attendance.ai_engine import face_engine
from attendance.image_utils import stamp_id_and_name_on_image

def load_dataset():
    """
    100% OFFLINE DATASET LOADER:
    - Reads student pictures from local directory: dataset/raw_photos/<student_id>.jpg
    - Stamps Student ID and Full Name directly onto the image footer.
    - Saves stamped images as:
        1. dataset/students/<id>.jpg
        2. dataset/students/<id>_<safe_name>.jpg
        3. dataset/students_with_id_name/<id> - <name>.jpg
        4. media/students/photos/<id>.jpg & <id>_<safe_name>.jpg
    - Computes and stores 128D mathematical embeddings locally in dataset/face_embeddings.json
    - Syncs everything into Django SQLite database
    - Zero external network requests or website connections required.
    """
    print("=" * 75)
    print(" LOCAL OFFLINE DATASET LOADER: EMBEDDING ID & NAME IN IMAGES")
    print("=" * 75)

    dataset_dir = os.path.join(settings.BASE_DIR, 'dataset')
    raw_photos_dir = os.path.join(dataset_dir, 'raw_photos')
    photos_src_dir = os.path.join(dataset_dir, 'students')
    named_photos_dir = os.path.join(dataset_dir, 'students_with_id_name')
    students_json_path = os.path.join(dataset_dir, 'students.json')
    embeddings_json_path = os.path.join(dataset_dir, 'face_embeddings.json')

    media_photos_dir = os.path.join(settings.MEDIA_ROOT, 'students', 'photos')
    incoming_dir = os.path.join(settings.MEDIA_ROOT, 'incoming_student_photos')

    os.makedirs(raw_photos_dir, exist_ok=True)
    os.makedirs(photos_src_dir, exist_ok=True)
    os.makedirs(named_photos_dir, exist_ok=True)
    os.makedirs(media_photos_dir, exist_ok=True)
    os.makedirs(incoming_dir, exist_ok=True)

    if not os.path.exists(students_json_path):
        print(f"[!] Error: {students_json_path} not found.")
        return

    with open(students_json_path, 'r', encoding='utf-8') as f:
        students_list = json.load(f)

    print(f"[*] Found {len(students_list)} students in local dataset.")
    print(f"[*] Stamping Student ID & Name on images...\n")

    embeddings_dict = {}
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

    for idx, st_data in enumerate(students_list, start=1):
        sid = st_data["id"]
        name = st_data["name"]
        email = st_data["email"]
        dept = st_data["department"]

        safe_name = name.replace(" ", "_").replace(".", "").replace("/", "")
        std_photo_name = f"{sid}.jpg"
        named_photo_name = f"{sid}_{safe_name}.jpg"
        readable_photo_name = f"{sid} - {name}.jpg"

        # Determine source raw photo
        raw_src = os.path.join(raw_photos_dir, std_photo_name)
        if not os.path.exists(raw_src):
            raw_src = os.path.join(photos_src_dir, std_photo_name)
            if os.path.exists(raw_src):
                shutil.copy2(raw_src, os.path.join(raw_photos_dir, std_photo_name))

        if not os.path.exists(raw_src):
            print(f"[{idx:02d}/17] WARNING: Photo missing for {name} ({sid}) at {raw_src}")
            continue

        # Stamp ID and Name on image
        stamped_canvas = stamp_id_and_name_on_image(raw_src, sid, name)

        # Write to all target destinations
        cv2.imwrite(os.path.join(photos_src_dir, std_photo_name), stamped_canvas)
        cv2.imwrite(os.path.join(photos_src_dir, named_photo_name), stamped_canvas)
        cv2.imwrite(os.path.join(named_photos_dir, readable_photo_name), stamped_canvas)
        cv2.imwrite(os.path.join(media_photos_dir, std_photo_name), stamped_canvas)
        cv2.imwrite(os.path.join(media_photos_dir, named_photo_name), stamped_canvas)

        dest_photo = os.path.join(media_photos_dir, std_photo_name)

        # Extract 128D mathematical embedding using local SFace model
        embedding = face_engine.extract_from_image_path(dest_photo)
        if embedding:
            embeddings_dict[sid] = {
                "name": name,
                "embedding": embedding,
                "dimensions": len(embedding)
            }
            status_text = "128D Embedding Stored"
        else:
            status_text = "Embedding Failed"

        # Update JSON record with both filenames
        st_data["photo_file"] = std_photo_name
        st_data["named_photo_file"] = named_photo_name
        st_data["annotated_photo_path"] = f"dataset/students_with_id_name/{readable_photo_name}"

        # Update or create database record
        student, _ = Student.objects.update_or_create(
            student_id=sid,
            defaults={
                'name': name,
                'email': email,
                'roll_number': sid,
                'department': dept,
                'photo': f"students/photos/{std_photo_name}",
                'face_embedding': embedding if embedding else [],
                'is_active': True
            }
        )

        course.students.add(student)

        # Sync attendance records for active sessions
        for sess in ClassSession.objects.filter(status__in=['IN_PROGRESS', 'SCHEDULED']):
            AttendanceRecord.objects.get_or_create(
                session=sess,
                student=student,
                defaults={'final_status': 'ABSENT'}
            )

        print(f"[{idx:02d}/17] Stamped: {sid} | {name:<26} | Saved: {named_photo_name}")

    # Re-save updated students.json with named photo paths
    with open(students_json_path, 'w', encoding='utf-8') as f:
        json.dump(students_list, f, indent=2)

    # Save all pre-computed mathematical embeddings to local JSON file
    with open(embeddings_json_path, 'w', encoding='utf-8') as f:
        json.dump(embeddings_dict, f, indent=2)
    print(f"\n[+] Saved all local face embeddings to: {embeddings_json_path}")

    # Re-generate CSV dataset roster
    generate_csv_roster(students_list, embeddings_dict)

    # Rebuild local classroom verification frames with ID + Name badges
    print("\n[*] Updating local classroom verification simulation frames...")
    rebuild_local_classroom_frames()

    print("=" * 75)
    print(" DATASET READY: ALL IMAGES STAMPED WITH ID & NAME (100% OFFLINE)")
    print("=" * 75)

def generate_csv_roster(students_list, embeddings_dict):
    csv_path = os.path.join(settings.BASE_DIR, 'students_dataset.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("Student ID,Full Name,Gmail,Department,Photo File,Named Photo File,Face Embedding Dimensions\n")
        for s in students_list:
            sid = s["id"]
            name = s["name"]
            email = s["email"]
            dept = s["department"]
            pfile = s.get("photo_file", f"{sid}.jpg")
            npfile = s.get("named_photo_file", f"{sid}.jpg")
            dims = embeddings_dict.get(sid, {}).get("dimensions", 128)
            f.write(f'"{sid}","{name}","{email}","{dept}","{pfile}","{npfile}",{dims}\n')
    print(f"[+] Updated CSV roster at: {csv_path}")

def rebuild_local_classroom_frames():
    try:
        from generate_mock_classroom import generate_classroom_frames
        generate_classroom_frames()
    except Exception as e:
        print(f"[!] Error in generate_classroom_frames: {e}")

if __name__ == '__main__':
    load_dataset()

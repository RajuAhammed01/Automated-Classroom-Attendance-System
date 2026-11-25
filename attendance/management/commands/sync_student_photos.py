import os
import shutil
import cv2
from django.core.management.base import BaseCommand
from django.conf import settings
from attendance.models import Student

class Command(BaseCommand):
    help = "Syncs student reference photos from media/incoming_student_photos/ and extracts AI face embeddings."

    def handle(self, *args, **options):
        incoming_dir = os.path.join(settings.MEDIA_ROOT, 'incoming_student_photos')
        photos_dir = os.path.join(settings.MEDIA_ROOT, 'students', 'photos')
        os.makedirs(incoming_dir, exist_ok=True)
        os.makedirs(photos_dir, exist_ok=True)

        self.stdout.write(self.style.SUCCESS("=" * 65))
        self.stdout.write(self.style.SUCCESS(" Syncing Incoming Student Photos & Extracting Embeddings"))
        self.stdout.write(f"[*] Scanning drop folder: {incoming_dir}")

        files = [f for f in os.listdir(incoming_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not files:
            self.stdout.write("[-] No image files found in incoming_student_photos/.")
            self.stdout.write("[-] Drop photos named by Student ID (e.g. 221014036.jpg) into this folder.")
            return

        synced = 0
        for fname in files:
            student_id = os.path.splitext(fname)[0].strip()
            student = Student.objects.filter(student_id=student_id).first()
            if not student:
                self.stdout.write(self.style.WARNING(f"  [!] Student ID '{student_id}' not found in database. Skipping."))
                continue

            from attendance.image_utils import stamp_id_and_name_on_image

            src = os.path.join(incoming_dir, fname)
            dest_fname = f"{student_id}.jpg"
            safe_name = student.name.replace(" ", "_").replace(".", "").replace("/", "")
            named_dest_fname = f"{student_id}_{safe_name}.jpg"
            dest = os.path.join(photos_dir, dest_fname)
            named_dest = os.path.join(photos_dir, named_dest_fname)

            # Stamp Student ID and Name visibly onto image
            stamped = stamp_id_and_name_on_image(src, student_id, student.name)
            cv2.imwrite(dest, stamped)
            cv2.imwrite(named_dest, stamped)

            student.photo = f"students/photos/{dest_fname}"
            student.save(update_fields=['photo'])

            # Re-extract face embedding
            success = student.generate_and_save_embedding()
            if success:
                self.stdout.write(self.style.SUCCESS(f"  [+] {student.name} ({student_id}): Updated photo and 128D embedding!"))
                synced += 1
            else:
                self.stdout.write(self.style.WARNING(f"  [?] {student.name} ({student_id}): Photo updated, but no face detected above threshold."))

        self.stdout.write(self.style.SUCCESS(f"[*] Sync completed: {synced} student embeddings updated."))

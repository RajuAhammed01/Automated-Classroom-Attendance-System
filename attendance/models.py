import os
import logging
from django.db import models
from django.utils import timezone
from django.conf import settings

logger = logging.getLogger(__name__)

class Student(models.Model):
    """
    Stores enrolled student profile and mathematical face embedding.
    """
    student_id = models.CharField(max_length=50, unique=True, db_index=True, help_text="e.g., STU-2026-001")
    name = models.CharField(max_length=150)
    email = models.EmailField(blank=True)
    roll_number = models.CharField(max_length=50, blank=True)
    department = models.CharField(max_length=100, default='Computer Science & Engineering')
    photo = models.ImageField(upload_to='students/photos/', help_text="Reference portrait photo for face recognition")
    face_embedding = models.JSONField(default=list, blank=True, help_text="128-dimensional mathematical vector")
    is_active = models.BooleanField(default=True)
    registered_at = models.DateTimeField(auto_now_add=True)
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ['student_id']

    def __str__(self):
        return f"{self.student_id} - {self.name}"

    def generate_and_save_embedding(self):
        """
        Extracts 128D mathematical embedding from the student reference photo using FaceEngine.
        """
        if not self.photo:
            return False

        try:
            from .ai_engine import face_engine
            photo_path = self.photo.path
            embedding = face_engine.extract_from_image_path(photo_path)
            if embedding:
                self.face_embedding = embedding
                self.save(update_fields=['face_embedding'])
                logger.info(f"Generated embedding for {self.student_id} ({self.name})")
                return True
            else:
                logger.warning(f"Could not extract face embedding for {self.student_id}")
                return False
        except Exception as e:
            logger.error(f"Error extracting embedding for {self.student_id}: {e}", exc_info=True)
            return False

    def get_all_embeddings(self):
        """
        Returns all valid 128D mathematical embeddings for this student.
        Combines the primary profile embedding (if present) with all valid extra angle samples.
        Guarantees zero data loss for existing students while empowering multi-image matching.
        """
        embeddings = []
        if isinstance(self.face_embedding, list) and len(self.face_embedding) == 128:
            embeddings.append(self.face_embedding)

        for sample in self.face_samples.filter(is_valid=True):
            if isinstance(sample.face_embedding, list) and len(sample.face_embedding) == 128:
                embeddings.append(sample.face_embedding)

        return embeddings

    @property
    def total_sample_count(self):
        """
        Returns total number of active facial reference embeddings for this student.
        """
        count = 1 if (isinstance(self.face_embedding, list) and len(self.face_embedding) == 128) else 0
        count += self.face_samples.filter(is_valid=True).count()
        return count

    def add_face_sample(self, image_file, angle_label='OTHER'):
        """
        Validates quality (detection, face size, sharpness) and extracts SFace 128D embedding.
        If accepted, saves a new StudentFaceSample linked to this student.
        Returns (success: bool, sample: Optional[StudentFaceSample], error_msg: Optional[str]).
        """
        from .ai_engine import face_engine
        
        # Create tentative model instance
        sample = StudentFaceSample(
            student=self,
            photo=image_file,
            angle_label=angle_label
        )
        sample.save()

        # Run extraction & quality verification
        photo_path = sample.photo.path
        result = face_engine.extract_enrollment_embedding_from_path(photo_path)

        if not result['success']:
            error_reason = result['error']
            logger.warning(f"Face sample rejected for {self.student_id}: {error_reason}")
            # Delete rejected file and record
            try:
                if os.path.exists(photo_path):
                    os.remove(photo_path)
            except Exception:
                pass
            sample.delete()
            return False, None, error_reason

        # Quality passed: store extraction metrics
        sample.face_embedding = result['embedding']
        sample.face_width = result['bbox'][2]
        sample.face_height = result['bbox'][3]
        sample.sharpness_score = result['sharpness']
        sample.detection_confidence = result['confidence']
        sample.is_valid = True
        sample.save()
        logger.info(f"Enrolled sample #{sample.id} ({angle_label}) for {self.student_id} (sharpness: {sample.sharpness_score:.1f})")
        return True, sample, None


class StudentFaceSample(models.Model):
    """
    Stores supplementary facial enrollment photos and 128D embeddings for multi-angle / multi-lighting matching.
    Allows 3-5 reference angles per student while keeping primary student photo intact.
    """
    ANGLE_CHOICES = [
        ('FRONTAL', 'Frontal View'),
        ('LEFT', 'Left Angle (~30°)'),
        ('RIGHT', 'Right Angle (~30°)'),
        ('TILT', 'Tilted / Pitch Angle'),
        ('LIGHTING', 'Alternate Lighting'),
        ('OTHER', 'Other Angle / Pose'),
    ]

    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name='face_samples')
    photo = models.ImageField(upload_to='students/photos/samples/', help_text="Multi-angle facial reference image")
    face_embedding = models.JSONField(default=list, blank=True, help_text="128D unit vector for this sample")
    angle_label = models.CharField(max_length=20, choices=ANGLE_CHOICES, default='OTHER')
    face_width = models.IntegerField(default=0)
    face_height = models.IntegerField(default=0)
    sharpness_score = models.FloatField(default=0.0, help_text="Laplacian blur variance score")
    detection_confidence = models.FloatField(default=0.0)
    is_valid = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['created_at']

    def __str__(self):
        return f"{self.student.student_id} Sample ({self.get_angle_label_display()}) - #{self.id}"


class Course(models.Model):
    """
    Course/Subject details, enrolled students, and default capture times.
    """
    code = models.CharField(max_length=20, unique=True, help_text="e.g., CSE-401")
    title = models.CharField(max_length=200, help_text="e.g., Artificial Intelligence & Computer Vision")
    instructor_name = models.CharField(max_length=150, default="Dr. Sarah Johnson")
    room_number = models.CharField(max_length=50, default="Room 402")
    default_duration_minutes = models.IntegerField(default=80, help_text="Default class duration in minutes (e.g. 80)")
    default_checkpoints = models.CharField(
        max_length=100,
        default="25,50,65",
        help_text="Default capture minutes separated by commas (e.g., 25,50,65)"
    )
    students = models.ManyToManyField(Student, blank=True, related_name='courses')
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.code} - {self.title}"

    def get_default_checkpoints_list(self):
        try:
            return [int(x.strip()) for x in self.default_checkpoints.split(',') if x.strip().isdigit()]
        except Exception:
            return [25, 50, 65]


class ClassSession(models.Model):
    """
    An active or scheduled class instance with teacher-configured capture checkpoints.
    """
    STATUS_CHOICES = [
        ('SCHEDULED', 'Scheduled'),
        ('IN_PROGRESS', 'In Progress'),
        ('COMPLETED', 'Completed'),
        ('CANCELLED', 'Cancelled'),
    ]

    CAMERA_TYPE_CHOICES = [
        ('RTSP', 'RTSP IP Camera (Tapo C210/C232)'),
        ('WEBCAM', 'Local USB / Built-in Webcam'),
        ('MOCK', 'Classroom Simulator / Test Frames'),
    ]

    course = models.ForeignKey(Course, on_delete=models.CASCADE, related_name='sessions')
    session_code = models.CharField(max_length=60, unique=True, db_index=True)
    title = models.CharField(max_length=200, blank=True)
    room = models.CharField(max_length=50, default="Room 402")
    start_time = models.DateTimeField(default=timezone.now)
    duration_minutes = models.IntegerField(default=80)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='SCHEDULED')

    # Hardware & Camera settings
    camera_type = models.CharField(max_length=20, choices=CAMERA_TYPE_CHOICES, default='MOCK')
    camera_source = models.CharField(
        max_length=500,
        blank=True,
        default="rtsp://admin:tapo123@192.168.1.100:554/stream1",
        help_text="RTSP URL, camera index (e.g. 0), or 'MOCK'"
    )
    burst_duration_seconds = models.IntegerField(default=5, help_text="Duration of photo burst in seconds (e.g. 5)")
    burst_fps = models.IntegerField(default=2, help_text="Frames captured per second in burst (default: 2)")

    # Teacher-Controlled Capture Timing
    checkpoint_minutes = models.CharField(
        max_length=100,
        default="25,50,65",
        help_text="Teacher-configurable capture times, e.g., '25,50,65' or '15,40,70'"
    )
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-start_time']

    def __str__(self):
        return f"{self.session_code} ({self.course.code}) - {self.status}"

    def get_checkpoint_minutes_list(self):
        """
        Returns sorted list of target minutes, e.g. [25, 50, 65]
        """
        try:
            minutes = [int(x.strip()) for x in self.checkpoint_minutes.split(',') if x.strip().isdigit()]
            return sorted(list(set(minutes)))
        except Exception:
            return [25, 50, 65]

    def create_or_sync_checkpoints(self):
        """
        Ensures Checkpoint objects exist for each configured target minute.
        """
        target_minutes = self.get_checkpoint_minutes_list()
        for idx, minute in enumerate(target_minutes, start=1):
            scheduled_at = self.start_time + timezone.timedelta(minutes=minute)
            Checkpoint.objects.get_or_create(
                session=self,
                checkpoint_number=idx,
                defaults={
                    'target_minute': minute,
                    'scheduled_time': scheduled_at,
                    'status': 'PENDING'
                }
            )

    def evaluate_attendance(self):
        """
        Applies Core Business Rules:
        - Present in 2 or 3 checkpoints -> Marked 'PRESENT'
        - Present in 1 checkpoint -> Marked 'FLAGGED' (partial attendance / late arrival / bunked early)
        - Present in 0 checkpoints -> Marked 'ABSENT'
        """
        students = self.course.students.all()
        checkpoints = self.checkpoints.all().order_by('checkpoint_number')

        for student in students:
            record, _ = AttendanceRecord.objects.get_or_create(
                session=self,
                student=student
            )

            # Check presence in each checkpoint
            cp_results = {}
            present_count = 0

            for cp in checkpoints:
                # Student is present if there is at least one verified detection in this checkpoint
                is_present_in_cp = cp.detections.filter(student=student).exists()
                cp_key = f"CP{cp.checkpoint_number}_{cp.target_minute}m"
                cp_results[cp_key] = is_present_in_cp
                if is_present_in_cp:
                    present_count += 1

            record.checkpoints_present_count = present_count
            record.checkpoint_details = cp_results

            # Apply Attendance Threshold Rules
            # For single-checkpoint / quick-capture sessions, 1 detection = PRESENT.
            # For multi-checkpoint sessions (2+ checkpoints), 2+ = PRESENT, 1 = FLAGGED.
            total_cps = checkpoints.count()
            if total_cps <= 1:
                auto_status = 'PRESENT' if present_count >= 1 else 'ABSENT'
            elif present_count >= 2:
                auto_status = 'PRESENT'
            elif present_count == 1:
                auto_status = 'FLAGGED'
            else:
                auto_status = 'ABSENT'

            record.final_status = auto_status
            record.save()

    def get_attendance_statistics(self):
        records = self.attendance_records.all()
        total_enrolled = self.course.students.count()

        present_count = 0
        flagged_count = 0
        absent_count = 0

        for r in records:
            effective = r.effective_status
            if effective == 'PRESENT':
                present_count += 1
            elif effective == 'FLAGGED':
                flagged_count += 1
            elif effective == 'ABSENT':
                absent_count += 1

        unrecorded = max(0, total_enrolled - records.count())
        absent_count += unrecorded

        attendance_rate = (present_count / max(1, total_enrolled)) * 100

        return {
            'total_enrolled': total_enrolled,
            'present_count': present_count,
            'flagged_count': flagged_count,
            'absent_count': absent_count,
            'attendance_rate': round(attendance_rate, 1)
        }


class Checkpoint(models.Model):
    """
    A single scheduled verification moment (e.g., at 25m, 50m, 65m)
    that triggers a 5-second photo burst.
    """
    STATUS_CHOICES = [
        ('PENDING', 'Pending'),
        ('RUNNING', 'Running Capture'),
        ('COMPLETED', 'Completed'),
        ('FAILED', 'Failed'),
        ('SKIPPED', 'Skipped'),
    ]

    session = models.ForeignKey(ClassSession, on_delete=models.CASCADE, related_name='checkpoints')
    checkpoint_number = models.IntegerField(help_text="1, 2, or 3")
    target_minute = models.IntegerField(help_text="Class minute when capture occurs, e.g. 25")
    scheduled_time = models.DateTimeField()
    executed_at = models.DateTimeField(null=True, blank=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='PENDING')

    burst_frames_captured = models.IntegerField(default=0)
    total_faces_detected = models.IntegerField(default=0)
    unique_students_recognized = models.IntegerField(default=0)
    summary_snapshot = models.ImageField(upload_to='checkpoints/snapshots/', null=True, blank=True)
    execution_log = models.TextField(blank=True)

    class Meta:
        ordering = ['session', 'checkpoint_number']
        unique_together = ['session', 'checkpoint_number']

    def __str__(self):
        return f"{self.session.session_code} - CP{self.checkpoint_number} ({self.target_minute}m) - {self.status}"


class CheckpointDetection(models.Model):
    """
    Individual face detection match recorded during a checkpoint burst.
    """
    checkpoint = models.ForeignKey(Checkpoint, on_delete=models.CASCADE, related_name='detections')
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name='detections')
    similarity_score = models.FloatField(default=0.0)
    detection_confidence = models.FloatField(default=0.0)
    box_coordinates = models.JSONField(default=dict, help_text="[x, y, w, h]")
    frame_index = models.IntegerField(default=0)
    detected_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.student.student_id} in {self.checkpoint} (Score: {self.similarity_score:.2f})"


class AttendanceRecord(models.Model):
    """
    Final attendance outcome for a student in a specific session.
    Implements rule calculation and teacher manual override capability.
    """
    STATUS_CHOICES = [
        ('PRESENT', 'Present (2-3 Checkpoints)'),
        ('FLAGGED', 'Flagged / Partial (1 Checkpoint)'),
        ('ABSENT', 'Absent (0 Checkpoints)'),
    ]

    session = models.ForeignKey(ClassSession, on_delete=models.CASCADE, related_name='attendance_records')
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name='attendance_records')
    checkpoints_present_count = models.IntegerField(default=0)
    checkpoint_details = models.JSONField(default=dict, help_text='{"CP1_25m": true, "CP2_50m": true, "CP3_65m": false}')
    final_status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='ABSENT')

    # Teacher manual override fields
    is_manually_overridden = models.BooleanField(default=False)
    override_status = models.CharField(max_length=20, choices=STATUS_CHOICES, blank=True, null=True)
    override_reason = models.TextField(blank=True)
    override_by = models.CharField(max_length=100, blank=True)
    override_timestamp = models.DateTimeField(null=True, blank=True)
    last_evaluated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ['session', 'student']
        ordering = ['student__student_id']

    def __str__(self):
        return f"{self.student.student_id} - {self.effective_status}"

    @property
    def effective_status(self):
        if self.is_manually_overridden and self.override_status:
            return self.override_status
        return self.final_status


class CameraConfig(models.Model):
    """
    Pre-configured classroom cameras (e.g. Tapo C210 or C232).
    """
    name = models.CharField(max_length=100, help_text="e.g. Tapo C210 - Room 402")
    camera_type = models.CharField(max_length=20, choices=ClassSession.CAMERA_TYPE_CHOICES, default='RTSP')
    rtsp_url = models.CharField(
        max_length=500,
        help_text="rtsp://<user>:<password>@<ip>:554/stream1"
    )
    ip_address = models.GenericIPAddressField(blank=True, null=True)
    room_number = models.CharField(max_length=50, default="Room 402")
    is_default = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.name} ({self.room_number})"

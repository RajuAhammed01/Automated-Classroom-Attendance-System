from rest_framework import serializers
from .models import (
    Student, StudentFaceSample, Course, ClassSession, Checkpoint,
    CheckpointDetection, AttendanceRecord, CameraConfig,
    RFIDEntryRecord, TemporaryLeaveRequest
)


def validate_schedule_string(value):
    """Validates capture schedule string (1 to MAX_CHECKPOINTS_PER_SESSION entries)."""
    probe = ClassSession()
    try:
        probe.parse_checkpoint_schedule(value)
    except ValueError as exc:
        raise serializers.ValidationError(str(exc))
    return value

class StudentFaceSampleSerializer(serializers.ModelSerializer):
    photo_url = serializers.SerializerMethodField()
    angle_display = serializers.CharField(source='get_angle_label_display', read_only=True)

    class Meta:
        model = StudentFaceSample
        fields = [
            'id', 'student', 'photo', 'photo_url', 'angle_label', 'angle_display',
            'face_width', 'face_height', 'sharpness_score', 'detection_confidence',
            'is_valid', 'created_at'
        ]

    def get_photo_url(self, obj):
        if obj.photo:
            return obj.photo.url
        return None


class StudentSerializer(serializers.ModelSerializer):
    has_embedding = serializers.SerializerMethodField()
    photo_url = serializers.SerializerMethodField()
    total_samples = serializers.IntegerField(source='total_sample_count', read_only=True)
    face_samples = StudentFaceSampleSerializer(many=True, read_only=True)

    class Meta:
        model = Student
        fields = [
            'id', 'student_id', 'name', 'email', 'roll_number',
            'department', 'photo', 'photo_url', 'has_embedding',
            'total_samples', 'face_samples', 'is_active', 'registered_at'
        ]

    def get_has_embedding(self, obj):
        return bool(obj.face_embedding and len(obj.face_embedding) > 0)

    def get_photo_url(self, obj):
        if obj.photo:
            return obj.photo.url
        return None


class StudentRegistrationSerializer(serializers.ModelSerializer):
    class Meta:
        model = Student
        fields = ['student_id', 'name', 'email', 'roll_number', 'department', 'photo', 'notes']

    def create(self, validated_data):
        student = Student.objects.create(**validated_data)
        student.generate_and_save_embedding()
        return student


class CourseSerializer(serializers.ModelSerializer):
    enrolled_count = serializers.SerializerMethodField()
    default_checkpoints_list = serializers.SerializerMethodField()

    class Meta:
        model = Course
        fields = [
            'id', 'code', 'title', 'instructor_name', 'room_number',
            'default_duration_minutes', 'default_checkpoints',
            'default_checkpoints_list', 'enrolled_count'
        ]

    def get_enrolled_count(self, obj):
        return obj.students.count()

    def get_default_checkpoints_list(self, obj):
        return obj.get_default_checkpoints_list()


class CheckpointDetectionSerializer(serializers.ModelSerializer):
    student_name = serializers.CharField(source='student.name', read_only=True)
    student_id = serializers.CharField(source='student.student_id', read_only=True)
    roll_number = serializers.CharField(source='student.roll_number', read_only=True)

    class Meta:
        model = CheckpointDetection
        fields = [
            'id', 'student_id', 'student_name', 'roll_number',
            'similarity_score', 'detection_confidence', 'box_coordinates',
            'frame_index', 'detected_at'
        ]


class CheckpointSerializer(serializers.ModelSerializer):
    snapshot_url = serializers.SerializerMethodField()
    detections = CheckpointDetectionSerializer(many=True, read_only=True)

    class Meta:
        model = Checkpoint
        fields = [
            'id', 'checkpoint_number', 'target_minute', 'scheduled_time',
            'executed_at', 'status', 'burst_frames_captured',
            'total_faces_detected', 'unique_students_recognized',
            'summary_snapshot', 'snapshot_url', 'execution_log', 'detections'
        ]

    def get_snapshot_url(self, obj):
        if obj.summary_snapshot:
            return obj.summary_snapshot.url
        return None


class RFIDEntryRecordSerializer(serializers.ModelSerializer):
    student_id = serializers.CharField(source='student.student_id', read_only=True)
    student_name = serializers.CharField(source='student.name', read_only=True)

    class Meta:
        model = RFIDEntryRecord
        fields = [
            'id', 'session', 'student', 'student_id', 'student_name',
            'card_uid', 'tap_timestamp', 'is_simulated'
        ]


class TemporaryLeaveRequestSerializer(serializers.ModelSerializer):
    student_id = serializers.CharField(source='student.student_id', read_only=True)
    student_name = serializers.CharField(source='student.name', read_only=True)
    session_code = serializers.CharField(source='session.session_code', read_only=True)

    class Meta:
        model = TemporaryLeaveRequest
        fields = [
            'id', 'session', 'session_code', 'student', 'student_id', 'student_name',
            'reason', 'duration_minutes', 'leave_time', 'expected_return_time',
            'actual_return_time', 'status', 'follow_up_scheduled', 'created_at'
        ]
        read_only_fields = ['expected_return_time', 'actual_return_time', 'status', 'follow_up_scheduled', 'created_at']


class AttendanceRecordSerializer(serializers.ModelSerializer):
    student_id = serializers.CharField(source='student.student_id', read_only=True)
    student_name = serializers.CharField(source='student.name', read_only=True)
    student_roll = serializers.CharField(source='student.roll_number', read_only=True)
    student_photo = serializers.SerializerMethodField()
    effective_status = serializers.CharField(read_only=True)
    has_rfid_entry = serializers.SerializerMethodField()

    class Meta:
        model = AttendanceRecord
        fields = [
            'id', 'student', 'student_id', 'student_name', 'student_roll',
            'student_photo', 'checkpoints_present_count', 'checkpoint_details',
            'final_status', 'verification_note', 'has_rfid_entry',
            'is_manually_overridden', 'override_status',
            'override_reason', 'override_by', 'override_timestamp',
            'effective_status', 'last_evaluated_at'
        ]

    def get_student_photo(self, obj):
        if obj.student.photo:
            return obj.student.photo.url
        return None

    def get_has_rfid_entry(self, obj):
        return obj.session.rfid_entries.filter(student_id=obj.student_id).exists()


class ClassSessionListSerializer(serializers.ModelSerializer):
    course_code = serializers.CharField(source='course.code', read_only=True)
    course_title = serializers.CharField(source='course.title', read_only=True)
    statistics = serializers.SerializerMethodField()

    class Meta:
        model = ClassSession
        fields = [
            'id', 'session_code', 'course', 'course_code', 'course_title',
            'room', 'start_time', 'duration_minutes', 'status',
            'camera_type', 'camera_source', 'burst_duration_seconds',
            'checkpoint_minutes', 'statistics', 'created_at'
        ]

    def validate_checkpoint_minutes(self, value):
        return validate_schedule_string(value)

    def get_statistics(self, obj):
        return obj.get_attendance_statistics()


class ClassSessionDetailSerializer(serializers.ModelSerializer):
    course_code = serializers.CharField(source='course.code', read_only=True)
    course_title = serializers.CharField(source='course.title', read_only=True)
    instructor_name = serializers.CharField(source='course.instructor_name', read_only=True)
    checkpoints = CheckpointSerializer(many=True, read_only=True)
    attendance_records = AttendanceRecordSerializer(many=True, read_only=True)
    rfid_entries = RFIDEntryRecordSerializer(many=True, read_only=True)
    leave_requests = TemporaryLeaveRequestSerializer(many=True, read_only=True)
    rfid_active = serializers.SerializerMethodField()
    statistics = serializers.SerializerMethodField()
    checkpoint_minutes_list = serializers.SerializerMethodField()

    class Meta:
        model = ClassSession
        fields = [
            'id', 'session_code', 'course', 'course_code', 'course_title',
            'instructor_name', 'room', 'start_time', 'duration_minutes',
            'status', 'camera_type', 'camera_source', 'burst_duration_seconds',
            'burst_fps', 'checkpoint_minutes', 'checkpoint_minutes_list',
            'checkpoints', 'attendance_records', 'rfid_entries', 'leave_requests',
            'rfid_active', 'statistics', 'notes', 'created_at'
        ]

    def validate_checkpoint_minutes(self, value):
        return validate_schedule_string(value)

    def get_rfid_active(self, obj):
        return obj.rfid_entries.exists()

    def get_statistics(self, obj):
        return obj.get_attendance_statistics()

    def get_checkpoint_minutes_list(self, obj):
        return obj.get_checkpoint_minutes_list()


class CameraConfigSerializer(serializers.ModelSerializer):
    class Meta:
        model = CameraConfig
        fields = '__all__'

from django.contrib import admin
from .models import Student, Course, ClassSession, Checkpoint, CheckpointDetection, AttendanceRecord, CameraConfig

@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display = ['student_id', 'name', 'roll_number', 'department', 'is_active', 'has_embedding', 'registered_at']
    search_fields = ['student_id', 'name', 'roll_number', 'department']
    list_filter = ['department', 'is_active']
    actions = ['recompute_embeddings']

    def has_embedding(self, obj):
        return bool(obj.face_embedding and len(obj.face_embedding) > 0)
    has_embedding.boolean = True

    @admin.action(description="Recompute AI Face Embeddings")
    def recompute_embeddings(self, request, queryset):
        success_count = 0
        for s in queryset:
            if s.generate_and_save_embedding():
                success_count += 1
        self.message_user(request, f"Successfully recomputed face embeddings for {success_count} students.")


@admin.register(Course)
class CourseAdmin(admin.ModelAdmin):
    list_display = ['code', 'title', 'instructor_name', 'room_number', 'default_duration_minutes', 'default_checkpoints']
    search_fields = ['code', 'title', 'instructor_name']
    filter_horizontal = ['students']


class CheckpointInline(admin.TabularInline):
    model = Checkpoint
    extra = 0
    readonly_fields = ['executed_at', 'burst_frames_captured', 'total_faces_detected', 'unique_students_recognized']


@admin.register(ClassSession)
class ClassSessionAdmin(admin.ModelAdmin):
    list_display = ['session_code', 'course', 'room', 'start_time', 'duration_minutes', 'status', 'checkpoint_minutes', 'camera_type']
    list_filter = ['status', 'camera_type', 'course']
    search_fields = ['session_code', 'course__code', 'course__title', 'room']
    inlines = [CheckpointInline]
    actions = ['trigger_checkpoint_generation']

    @admin.action(description="Sync Checkpoint Objects")
    def trigger_checkpoint_generation(self, request, queryset):
        for s in queryset:
            s.create_or_sync_checkpoints()
        self.message_user(request, "Synced checkpoint schedules.")


@admin.register(Checkpoint)
class CheckpointAdmin(admin.ModelAdmin):
    list_display = ['session', 'checkpoint_number', 'target_minute', 'scheduled_time', 'status', 'unique_students_recognized', 'executed_at']
    list_filter = ['status', 'session__course']
    search_fields = ['session__session_code']


@admin.register(CheckpointDetection)
class CheckpointDetectionAdmin(admin.ModelAdmin):
    list_display = ['checkpoint', 'student', 'similarity_score', 'detection_confidence', 'frame_index', 'detected_at']
    list_filter = ['checkpoint__session', 'checkpoint']
    search_fields = ['student__student_id', 'student__name']


@admin.register(AttendanceRecord)
class AttendanceRecordAdmin(admin.ModelAdmin):
    list_display = ['session', 'student', 'checkpoints_present_count', 'final_status', 'is_manually_overridden', 'effective_status']
    list_filter = ['final_status', 'is_manually_overridden', 'session__course']
    search_fields = ['student__student_id', 'student__name', 'session__session_code']


@admin.register(CameraConfig)
class CameraConfigAdmin(admin.ModelAdmin):
    list_display = ['name', 'camera_type', 'room_number', 'rtsp_url', 'is_default']

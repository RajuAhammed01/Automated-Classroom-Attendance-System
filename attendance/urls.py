from django.urls import path, include
from rest_framework.routers import DefaultRouter
from . import web_views
from . import api_views

router = DefaultRouter()
router.register(r'sessions', api_views.ClassSessionViewSet, basename='api_session')
router.register(r'students', api_views.StudentViewSet, basename='api_student')
router.register(r'courses', api_views.CourseViewSet, basename='api_course')
router.register(r'leave-requests', api_views.TemporaryLeaveRequestViewSet, basename='api_leave_request')

urlpatterns = [
    # Teacher Dashboard Web Pages
    path('', web_views.dashboard_home, name='dashboard_home'),
    path('sessions/', web_views.sessions_list, name='sessions_list'),
    path('sessions/<int:session_id>/', web_views.session_detail, name='session_detail'),
    path('students/', web_views.students_list, name='students_list'),
    path('leave-request/', web_views.leave_request_portal, name='leave_request_portal'),
    path('camera-setup/', web_views.camera_setup, name='camera_setup'),

    # REST APIs
    path('api/', include(router.urls)),
    path('api/dashboard/stats/', api_views.DashboardStatsView.as_view(), name='api_dashboard_stats'),
    path('api/checkpoints/<int:checkpoint_id>/trigger/', api_views.CheckpointTriggerView.as_view(), name='api_checkpoint_trigger'),
    path('api/attendance/<int:record_id>/override/', api_views.ManualAttendanceOverrideView.as_view(), name='api_attendance_override'),
    path('api/camera/test/', api_views.CameraTestView.as_view(), name='api_camera_test'),
    path('api/camera/config/', api_views.CameraConfigView.as_view(), name='api_camera_config'),
    path('api/camera/discover/', api_views.CameraDiscoverView.as_view(), name='api_camera_discover'),
    path('api/camera/instant-capture/', api_views.InstantCameraCaptureView.as_view(), name='api_instant_capture'),
]

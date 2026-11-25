import os
import sys
from django.apps import AppConfig

class AttendanceConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'attendance'

    def ready(self):
        # Only start scheduler once when running server (avoid autoreload duplicate)
        if 'runserver' in sys.argv:
            if os.environ.get('RUN_MAIN') == 'true':
                from .scheduler import scheduler
                scheduler.start(poll_interval=10)

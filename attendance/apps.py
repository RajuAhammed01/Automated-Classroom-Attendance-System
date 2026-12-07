import os
import sys
from django.apps import AppConfig

class AttendanceConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'attendance'

    def ready(self):
        # Background scheduler is off by default so camera only captures on explicit command.
        from django.conf import settings
        if getattr(settings, 'AUTO_START_SCHEDULER', False) and 'runserver' in sys.argv:
            if os.environ.get('RUN_MAIN') == 'true':
                from .scheduler import scheduler
                scheduler.start(poll_interval=10)

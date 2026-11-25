import time
from django.core.management.base import BaseCommand
from django.utils import timezone
from attendance.scheduler import scheduler
from attendance.models import ClassSession

class Command(BaseCommand):
    help = "Runs the Smart Checkpoint-Based Dynamic Attendance Scheduler Daemon"

    def add_arguments(self, parser):
        parser.add_argument(
            '--interval',
            type=int,
            default=5,
            help='Polling interval in seconds (default: 5)'
        )

    def handle(self, *args, **options):
        interval = options['interval']
        self.stdout.write(self.style.SUCCESS("=" * 70))
        self.stdout.write(self.style.SUCCESS(" Smart Checkpoint Attendance System - Dynamic Scheduler Daemon"))
        self.stdout.write(self.style.SUCCESS("=" * 70))
        self.stdout.write(f"[*] Starting dynamic scheduler with {interval}s poll interval...")
        self.stdout.write("[*] Press Ctrl+C to stop.")

        scheduler.start(poll_interval=interval)

        try:
            while True:
                active_count = ClassSession.objects.filter(status='IN_PROGRESS').count()
                now_str = timezone.now().strftime("%Y-%m-%d %H:%M:%S")
                self.stdout.write(
                    f"[{now_str}] Scheduler Active | Monitoring {active_count} In-Progress session(s)..."
                )
                time.sleep(interval * 2)
        except KeyboardInterrupt:
            self.stdout.write(self.style.WARNING("\nStopping scheduler..."))
            scheduler.stop()
            self.stdout.write(self.style.SUCCESS("Scheduler daemon terminated safely."))

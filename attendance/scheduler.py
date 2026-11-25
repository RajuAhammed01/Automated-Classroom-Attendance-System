import time
import threading
import logging
from django.utils import timezone
from .models import ClassSession, Checkpoint
from .checkpoint_executor import execute_checkpoint

logger = logging.getLogger(__name__)

class AttendanceScheduler:
    """
    Background dynamic scheduler that continuously monitors active class sessions,
    and automatically executes 5-second camera bursts at teacher-configured capture checkpoints.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(AttendanceScheduler, cls).__new__(cls)
                    cls._instance._thread = None
                    cls._instance._stop_event = threading.Event()
                    cls._instance._active_checkpoints = set()
        return cls._instance

    def start(self, poll_interval: int = 10):
        """
        Starts the background monitoring loop if not already running.
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                logger.info("Scheduler thread is already active.")
                return

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(poll_interval,),
                daemon=True,
                name="AttendanceSchedulerWorker"
            )
            self._thread.start()
            logger.info("AttendanceScheduler started in background.")

    def stop(self):
        """
        Gracefully signals the scheduler thread to stop.
        """
        with self._lock:
            if self._thread is not None:
                self._stop_event.set()
                self._thread.join(timeout=3)
                self._thread = None
                logger.info("AttendanceScheduler stopped.")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_loop(self, poll_interval: int):
        logger.info(f"AttendanceScheduler loop running (poll interval: {poll_interval}s)")
        while not self._stop_event.is_set():
            try:
                self._check_and_trigger_due_checkpoints()
            except Exception as e:
                logger.error(f"Error in scheduler tick: {e}", exc_info=True)

            self._stop_event.wait(poll_interval)

    def _check_and_trigger_due_checkpoints(self):
        now = timezone.now()

        # Find all in-progress class sessions
        active_sessions = ClassSession.objects.filter(status='IN_PROGRESS')

        for session in active_sessions:
            due_checkpoints = session.checkpoints.filter(
                status='PENDING',
                scheduled_time__lte=now
            ).order_by('checkpoint_number')

            for cp in due_checkpoints:
                if cp.id in self._active_checkpoints:
                    continue

                logger.info(
                    f"⏰ Checkpoint DUE: Session {session.session_code} | "
                    f"CP{cp.checkpoint_number} ({cp.target_minute}m). Triggering burst capture..."
                )
                self._active_checkpoints.add(cp.id)

                # Launch checkpoint execution in a separate task thread
                def _worker(cid=cp.id):
                    try:
                        execute_checkpoint(cid)
                    finally:
                        self._active_checkpoints.discard(cid)

                t = threading.Thread(target=_worker, daemon=True)
                t.start()

            # Check if all checkpoints completed and session duration has elapsed
            pending_count = session.checkpoints.filter(status__in=['PENDING', 'RUNNING']).count()
            elapsed_minutes = (now - session.start_time).total_seconds() / 60.0
            if pending_count == 0 and elapsed_minutes >= session.duration_minutes:
                session.status = 'COMPLETED'
                session.save(update_fields=['status'])
                logger.info(f"Session {session.session_code} marked as COMPLETED.")

# Global instance
scheduler = AttendanceScheduler()

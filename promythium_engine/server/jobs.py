"""An in-process job queue: threads, a priority heap, bounded history.

Deliberately not a broker: a crashed server loses only jobs a client can
resubmit, because the client keeps the media.

Each worker thread carries its own context. Model objects are not thread-safe,
so parallelism is one worker per context, never N threads over one model.

Only finished jobs' summaries are kept in memory, never their results, which
can run to tens of MB and are already on disk in the scratch.
"""
import heapq
import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import uuid4

QUEUED, RUNNING, DONE, FAILED, CANCELLED = (
    "queued", "running", "done", "failed", "cancelled")


@dataclass
class Job:
    id: str
    path: str
    capabilities: tuple[str, ...] | None
    scratch: str | None
    priority: int = 0
    context: dict | None = None
    status: str = QUEUED
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict[str, str] = field(default_factory=dict)
    result_path: str | None = None
    timings: dict[str, float] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    # Not echoed by summary(): a webhook URL often carries its own secret in
    # a query string.
    callback_url: str | None = None
    callback_status: str | None = None
    # A per-job Engine for work carrying request params; None runs on the
    # worker's resident engine.
    engine: Any = None

    def summary(self) -> dict[str, Any]:
        out = {"id": self.id, "path": self.path, "status": self.status,
               "capabilities": list(self.capabilities or []),
               "priority": self.priority,
               "submitted_at": self.submitted_at,
               "started_at": self.started_at,
               "finished_at": self.finished_at,
               "progress": dict(self.progress),
               "error": self.error}
        if self.callback_status is not None:
            out["callback_status"] = self.callback_status
        if self.result_path is not None:
            out["result_path"] = self.result_path
            out["timings"] = dict(self.timings)
            out["errors"] = dict(self.errors)
        return out


class JobQueue:
    def __init__(self, run: Callable[[Job, Any], None],
                 contexts: tuple = (None,), keep_finished: int = 32,
                 on_finished: Callable[[Job], None] | None = None):
        self._run = run
        # Called once a job's status is final. It must not block: this thread
        # picks up the next job.
        self._finished = on_finished
        self._keep = keep_finished
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._heap: list[tuple[int, int, str]] = []
        self._seq = itertools.count()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._stop = False
        self._threads = [
            threading.Thread(target=self._loop, args=(ctx,), daemon=True,
                             name=f"engine-job-{i}")
            for i, ctx in enumerate(contexts or (None,))]
        for t in self._threads:
            t.start()

    def submit(self, path: str, capabilities=None, scratch=None,
               priority: int = 0, context: dict | None = None,
               callback_url: str | None = None, engine=None) -> Job:
        # `is not None`, not truthiness: an empty list means "run nothing", and
        # None means "run everything".
        job = Job(id=uuid4().hex, path=path,
                  capabilities=(tuple(capabilities)
                                if capabilities is not None else None),
                  scratch=scratch, priority=priority, context=context,
                  callback_url=callback_url, engine=engine)
        with self._wake:
            self._jobs[job.id] = job
            self._order.append(job.id)
            heapq.heappush(self._heap, (-priority, next(self._seq), job.id))
            self._trim()
            self._wake.notify()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        """Only a queued job can be cancelled: killing a running extraction
        halfway is how half a result gets mistaken for a whole one."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job and job.status == QUEUED:
                job.status = CANCELLED
                job.finished_at = time.time()
            return job

    def jobs(self) -> list[dict]:
        with self._lock:
            return [self._jobs[j].summary() for j in self._order]

    def shutdown(self):
        with self._wake:
            self._stop = True
            self._wake.notify_all()

    def _trim(self):
        finished = [j for j in self._order
                    if self._jobs[j].status in (DONE, FAILED, CANCELLED)]
        for job_id in finished[:max(0, len(finished) - self._keep)]:
            self._order.remove(job_id)
            del self._jobs[job_id]

    def _next(self) -> Job | None:
        while self._heap:
            _, _, job_id = heapq.heappop(self._heap)
            job = self._jobs.get(job_id)
            if job and job.status == QUEUED:
                return job
        return None

    def _loop(self, context):
        while True:
            with self._wake:
                job = self._next()
                while job is None and not self._stop:
                    self._wake.wait()
                    job = self._next()
                if job is None:
                    return
                job.status = RUNNING
                job.started_at = time.time()
            try:
                self._run(job, context)
                job.status = FAILED if job.error else DONE
            except Exception as exc:
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = FAILED
            finally:
                job.finished_at = time.time()
                if self._finished is not None:
                    try:
                        self._finished(job)
                    except Exception as exc:      # a hook cannot fail a job
                        job.callback_status = f"{type(exc).__name__}: {exc}"[:200]


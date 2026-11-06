"""In-process background jobs: an asyncio queue with one worker. No Redis or Celery."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

log = logging.getLogger(__name__)


class JobQueue:
    def __init__(self, handler: Callable[[int], None]):
        self.handler = handler  # sync function, run in a worker thread
        self.queue: asyncio.Queue[int] = asyncio.Queue()
        self.task: asyncio.Task | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

    async def enqueue(self, run_id: int) -> None:
        await self.queue.put(run_id)

    async def join(self) -> None:
        await self.queue.join()

    async def _worker(self) -> None:
        while True:
            run_id = await self.queue.get()
            try:
                await asyncio.to_thread(self.handler, run_id)
            except Exception:
                log.exception("job for run %s crashed", run_id)
            finally:
                self.queue.task_done()

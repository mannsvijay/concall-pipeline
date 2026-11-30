"""WebSocket fan-out. Each subscriber gets its own bounded queue, so one slow client cannot stall the pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone

from fastapi import WebSocket

log = logging.getLogger(__name__)


class Hub:
    def __init__(self, queue_size: int = 100):
        self._clients: dict[WebSocket, asyncio.Queue] = {}
        self.queue_size = queue_size

    @property
    def count(self) -> int:
        return len(self._clients)

    def register(self, ws: WebSocket) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(self.queue_size)
        self._clients[ws] = q
        return q

    def unregister(self, ws: WebSocket) -> None:
        self._clients.pop(ws, None)

    async def publish(self, event_type: str, data: dict) -> None:
        msg = json.dumps({"type": event_type, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data": data},
                         default=str)
        for ws, q in list(self._clients.items()):
            if q.full():  # drop the oldest message for a slow consumer rather than block everyone
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(msg)

from threading import Lock
from uuid import uuid4


class SessionStore:
    """In-memory chat history keyed by session id."""

    def __init__(self, max_messages: int = 20):
        self.max_messages = max_messages
        self._sessions: dict[str, list[dict]] = {}
        self._lock = Lock()

    def create(self) -> str:
        session_id = uuid4().hex
        with self._lock:
            self._sessions[session_id] = []
        return session_id

    def get(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def replace(self, session_id: str, history: list[dict]) -> list[dict]:
        trimmed = history[-self.max_messages :]
        with self._lock:
            self._sessions[session_id] = list(trimmed)
            return list(trimmed)

    def append(self, session_id: str, role: str, content: str) -> list[dict]:
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            history.append({"role": role, "content": content})
            if len(history) > self.max_messages:
                del history[: len(history) - self.max_messages]
            return list(history)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

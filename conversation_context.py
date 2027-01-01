import json
from collections import deque
from pathlib import Path


class ConversationContext:
    def __init__(self, max_turns=10):
        self.max_turns = max_turns
        self.file = Path(__file__).resolve().parent / "conversation_context.json"
        self.history = deque(maxlen=max_turns)
        self.current_topic = None
        self.load()

    def load(self):
        if not self.file.exists():
            return

        try:
            data = json.loads(self.file.read_text())

            self.history = deque(
                data.get("history", [])[-self.max_turns:],
                maxlen=self.max_turns
            )
            self.current_topic = data.get("current_topic")

        except (json.JSONDecodeError, OSError, TypeError):
            print("Warning: Could not load conversation context.")

    def save(self):
        data = {
            "history": list(self.history),
            "current_topic": self.current_topic
        }

        self.file.write_text(
            json.dumps(data, indent=4, ensure_ascii=False)
        )

    def add(self, role, content, topic=None):
        if role not in ("user", "athena"):
            raise ValueError("Invalid conversation role.")

        self.history.append({
            "role": role,
            "content": content,
            "topic": topic
        })

        if topic is not None:
            self.current_topic = topic

        self.save()

    def get_history(self):
        return list(self.history)

    def get_topic(self):
        return self.current_topic

    def clear(self):
        self.history.clear()
        self.current_topic = None
        self.save()

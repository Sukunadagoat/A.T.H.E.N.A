
import json
import os
from datetime import datetime

MEMORY_FILE = "memories.json"
STATE_FILE = "state.json"
LEARNING_FILE = "learning_memory.json"


def load_json(filename, default):
    if not os.path.exists(filename):
        return default

    try:
        with open(filename, "r") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return default


def save_json(filename, data):
    with open(filename, "w") as file:
        json.dump(data, file, indent=4)


class ATHENA:

    def __init__(self):
        self.memories = load_json(MEMORY_FILE, [])

        self.state = load_json(STATE_FILE, {
            "curiosity": 0.5,
            "confidence": 0.5,
            "mood": 0.5,
            "energy": 1.0,
            "goals": []
        })

        self.learning = load_json(LEARNING_FILE, [])

    def remember(self, information):
        if not information:
            print("ATHENA: What should I remember?")
            return

        self.memories.append({
            "text": information,
            "time": datetime.now().isoformat()
        })

        save_json(MEMORY_FILE, self.memories)
        print("ATHENA: Information stored.")

    def recall(self, keyword=None):
        if not self.memories:
            print("ATHENA: My memory is empty.")
            return

        results = self.memories

        if keyword:
            results = [
                item for item in self.memories
                if keyword.lower() in str(item.get("text", "")).lower()
            ]

        if not results:
            print("ATHENA: No matching memories found.")
            return

        for item in results:
            if isinstance(item, dict):
                print("ATHENA:", item.get("text", ""))
            else:
                print("ATHENA:", item)

    def show_status(self):
        print("\n--- INTERNAL STATE ---")

        for key, value in self.state.items():
            print(f"{key}: {value}")

        print("----------------------")

    def show_learning(self):
        if not self.learning:
            print("ATHENA: No learning data found.")
            return

        print("\n--- LEARNED DECISIONS ---")

        if isinstance(self.learning, list):

            for position, values in enumerate(self.learning):

                if isinstance(values, (list, tuple)) and len(values) >= 2:
                    action = "RIGHT" if values[1] > values[0] else "LEFT"
                    print(f"Position {position}: {action}")

                else:
                    print(f"Entry {position}: {values}")

        elif isinstance(self.learning, dict):

            for position, values in self.learning.items():
                print(f"Position {position}: {values}")

        else:
            print("ATHENA: Unknown learning-data format.")

        print("-------------------------")

    def respond(self, message):
        message = message.strip()
        lower = message.lower()

        if not message:
            return

        if lower in ("hello", "hi", "hey", "hello athena"):
            print("ATHENA: Hello. I'm listening.")

        elif lower in ("help", "commands"):
            print("""
ATHENA COMMANDS

remember [information]  - Store a memory
recall                  - Recall all memories
recall [keyword]        - Search memories
status                  - Inspect internal state
learning                - Inspect learned decisions
help                    - Show commands
exit                    - Shut down
""")

        elif lower.startswith("remember "):
            self.remember(message[9:].strip())

        elif lower == "recall":
            self.recall()

        elif lower.startswith("recall "):
            self.recall(message[7:].strip())

        elif lower in ("status", "how are you"):
            self.show_status()

        elif lower in ("learning", "what have you learned"):
            self.show_learning()

        elif lower == "exit":
            raise SystemExit

        else:
            print("ATHENA: I don't understand that yet.")
            print("ATHENA: Try 'help' to see my commands.")


athena = ATHENA()

print("================================")
print("          ATHENA v0.3")
print("          SYSTEM ONLINE")
print("================================")
print("Type 'help' to see commands.")

while True:
    try:
        user_input = input("\nYOU: ")
        athena.respond(user_input)

    except (KeyboardInterrupt, EOFError):
        print("\nATHENA: Shutting down.")
        break


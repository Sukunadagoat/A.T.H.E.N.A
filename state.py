import json
import os
import random

class AthenaState:

    def __init__(self):
        self.file = "state.json"
        self.state = self.load()

    def load(self):
        if os.path.exists(self.file):
            with open(self.file, "r") as f:
                return json.load(f)

        return {
            "curiosity": 0.5,
            "confidence": 0.5,
            "mood": 0.5,
            "energy": 1.0,
            "goals": []
        }

    def save(self):
        with open(self.file, "w") as f:
            json.dump(self.state, f, indent=4)

    def experience(self, success):
        if success:
            self.state["confidence"] += 0.05
            self.state["mood"] += 0.03
        else:
            self.state["confidence"] -= 0.03
            self.state["mood"] -= 0.05

        self.state["curiosity"] += random.uniform(-0.02, 0.05)

        for key in ["curiosity", "confidence", "mood"]:
            self.state[key] = max(0, min(1, self.state[key]))

        self.save()

    def record_outcome(self, action=None, grounded=None, language_failed=False,
                       language_generated=False):
        """Apply a small, bounded and explainable update from one completed decision."""
        if action == "SILENCE":
            return
        if action not in ("RESPOND", "ASK", "INVESTIGATE", "REFLECT"):
            return

        defaults = {"curiosity": 0.5, "confidence": 0.5, "mood": 0.5, "energy": 1.0}
        for key, value in defaults.items():
            self.state.setdefault(key, value)

        if language_failed:
            self.state["confidence"] -= 0.02
            self.state["mood"] -= 0.01
        elif grounded:
            self.state["confidence"] += 0.01
            self.state["mood"] += 0.01

        if action in ("ASK", "INVESTIGATE"):
            self.state["curiosity"] += 0.01
        elif action == "RESPOND" and grounded:
            self.state["curiosity"] -= 0.01

        if language_generated:
            self.state["energy"] -= 0.002

        for key in ("curiosity", "confidence", "mood"):
            self.state[key] = max(0.0, min(1.0, self.state[key]))
        self.state["energy"] = max(0.05, min(1.0, self.state["energy"]))
        self.save()

    def status(self):
        for key, value in self.state.items():
            print(f"{key}: {value}")

    def add_goal(self, goal):
        self.state["goals"].append({
            "goal": goal,
            "completed": False
        })
        self.save()
        print("Goal added.")

if __name__ == "__main__":
    athena = AthenaState()

    while True:
        print("\nATHENA INTERNAL STATE")
        print("1. View state")
        print("2. Record successful experience")
        print("3. Record unsuccessful experience")
        print("4. Add goal")
        print("5. Exit")

        choice = input("> ")

        if choice == "1":
            athena.status()
        elif choice == "2":
            athena.experience(True)
        elif choice == "3":
            athena.experience(False)
        elif choice == "4":
            athena.add_goal(input("Enter goal: "))
        elif choice == "5":
            break

import json
import os
from datetime import datetime

class AthenaMemory:

    def __init__(self):
        self.file = "memories.json"
        self.memories = self.load()

    def load(self):
        if os.path.exists(self.file):
            with open(self.file, "r") as f:
                return json.load(f)
        return []

    def remember(self, information):
        memory = {
            "information": information,
            "time": datetime.now().isoformat()
        }

        self.memories.append(memory)
        self.save()

        print("Memory stored.")

    def save(self):
        with open(self.file, "w") as f:
            json.dump(self.memories, f, indent=4)

    def recall(self):
        if not self.memories:
            print("No memories yet.")
            return

        for memory in self.memories:
            print("-", memory["information"])

    def search(self, keyword):
        results = []

        for memory in self.memories:
            content = memory.get(
                "information",
                memory.get("text", "")
            )

            if keyword.casefold() in content.casefold():
                results.append(memory)

        for memory in results:
            print("-", memory.get("information", memory.get("text", "")))

        return results

if __name__ == "__main__":
    memory = AthenaMemory()

    while True:
        print("\nATHENA MEMORY")
        print("1. Remember something")
        print("2. Recall memories")
        print("3. Search memories")
        print("4. Exit")

        choice = input("> ")

        if choice == "1":
            memory.remember(input("What should I remember? "))

        elif choice == "2":
            memory.recall()

        elif choice == "3":
            memory.search(input("Search: "))

        elif choice == "4":
            break

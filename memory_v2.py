import json
import uuid
from pathlib import Path
from datetime import datetime


class AthenaMemory:
    CATEGORIES = {
        "experience", "knowledge", "association",
        "preference", "reflection"
    }

    MEMORY_TYPES = {"episodic", "semantic", "procedural"}

    CATEGORY_TYPES = {
        "experience": "episodic",
        "reflection": "episodic",
        "knowledge": "semantic",
        "association": "semantic",
        "preference": "semantic"
    }

    def __init__(self):
        self.file = Path(__file__).with_name("memories_v2.json")
        self.memories = self.load()

    def load(self):
        if not self.file.exists():
            return []
        with open(self.file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("Memory file has an invalid format.")
        return data

    def save(self):
        temporary = self.file.with_suffix(".tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(self.memories, f, indent=4, ensure_ascii=False)
        temporary.replace(self.file)

    def add_memory(self, content, category, source="ATHENA",
                   memory_type=None):
        category = category.lower().strip()

        if category not in self.CATEGORIES:
            raise ValueError("Unknown memory category.")

        if not content.strip():
            raise ValueError("Memory cannot be empty.")

        if memory_type is None:
            memory_type = self.CATEGORY_TYPES[category]

        memory_type = memory_type.lower().strip()

        if memory_type not in self.MEMORY_TYPES:
            raise ValueError("Unknown memory type.")

        memory = {
            "id": str(uuid.uuid4()),
            "content": content.strip(),
            "category": category,
            "memory_type": memory_type,
            "source": source,
            "created": datetime.now().isoformat(),
            "updated": None,
            "related": [],
            "archived": False,
            "revision_history": []
        }

        self.memories.append(memory)
        self.save()
        return memory["id"]

    def recall(self, include_archived=False):
        return [
            memory for memory in self.memories
            if include_archived or not memory["archived"]
        ]

    def recall_type(self, memory_type):
        if memory_type not in self.MEMORY_TYPES:
            raise ValueError("Unknown memory type.")
        return [
            memory for memory in self.recall()
            if memory.get(
                "memory_type",
                self.CATEGORY_TYPES.get(memory.get("category"))
            ) == memory_type
        ]

    def search(self, query):
        query = query.lower().strip()
        return [
            memory for memory in self.recall()
            if query in memory["content"].lower()
            or query in memory["category"].lower()
            or query in memory.get("memory_type", "").lower()
        ]

    def connect(self, first_id, second_id):
        first = self.find(first_id)
        second = self.find(second_id)

        if first is None or second is None:
            raise ValueError("Memory not found.")
        if first_id == second_id:
            raise ValueError("A memory cannot connect to itself.")

        if second_id not in first["related"]:
            first["related"].append(second_id)
        if first_id not in second["related"]:
            second["related"].append(first_id)

        self.save()

    def find(self, memory_id):
        for memory in self.memories:
            if memory["id"] == memory_id:
                return memory
        return None

    def revise(self, memory_id, new_content):
        memory = self.find(memory_id)
        if memory is None:
            raise ValueError("Memory not found.")
        if not new_content.strip():
            raise ValueError("New content cannot be empty.")

        memory["revision_history"].append({
            "previous_content": memory["content"],
            "revised_at": datetime.now().isoformat()
        })

        memory["content"] = new_content.strip()
        memory["updated"] = datetime.now().isoformat()
        self.save()

    def archive(self, memory_id):
        memory = self.find(memory_id)
        if memory is None:
            raise ValueError("Memory not found.")

        memory["archived"] = True
        self.save()


if __name__ == "__main__":
    memory = AthenaMemory()
    print("ATHENA MEMORY V2")
    print("Memory engine initialized.")
    print("Existing memories:", len(memory.memories))
    print("Original memory file untouched.")

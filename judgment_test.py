from memory_judgment import MemoryJudgment


class TestMemory:

    def recall(self):
        return [
            {
                "content": "I enjoy exploring unfamiliar places."
            },
            {
                "content": "I am learning how computers work."
            },
            {
                "content": "I like discovering new ideas."
            }
        ]


if __name__ == "__main__":

    judgment = MemoryJudgment()

    # Replace real memory access with temporary test data
    judgment.memory = TestMemory()

    print("ATHENA JUDGMENT SANDBOX")
    print("Using three fictional test memories.")
    print("Real memories are untouched.")
    print("Type 'exit' to quit.")

    while True:
        content = input("\nExperience: ")

        if content.lower().strip() == "exit":
            break

        result = judgment.evaluate(content)

        for key, value in result.items():
            print(f"{key.capitalize()}: {value}")

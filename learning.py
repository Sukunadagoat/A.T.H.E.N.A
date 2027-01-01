import numpy as np
import json
import os
import random

class AthenaLearning:

    def __init__(self):
        self.file = "learning_memory.json"

        if os.path.exists(self.file):
            with open(self.file, "r") as f:
                self.q_table = np.array(json.load(f), dtype=float)
        else:
            self.q_table = np.zeros((5, 2))

        self.learning_rate = 0.15
        self.discount = 0.90
        self.exploration = 1.0

        self.actions = ["LEFT", "RIGHT"]

    def choose_action(self, state):
        if random.random() < self.exploration:
            return random.randint(0, 1)

        return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state):
        old_value = self.q_table[state, action]

        future_value = np.max(self.q_table[next_state])

        new_value = old_value + self.learning_rate * (
            reward + self.discount * future_value - old_value
        )

        self.q_table[state, action] = new_value

    def save(self):
        with open(self.file, "w") as f:
            json.dump(self.q_table.tolist(), f, indent=4)

    def train(self, episodes=2000):

        for episode in range(episodes):

            state = 0
            finished = False

            while not finished:

                action = self.choose_action(state)

                if action == 0:
                    next_state = max(0, state - 1)
                else:
                    next_state = min(4, state + 1)

                if next_state == 4:
                    reward = 10
                    finished = True
                else:
                    reward = -1

                self.learn(
                    state,
                    action,
                    reward,
                    next_state
                )

                state = next_state

            self.exploration = max(
                0.05,
                self.exploration * 0.995
            )

            if episode % 200 == 0:
                print(
                    f"Episode {episode} | "
                    f"Exploration: {self.exploration:.3f}"
                )

        self.save()
        print("\nLearning complete. Knowledge saved.")

    def demonstrate(self):

        print("\nATHENA'S LEARNED DECISIONS")

        state = 0

        for step in range(10):

            action = int(np.argmax(self.q_table[state]))

            print(
                f"Position {state} -> "
                f"{self.actions[action]}"
            )

            if action == 0:
                state = max(0, state - 1)
            else:
                state = min(4, state + 1)

            if state == 4:
                print("ATHENA reached her goal.")
                return

if __name__ == "__main__":

    athena = AthenaLearning()

    athena.train()
    athena.demonstrate()

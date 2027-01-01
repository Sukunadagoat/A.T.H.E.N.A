import numpy as np
from gru_language import GRULanguageModel

x = np.linspace(-100, 100, 100000)
old = GRULanguageModel._sigmoid(x)

new = np.empty_like(x)
positive = x >= 0

new[positive] = 1 / (1 + np.exp(-x[positive]))

e = np.exp(x[~positive])
new[~positive] = e / (1 + e)

print("Maximum difference:", np.max(np.abs(old - new)))
print("All finite:", np.all(np.isfinite(new)))
print("Old implementation:", end=" ")

import time
start = time.perf_counter()
for _ in range(100):
    GRULanguageModel._sigmoid(x)
print(time.perf_counter() - start)

print("New implementation:", end=" ")
start = time.perf_counter()
for _ in range(100):
    positive = x >= 0
    result = np.empty_like(x)
    result[positive] = 1 / (1 + np.exp(-x[positive]))
    e = np.exp(x[~positive])
    result[~positive] = e / (1 + e)
print(time.perf_counter() - start)

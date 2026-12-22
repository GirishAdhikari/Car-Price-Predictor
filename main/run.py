from main import prediction
import numpy as np

from main import prediction
import numpy as np
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve()
DATA_DIR = CURRENT_DIR.parent.parent/"data"

weights = np.loadtxt(DATA_DIR/"weights.csv",delimiter=",")
test_data = np.loadtxt(DATA_DIR/"test.csv",delimiter=",")

print(test_data)

for i in range(10):
    true_ans = np.expm1(test_data[i,-1])
    predicted = prediction(test_data[i,:-1],weights)

    print(f"True ans: {true_ans} predicted ans: {predicted}")
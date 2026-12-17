from main import test_model
import numpy as np
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve()
DATA_DIR = CURRENT_DIR.parent.parent/"data"

weights = np.loadtxt(DATA_DIR/"weights.csv",delimiter=",")
test_data = np.loadtxt(DATA_DIR/"train.csv",delimiter=",")

test_results = test_model(test_data,weights)

print(f"The sum of squared errors is: {test_results[2]}")
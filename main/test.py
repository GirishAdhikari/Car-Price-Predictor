from main import test_model, prediction
import numpy as np
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve()
DATA_DIR = CURRENT_DIR.parent.parent/"data"

weights = np.loadtxt(DATA_DIR/"weights.csv",delimiter=",")
test_data = np.loadtxt(DATA_DIR/"test.csv",delimiter=",")

test_results = test_model(test_data,weights)

# ORDER: y_pred, pred_error, sse, cost_function, rmse

print(f"The test results are: {(test_results[2:])}")
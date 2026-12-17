from main import calc_coeff
from pathlib import Path
import numpy as np

CURRENT_DIR = Path(__file__).resolve()
DATA_DIR = CURRENT_DIR.parent.parent/"data"

data = np.loadtxt(DATA_DIR/"train.csv",delimiter = ",")
weights = calc_coeff(data)[2]

np.savetxt(DATA_DIR/"weights.csv",weights,delimiter=",")
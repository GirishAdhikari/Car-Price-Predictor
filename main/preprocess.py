import pandas as pd
import numpy as np
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve()
DATA_DIR = CURRENT_DIR.parent.parent/"data"

data = DATA_DIR/"data.csv" # Change according to new data files
df = pd.read_csv(data)

# SPLIT DATA

#shuffle
n = len(df)
idx = np.arange(n)
np.random.shuffle(idx)

# portions: 80% train 20% test
TrainPortion = int(0.6 * n)

# new dataframes
TrainSet = df.iloc[idx[:TrainPortion]].reset_index(drop=True)
TestSet = df.iloc[idx[TrainPortion:]].reset_index(drop=True)

# set independent variable columns
IndependentColumns = ["city_mpg","popularity","engine_hp"]

SelectedColumns = IndependentColumns + ["msrp"]

def pipeline(df):
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df = df[SelectedColumns]
    df = df.dropna()

    yTrain = np.log1p(df.msrp.values).reshape(-1,1)
    xTrain = np.log1p(df[IndependentColumns].values)

    TrainArr = np.concatenate((xTrain,yTrain), axis = 1)

    return TrainArr

# Train arr: [city_mpg, popularity, engine_hp, msrp]


TrainExportArr = pipeline(TrainSet)
np.savetxt(DATA_DIR/"train.csv",TrainExportArr,delimiter = ",", comments="",)

TestExportArr = pipeline(TestSet)
np.savetxt(DATA_DIR/"test.csv", TestExportArr, delimiter=",", comments="")


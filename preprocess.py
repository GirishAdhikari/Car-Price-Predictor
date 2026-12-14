import pandas as pd
import numpy as np

data = "data.csv" # Change according to new data files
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

def pipeline(df):
    pass
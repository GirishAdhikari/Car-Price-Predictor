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
np.random.seed(42)
np.random.shuffle(idx)

# portions: 80% train 20% test
TrainPortion = int(0.8 * n)

# format make column properly
df.Make = df.Make.str.lower().str.replace(r" |,|-", "_",regex=True)

# new dataframes
TrainSet = df.iloc[idx[:TrainPortion]].reset_index(drop=True)
TestSet = df.iloc[idx[TrainPortion:]].reset_index(drop=True)

# set independent variable columns
make_categories = sorted(df.Make.dropna().unique().tolist())
make_list = make_categories[1:]


IndependentColumns = ["city_mpg","popularity","engine_hp","age"]

SelectedColumns = IndependentColumns + make_list + ["msrp"]

LoggedColumns = IndependentColumns[:-1]

ref_age = df["Year"].min()

def pipeline(df):
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df = df.dropna()
    df["age"] = df["year"] - ref_age

    # onehot encoding
    # onehot encoding with fixed categories
    make_encoded = pd.get_dummies(
    pd.Categorical(df["make"], categories=make_categories),
    drop_first=True,
    dtype=int,
    prefix="",
    prefix_sep=""
    )

    make_encoded.index = df.index

    df = pd.concat(
    [df.drop(columns=["make"]), make_encoded],
    axis=1
    )



    yTrain = np.log1p(df.msrp.values).reshape(-1,1)
    xTrain = np.log1p(df[LoggedColumns].values)

    unlogged_col = df[["age"]+make_list].to_numpy()
    xTrain = np.concatenate((xTrain,unlogged_col),axis=1)

    TrainArr = np.concatenate((xTrain,yTrain), axis = 1)
    TrainArr = np.delete(TrainArr, 47, axis=1)
    
    return TrainArr

# Train arr: [city_mpg, popularity, engine_hp, age, msrp]

TrainExportArr = pipeline(TrainSet)
np.savetxt(DATA_DIR/"train.csv",TrainExportArr,delimiter = ",", comments="",)

TestExportArr = pipeline(TestSet)
np.savetxt(DATA_DIR/"test.csv", TestExportArr, delimiter=",", comments="")

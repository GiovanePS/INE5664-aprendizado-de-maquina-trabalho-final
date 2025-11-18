import pandas as pd
from layertrons.models import Model
from layertrons.layers import Dense
from layertrons.losses import mean_square_error, mean_square_error_derivative
from layertrons.utils import get_dataset

def train():
    model = Model(Dense(10, 5, activation="relu"), mean_square_error, mean_square_error_derivative)

    batch_size = 1 # linhas do dataset
    epochs = 10

    cols = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist", "class"]
    df = pd.read_csv("datasets/magic04.data", names=cols)
    df["class"] = (df["class"] == "g").astype(int) # transform labels em 0 e 1

    model.fit(df[df.columns[:-1]].values, df["class"], epochs, batch_size)

    # Algo do tipo é importante.
    # train, validation, test = layertrons.load_data()


if __name__ == "__main__":
    train()


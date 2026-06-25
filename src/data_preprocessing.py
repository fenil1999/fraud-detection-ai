import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(path):
    return pd.read_csv(path)


def preprocess(df):

    scaler = StandardScaler()

    df["Amount"] = scaler.fit_transform(
        df["Amount"].values.reshape(-1,1)
    )

    df["Time"] = scaler.fit_transform(
        df["Time"].values.reshape(-1,1)
    )

    return df


if __name__ == "__main__":

    df = load_data("data/creditcard.csv")

    df = preprocess(df)

    print(df.head())
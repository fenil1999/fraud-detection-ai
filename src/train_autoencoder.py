import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("data/creditcard.csv")

normal_data = df[df["Class"] == 0]

X = normal_data.drop("Class", axis=1)

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

input_dim = X_scaled.shape[1]

model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        14,
        activation="relu",
        input_shape=(input_dim,)
    ),
    tf.keras.layers.Dense(
        7,
        activation="relu"
    ),
    tf.keras.layers.Dense(
        14,
        activation="relu"
    ),
    tf.keras.layers.Dense(
        input_dim,
        activation="sigmoid"
    )
])

model.compile(
    optimizer="adam",
    loss="mse"
)

model.fit(
    X_scaled,
    X_scaled,
    epochs=10,
    batch_size=32
)

model.save(
    "models/autoencoder.h5"
)

print("Autoencoder saved.")
import numpy as np
import joblib
import tensorflow as tf

xgb_model = joblib.load("models/xgboost_model.pkl")

autoencoder = tf.keras.models.load_model(
    "models/autoencoder.h5"
)

def predict_xgb(data):
    return xgb_model.predict(data)

def predict_autoencoder(data):

    recon = autoencoder.predict(data)

    loss = np.mean(
        np.abs(data - recon),
        axis=1
    )

    return loss > 0.02
import joblib
from sklearn.metrics import r2_score
import pandas as pd

def test_model_accuracy():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    
    # load a small slice of your data to test on
    df = pd.read_csv("validation_tracking.csv")
    X = df.drop("Days for shipping (real)", axis=1)  # replace with your actual target col name
    y = df["Days for shipping (real)"]
    
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    
    assert r2_score(y, preds) > 0.6, "Model accuracy dropped below threshold"
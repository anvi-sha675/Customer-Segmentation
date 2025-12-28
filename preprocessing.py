import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(file_path, feature_cols):
    data = pd.read_csv(file_path)
    data = data.dropna()

    X = data.iloc[:, feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return data, X_scaled

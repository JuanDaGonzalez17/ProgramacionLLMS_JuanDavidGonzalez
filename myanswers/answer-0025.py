import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

def predict_churn(df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict:
    """
    Entrena un modelo de predicción de churn y evalúa sobre datos de prueba.

    Args:
        df_train: DataFrame de entrenamiento con features y columna 'churn'.
        df_test:  DataFrame de prueba con features y columna 'churn'.

    Returns:
        dict con:
            - predictions:        array de clases predichas (0/1)
            - probabilities:      array de probabilidad de churn
            - accuracy:           exactitud sobre el conjunto de prueba
            - feature_importances: dict {feature: importancia}
    """
    features = [
        "tenure_months",
        "monthly_charge",
        "num_complaints",
        "num_products",
        "last_login_days",
    ]

    X_train = df_train[features]
    y_train = df_train["churn"]
    X_test  = df_test[features]
    y_test  = df_test["churn"]

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # imputa nulos con mediana
        ("scaler",  StandardScaler()),                   # normaliza a µ=0, σ=1
        ("clf",     RandomForestClassifier(n_estimators=100, random_state=42)),
    ])

    pipe.fit(X_train, y_train)

    preds  = pipe.predict(X_test)
    probs  = pipe.predict_proba(X_test)[:, 1]
    acc    = accuracy_score(y_test, preds)
    importances = dict(zip(features, pipe.named_steps["clf"].feature_importances_))

    return {
        "predictions":        preds,
        "probabilities":      probs,
        "accuracy":           acc,
        "feature_importances": importances,
    }
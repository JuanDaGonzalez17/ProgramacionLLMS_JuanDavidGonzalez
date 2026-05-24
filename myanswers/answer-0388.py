import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import TweedieRegressor
from sklearn.metrics import mean_absolute_error

def evaluar_modelo_tweedie(
    df: pd.DataFrame,
    columnas: list[str],
    columna_objetivo: str,
    test_size: float
) -> float:
    """
    Entrena un TweedieRegressor sobre df y retorna el MAE en el conjunto de prueba.

    Args:
        df:               DataFrame con features y target.
        columnas:         Lista de columnas predictoras.
        columna_objetivo: Nombre de la columna target (valores positivos continuos).
        test_size:        Fracción del dataset destinada a prueba (ej. 0.2, 0.25, 0.3).

    Returns:
        float: Mean Absolute Error (MAE) sobre el conjunto de prueba.
    """
    X = df[columnas].to_numpy()
    y = df[columna_objetivo].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)        # solo transform, sin refit

    model = TweedieRegressor(power=1.5, alpha=0.0)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    return mean_absolute_error(y_test, y_pred)
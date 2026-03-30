import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor


# ──────────────────────────────────────────────
# Función original que se quiere testear
# ──────────────────────────────────────────────
def detectar_convergencia(df, target_col, fracciones, umbral, random_state):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    rmses = []
    for fraccion in fracciones:
        n = max(2, int(len(X_train_sc) * fraccion))
        X_sub = X_train_sc[:n]
        y_sub = y_train.iloc[:n]

        model = GradientBoostingRegressor(n_estimators=50, random_state=random_state)
        model.fit(X_sub, y_sub)

        y_pred = model.predict(X_test_sc)
        rmse = np.sqrt(np.mean((y_test.values - y_pred) ** 2))
        rmses.append(rmse)

    for i in range(1, len(rmses)):
        mejora_relativa = (rmses[i - 1] - rmses[i]) / rmses[i - 1]
        if mejora_relativa < umbral:
            return int(i)

    return int(len(fracciones) - 1)


# ──────────────────────────────────────────────
# Generador de casos de uso aleatorios
# ──────────────────────────────────────────────
def generar_caso_de_uso_detectar_convergencia():
    """
    Genera un par (input, output) aleatorio para detectar_convergencia.

    Returns
    -------
    input_data : dict
        Diccionario con los argumentos de detectar_convergencia.
    output_data : int
        Resultado esperado de detectar_convergencia con ese input.
    """
    rng = random.Random()  # instancia local sin semilla fija → verdadera aleatoriedad

    # ── 1. random_state ────────────────────────────────────────────────
    random_state = rng.randint(0, 999)

    # ── 2. Dimensiones del DataFrame ───────────────────────────────────
    n_rows = rng.randint(80, 300)          # filas suficientes para submuestrear
    n_features = rng.randint(2, 8)         # columnas de features

    # ── 3. Tipo de relación (para variedad en la señal) ────────────────
    relation = rng.choice(["linear", "quadratic", "noisy"])

    np_rng = np.random.RandomState(random_state)
    feature_names = [f"x{i}" for i in range(n_features)]

    X_raw = np_rng.randn(n_rows, n_features)
    coefs = np_rng.randn(n_features)

    if relation == "linear":
        y_raw = X_raw @ coefs + np_rng.randn(n_rows) * 0.5
    elif relation == "quadratic":
        y_raw = (X_raw ** 2) @ np.abs(coefs) + np_rng.randn(n_rows) * 0.5
    else:  # noisy
        y_raw = X_raw @ coefs + np_rng.randn(n_rows) * 3.0

    target_col = "target"
    df = pd.DataFrame(X_raw, columns=feature_names)
    df[target_col] = y_raw

    # ── 4. Fracciones ──────────────────────────────────────────────────
    opciones_fracciones = [
        [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
        [0.2, 0.4, 0.6, 0.8, 1.0],
        [0.1, 0.3, 0.5, 0.7, 1.0],
        [0.25, 0.5, 0.75, 1.0],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    ]
    fracciones = rng.choice(opciones_fracciones)

    # ── 5. Umbral ──────────────────────────────────────────────────────
    # Variamos el umbral para provocar distintos puntos de convergencia
    umbral = round(rng.uniform(0.001, 0.15), 4)

    # ── 6. Calcular output ejecutando la función real ──────────────────
    input_data = {
        "df": df,
        "target_col": target_col,
        "fracciones": fracciones,
        "umbral": umbral,
        "random_state": random_state,
    }

    output_data = detectar_convergencia(**input_data)

    return input_data, output_data
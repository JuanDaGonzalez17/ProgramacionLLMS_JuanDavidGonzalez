import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def generar_caso_de_uso_calibrar_por_celda():
    """
    Genera un caso de uso aleatorio para la función calibrar_por_celda.

    Returns:
        input_data (dict): Diccionario con los argumentos de la función:
            - df        : pd.DataFrame con coordenadas, features y target
            - lat_col   : str, nombre columna latitud
            - lon_col   : str, nombre columna longitud
            - target_col: str, nombre columna objetivo
            - n_celdas  : int, divisiones por eje
            - alpha     : float, regularización Ridge
        output (np.ndarray): Array de forma (n_celdas * n_celdas,) con el
            MAE de cada celda (np.nan para celdas sin observaciones).
    """
    rng = np.random.default_rng()

    # ---- Parámetros aleatorios ----------------------------------------
    n_celdas  = int(rng.integers(2, 5))             # 2, 3 o 4
    alpha     = float(round(rng.uniform(0.01, 10.0), 4))
    n_features = int(rng.integers(1, 6))             # mínimo 1, hasta 5
    n_rows    = int(rng.integers(20, 121))

    # ---- Nombres de columnas aleatorios ----------------------------------
    lat_col    = str(rng.choice(["latitud", "lat", "latitude"]))
    lon_col    = str(rng.choice(["longitud", "lon", "longitude"]))
    target_col = str(rng.choice(["objetivo", "target", "y_resp", "casos"]))
    feature_names = [f"feature_{i}" for i in range(n_features)]

    # ---- Coordenadas geográficas -----------------------------------------
    lat_min, lat_max = float(np.sort(rng.uniform(-90,  90,  2))[0]), \
                       float(np.sort(rng.uniform(-90,  90,  2))[1])
    lon_min, lon_max = float(np.sort(rng.uniform(-180, 180, 2))[0]), \
                       float(np.sort(rng.uniform(-180, 180, 2))[1])

    # Garantizar rango mínimo para evitar bins duplicados en pd.cut
    if lat_max - lat_min < 1e-3:
        lat_max = lat_min + 1.0
    if lon_max - lon_min < 1e-3:
        lon_max = lon_min + 1.0

    # ---- DataFrame -------------------------------------------------------
    data = {
        lat_col:    rng.uniform(lat_min, lat_max, n_rows),
        lon_col:    rng.uniform(lon_min, lon_max, n_rows),
        target_col: rng.normal(50.0, 15.0, n_rows),
    }
    for feat in feature_names:
        data[feat] = rng.normal(0.0, 1.0, n_rows)

    df = pd.DataFrame(data)

    # ==================================================================== #
    #  Lógica de calibrar_por_celda (reproducida para calcular el output)  #
    # ==================================================================== #

    # 1. Construir la cuadrícula
    lat_bins = np.linspace(df[lat_col].min(), df[lat_col].max(), n_celdas + 1)
    lon_bins = np.linspace(df[lon_col].min(), df[lon_col].max(), n_celdas + 1)

    # 2. Asignar cada fila a su celda
    df_work = df.copy()
    df_work["_cell_lat"] = pd.cut(
        df_work[lat_col], bins=lat_bins, labels=False, include_lowest=True
    )
    df_work["_cell_lon"] = pd.cut(
        df_work[lon_col], bins=lon_bins, labels=False, include_lowest=True
    )

    # 3. Features: columnas numéricas excepto lat, lon, target y auxiliares
    exclude = {lat_col, lon_col, target_col, "_cell_lat", "_cell_lon"}
    feature_cols = [
        c for c in df_work.select_dtypes(include=[np.number]).columns
        if c not in exclude
    ]

    # 4. Iterar celdas en orden fila × columna
    maes = []
    for i in range(n_celdas):
        for j in range(n_celdas):
            mask   = (df_work["_cell_lat"] == i) & (df_work["_cell_lon"] == j)
            subset = df_work[mask]

            if len(subset) < 2:
                maes.append(np.nan)
                continue

            X = subset[feature_cols].values          # shape (n_obs, n_features)
            y = subset[target_col].values

            scaler  = StandardScaler()
            X_sc    = scaler.fit_transform(X)

            model   = Ridge(alpha=alpha)
            model.fit(X_sc, y)
            y_pred  = model.predict(X_sc)

            maes.append(float(np.mean(np.abs(y - y_pred))))

    # 5. Retornar array de forma (n_celdas * n_celdas,)
    output = np.array(maes)                          # garantizado len = n_celdas²

    # ---- Input (sin columnas auxiliares internas) ------------------------
    input_data = {
        "df":         df,          # DataFrame original sin _cell_lat/_cell_lon
        "lat_col":    lat_col,
        "lon_col":    lon_col,
        "target_col": target_col,
        "n_celdas":   n_celdas,
        "alpha":      alpha,
    }

    return input_data, output
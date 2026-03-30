import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering


def generar_caso_de_uso_detectar_regimenes():
    """
    Genera un par (input, output) aleatorio para la función detectar_regimenes.

    Returns:
        input_caso  (dict): argumentos listos para pasar a detectar_regimenes(**input_caso)
        output_caso (np.ndarray): etiquetas esperadas de forma (n_ventanas,)
    """
    rng = np.random.default_rng()

    # ── 1. Parámetros aleatorios ──────────────────────────────────────────────
    n_regimenes = int(rng.integers(2, 5))          # 2, 3 o 4 regímenes
    ventana     = int(rng.integers(10, 61))        # ventana entre 10 y 60
    n_ventanas  = int(rng.integers(10, 51))        # número de ventanas completas
    n_filas     = n_ventanas * ventana + int(rng.integers(0, ventana))  # filas sobrantes opcionales
    col         = rng.choice(["aceleracion", "acc_x", "sensor_a", "senal"])

    # ── 2. Señal sintética con segmentos diferenciados ────────────────────────
    #    Dividimos en n_regimenes segmentos, cada uno con media y std distintos
    segmento_len = n_filas // n_regimenes
    segmentos = []
    for i in range(n_regimenes):
        media = rng.uniform(-5, 10)
        std   = rng.uniform(0.5, 3.0)
        largo = segmento_len if i < n_regimenes - 1 else (n_filas - segmento_len * (n_regimenes - 1))
        segmentos.append(rng.normal(media, std, largo))

    senal = np.concatenate(segmentos)
    df    = pd.DataFrame({col: senal})

    # ── 3. Computar la salida esperada (misma lógica que detectar_regimenes) ──
    valores    = df[col].to_numpy()
    n_v_real   = len(valores) // ventana                 # filas sobrantes descartadas
    matriz     = valores[: n_v_real * ventana].reshape(n_v_real, ventana)

    features = np.column_stack([
        np.mean(matriz, axis=1),
        np.std(matriz,  axis=1),
        np.max(matriz,  axis=1),
        np.max(matriz,  axis=1) - np.min(matriz, axis=1),
    ])

    features_scaled = StandardScaler().fit_transform(features)

    modelo  = AgglomerativeClustering(n_clusters=n_regimenes, linkage="ward")
    modelo.fit(features_scaled)
    labels  = modelo.labels_                             # np.ndarray (n_ventanas,)

    # ── 4. Empaquetar ─────────────────────────────────────────────────────────
    input_caso = {
        "df":          df,
        "col":         str(col),
        "ventana":     ventana,
        "n_regimenes": n_regimenes,
    }
    output_caso = labels

    return input_caso, output_caso
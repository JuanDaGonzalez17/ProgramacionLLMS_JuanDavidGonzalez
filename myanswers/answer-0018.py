from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import pandas as pd


def detectar_anomalias_sensores(df_sensores: pd.DataFrame) -> pd.DataFrame:
    """
    Detecta anomalías en datos de sensores usando PCA + IsolationForest.

    Args:
        df_sensores: DataFrame con lecturas de sensores (columnas s1, s2, s3, s4)

    Returns:
        DataFrame original con columna adicional 'es_anomalia'
        donde -1 indica anomalía y 1 indica normal.
    """
    # Normalización z-score
    df_norm = (df_sensores - df_sensores.mean()) / df_sensores.std()

    # Reducción de dimensionalidad con PCA
    pca = PCA(n_components=2)
    componentes = pca.fit_transform(df_norm)

    # Detección de anomalías con IsolationForest
    iso = IsolationForest(contamination=0.1, random_state=7)
    anomalias = iso.fit_predict(componentes)

    # Añadir etiquetas al DataFrame original
    df_resultado = df_sensores.copy()
    df_resultado['es_anomalia'] = anomalias

    return df_resultado
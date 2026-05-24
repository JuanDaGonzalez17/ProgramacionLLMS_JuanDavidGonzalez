import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def clasificar_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k: int
) -> dict:
    """
    Entrena un clasificador KNN y retorna métricas de evaluación.

    Args:
        X_train: Features de entrenamiento.
        y_train: Etiquetas de entrenamiento.
        X_test:  Features de prueba.
        y_test:  Etiquetas reales de prueba.
        k:       Número de vecinos (n_neighbors).

    Returns:
        dict con accuracy, precision, recall y f1_score sobre el set de prueba.
    """
    modelo = KNeighborsClassifier(n_neighbors=k)
    modelo.fit(X_train, y_train)
    preds = modelo.predict(X_test)

    return {
        "accuracy":  accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall":    recall_score(y_test, preds,    zero_division=0),
        "f1_score":  f1_score(y_test, preds,        zero_division=0),
    }
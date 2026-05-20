import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import random


def generar_caso_de_uso_cluster_cohorts_by_survival():
    """
    Genera un par (input, output) aleatorio para cluster_cohorts_by_survival.

    Returns
    -------
    input_data : dict
        {'df': pd.DataFrame, 'k': int}
    output_data : np.ndarray
        Array de etiquetas de cluster por cohorte (resultado de KMeans).
    """

    # ── Lógica interna de cluster_cohorts_by_survival ──────────────────
    def _cluster_cohorts_by_survival(df, k):
        cohorts = df['cohort'].unique()

        def kaplan_meier_median(group):
            times    = np.sort(group['days_active'].unique())
            survival = 1.0
            median   = None
            for t in times:
                at_risk = (group['days_active'] >= t).sum()
                events  = ((group['days_active'] == t) & (group['churned'] == 1)).sum()
                if at_risk == 0:
                    continue
                survival *= (1 - events / at_risk)
                if survival <= 0.5 and median is None:
                    median = t
            return median if median is not None else times[-1]

        features = []
        for cohort in cohorts:
            group      = df[df['cohort'] == cohort]
            median_surv = kaplan_meier_median(group)
            size        = len(group)
            features.append([median_surv, size])

        features_scaled = StandardScaler().fit_transform(
            np.array(features, dtype=float)
        )
        labels = KMeans(
            n_clusters=k, random_state=42, n_init=10
        ).fit_predict(features_scaled)

        return labels

    # ── Componente aleatorio ───────────────────────────────────────────
    random.seed(random.randint(0, 99999))
    np.random.seed(random.randint(0, 99999))

    n_cohorts = random.randint(3, 7)
    k         = random.randint(2, min(n_cohorts, 4))

    # Generar nombres de cohortes únicos
    seen         = set()
    cohort_names = []
    while len(cohort_names) < n_cohorts:
        candidate = f"C{random.randint(2020, 2025)}Q{random.randint(1, 4)}"
        if candidate not in seen:
            seen.add(candidate)
            cohort_names.append(candidate)

    # Generar datos de jugadores por cohorte
    rows = []
    for cohort in cohort_names:
        n_players = random.randint(20, 80)
        scale     = random.uniform(10, 120)
        for _ in range(n_players):
            days    = int(np.random.exponential(scale)) + 1
            days    = min(days, 365)
            churned = 1 if random.random() < 0.75 else 0
            rows.append({'cohort': cohort, 'days_active': days, 'churned': churned})

    df = pd.DataFrame(rows)

    input_data  = {'df': df, 'k': k}
    output_data = _cluster_cohorts_by_survival(df=df, k=k)

    return input_data, output_data

"""Arma el dataset con etiqueta y entrena con validación TEMPORAL.

Etiqueta: la empresa entra a insolvencia en los HORIZONTE años siguientes al año de sus estados
(t+1..t+H). Se descartan filas de empresas que ya estaban en insolvencia en el año t o antes.
Entrena con los años más viejos y evalúa con los más recientes (nunca mezcla futuro y pasado).
Métricas para clases desbalanceadas: PR-AUC (principal), ROC-AUC, recall y precisión en el top 10 %.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.indicadores import INDICADORES

HORIZONTE = 2


def etiquetar(ind, insolvencia, horizonte=HORIZONTE, ultimo_anio_etiqueta=None):
    d = ind.merge(insolvencia, on="nit", how="left")
    ya = d["anio_insolvencia"].notna() & (d["anio_insolvencia"] <= d["anio"])
    d = d[~ya].copy()
    d["y"] = (d["anio_insolvencia"].notna() & (d["anio_insolvencia"] <= d["anio"] + horizonte)).astype(int)
    if ultimo_anio_etiqueta is not None:      # años recientes aún no tienen el horizonte completo observado
        d = d[d["anio"] + horizonte <= ultimo_anio_etiqueta]
    return d


def separar_por_anio(d, anios_prueba=2):
    anios = sorted(d["anio"].unique())
    corte = anios[-anios_prueba]
    return d[d["anio"] < corte], d[d["anio"] >= corte], corte


def metricas(y, p):
    orden = np.argsort(-p)
    top = orden[: max(1, int(0.10 * len(p)))]
    return {"n": int(len(y)), "positivos": int(y.sum()),
            "pr_auc": float(average_precision_score(y, p)) if y.sum() else None,
            "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "base_rate": float(y.mean()),
            "recall_top10": float(y[top].sum() / y.sum()) if y.sum() else None,
            "precision_top10": float(y[top].mean())}


def modelos():
    return {
        "logistica": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   LogisticRegression(max_iter=2000, class_weight="balanced")),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                            class_weight="balanced", random_state=0),
    }


def entrenar_y_evaluar(d, anios_prueba=2):
    tr, te, corte = separar_por_anio(d, anios_prueba)
    # una variable sin ningún dato en entrenamiento (p. ej. crecimiento en el primer año) no aporta: se omite
    usadas = [c for c in INDICADORES if tr[c].notna().any()]
    X_tr, y_tr, X_te, y_te = tr[usadas], tr["y"].values, te[usadas], te["y"].values
    res = {"corte_prueba": int(corte), "horizonte": HORIZONTE, "variables": usadas,
           "anios_entrenamiento": sorted(int(a) for a in tr["anio"].unique()),
           "anios_prueba": sorted(int(a) for a in te["anio"].unique()), "modelos": {}}
    entrenados = {}
    for nombre, m in modelos().items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        res["modelos"][nombre] = metricas(y_te, p)
        entrenados[nombre] = m
    return res, entrenados


if __name__ == "__main__":
    from pathlib import Path

    from src.cargar import cargar_estados, cargar_insolvencia
    from src.indicadores import calcular

    raiz = Path(__file__).resolve().parents[1]
    from src.cargar_siis import cargar_estados_siis, cargar_insolvencia_siis

    carpeta = raiz / "datos" / "estados"
    if any(carpeta.glob("*_2*_210030.xlsx")):       # formato real del SIIS (Reportes masivos)
        est, ins = cargar_estados_siis(), cargar_insolvencia_siis()
    else:                                           # formato genérico (columnas.json)
        est, ins = cargar_estados(), cargar_insolvencia()
    print(f"Estados: {len(est):,} filas, años {sorted(est['anio'].unique())}; insolvencias: {len(ins):,}")
    d = etiquetar(calcular(est), ins, ultimo_anio_etiqueta=int(ins["anio_insolvencia"].max()))
    res, _ = entrenar_y_evaluar(d)
    (raiz / "resultados").mkdir(exist_ok=True)
    (raiz / "resultados" / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))

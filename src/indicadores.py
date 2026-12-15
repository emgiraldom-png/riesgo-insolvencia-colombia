"""Indicadores financieros calculados en código (nunca por un modelo de lenguaje)."""
import numpy as np
import pandas as pd

INDICADORES = ["razon_corriente", "endeudamiento", "endeudamiento_cp", "margen_operacional", "margen_neto",
               "roa", "rotacion_activos", "efectivo_sobre_activo", "patrimonio_negativo",
               "crec_ingresos", "cambio_endeudamiento", "log_activos"]


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    return r.replace([np.inf, -np.inf], np.nan)


def calcular(df):
    """df: una fila por (nit, anio) con las cuentas estándar. Devuelve df + indicadores."""
    d = df.sort_values(["nit", "anio"]).copy()
    d["razon_corriente"] = _div(d["activo_corriente"], d["pasivo_corriente"])
    d["endeudamiento"] = _div(d["pasivo_total"], d["activo_total"])
    d["endeudamiento_cp"] = _div(d["pasivo_corriente"], d["pasivo_total"])
    d["margen_operacional"] = _div(d["utilidad_operacional"], d["ingresos"])
    d["margen_neto"] = _div(d["utilidad_neta"], d["ingresos"])
    d["roa"] = _div(d["utilidad_neta"], d["activo_total"])
    d["rotacion_activos"] = _div(d["ingresos"], d["activo_total"])
    d["efectivo_sobre_activo"] = _div(d["efectivo"], d["activo_total"])
    d["patrimonio_negativo"] = (d["patrimonio"] < 0).astype(float)
    d["log_activos"] = np.log1p(d["activo_total"].clip(lower=0))
    g = d.groupby("nit")
    anterior = g["anio"].shift(1)
    consecutivo = (d["anio"] - anterior) == 1                     # solo compara con el año inmediatamente anterior
    d["crec_ingresos"] = _div(d["ingresos"], g["ingresos"].shift(1)).sub(1).where(consecutivo)
    d["cambio_endeudamiento"] = (d["endeudamiento"] - g["endeudamiento"].shift(1)).where(consecutivo)
    # recorta extremos (empresas con denominadores casi cero) para que no dominen el modelo
    for c in INDICADORES:
        if c != "patrimonio_negativo":
            lo, hi = d[c].quantile([0.01, 0.99])
            d[c] = d[c].clip(lo, hi)
    return d

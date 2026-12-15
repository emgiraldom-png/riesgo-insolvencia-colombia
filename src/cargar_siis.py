"""Carga los "Reportes masivos" del SIIS (Supersociedades) tal como se descargan.

Archivos esperados en datos/estados/ (el nombre lo pone quien descarga):
    <entrada>_<año>_210030.xlsx   Estado de situación financiera (balance)
    <entrada>_<año>_310030.xlsx   Estado de resultado integral (por función del gasto)
    entrada = plenas | pymes

Cada archivo trae dos filas por empresa: "Periodo Actual" (año del archivo) y "Periodo Anterior"
(año - 1). Por eso basta con descargar años alternos (2017, 2019, 2021, 2023, 2025) para cubrir
2016-2025. Si un año aparece como actual en un archivo y como anterior en otro, gana el actual.
Solo se usan cortes al 31 de diciembre (se descartan cortes intermedios).
Las columnas se buscan por su etiqueta XBRL en inglés (lo que va entre paréntesis), que es estable.
Fuente: Superintendencia de Sociedades: www.supersociedades.gov.co
"""
import re
from pathlib import Path

import pandas as pd

from src.cargar import normalizar_nit

RAIZ = Path(__file__).resolve().parents[1]

CUENTAS = {
    "210030": {
        "activo_corriente": "CurrentAssets",
        "activo_total": "Assets",
        "pasivo_corriente": "CurrentLiabilities",
        "pasivo_total": "Liabilities",
        "patrimonio": "Equity",
        "efectivo": "CashAndCashEquivalents",
    },
    "310030": {
        "ingresos": "Revenue",
        "utilidad_operacional": ["ProfitLossFromOperatingActivities", "GananciaPerdidaPorActividadesDeOperacion"],
        "utilidad_neta": "ProfitLoss",
        "gastos_financieros": "FinanceCosts",
    },
}
BASE = {"NIT": "nit", "Fecha de Corte": "fecha_corte", "Periodo": "periodo",
        "Razón social de la sociedad": "razon_social"}


def _etiqueta(col):
    m = re.search(r"\((\w+)\)\s*$", str(col))
    return m.group(1) if m else None


def leer_formulario(ruta, codigo):
    df = pd.read_excel(ruta, dtype=object)
    por_tag = {_etiqueta(c): c for c in df.columns if _etiqueta(c)}
    ciiu = next((c for c in df.columns if "CIIU" in str(c)), None)
    cols = {k: v for k, v in BASE.items() if k in df.columns}
    if ciiu:
        cols[ciiu] = "ciiu"
    faltan = []
    for estandar, tag in CUENTAS[codigo].items():
        tags = [tag] if isinstance(tag, str) else tag      # alternativas (Plenas y Pymes usan etiquetas distintas)
        real = next((por_tag[t] for t in tags if t in por_tag), None)
        if real is not None:
            cols[real] = estandar
        else:
            faltan.append(estandar)
    if faltan:
        print(f"[{Path(ruta).name}] sin cuentas: {', '.join(faltan)}")
    d = df[list(cols)].rename(columns=cols)
    fecha = pd.to_datetime(d["fecha_corte"], errors="coerce")
    d = d[(fecha.dt.month == 12) & (fecha.dt.day == 31)].copy()
    anio_corte = fecha[d.index].dt.year
    es_actual = d["periodo"].astype(str).str.contains("Actual", case=False)
    d["anio"] = anio_corte.where(es_actual, anio_corte - 1).astype(int)
    d["prioridad"] = es_actual.astype(int)
    d["nit"] = d["nit"].map(normalizar_nit)
    for c in CUENTAS[codigo]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.drop(columns=["fecha_corte", "periodo"])


def _consolidar(partes):
    d = pd.concat(partes, ignore_index=True).dropna(subset=["nit"])
    d = d.sort_values("prioridad").drop_duplicates(subset=["nit", "anio"], keep="last")
    return d.drop(columns="prioridad")


def cargar_estados_siis(carpeta=RAIZ / "datos" / "estados"):
    grupos = {"210030": [], "310030": []}
    for ruta in sorted(Path(carpeta).glob("*.xlsx")):
        m = re.search(r"(plenas|pymes)_(20\d{2})_(210030|310030)", ruta.stem, re.I)
        if not m:
            continue
        d = leer_formulario(ruta, m.group(3))
        d["entrada"] = m.group(1).lower()
        grupos[m.group(3)].append(d)
    if not grupos["210030"]:
        raise FileNotFoundError(f"No hay balances (210030) en {carpeta}")
    bal = _consolidar(grupos["210030"])
    if grupos["310030"]:
        res = _consolidar(grupos["310030"]).drop(columns=["razon_social", "ciiu", "entrada"], errors="ignore")
        bal = bal.merge(res, on=["nit", "anio"], how="left")
    return bal.reset_index(drop=True)


def cargar_insolvencia_siis(carpeta=RAIZ / "datos" / "insolvencia"):
    """Una fila por NIT con el año más antiguo de admisión (une todos los cortes que haya)."""
    partes = []
    for ruta in sorted(Path(carpeta).glob("*.xls*")):
        df = pd.read_excel(ruta, dtype=object)
        df.columns = [str(c).strip().upper().replace("_", " ") for c in df.columns]
        col_fecha = next((c for c in df.columns if "ADMISION" in c.replace("Ó", "O") and "FECHA" in c), None)
        col_anio = next((c for c in df.columns if c.startswith("AÑO DE APERTURA")), None)
        if "NIT" not in df.columns or (col_fecha is None and col_anio is None):
            print(f"[{ruta.name}] sin NIT o fecha de admisión: lo salto")
            continue
        anio = pd.to_datetime(df[col_fecha], errors="coerce", dayfirst=True).dt.year if col_fecha else None
        if col_anio:
            alterno = pd.to_numeric(df[col_anio], errors="coerce")
            anio = alterno if anio is None else anio.fillna(alterno)
        proceso = df["PROCESO"] if "PROCESO" in df.columns else None
        partes.append(pd.DataFrame({"nit": df["NIT"].map(normalizar_nit), "anio_insolvencia": anio,
                                    "proceso": proceso, "archivo": ruta.name}))
    if not partes:
        raise FileNotFoundError(f"No hay archivos de insolvencia en {carpeta}")
    d = pd.concat(partes, ignore_index=True).dropna(subset=["nit", "anio_insolvencia"])
    d["anio_insolvencia"] = d["anio_insolvencia"].astype(int)
    return d.sort_values("anio_insolvencia").groupby("nit", as_index=False).first()

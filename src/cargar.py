"""Carga y une los archivos de la Supersociedades.

- datos/estados/<año>.xlsx (o .csv): un archivo por año, descargado de "Reportes masivos" del SIIS.
- datos/insolvencia/*.xlsx: la base de insolvencia (cualquier corte; se unen todos los que haya).
Los nombres de columna se leen de columnas.json (ajústalos una vez al ver los archivos reales).
Fuente: Superintendencia de Sociedades: www.supersociedades.gov.co
"""
import json
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]


def mapa_columnas(seccion, ruta=RAIZ / "columnas.json"):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))[seccion]


def normalizar_nit(valor):
    """'900.123.456-7' → '900123456' (sin puntos ni dígito de verificación). None si no hay número."""
    if pd.isna(valor):
        return None
    texto = str(valor).strip()
    texto = re.sub(r"\.0$", "", texto)            # 900123456.0 que viene de Excel
    texto = texto.split("-")[0]
    digitos = re.sub(r"\D", "", texto)
    return digitos or None


def renombrar(df, mapa):
    """Pasa las columnas reales a nombres estándar. Avisa cuáles no encontró."""
    nuevo, faltan = {}, []
    for estandar, alternativas in mapa.items():
        if estandar.startswith("_"):
            continue
        real = next((a for a in alternativas if a in df.columns), None)
        if real is None:
            faltan.append(estandar)
        else:
            nuevo[real] = estandar
    return df.rename(columns=nuevo)[list(nuevo.values())], faltan


def leer_tabla(ruta):
    ruta = Path(ruta)
    if ruta.suffix.lower() == ".csv":
        return pd.read_csv(ruta, dtype=str, sep=None, engine="python")
    return pd.read_excel(ruta, dtype=str)


def a_numero(serie):
    """Convierte texto con separadores colombianos ('1.234.567,8') o normales a float."""
    s = serie.astype(str).str.strip()
    coma_decimal = s.str.contains(r",\d{1,2}$", regex=True)
    s = s.where(~coma_decimal, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def cargar_estados(carpeta=RAIZ / "datos" / "estados"):
    mapa = mapa_columnas("estados")
    partes = []
    for ruta in sorted(Path(carpeta).glob("*")):
        m = re.search(r"(19|20)\d{2}", ruta.stem)
        if not m or ruta.suffix.lower() not in (".xlsx", ".xls", ".csv"):
            continue
        df, faltan = renombrar(leer_tabla(ruta), mapa)
        if faltan:
            print(f"[{ruta.name}] sin columnas: {', '.join(faltan)} (ajusta columnas.json)")
        df["anio"] = int(m.group(0))
        partes.append(df)
    if not partes:
        raise FileNotFoundError(f"No hay archivos por año en {carpeta}")
    df = pd.concat(partes, ignore_index=True)
    df["nit"] = df["nit"].map(normalizar_nit)
    for c in df.columns:
        if c not in ("nit", "razon_social", "ciiu", "anio"):
            df[c] = a_numero(df[c])
    df = df.dropna(subset=["nit"]).drop_duplicates(subset=["nit", "anio"], keep="last")
    return df


def cargar_insolvencia(carpeta=RAIZ / "datos" / "insolvencia"):
    """Una fila por NIT con el AÑO de admisión más antiguo a insolvencia."""
    mapa = mapa_columnas("insolvencia")
    partes = []
    for ruta in sorted(Path(carpeta).glob("*")):
        if ruta.suffix.lower() not in (".xlsx", ".xls", ".csv"):
            continue
        df, faltan = renombrar(leer_tabla(ruta), mapa)
        if "nit" in faltan or "fecha" in faltan:
            print(f"[{ruta.name}] sin NIT o fecha: lo salto (ajusta columnas.json)")
            continue
        partes.append(df)
    if not partes:
        raise FileNotFoundError(f"No hay archivos de insolvencia en {carpeta}")
    df = pd.concat(partes, ignore_index=True)
    df["nit"] = df["nit"].map(normalizar_nit)
    df["anio_insolvencia"] = pd.to_datetime(df["fecha"], errors="coerce", dayfirst=True).dt.year
    df = df.dropna(subset=["nit", "anio_insolvencia"])
    return df.groupby("nit", as_index=False)["anio_insolvencia"].min()

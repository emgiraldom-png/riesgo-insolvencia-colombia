"""Pruebas con datos sintéticos (no reales): carga, indicadores, etiqueta sin fuga temporal y modelo."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cargar import a_numero, cargar_estados, cargar_insolvencia, normalizar_nit
from src.indicadores import INDICADORES, calcular
from src.modelo import entrenar_y_evaluar, etiquetar, separar_por_anio


def sinteticos(n=600, anios=range(2016, 2025), semilla=0):
    """Empresas falsas: las que van a quebrar se endeudan y pierden margen antes."""
    r = np.random.default_rng(semilla)
    filas, insolv = [], []
    for i in range(n):
        nit = str(800000000 + i)
        quiebra = r.random() < 0.08
        anio_q = int(r.integers(2019, 2025)) if quiebra else None
        activo = r.lognormal(14, 1)
        for a in anios:
            if anio_q and a >= anio_q:
                break
            riesgo = 0 if not anio_q else max(0, 3 - (anio_q - a)) / 3
            pasivo = activo * min(0.95, r.uniform(0.3, 0.6) + 0.4 * riesgo)
            ingresos = activo * r.uniform(0.5, 1.5)
            filas.append({"NIT": f"{nit[:3]}.{nit[3:6]}.{nit[6:]}-1", "Total de activos": activo,
                          "Activos corrientes totales": activo * 0.5, "Total pasivos": pasivo,
                          "Pasivos corrientes totales": pasivo * (0.5 + 0.3 * riesgo),
                          "Patrimonio total": activo - pasivo, "Ingresos de actividades ordinarias": ingresos,
                          "Ganancia (pérdida) por actividades de operación": ingresos * (0.08 - 0.15 * riesgo),
                          "Ganancia (pérdida)": ingresos * (0.04 - 0.15 * riesgo),
                          "Efectivo y equivalentes al efectivo": activo * (0.1 - 0.07 * riesgo), "anio": a})
            activo *= r.uniform(0.95, 1.1)
        if anio_q:
            insolv.append({"NIT": nit, "FECHA DE ADMISIÓN": f"15/06/{anio_q}"})
    return pd.DataFrame(filas), pd.DataFrame(insolv)


class TestCarga(unittest.TestCase):
    def test_nit(self):
        self.assertEqual(normalizar_nit("900.123.456-7"), "900123456")
        self.assertEqual(normalizar_nit(900123456.0), "900123456")
        self.assertIsNone(normalizar_nit(None))

    def test_numeros_colombianos(self):
        s = a_numero(pd.Series(["1.234.567,5", "1234567.5", "1,234,567.5", "x"]))
        self.assertAlmostEqual(s[0], 1234567.5)
        self.assertAlmostEqual(s[1], 1234567.5)
        self.assertAlmostEqual(s[2], 1234567.5)
        self.assertTrue(np.isnan(s[3]))

    def test_carga_y_union_desde_archivos(self):
        est, ins = sinteticos(n=50)
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "e").mkdir()
            (t / "i").mkdir()
            for a, g in est.groupby("anio"):
                g.drop(columns="anio").to_csv(t / "e" / f"estados_{a}.csv", index=False)
            ins.to_csv(t / "i" / "insolvencia.csv", index=False)
            e = cargar_estados(t / "e")
            i = cargar_insolvencia(t / "i")
        self.assertEqual(set(e["anio"]), set(est["anio"]))
        self.assertTrue(e["nit"].str.fullmatch(r"\d{9}").all())
        self.assertEqual(len(i), len(ins))


class TestModelo(unittest.TestCase):
    def preparar(self):
        est, ins = sinteticos()
        est = est.rename(columns={"NIT": "nit", "Total de activos": "activo_total",
                                  "Activos corrientes totales": "activo_corriente", "Total pasivos": "pasivo_total",
                                  "Pasivos corrientes totales": "pasivo_corriente", "Patrimonio total": "patrimonio",
                                  "Ingresos de actividades ordinarias": "ingresos",
                                  "Ganancia (pérdida) por actividades de operación": "utilidad_operacional",
                                  "Ganancia (pérdida)": "utilidad_neta",
                                  "Efectivo y equivalentes al efectivo": "efectivo"})
        est["nit"] = est["nit"].map(normalizar_nit)
        ins = pd.DataFrame({"nit": ins["NIT"], "anio_insolvencia": ins["FECHA DE ADMISIÓN"].str[-4:].astype(int)})
        return calcular(est), ins

    def test_indicadores_existen(self):
        ind, _ = self.preparar()
        for c in INDICADORES:
            self.assertIn(c, ind.columns)

    def test_sin_fuga_temporal(self):
        ind, ins = self.preparar()
        d = etiquetar(ind, ins, horizonte=2)
        # nunca hay filas del año de la insolvencia o posteriores
        con = d.dropna(subset=["anio_insolvencia"])
        self.assertTrue((con["anio"] < con["anio_insolvencia"]).all())
        # y=1 solo si la insolvencia cae en t+1..t+2
        pos = d[d["y"] == 1]
        self.assertTrue(((pos["anio_insolvencia"] - pos["anio"]).between(1, 2)).all())
        tr, te, corte = separar_por_anio(d)
        self.assertTrue(tr["anio"].max() < corte <= te["anio"].min())

    def test_el_modelo_supera_al_azar(self):
        ind, ins = self.preparar()
        d = etiquetar(ind, ins, horizonte=2, ultimo_anio_etiqueta=2024)
        res, _ = entrenar_y_evaluar(d)
        for m in res["modelos"].values():
            self.assertGreater(m["pr_auc"], 2 * m["base_rate"])


if __name__ == "__main__":
    unittest.main()

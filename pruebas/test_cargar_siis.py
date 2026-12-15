"""Pruebas del lector del formato real del SIIS con archivos pequeños inventados (no reales)."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.cargar_siis import cargar_estados_siis, cargar_insolvencia_siis

BASE = {"Punto de Entrada": "Pymes-Individuales", "Nombre Formulario": "x",
        "Razón social de la sociedad": "EMPRESA DE PRUEBA SAS",
        "Clasificación Industrial Internacional Uniforme Versión 4 A.C (CIIU)": "G4711 - Comercio"}


def balance(nit, corte, periodo, activo):
    return {**BASE, "NIT": nit, "Fecha de Corte": corte, "Periodo": periodo,
            "Activos corrientes totales (CurrentAssets)": activo / 2, "Total de activos (Assets)": activo,
            "Pasivos corrientes totales (CurrentLiabilities)": activo / 4, "Total pasivos (Liabilities)": activo / 2,
            "Patrimonio total (Equity)": activo / 2, "Efectivo y equivalentes al efectivo (CashAndCashEquivalents)": 1}


def resultados(nit, corte, periodo, ingresos, etiqueta_operacion):
    return {**BASE, "NIT": nit, "Fecha de Corte": corte, "Periodo": periodo,
            "Ingresos de actividades ordinarias (Revenue)": ingresos,
            f"Ganancia por actividades de operación ({etiqueta_operacion})": ingresos / 10,
            "Ganancia (pérdida) (ProfitLoss)": ingresos / 20, "Costos financieros (FinanceCosts)": 5}


class TestCargarSiis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_actual_gana_y_descarta_cortes_intermedios(self):
        pd.DataFrame([balance(900111, "2023-12-31", "Periodo Actual", 100),
                      balance(900111, "2023-12-31", "Periodo Anterior", 80),
                      balance(900222, "2023-06-30", "Periodo Actual", 999)]).to_excel(
            self.dir / "pymes_2023_210030.xlsx", index=False)
        pd.DataFrame([balance(900111, "2022-12-31", "Periodo Actual", 85)]).to_excel(
            self.dir / "pymes_2022_210030.xlsx", index=False)
        pd.DataFrame([resultados(900111, "2023-12-31", "Periodo Actual", 50, "GananciaPerdidaPorActividadesDeOperacion")]).to_excel(
            self.dir / "pymes_2023_310030.xlsx", index=False)
        d = cargar_estados_siis(self.dir).set_index(["nit", "anio"])
        self.assertNotIn("900222", d.index.get_level_values("nit"))        # corte de junio descartado
        self.assertEqual(d.loc[("900111", 2022), "activo_total"], 85)      # el "actual" de 2022 gana al "anterior" de 2023
        self.assertEqual(d.loc[("900111", 2023), "activo_total"], 100)
        self.assertEqual(d.loc[("900111", 2023), "utilidad_operacional"], 5)  # etiqueta de Pymes reconocida

    def test_insolvencia_une_cortes_y_toma_el_anio_mas_antiguo(self):
        pd.DataFrame({"NIT": [900111, 900333], "PROCESO": ["REORGANIZACIÓN", "LIQUIDACIÓN"],
                      "AÑO_DE_APERTURA/CELEBRACIÓN": [2019, 2020]}).to_excel(self.dir / "corte_2020.xlsx", index=False)
        pd.DataFrame({"NIT": [900111], "PROCESO": ["LIQUIDACIÓN"], "AÑO_DE_APERTURA_CELEBRACION": [2022],
                      "FECHA AUTO ADMISION": ["2022-03-01"]}).to_excel(self.dir / "corte_2026.xlsx", index=False)
        d = cargar_insolvencia_siis(self.dir).set_index("nit")
        self.assertEqual(d.loc["900111", "anio_insolvencia"], 2019)
        self.assertEqual(d.loc["900333", "anio_insolvencia"], 2020)


if __name__ == "__main__":
    unittest.main()

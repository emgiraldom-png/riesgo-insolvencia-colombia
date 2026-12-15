"""Actor: estados financieros de empresas colombianas por NIT (Superintendencia de Sociedades, SIIS).

Fuente: Superintendencia de Sociedades - www.supersociedades.gov.co. Datos públicos (Ley 1712 de 2014).
Consulta la misma API pública que usa la "Vista 360" del SIIS, con un ritmo bajo para no cargar el servidor.
"""
import asyncio
import re

import httpx
from apify import Actor

URL = "https://siis.ia.supersociedades.gov.co/siis_backend/api/v1/qr/siis_financieros/_search"
PAUSA_S = 0.5            # máximo ~2 consultas por segundo
FUENTE = "Superintendencia de Sociedades - www.supersociedades.gov.co"


def limpiar_nit(valor):
    texto = str(valor).strip().split("-")[0]
    digitos = re.sub(r"\D", "", texto)
    return digitos or None


def num(d, *ruta):
    for k in ruta:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def fila(s):
    info = s.get("infoEmpresa") or {}
    return {
        "nit": s.get("NIT"),
        "nombre": s.get("nombreEmpresa") or info.get("nombreEmpresa"),
        "corte": s.get("fechaCorte"),
        "puntoEntrada": s.get("puntoEntrada") or info.get("puntoEntrada"),
        "estado": s.get("estado"),
        "fechaEstado": s.get("fechaEstado"),
        "actividadEconomica": (s.get("actividadesEconomicas") or [None])[0],
        "macroSector": s.get("macroSector"),
        "ciudad": s.get("ciudad"),
        "departamento": s.get("departamento"),
        "fechaConstitucion": s.get("fechaConstitucion"),
        "activo": num(s, "situacionFinanciera", "activo"),
        "activoAnterior": num(s, "situacionFinanciera", "activoAnterior"),
        "pasivo": num(s, "situacionFinanciera", "pasivo"),
        "pasivoAnterior": num(s, "situacionFinanciera", "pasivoAnterior"),
        "patrimonio": num(s, "situacionFinanciera", "patrimonio"),
        "patrimonioAnterior": num(s, "situacionFinanciera", "patrimonioAnterior"),
        "ingresos": num(s, "resultadoIntegral", "ingreso"),
        "ingresosAnterior": num(s, "resultadoIntegral", "ingresoAnterior"),
        "utilidad": num(s, "resultadoIntegral", "utilidad"),
        "utilidadAnterior": num(s, "resultadoIntegral", "utilidadAnterior"),
        "flujoOperacion": num(s, "flujoEfectivo", "operacion"),
        "flujoInversion": num(s, "flujoEfectivo", "inversion"),
        "flujoFinanciacion": num(s, "flujoEfectivo", "financiacion"),
        "endeudamiento": num(s, "indicadores", "endeudamiento"),
        "liquidez": num(s, "indicadores", "liquidez"),
        "roa": num(s, "indicadores", "roa"),
        "roe": num(s, "indicadores", "roe"),
        "empleados": (num(s, "empleados", "hombres") or 0) + (num(s, "empleados", "mujeres") or 0) or None,
        "procesosActivos": num(s, "procesos", "activos"),
        "procesosCerrados": num(s, "procesos", "cerrados"),
        "radicado": info.get("num_radicado"),
        "unidades": "Miles de pesos colombianos",
        "fuente": FUENTE,
    }


async def consultar(cliente, nit):
    cuerpo = {"size": 200, "query": {"term": {"NIT": nit}}}
    for intento in range(3):
        try:
            r = await cliente.post(URL, json=cuerpo)
            r.raise_for_status()
            return [h["_source"] for h in r.json().get("hits", {}).get("hits", [])]
        except (httpx.HTTPError, ValueError) as e:
            Actor.log.warning(f"NIT {nit}: intento {intento + 1} falló ({e})")
            await asyncio.sleep(2 * (intento + 1))
    return None


async def main():
    async with Actor:
        entrada = await Actor.get_input() or {}
        nits = [n for n in (limpiar_nit(x) for x in entrada.get("nits", [])) if n]
        solo_anual = entrada.get("soloCierreAnual", True)
        puntos = set(entrada.get("puntosEntrada") or [])
        if not nits:
            raise ValueError("Escribe al menos un NIT en la entrada.")
        Actor.log.info(f"Consultando {len(nits)} NIT. Fuente: {FUENTE}")
        cabeceras = {"Content-Type": "application/json", "User-Agent": "apify-actor-estados-financieros-co/0.1"}
        async with httpx.AsyncClient(timeout=30, headers=cabeceras) as cliente:
            for nit in nits:
                docs = await consultar(cliente, nit)
                if docs is None:
                    await Actor.push_data({"nit": nit, "error": "La fuente no respondió", "fuente": FUENTE})
                elif not docs:
                    await Actor.push_data({"nit": nit, "error": "Sin estados financieros en el SIIS", "fuente": FUENTE})
                else:
                    filas = [fila(s) for s in docs]
                    if solo_anual:
                        filas = [f for f in filas if str(f["corte"] or "").endswith("12-31")]
                    if puntos:
                        filas = [f for f in filas if f["puntoEntrada"] in puntos]
                    filas.sort(key=lambda f: (f["corte"] or "", f["puntoEntrada"] or ""), reverse=True)
                    await Actor.push_data(filas)
                    Actor.log.info(f"NIT {nit}: {len(filas)} cortes")
                await asyncio.sleep(PAUSA_S)

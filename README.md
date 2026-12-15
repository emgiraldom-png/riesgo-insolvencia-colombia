# Riesgo de insolvencia de empresas colombianas

Modelo de machine learning que estima la probabilidad de que una empresa colombiana entre a un proceso de
insolvencia (reorganización o liquidación judicial) en los **2 años siguientes**, usando solo sus estados
financieros públicos.

**Resultado principal:** revisando el 10 % de empresas con mayor puntaje se encuentra el **61 %** de las que
entran a insolvencia (ROC-AUC 0,878 en años que el modelo nunca vio).

Fuente de los datos: Superintendencia de Sociedades: www.supersociedades.gov.co (datos públicos, Ley 1712 de 2014).

> Análisis con fines de portafolio. No es asesoría financiera ni una calificación de crédito.

![Insolvencia real por decil de riesgo](figuras/deciles.png)

## Resultados

Entrenamiento 2016-2022, prueba 2023-2024: 50.832 empresas-año, 589 entran a insolvencia en 2 años (tasa base 1,2 %).

| Modelo | ROC-AUC | PR-AUC | Recall top 10 % | Precisión top 10 % |
| --- | --- | --- | --- | --- |
| Gradient boosting | 0,878 | 0,122 | 61,3 % | 7,1 % |
| Regresión logística | 0,814 | 0,048 | 38,7 % | 4,5 % |

- En el decil de mayor riesgo, el 7,1 % de las empresas entra a insolvencia: **6 veces la tasa base**. La mitad
  de menor riesgo casi no tiene casos.
- Las señales más fuertes son el **endeudamiento** y su aumento reciente, la **poca caja** frente al activo y los
  **márgenes negativos**. La empresa típica que entra a insolvencia debe el 74 % de sus activos (frente a 49 %) y
  tiene menos del 1 % del activo en efectivo (frente a 3,7 %).

![Importancia de las variables](figuras/importancia.png)

El análisis completo, con gráficos y tablas, está en [`notebooks/analisis_insolvencia.ipynb`](notebooks/analisis_insolvencia.ipynb).

## Datos

| Conjunto | Contenido | Tamaño |
| --- | --- | --- |
| Estados financieros (SIIS, Reportes masivos) | Balance (formulario 210030) y estado de resultados (310030), NIIF, empresas Plenas y Pymes, 2016-2025 | 239.578 empresas-año, 37.259 empresas |
| Bases de insolvencia | 8 cortes, dic-2019 a dic-2026, con NIT, proceso y fecha de admisión o año de apertura | 8.256 empresas |

Los datos no se incluyen en el repositorio. Para reproducir:

1. **Estados financieros:** en el SIIS (siis.ia.supersociedades.gov.co → Reportes masivos → Estados financieros),
   para los años 2017, 2019, 2021, 2023 y 2025 y los tipos *Plenas individuales* y *Pymes individuales*,
   descargar los formularios 210030 y 310030. Cada archivo trae el año pedido y el anterior, así que esos cinco
   años cubren 2016-2025. Guardarlos en `datos/estados/` como `<plenas|pymes>_<año>_<210030|310030>.xlsx`.
   Los de Pymes tardan unos 5 minutos cada uno en generarse; conviene pedirlos uno por uno.
2. **Insolvencia:** en supersociedades.gov.co → Procedimientos de insolvencia → Informes → Base de datos
   insolvencia, descargar los cortes de diciembre de cada año en `datos/insolvencia/`.

## Cómo correrlo

```
pip install -r requirements.txt
python -m src.modelo                       # entrena, evalúa y guarda resultados/metricas.json
python -m unittest discover -s pruebas -t .
jupyter notebook notebooks/analisis_insolvencia.ipynb
```

## Decisiones de diseño

| Riesgo | Cómo se evita |
| --- | --- |
| Fuga temporal | Indicadores del año t predicen insolvencia en t+1..t+2; se descartan las filas desde el año en que la empresa ya estaba en insolvencia |
| Evaluación optimista | Validación por años: entrena con los viejos y evalúa con los 2 más recientes |
| Desbalance (pocas insolventes) | PR-AUC como métrica principal, recall y precisión en el top 10 %, `class_weight="balanced"` |
| Años sin horizonte completo | No se etiquetan años cuyo t+2 aún no se ha observado |
| Empresas que ya salieron del proceso | Se unen todos los cortes de insolvencia, no solo el actual; con un solo corte, esas empresas contarían como sanas |
| Valores extremos | Indicadores recortados al percentil 1-99 |
| Cambios de formato entre años | Las cuentas se buscan por su etiqueta XBRL (`Assets`, `Revenue`...), que no cambia, y no por el texto en español |

**Limitaciones:** las empresas que dejan de reportar sin entrar a insolvencia cuentan como negativas; para empresas
sin fecha de admisión se usa el año de apertura del proceso; la precisión absoluta es baja (sirve para priorizar
revisiones, no para decidir sobre una empresa); solo incluye estados individuales de Plenas y Pymes.

## Estructura

- `src/cargar_siis.py`: lee los reportes masivos del SIIS y las bases de insolvencia tal como se descargan.
- `src/indicadores.py`: 12 indicadores de liquidez, endeudamiento, rentabilidad, actividad, crecimiento y tamaño.
- `src/modelo.py`: etiqueta, separación temporal, regresión logística y gradient boosting, métricas.
- `src/cargar.py`: lector genérico para otros formatos (nombres de columna en `columnas.json`).
- `notebooks/`: análisis con gráficos. `figuras/`: gráficos exportados. `resultados/`: métricas.
- `pruebas/`: 8 pruebas con datos inventados (no reales).

Autor: Emmanuel Giraldo Monsalve · Ingeniería de Control, Universidad Nacional de Colombia, Sede Medellín

# Evaluación de pronósticos con Python

> Realizar las actividades del notebook y posteriormente comparar el rendimiento de los modelos usando diferentes contextos de evaluación:
> - Variar la ventana de entrenamiento 1, 2, 3 semanas
> - Variar el gap, 24 horas, 1 semana
> - Variar el horizonte, 24 horas, 48 horas, 1 semana
>
> Analizar el rendimiento con gráficos.

Esta carpeta contiene el notebook con las actividades, los scripts de experimentos, las pruebas y los resultados de las corridas.

### Archivos

| Archivo | Descripción |
|---|---|
| [`02_pronostico_actividad.ipynb`](./02_pronostico_actividad.ipynb) | Notebook con las actividades 1 a 8, sus respuestas, la comparación de contextos (sección 9) y la conclusión. |
| [`experimentos.py`](./experimentos.py) | Ejecuta la grilla de 48 contextos con tres modelos y guarda los resultados. |
| [`test_experimentos.py`](./test_experimentos.py) | 15 pruebas automáticas, incluida la verificación de que no hay fuga de información. |
| [`hourly_energy_demand.csv`](./hourly_energy_demand.csv) | Datos: demanda eléctrica horaria sintética, 2024-01-01 a 2025-12-31. |
| [`pyproject.toml`](./pyproject.toml) | Dependencias del proyecto. |

### Cómo ejecutar

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn matplotlib pytest nbformat nbclient ipykernel
.venv/bin/python -m pytest -q          # 15 pruebas
.venv/bin/python experimentos.py       # corre la grilla y guarda resultados
.venv/bin/python experimentos.py --historial
```

### Índice de resultados

Cada corrida de `experimentos.py` se guarda en `resultados/corridas/<run_id>/`.

| Resultado | Ruta | Qué muestra |
|---|---|---|
| Historial de corridas | [`resultados/historial.csv`](./resultados/historial.csv) | Todas las filas de todas las corridas: modelo, ventana, gap, horizonte, MAE, RMSE y sMAPE. |
| Métricas de la corrida `20261204_115212` | [`metricas.csv`](./resultados/corridas/20261204_115212/metricas.csv) | 159 filas: notebook, validación cruzada y grilla. |
| Configuración de la corrida | [`config.json`](./resultados/corridas/20261204_115212/config.json) | Parámetros, versiones de paquetes y fecha de la corrida. |
| Gráfica de la grilla | [`mae_por_contexto.png`](./resultados/corridas/20261204_115212/mae_por_contexto.png) | MAE por ventana, gap y horizonte para los tres modelos. |
| Última semana de prueba | [`ultima_semana_notebook.png`](./resultados/corridas/20261204_115212/ultima_semana_notebook.png) | Demanda observada frente a los tres modelos, horizonte de 1 hora. |
| Gráfica de la grilla desde el notebook | [`mae_por_contexto_notebook.png`](./resultados/mae_por_contexto_notebook.png) | La misma gráfica, generada al ejecutar la sección 9 del notebook. |

![MAE por contexto de evaluación](./resultados/corridas/20261204_115212/mae_por_contexto.png)

### Resultados principales

Las gráficas que respaldan estos resultados son [`mae_por_contexto.png`](./resultados/corridas/20261204_115212/mae_por_contexto.png) (MAE por ventana, gap y horizonte) y [`ultima_semana_notebook.png`](./resultados/corridas/20261204_115212/ultima_semana_notebook.png) (última semana de prueba a 1 hora).

- **Modelo a 1 hora:** el bosque aleatorio tiene el menor error en la prueba de 14 días (MAE 24.87 MW), seguido de la regresión lineal (26.26 MW). La línea base estacional da 68.92 MW. Ver [`ultima_semana_notebook.png`](./resultados/corridas/20261204_115212/ultima_semana_notebook.png).
- **Ventana de entrenamiento:** el historial completo es el mejor contexto. Con una ventana de una semana, el error del bosque aleatorio sube de 24.87 a 32.41 MW.
- **Gap:** el efecto es pequeño. A 1 hora con historial completo, el MAE cambia 0.2 MW entre gap 0 y 168 horas.
- **Horizonte:** el mejor MAE sube de 24.67 MW (1 hora) a unos 34 MW (24 horas, 48 horas y 1 semana).

---

## Avance

**Proyecto:** Evaluacion_de_pronosticos_con_Python
**Entorno:** `.venv` (Python 3.12.12, pandas 3.1.2, scikit-learn 1.9.1, numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0)
**Corrida de referencia:** `20261204_115212`

## Tareas

### Tarea A. Actividad del notebook (`02_pronostico_actividad.ipynb`)

- [x] A1. Preparación de datos y serie de demanda (secciones 1-2)
- [x] A2. Variables disponibles antes del pronóstico, sin fuga de información (sección 3)
- [x] A3. Partición cronológica: 14 días de prueba (sección 4)
- [x] A4. Línea base estacional 24 h, regresión lineal y bosque aleatorio (sección 5)
- [x] A5. Métricas MAE, RMSE y sMAPE sobre prueba (sección 6)
- [x] A6. Gráfica de la última semana del conjunto de prueba (sección 7)
- [x] A7. Validación con origen móvil, 4 pliegues, `gap=24` (sección 8)
- [x] A8. Extensión: `gap` 0, 24 y 168 (cubierta por la Tarea B)
- [x] A9. Entregable: conclusión de 148 palabras (ver abajo)

### Tarea B. Comparación de contextos de evaluación (sin entregar)

- [x] B1. Ventana de entrenamiento: 1, 2 y 3 semanas, y todo el historial como referencia
- [x] B2. Gap: 0, 24 horas y 1 semana
- [x] B3. Horizonte: 1, 24, 48 horas y 1 semana
- [x] B4. Tres modelos (línea base, regresión lineal, bosque aleatorio) en las 48 combinaciones

### Infraestructura

- [x] I1. Recopilar tareas y crear este documento
- [x] I2. Crear el entorno `.venv` e instalar dependencias
- [x] I3. Script de experimentos con registro (logging) e historial
- [x] I4. Pruebas automáticas (pytest): 15 pruebas, todas pasan
- [x] I5. Ejecución completa y reporte de resultados
- [x] I6. Notebook entregable: `02_pronostico_actividad.ipynb` con respuestas, sección 9 (grilla), conclusión y resultados ejecutados sin errores

---

## Reportes

### Reporte de la Tarea A (notebook)

**Prueba de 14 días** (h = 1 h, todo el historial, gap 0)

| Modelo | MAE (MW) | RMSE (MW) | sMAPE (%) |
|---|---:|---:|---:|
| Línea base estacional (24 h) | 68.92 | 86.01 | 6.94 |
| Regresión lineal | 26.26 | 34.67 | 2.65 |
| Bosque aleatorio | 24.87 | 32.57 | 2.50 |

**Validación con origen móvil** (4 pliegues de 7 días, gap 24 h, últimos 120 días): MAE por pliegue

| Pliegue | Bosque aleatorio | Regresión lineal | Línea base |
|---:|---:|---:|---:|
| 1 | 25.11 | 32.12 | 59.59 |
| 2 | 24.69 | 27.49 | 54.20 |
| 3 | 23.08 | 27.10 | 55.12 |
| 4 | 31.36 | 32.19 | 82.72 |
| **Promedio** | **26.06 ± 3.64** | **29.73 ± 2.81** | **62.91 ± 13.42** |

**Respuestas a las actividades**

1. *¿Algún modelo supera la línea base en MAE y RMSE?* Sí, los dos. El bosque aleatorio reduce el MAE de 68.92 a 24.87 MW y la regresión lineal lo reduce a 26.26 MW.
2. *¿La clasificación cambia con otra métrica?* No. El bosque aleatorio es primero en MAE, RMSE y sMAPE. La regresión lineal es segunda en las tres.
3. *¿Qué métrica comunicaría a un operador en MW?* El MAE, porque es el error medio en MW y se interpreta directamente. El RMSE sirve como complemento porque castiga más los errores grandes en horas pico.
4. *Errores similares en un periodo.* Los errores de los dos modelos tienen correlación de 0.76. Ambos fallan más a medianoche (hora 0: 47.6 MW la regresión lineal y 39.1 MW el bosque aleatorio) y en las horas 17 y 21. Propuesta a verificar: una variable de cambio de demanda respecto a la hora anterior, o un indicador de hora pico.
5. *Modelo con menor MAE promedio y si su ventaja aparece en todos los pliegues.* El bosque aleatorio, con 26.06 MW. Gana en los cuatro pliegues. En el pliegue 4 la ventaja sobre la regresión lineal es pequeña (31.36 frente a 32.19 MW).
6. *¿Por qué la validación cruzada aleatoria sería inadecuada?* Mezclaría observaciones futuras en el entrenamiento. Las horas contiguas están muy correlacionadas, así que el modelo vería casi duplicados de la prueba y el error saldría optimista. Además, los rezagos de un modelo de series de tiempo dependen del orden temporal.

**Extensión (gap 0, 24 y 168 h)**: ver Reporte de la Tarea B.

**Conclusión (entregable, 148 palabras)**

> Para pronosticar la demanda una hora adelante, el bosque aleatorio tiene el menor error en la prueba de 14 días (MAE 24.87 MW, RMSE 32.57 MW), seguido de la regresión lineal (26.26 MW) y muy por encima de la línea base estacional de 24 h (68.92 MW). La ventaja se mantiene en los cuatro pliegues de validación (MAE promedio 26.06 frente a 29.73 MW). El error crece con el horizonte: a 24 h el mejor MAE es 34.52 MW, a 48 h 33.94 MW y a una semana 34.45 MW, mientras la línea base llega a 40.7 MW. Usar todo el historial mejora la precisión; una ventana de una semana la empeora. El gap de una semana casi no cambia los resultados. La limitación principal es que temperatura, humedad y festivos se suponen conocidos al momento del pronóstico, con datos sintéticos y una sola prueba de 14 días.

---

### Reporte de la Tarea B (grilla de contextos)

Cada configuración se evalúa sobre las mismas 336 horas de prueba. Solo cambian el entrenamiento y el horizonte. Resultados completos en `resultados/corridas/20261204_115212/metricas.csv`. Gráfica: `resultados/corridas/20261204_115212/mae_por_contexto.png`.

**MAE (MW) del bosque aleatorio** por ventana, gap y horizonte:

| Horizonte | Gap | 1 sem | 2 sem | 3 sem | Todo |
|---|---:|---:|---:|---:|---:|
| 1 h | 0 h | 32.41 | 29.19 | 29.08 | 24.87 |
| 1 h | 24 h | 33.47 | 29.87 | 28.83 | 24.80 |
| 1 h | 168 h | 31.89 | 30.01 | 29.06 | 24.67 |
| 24 h | 0 h | 40.94 | 39.31 | 38.31 | 34.68 |
| 24 h | 24 h | 41.39 | 39.40 | 38.89 | 34.52 |
| 24 h | 168 h | 42.85 | 39.77 | 38.60 | 35.01 |
| 48 h | 0 h | 39.88 | 37.82 | 37.49 | 33.97 |
| 48 h | 24 h | 39.90 | 38.55 | 37.11 | 33.99 |
| 48 h | 168 h | 41.98 | 38.66 | 37.73 | 33.94 |
| 168 h | 0 h | 40.78 | 39.25 | 39.01 | 35.66 |
| 168 h | 24 h | 42.28 | 40.22 | 39.01 | 35.68 |
| 168 h | 168 h | 42.42 | 38.96 | 38.55 | 35.66 |

**MAE (MW) de la regresión lineal** por ventana, gap y horizonte (en negrita, las celdas donde gana al bosque aleatorio):

| Horizonte | Gap | 1 sem | 2 sem | 3 sem | Todo |
|---|---:|---:|---:|---:|---:|
| 1 h | 0 h | **28.37** | **27.96** | **27.75** | 26.26 |
| 1 h | 24 h | **28.45** | **28.01** | **27.77** | 26.26 |
| 1 h | 168 h | **29.12** | **27.87** | **28.11** | 26.26 |
| 24 h | 0 h | **40.75** | 41.48 | 40.84 | 34.92 |
| 24 h | 24 h | 41.52 | 41.13 | 41.49 | 34.91 |
| 24 h | 168 h | 43.99 | 41.19 | 42.06 | **34.90** |
| 48 h | 0 h | **39.19** | 39.60 | 39.43 | 34.25 |
| 48 h | 24 h | 40.17 | 39.60 | 39.74 | 34.25 |
| 48 h | 168 h | 42.07 | 40.14 | 40.46 | 34.25 |
| 168 h | 0 h | **39.09** | 40.12 | 39.84 | **34.45** |
| 168 h | 24 h | **41.19** | **40.44** | **40.29** | **34.45** |
| 168 h | 168 h | 42.50 | 40.51 | 40.76 | **34.45** |

La línea base estacional (24 h para h ≤ 24; 48 h para h = 48; 1 semana para h = 168) tiene MAE de 68.92 MW (h = 1 y 24), 78.19 MW (h = 48) y 40.72 MW (h = 168). No depende de la ventana ni del gap.

**Hallazgos**

- **Ventana:** el historial completo es el mejor contexto para ambos modelos en casi todos los horizontes. A 1 h, el bosque aleatorio baja de 32.41 MW (1 semana) a 24.87 MW (historial completo).
- **Gap:** el efecto es pequeño. A 1 h con historial completo, el MAE del bosque aleatorio cambia 0.2 MW entre gap 0 y 168 h. Con ventana de una semana, la regresión lineal empeora de 28.37 a 29.12 MW al pasar de gap 0 a 168 h.
- **Horizonte:** el mejor MAE sube de 24.67 MW (1 h) a unos 34 MW (24 h, 48 h y 1 semana). Con historial completo, la línea base queda unos 6 MW por encima del mejor modelo a 1 semana (40.72 frente a 34.45 MW).
- **Modelos:** con historial completo, el bosque aleatorio gana a 1 h y a 48 h. A 24 h gana con gap 0 y 24 h, y con gap 168 h gana la regresión lineal (34.90 frente a 35.01 MW). A 1 semana gana la regresión lineal (34.45 frente a 35.66 MW). Con ventana de una semana, la regresión lineal gana en 7 de 12 configuraciones. Ningún modelo gana en todos los contextos.

*Gráfica completa: `resultados/corridas/20261204_115212/mae_por_contexto.png`.*

---

### Reporte de la Infraestructura

- **Script:** `experimentos.py`. Ejecuta el notebook y la grilla en unos 10 segundos.
- **Pruebas:** `test_experimentos.py`, 15 pruebas, todas pasan. Verifican que las variables no usan demanda posterior al origen, que con h=1 coinciden con las del notebook, que el gap y la ventana se aplican bien y que la prueba es idéntica en todos los contextos.
- **Registro (logging):** cada corrida escribe `logs/<run_id>.log` con nivel DEBUG, y muestra INFO en consola.
- **Historial:** cada corrida guarda `resultados/corridas/<run_id>/` (métricas, configuración y gráficas) y agrega filas a `resultados/historial.csv`.
- **Consulta de corridas pasadas:**
  - `.venv/bin/python experimentos.py --historial` lista las corridas y el mejor resultado de cada una.
  - `.venv/bin/python experimentos.py --mostrar <run_id>` muestra las tablas de una corrida.
- **Cómo ejecutar:**
  - `.venv/bin/python experimentos.py` ejecuta todo.
  - `--tarea notebook` o `--tarea grilla` ejecuta solo una parte.
  - `.venv/bin/python -m pytest` corre las pruebas.

**Supuestos y limitaciones**

- Temperatura, humedad y festivos se toman en el momento del pronóstico, como si fueran pronósticos conocidos de antemano. Si no se conocen, hay que quitarlos de las variables.
- El gap separa solo el conjunto de entrenamiento de la prueba, como en la sección 8 del notebook. No quita datos a las variables de la prueba.
- Los datos son sintéticos. Los resultados no deben generalizarse sin validar con datos reales.
- El notebook no fue modificado. Si hay que cambiarlo, se puede hacer a partir de `experimentos.py`.

# Evaluación de clasificadores con Python

Evaluación de un clasificador de fallas de equipo con un flujo reproducible: notebook de la actividad, ejecuciones aleatorias del split con análisis estadístico, y comparación de configuraciones de hiperparámetros con validación cruzada.

## Enunciado

Ejecutar el notebook con los códigos para evaluación de modelos de clasificación y contestar las actividades del notebook.

Además:

1. Realizar **al menos 5 ejecuciones aleatorias distintas** del random split y hacer un **análisis estadístico** de las ejecuciones. Reportar las métricas y las gráficas de cada ejecución individual y las consolidadas (todas las ejecuciones juntas).
2. **Manipular los parámetros** de los dos clasificadores y evaluarlos con **validación cruzada**, manteniendo el mismo split y la misma semilla para construir los pliegues. Discutir la diferencia entre **al menos 3 configuraciones distintas** de Random Forest y de Regresión Logística.

## Archivos

| Archivo | Descripción |
|---|---|
| [`01_clasificacion_actividad.ipynb`](./01_clasificacion_actividad.ipynb) | Notebook con las actividades 1 a 8, sus respuestas, las ejecuciones aleatorias (sección 9), las configuraciones con validación cruzada (sección 10) y la conclusión. |
| [`experimentos.py`](./experimentos.py) | Funciones de las ejecuciones aleatorias, el análisis estadístico, las configuraciones de validación cruzada y las gráficas. |
| [`test_experimentos.py`](./test_experimentos.py) | 9 pruebas automáticas de métricas, particiones, configuraciones y estadística. |
| [`equipment_fault_classification.csv`](./equipment_fault_classification.csv) | Datos: 3 200 registros de equipos, 2023-01 a 2025-03. |
| [`resultados/`](./resultados/) | Índice de resultados (ver abajo). |

## Cómo ejecutar

```bash
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn matplotlib scipy pytest nbformat nbclient ipykernel
.venv/bin/python -m pytest -q                              # 9 pruebas
.venv/bin/python experimentos.py                           # ejecuciones y configuraciones
.venv/bin/python experimentos.py --historial               # corridas pasadas
.venv/bin/python experimentos.py --mostrar <run_id>        # detalle de una corrida
```

## Datos

- 3 200 registros, 8 plantas, 3 turnos, sin valores faltantes ni duplicados.
- Variable objetivo: `fault_within_24h` (1 = falla en las siguientes 24 horas).
- Prevalencia: 12.7 % (406 positivos, 2 794 negativos).
- Variables usadas: 9 variables de sensores y operación. Se excluyen `record_id`, `timestamp`, `plant_id` y `shift`.

## Diseño

- **Split de prueba:** estratificado, 75 % entrenamiento y 25 % prueba. Ejecuciones con semillas `2026` a `2035` (10 particiones). La semilla 2026 es la del notebook.
- **Modelos:** línea base (`DummyClassifier`, clase más frecuente), regresión logística con escalamiento y `class_weight="balanced"`, y bosque aleatorio con `n_estimators=250`, `min_samples_leaf=4` y `class_weight="balanced"`.
- **Métricas:** accuracy, balanced accuracy, precisión, recall, F1 (umbral 0.50), ROC AUC y average precision. La métrica principal es **average precision**, porque la clase positiva es minoritaria. El recall es la métrica operativa para elegir el umbral.
- **Análisis estadístico:** media, desviación estándar e intervalo de confianza de 95 % (t de Student) por modelo y métrica. Comparación pareada entre modelos por semilla, con prueba t pareada y Wilcoxon.
- **Validación cruzada (sección 10):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)` para todas las configuraciones. Es el mismo objeto de validación y la misma semilla en todos los casos.
- **Configuraciones:**
  - Random Forest (5): `min_samples_leaf` ∈ {1, 4, 10} sin límite de profundidad, y `min_samples_leaf` ∈ {4, 10} con `max_depth=5`.
  - Regresión logística (4): `C` ∈ {0.01, 0.1, 1, 10}.

## Plan de trabajo

- [x] **P1.** Renombrar la carpeta de la tarea y preparar la estructura.
- [x] **P2.** Crear el entorno `.venv` (Python 3.12.12) e instalar dependencias.
- [x] **P3.** Escribir `experimentos.py`: ejecuciones aleatorias, gráficas, análisis estadístico, configuraciones con validación cruzada, registro e historial.
- [x] **P4.** Pruebas automáticas (pytest): 9 pruebas, todas pasan.
- [x] **P5.** Ejecutar pruebas y experimentos completos.
- [x] **P6.** Notebook entregable: celdas originales conservadas, respuestas, secciones 9 y 10, y conclusión. Ejecutado sin errores.
- [x] **P7.** Completar este README con resultados, discusión y conclusión.
- [x] **P8.** Copiar la tarea al repositorio y hacer commit (sin push).

## Resultados

### Actividad del notebook (partición semilla 2026)

| Modelo | Accuracy | Recall | Precisión | F1 | ROC AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Línea base | 0.872 | 0.000 | 0.000 | 0.000 | 0.500 | 0.128 |
| Regresión logística | 0.754 | **0.725** | 0.305 | 0.429 | **0.809** | **0.414** |
| Bosque aleatorio | 0.830 | 0.441 | **0.363** | 0.398 | 0.787 | 0.394 |

Umbral para la regresión logística (decisión elegida **0.35**: recall 87.3 %, precisión 22.5 %, 396 alertas):

| Umbral | Precisión | Recall | F1 | Alertas |
|---:|---:|---:|---:|---:|
| 0.20 | 0.172 | 0.971 | 0.292 | 577 |
| 0.35 | 0.225 | 0.873 | 0.357 | 396 |
| 0.50 | 0.305 | 0.725 | 0.429 | 243 |
| 0.65 | 0.374 | 0.510 | 0.432 | 139 |
| 0.80 | 0.523 | 0.225 | 0.315 | 44 |

### Ejecuciones aleatorias del split (10 semillas)

| Modelo | Average precision | ROC AUC | Recall | Precisión |
|---|---|---|---|---|
| Línea base | 0.128 | 0.500 | 0.000 | 0.000 |
| Regresión logística | **0.430 ± 0.044** (IC 95 %: 0.398 a 0.461) | **0.796 ± 0.018** (0.782 a 0.809) | **0.708 ± 0.039** (0.680 a 0.736) | 0.286 |
| Bosque aleatorio | 0.373 ± 0.041 (0.344 a 0.402) | 0.772 ± 0.023 (0.756 a 0.788) | 0.494 ± 0.050 (0.459 a 0.530) | **0.359** |

Pruebas pareadas por semilla (diferencia = bosque aleatorio menos regresión logística):

| Métrica | Diferencia media | Gana en | p (t pareada) | p (Wilcoxon) |
|---|---:|---:|---:|---:|
| Average precision | −0.056 | 0 de 10 | 2.3e-5 | 0.002 |
| ROC AUC | −0.024 | 0 de 10 | 5.1e-5 | 0.002 |
| Recall | −0.214 | 0 de 10 | 1.3e-8 | 0.002 |
| Precisión | +0.074 | 10 de 10 | 1.6e-6 | 0.002 |
| F1 | +0.008 | 7 de 10 | 0.29 | 0.32 |

En la columna "Gana en", se cuenta en cuántas ejecuciones el bosque aleatorio supera a la regresión logística.

Gráficas: [`semilla_2026.png`](./resultados/notebook/ejecuciones/semilla_2026.png) (ejemplo de una ejecución individual; hay una gráfica por semilla en la misma carpeta), [`consolidado_curvas.png`](./resultados/notebook/consolidado_curvas.png) (ROC y precisión-recall de las 10 ejecuciones juntas) y [`consolidado_metricas.png`](./resultados/notebook/consolidado_metricas.png) (distribución de las métricas por modelo).

### Configuraciones con validación cruzada (5 pliegues, semilla 2026)

| Familia | Configuración | Average precision | ROC AUC |
|---|---|---:|---:|
| Bosque aleatorio | hojas = 1, sin límite de profundidad | 0.370 ± 0.059 | 0.770 |
| Bosque aleatorio | hojas = 4, sin límite (notebook) | 0.390 ± 0.056 | 0.779 |
| Bosque aleatorio | hojas = 10, sin límite | 0.396 ± 0.059 | 0.786 |
| Bosque aleatorio | hojas = 4, profundidad = 5 | 0.395 ± 0.054 | 0.786 |
| Bosque aleatorio | hojas = 10, profundidad = 5 | 0.393 ± 0.053 | 0.786 |
| Regresión logística | C = 0.01 | 0.449 ± 0.047 | 0.806 |
| Regresión logística | C = 0.1 | 0.449 ± 0.046 | 0.805 |
| Regresión logística | C = 1 (notebook) | 0.449 ± 0.045 | 0.805 |
| Regresión logística | C = 10 | 0.449 ± 0.045 | 0.805 |

Comparación de cada configuración contra la del notebook de su familia, por pliegue:

| Configuración | Métrica | Diferencia media | Mejor en pliegues | p (t pareada) |
|---|---|---:|---:|---:|
| RF hojas = 1 | Average precision | −0.020 | 0 de 5 | 0.024 |
| RF hojas = 10 | Average precision | +0.006 | 4 de 5 | 0.067 |
| RF hojas = 10 | ROC AUC | +0.007 | 5 de 5 | 0.008 |
| RF hojas = 4, profundidad = 5 | ROC AUC | +0.006 | 5 de 5 | 0.035 |
| LR C = 0.01 | Average precision | −0.001 | 2 de 5 | 0.82 |
| LR C = 0.1 | Average precision | −0.000 | 2 de 5 | 0.95 |
| LR C = 10 | Average precision | −0.000 | 1 de 5 | 0.045 |

En "Mejor en pliegues" se cuenta en cuántos pliegues la configuración supera a la del notebook. Para la regresión logística, la diferencia con C = 10 es de 0.0002, sin relevancia práctica aunque la prueba la marque como significativa.

Gráfica: [`configuraciones_cv.png`](./resultados/notebook/configuraciones_cv.png).

## Discusión

- **La regresión logística es el mejor modelo para este problema.** Gana en las 10 ejecuciones aleatorias y en los 5 pliegues de validación cruzada, en average precision y ROC AUC. Su recall es mucho mayor (0.71 frente a 0.49), que es lo que importa para anticipar fallas.
- **El bosque aleatorio es más preciso**, con 0.36 frente a 0.29, pero deja más fallas sin detectar (57 falsos negativos frente a 28 en la partición del notebook).
- **El umbral es una decisión operativa.** Bajarlo a 0.35 da recall de 87 % a costa de 396 alertas, con precisión de 22.5 %. El F1 no sirve para elegirlo, porque no refleja el costo de una falla no detectada.
- **Random Forest es sensible a sus hiperparámetros.** Hojas de una muestra sobreajustan y empeoran la average precision. Hojas de 10 muestras mejoran un poco el ROC AUC. Limitar la profundidad no cambia el resultado de forma clara.
- **La regresión logística es casi insensible a `C`.** Con 9 variables estandarizadas, la penalización tiene poco efecto en el rango probado.
- **La familia del modelo importa más que el ajuste fino.** La peor configuración de regresión logística (0.449) supera a la mejor de Random Forest (0.396).

## Limitaciones

- Las gráficas y las pruebas de la sección 10 usan 5 pliegues. Con tan pocos pliegues, la potencia de las pruebas es baja, y no se corrigen las comparaciones múltiples. Los resultados son evidencia de tendencia, no una prueba definitiva.
- El split aleatorio ignora el orden temporal (los registros van de 2023 a 2025) y trata los registros como independientes. Si un mismo equipo aparece en entrenamiento y en prueba, el desempeño puede estar sobreestimado.
- Los datos son sintéticos, como indica el enunciado del notebook. Los resultados no deben generalizarse sin validarlos con datos reales.

## Conclusión

La población son 3 200 registros de equipos de ocho plantas, de enero de 2023 a marzo de 2025, y la unidad independiente es el registro. La métrica principal es average precision, porque la falla es minoritaria (12.7 %), y el recall es la métrica operativa al elegir el umbral. La regresión logística supera al bosque aleatorio en las 10 ejecuciones (AP 0.430 ± 0.044 frente a 0.373 ± 0.041) y en los 5 pliegues de validación cruzada, con una diferencia media de 0.059. El bosque aleatorio es más preciso, pero detecta menos fallas (recall 0.49 frente a 0.71). Con la regresión logística y umbral 0.35, el recall llega a 87 %, con 396 alertas. La limitación principal es que el split aleatorio ignora el orden temporal y trata los registros como independientes, lo que puede sobreestimar el desempeño si un mismo equipo aparece en entrenamiento y en prueba.

## Índice de resultados

Las ejecuciones del notebook están en `resultados/notebook/`. Las de la corrida por consola están en `resultados/corridas/<run_id>/`.

| Resultado | Ruta |
|---|---|
| Historial de todas las corridas | [`resultados/historial.csv`](./resultados/historial.csv) |
| Gráficas del notebook (ejecuciones y configuraciones) | [`resultados/notebook/`](./resultados/notebook/) |
| Corrida por consola: métricas por ejecución | [`metricas_ejecuciones.csv`](./resultados/corridas/20261204_122734/metricas_ejecuciones.csv) |
| Corrida por consola: resumen estadístico | [`resumen_estadistico.csv`](./resultados/corridas/20261204_122734/resumen_estadistico.csv) |
| Corrida por consola: pruebas pareadas | [`pruebas_pareadas.csv`](./resultados/corridas/20261204_122734/pruebas_pareadas.csv) |
| Corrida por consola: resumen de validación cruzada | [`configuraciones_cv_resumen.csv`](./resultados/corridas/20261204_122734/configuraciones_cv_resumen.csv) |
| Corrida por consola: resultados por pliegue | [`configuraciones_cv_pliegues.csv`](./resultados/corridas/20261204_122734/configuraciones_cv_pliegues.csv) |
| Corrida por consola: pruebas de configuraciones | [`configuraciones_cv_pruebas.csv`](./resultados/corridas/20261204_122734/configuraciones_cv_pruebas.csv) |
| Corrida por consola: configuración y versiones | [`config.json`](./resultados/corridas/20261204_122734/config.json) |

# Estadística aplicada al diseño de experimentos

Repositorio de tareas del curso.

## Tareas

- [Evaluacion_de_pronosticos_con_Python](./Evaluacion_de_pronosticos_con_Python/)

## Cómo ejecutar la tarea de pronósticos

```bash
cd "Evaluacion_de_pronosticos_con_Python"
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn matplotlib pytest nbformat nbclient ipykernel
.venv/bin/python -m pytest -q
.venv/bin/python experimentos.py
```

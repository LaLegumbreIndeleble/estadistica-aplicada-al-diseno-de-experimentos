# Estadística aplicada al diseño de experimentos

Repositorio de tareas del curso.

## Tareas

- [Evaluación de pronósticos con Python](./Evaluación%20de%20pronósticos%20con%20Python/) — entrega 12 nov.

## Cómo ejecutar la tarea de pronósticos

```bash
cd "Evaluación de pronósticos con Python"
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn matplotlib pytest nbformat nbclient ipykernel
.venv/bin/python -m pytest -q
.venv/bin/python experimentos.py
```

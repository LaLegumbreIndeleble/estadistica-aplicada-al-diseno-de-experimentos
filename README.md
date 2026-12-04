# Estadística aplicada al diseño de experimentos

Repositorio de tareas del curso.

## Tareas

- [Evaluación_de_pronósticos_con_Python](./Evaluación_de_pronósticos_con_Python/)

## Cómo ejecutar la tarea de pronósticos

```bash
cd "Evaluación_de_pronósticos_con_Python"
python3 -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn matplotlib pytest nbformat nbclient ipykernel
.venv/bin/python -m pytest -q
.venv/bin/python experimentos.py
```

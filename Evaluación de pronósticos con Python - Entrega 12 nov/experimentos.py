"""Experimentos de evaluación de pronósticos de demanda eléctrica horaria.

Ejecuta:
  1. La actividad del notebook (02_pronostico_actividad.ipynb): prueba de 14 días,
     gráfica de la última semana y validación con origen móvil.
  2. La grilla de contextos de evaluación: ventana de entrenamiento, gap y horizonte.

Cada corrida guarda sus resultados en resultados/corridas/<run_id>/, registra una
línea por modelo en resultados/historial.csv y escribe un log en logs/<run_id>.log.

Uso (desde la carpeta del proyecto, con .venv activado o usando su Python):
    .venv/bin/python experimentos.py                    # notebook + grilla
    .venv/bin/python experimentos.py --tarea notebook   # solo notebook
    .venv/bin/python experimentos.py --tarea grilla     # solo grilla
    .venv/bin/python experimentos.py --historial        # resumen de corridas pasadas
    .venv/bin/python experimentos.py --mostrar <run_id> # detalle de una corrida
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.metrics import mean_absolute_error, root_mean_squared_error  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DATA_FILENAME = "hourly_energy_demand.csv"
RESULTS_DIR = BASE_DIR / "resultados"
RUNS_DIR = RESULTS_DIR / "corridas"
HISTORY_PATH = RESULTS_DIR / "historial.csv"
LOG_DIR = BASE_DIR / "logs"

RANDOM_STATE = 2026
TEST_HOURS = 24 * 14  # 14 días de prueba, igual que el notebook

# Contextos de evaluación de la grilla
WINDOWS_WEEKS: list[int | None] = [1, 2, 3, None]  # None = todo el historial
GAPS_HOURS = [0, 24, 168]
HORIZONS_HOURS = [1, 24, 48, 168]

FEATURES = [
    "temperature_c",
    "humidity_pct",
    "holiday",
    "last_obs",
    "same_hour_lag",
    "weekly_lag",
    "rolling_mean_24",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]
BASELINE = "Línea base estacional"
MODEL_NAMES = [BASELINE, "Regresión lineal", "Bosque aleatorio"]

logger = logging.getLogger("experimentos")


# ---------------------------------------------------------------------------
# Registro (logging)
# ---------------------------------------------------------------------------
def setup_logging(run_id: str) -> Path:
    """Configura consola (INFO) y archivo (DEBUG) para una corrida."""
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"{run_id}.log"

    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    return log_path


# ---------------------------------------------------------------------------
# Datos y variables
# ---------------------------------------------------------------------------
def find_data_file() -> Path:
    candidates = [
        BASE_DIR / DATA_FILENAME,
        BASE_DIR / "data" / DATA_FILENAME,
        BASE_DIR.parent / "data" / DATA_FILENAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No se encontró {DATA_FILENAME} en: {[str(c) for c in candidates]}")


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    steps = df["timestamp"].diff().dropna().unique()
    if len(steps) != 1 or steps[0] != pd.Timedelta(hours=1):
        raise ValueError("La serie debe ser horaria, continua y sin duplicados.")
    if df[["demand_mw", "temperature_c", "humidity_pct", "holiday"]].isna().any().any():
        raise ValueError("Hay valores faltantes en las columnas usadas.")
    return df


def build_samples(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Construye una fila por hora objetivo t con datos disponibles hasta el origen c = t - horizon.

    Con horizon = 1 las variables coinciden con las del notebook:
    last_obs = lag_1, same_hour_lag = lag_24, weekly_lag = lag_168,
    rolling_mean_24 = rolling_mean_24.
    """
    y = df["demand_mw"]
    same_hour = 24 * int(np.ceil(horizon / 24))  # misma hora, último día disponible
    weekly = 168 * int(np.ceil(horizon / 168))  # misma hora y día, última semana disponible
    ts = df["timestamp"]

    out = pd.DataFrame(
        {
            "timestamp": ts,
            "demand_mw": y,
            "temperature_c": df["temperature_c"],  # supuesto: pronóstico meteorológico conocido
            "humidity_pct": df["humidity_pct"],
            "holiday": df["holiday"],
            "last_obs": y.shift(horizon),
            "same_hour_lag": y.shift(same_hour),
            "weekly_lag": y.shift(weekly),
            "rolling_mean_24": y.shift(horizon).rolling(24).mean(),
            "hour_sin": np.sin(2 * np.pi * ts.dt.hour / 24),
            "hour_cos": np.cos(2 * np.pi * ts.dt.hour / 24),
            "dow_sin": np.sin(2 * np.pi * ts.dt.day_of_week / 7),
            "dow_cos": np.cos(2 * np.pi * ts.dt.day_of_week / 7),
        }
    )
    out = out.dropna(subset=FEATURES + ["demand_mw"]).reset_index(drop=True)
    out["horizonte_horas"] = horizon
    return out


# ---------------------------------------------------------------------------
# Contextos, métricas y modelos
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Contexto:
    ventana_semanas: int | None
    gap_horas: int
    horizonte_horas: int

    @property
    def ventana_etiqueta(self) -> str:
        return "todo" if self.ventana_semanas is None else f"{self.ventana_semanas} sem"


def split_for_context(samples: pd.DataFrame, ctx: Contexto) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prueba fija de 14 días. El entrenamiento termina `gap` horas antes de la prueba."""
    test_start = samples["timestamp"].max() - pd.Timedelta(hours=TEST_HOURS - 1)
    cutoff = test_start - pd.Timedelta(hours=1 + ctx.gap_horas)

    test = samples[samples["timestamp"] >= test_start]
    train = samples[samples["timestamp"] <= cutoff]
    if ctx.ventana_semanas is not None:
        window_start = cutoff - pd.Timedelta(hours=168 * ctx.ventana_semanas - 1)
        train = train[train["timestamp"] >= window_start]
    if train.empty:
        raise ValueError(f"Entrenamiento vacío para {ctx}")
    return train, test


def smape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denominator = np.abs(y_true) + np.abs(y_pred)
    terms = np.where(denominator == 0, 0, 2 * np.abs(y_true - y_pred) / denominator)
    return float(100 * np.mean(terms))


def forecast_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE_MW": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_MW": float(root_mean_squared_error(y_true, y_pred)),
        "sMAPE_pct": smape(y_true, y_pred),
    }


def make_models() -> dict[str, object]:
    return {
        "Regresión lineal": make_pipeline(StandardScaler(), LinearRegression()),
        "Bosque aleatorio": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def run_context(samples: pd.DataFrame, ctx: Contexto) -> tuple[list[dict], pd.DataFrame, dict]:
    train, test = split_for_context(samples, ctx)
    X_train, y_train = train[FEATURES], train["demand_mw"]
    X_test, y_test = test[FEATURES], test["demand_mw"]

    predictions = {BASELINE: test["same_hour_lag"].to_numpy()}
    for name, model in make_models().items():
        predictions[name] = clone(model).fit(X_train, y_train).predict(X_test)

    rows = []
    for name in MODEL_NAMES:
        rows.append(
            {
                "experimento": "",
                "ventana": ctx.ventana_etiqueta,
                "gap_horas": ctx.gap_horas,
                "horizonte_horas": ctx.horizonte_horas,
                "modelo": name,
                **forecast_metrics(y_test, predictions[name]),
                "n_train": len(train),
                "n_test": len(test),
                "inicio_entrenamiento": train["timestamp"].min(),
                "fin_entrenamiento": train["timestamp"].max(),
                "inicio_prueba": test["timestamp"].min(),
                "fin_prueba": test["timestamp"].max(),
            }
        )
    return rows, test, predictions


# ---------------------------------------------------------------------------
# Tareas
# ---------------------------------------------------------------------------
def run_notebook(df: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    logger.info("[Notebook] Prueba de 14 días, entrenamiento con todo el historial, gap 0, h=1")
    samples = build_samples(df, horizon=1)
    rows, test, predictions = run_context(samples, Contexto(None, 0, 1))
    table = pd.DataFrame(rows)
    logger.info("\n%s", table[["modelo", "MAE_MW", "RMSE_MW", "sMAPE_pct"]].round(2).to_string(index=False))

    plot_last_week(test, predictions, run_dir / "ultima_semana_notebook.png")
    logger.info("Gráfica guardada: %s", run_dir / "ultima_semana_notebook.png")

    cv_rows = run_cv_notebook(samples)
    cv_table = pd.DataFrame(cv_rows)
    logger.info(
        "[Notebook] Validación con origen móvil (4 pliegues, gap=24) — MAE por pliegue:\n%s",
        cv_table.pivot(index="pliegue", columns="modelo", values="MAE_MW").round(2).to_string(),
    )

    table["experimento"] = "notebook"
    cv_table["experimento"] = "validacion_cruzada"
    return pd.concat([table, cv_table], ignore_index=True)


def run_cv_notebook(samples: pd.DataFrame) -> list[dict]:
    """Replica la sección 8 del notebook: últimos 120 días, TimeSeriesSplit(4, 7 días, gap 24 h)."""
    cv_data = samples.tail(24 * 120).reset_index(drop=True)
    X, y = cv_data[FEATURES], cv_data["demand_mw"]
    splitter = TimeSeriesSplit(n_splits=4, test_size=24 * 7, gap=24)

    rows = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
        y_test = y.iloc[test_idx]
        base = {
            "experimento": "validacion_cruzada",
            "pliegue": fold,
            "ventana": "previa al pliegue",
            "gap_horas": 24,
            "horizonte_horas": 1,
            "n_train": len(train_idx),
            "n_test": len(test_idx),
            "inicio_prueba": cv_data["timestamp"].iloc[test_idx[0]],
            "fin_prueba": cv_data["timestamp"].iloc[test_idx[-1]],
        }
        preds = {BASELINE: X.iloc[test_idx]["same_hour_lag"].to_numpy()}
        for name, model in make_models().items():
            preds[name] = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx]).predict(X.iloc[test_idx])
        for name in MODEL_NAMES:
            rows.append({**base, "modelo": name, **forecast_metrics(y_test, preds[name])})
        logger.debug("Pliegue %d listo: %d entrenamiento, %d prueba", fold, len(train_idx), len(test_idx))
    return rows


def run_grid(df: pd.DataFrame) -> pd.DataFrame:
    total = len(HORIZONS_HOURS) * len(WINDOWS_WEEKS) * len(GAPS_HOURS)
    logger.info("[Grilla] %d configuraciones x %d modelos", total, len(MODEL_NAMES))

    rows: list[dict] = []
    done = 0
    for horizon in HORIZONS_HOURS:
        samples = build_samples(df, horizon)
        for weeks in WINDOWS_WEEKS:
            for gap in GAPS_HOURS:
                done += 1
                started = time.perf_counter()
                ctx = Contexto(weeks, gap, horizon)
                try:
                    config_rows, _, _ = run_context(samples, ctx)
                except Exception:
                    logger.exception("Error en configuración %s", asdict(ctx))
                    continue
                for r in config_rows:
                    r["experimento"] = "grilla"
                rows.extend(config_rows)
                best = min(config_rows, key=lambda r: r["MAE_MW"])
                logger.info(
                    "[%2d/%d] h=%3dh gap=%3dh ventana=%-5s | mejor: %-22s MAE=%.2f | %.1fs",
                    done,
                    total,
                    horizon,
                    gap,
                    ctx.ventana_etiqueta,
                    best["modelo"],
                    best["MAE_MW"],
                    time.perf_counter() - started,
                )
    return pd.DataFrame(rows)


def plot_last_week(test: pd.DataFrame, predictions: dict, path: Path) -> None:
    last = test.tail(24 * 7)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(last["timestamp"], last["demand_mw"], label="Observado", color="#102A43", linewidth=2)
    for name in MODEL_NAMES:
        ax.plot(last["timestamp"], predictions[name][-len(last):], label=name, alpha=0.8)
    ax.set_ylabel("Demanda (MW)")
    ax.set_title("Última semana del conjunto de prueba (h = 1 h)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_grid(metrics: pd.DataFrame, path: Path) -> None:
    grid = metrics[metrics["experimento"] == "grilla"]
    labels = ["1 sem", "2 sem", "3 sem", "todo"]
    fig, axes = plt.subplots(
        len(GAPS_HOURS), len(HORIZONS_HOURS), figsize=(4 * len(HORIZONS_HOURS), 3.2 * len(GAPS_HOURS)),
        sharey=True, squeeze=False,
    )
    for i, gap in enumerate(GAPS_HOURS):
        for j, horizon in enumerate(HORIZONS_HOURS):
            ax = axes[i][j]
            sub = grid[(grid["gap_horas"] == gap) & (grid["horizonte_horas"] == horizon)]
            for name in MODEL_NAMES:
                s = sub[sub["modelo"] == name].set_index("ventana")["MAE_MW"].reindex(labels)
                ax.plot(labels, s.values, marker="o", label=name)
            ax.set_title(f"h={horizon} h, gap={gap} h", fontsize=10)
            ax.grid(alpha=0.2)
            if j == 0:
                ax.set_ylabel("MAE (MW)")
            if i == len(GAPS_HOURS) - 1:
                ax.set_xlabel("Ventana de entrenamiento")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("MAE por contexto de evaluación (prueba de 14 días)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Persistencia e historial
# ---------------------------------------------------------------------------
def save_run(run_id: str, config: dict, metrics: pd.DataFrame) -> Path:
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics = metrics.copy()
    metrics.insert(0, "run_id", run_id)
    metrics.insert(1, "fecha", config["fecha"])
    metrics.to_csv(run_dir / "metricas.csv", index=False)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    history = pd.concat([pd.read_csv(HISTORY_PATH), metrics], ignore_index=True) if HISTORY_PATH.exists() else metrics
    RESULTS_DIR.mkdir(exist_ok=True)
    history.to_csv(HISTORY_PATH, index=False)
    return run_dir


def show_history() -> None:
    if not HISTORY_PATH.exists():
        print("Aún no hay corridas registradas.")
        return
    h = pd.read_csv(HISTORY_PATH)
    summary = h.groupby("run_id").agg(
        fecha=("fecha", "first"),
        experimentos=("experimento", lambda s: ", ".join(sorted(s.unique()))),
        filas=("modelo", "size"),
    )
    print(summary.to_string())

    grid = h[h["experimento"] == "grilla"]
    if not grid.empty:
        print("\nMejor resultado de grilla por corrida (MAE mínimo):")
        for run_id, sub in grid.groupby("run_id"):
            best = sub.loc[sub["MAE_MW"].idxmin()]
            print(
                f"  {run_id}: {best['modelo']} | h={int(best['horizonte_horas'])} h, "
                f"gap={int(best['gap_horas'])} h, ventana={best['ventana']} | MAE={best['MAE_MW']:.2f}"
            )


def show_run(run_id: str) -> None:
    path = RUNS_DIR / run_id / "metricas.csv"
    if not path.exists():
        print(f"No existe la corrida {run_id}. Use --historial para ver las disponibles.")
        return
    m = pd.read_csv(path)
    print(f"Corrida {run_id} ({m['fecha'].iloc[0]})\n")
    nb = m[m["experimento"] == "notebook"]
    if not nb.empty:
        print("Notebook: prueba de 14 días (h=1, gap 0, todo el historial)")
        print(nb[["modelo", "MAE_MW", "RMSE_MW", "sMAPE_pct"]].round(2).to_string(index=False), "\n")
    cv = m[m["experimento"] == "validacion_cruzada"]
    if not cv.empty:
        print("Validación cruzada: MAE por pliegue")
        cv_table = cv.assign(pliegue=cv["pliegue"].astype(int))
        print(cv_table.pivot(index="pliegue", columns="modelo", values="MAE_MW").round(2).to_string(), "\n")
    grid = m[m["experimento"] == "grilla"]
    if not grid.empty:
        print("Grilla: MAE por contexto")
        pivot = grid.pivot_table(index=["horizonte_horas", "gap_horas", "ventana"], columns="modelo", values="MAE_MW")
        print(pivot.round(2).to_string())


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experimentos de evaluación de pronósticos.")
    parser.add_argument("--tarea", choices=["notebook", "grilla", "todo"], default="todo")
    parser.add_argument("--historial", action="store_true", help="Muestra las corridas pasadas.")
    parser.add_argument("--mostrar", metavar="RUN_ID", help="Muestra los resultados de una corrida.")
    args = parser.parse_args(argv)

    if args.historial:
        show_history()
        return 0
    if args.mostrar:
        show_run(args.mostrar)
        return 0

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = setup_logging(run_id)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "run_id": run_id,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "tarea": args.tarea,
        "prueba_horas": TEST_HOURS,
        "ventanas_semanas": [w for w in WINDOWS_WEEKS],
        "gaps_horas": GAPS_HOURS,
        "horizontes_horas": HORIZONS_HOURS,
        "variables": FEATURES,
        "random_state": RANDOM_STATE,
        "python": sys.version.split()[0],
        "plataforma": platform.platform(),
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "log": str(log_path),
    }
    logger.info("Corrida %s | tarea=%s | log=%s", run_id, args.tarea, log_path)

    started = time.perf_counter()
    try:
        data_path = find_data_file()
        df = load_data(data_path)
        config["datos"] = str(data_path)
        logger.info("Datos: %s (%d observaciones, %s a %s)", data_path.name, len(df),
                    df["timestamp"].min(), df["timestamp"].max())

        frames = []
        if args.tarea in ("notebook", "todo"):
            frames.append(run_notebook(df, run_dir))
        if args.tarea in ("grilla", "todo"):
            grid = run_grid(df)
            frames.append(grid)
            plot_grid(grid, run_dir / "mae_por_contexto.png")
            logger.info("Gráfica de grilla guardada: %s", run_dir / "mae_por_contexto.png")
        metrics = pd.concat(frames, ignore_index=True)
    except Exception:
        logger.exception("La corrida %s falló", run_id)
        return 1

    config["duracion_segundos"] = round(time.perf_counter() - started, 1)
    save_run(run_id, config, metrics)
    logger.info("Resultados guardados en %s (%d filas, %.1fs)", run_dir, len(metrics), config["duracion_segundos"])
    logger.info("Historial actualizado: %s", HISTORY_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())

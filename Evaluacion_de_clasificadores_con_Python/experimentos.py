"""Experimentos de evaluación de clasificadores de fallas de equipo.

Ejecuta:
  1. Ejecuciones aleatorias del split estratificado (10 semillas), con métricas,
     gráficas individuales, gráficas consolidadas y análisis estadístico.
  2. Configuraciones de hiperparámetros para Random Forest y Regresión Logística,
     evaluadas con validación cruzada de 5 pliegues y la misma semilla.

Cada corrida guarda sus resultados en resultados/corridas/<run_id>/, agrega filas
a resultados/historial.csv y escribe un log en logs/<run_id>.log.

Uso (desde la carpeta de la tarea):
    .venv/bin/python experimentos.py                      # todo
    .venv/bin/python experimentos.py --tarea ejecuciones  # solo ejecuciones aleatorias
    .venv/bin/python experimentos.py --tarea configuraciones
    .venv/bin/python experimentos.py --historial
    .venv/bin/python experimentos.py --mostrar <run_id>
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILENAME = "equipment_fault_classification.csv"
RESULTS_DIR = BASE_DIR / "resultados"
RUNS_DIR = RESULTS_DIR / "corridas"
HISTORY_PATH = RESULTS_DIR / "historial.csv"
LOG_DIR = BASE_DIR / "logs"

TARGET = "fault_within_24h"
FEATURES = [
    "machine_age_years",
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "throughput_units_h",
    "maintenance_days_ago",
    "operator_experience_years",
    "ambient_humidity_pct",
    "sensor_drift",
]
RANDOM_STATE = 2026
TEST_SIZE = 0.25
THRESHOLD = 0.50
RUN_SEEDS = list(range(2026, 2036))  # 10 ejecuciones aleatorias distintas
CV_SPLITS = 5

BASELINE = "Línea base"
LOGREG = "Regresión logística"
FOREST = "Bosque aleatorio"
MODEL_NAMES = [BASELINE, LOGREG, FOREST]
COLORS = {BASELINE: "#8C8C8C", LOGREG: "#1F77B4", FOREST: "#D62728"}
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
CV_METRICS = ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]

logger = logging.getLogger("clasificadores")


# ---------------------------------------------------------------------------
# Registro (logging)
# ---------------------------------------------------------------------------
def setup_logging(run_id: str) -> Path:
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
# Datos y modelos
# ---------------------------------------------------------------------------
def find_data_file() -> Path:
    candidates = [BASE_DIR / DATA_FILENAME, BASE_DIR / "data" / DATA_FILENAME, BASE_DIR.parent / "data" / DATA_FILENAME]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No se encontró {DATA_FILENAME} en: {[str(c) for c in candidates]}")


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Hay valores faltantes en las variables usadas.")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("La variable objetivo debe ser binaria (0/1).")
    return df


def make_models() -> dict[str, object]:
    """Modelos del notebook, con los mismos parámetros."""
    return {
        BASELINE: DummyClassifier(strategy="prior"),
        LOGREG: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        ),
        FOREST: RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def split_data(df: pd.DataFrame, seed: int):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


def classification_metrics(name: str, model, X_eval, y_eval, threshold: float = THRESHOLD) -> dict:
    probability = model.predict_proba(X_eval)[:, 1]
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_eval, prediction, labels=[0, 1]).ravel()
    return {
        "modelo": name,
        "accuracy": accuracy_score(y_eval, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_eval, prediction),
        "precision": precision_score(y_eval, prediction, zero_division=0),
        "recall": recall_score(y_eval, prediction, zero_division=0),
        "f1": f1_score(y_eval, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_eval, probability),
        "average_precision": average_precision_score(y_eval, probability),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


# ---------------------------------------------------------------------------
# Estadística
# ---------------------------------------------------------------------------
def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Media, desviación, IC 95 % (t de Student) por modelo y métrica."""
    rows = []
    for name in MODEL_NAMES:
        sub = metrics[metrics["modelo"] == name]
        for metric in METRICS:
            values = sub[metric].to_numpy(dtype=float)
            n = len(values)
            mean = values.mean()
            std = values.std(ddof=1)
            half = stats.t.ppf(0.975, n - 1) * std / np.sqrt(n)
            rows.append({
                "modelo": name, "metrica": metric, "n": n, "media": mean, "desv_std": std,
                "ic95_inf": mean - half, "ic95_sup": mean + half,
                "minimo": values.min(), "maximo": values.max(),
            })
    return pd.DataFrame(rows)


def paired_tests(metrics: pd.DataFrame, metric_names=METRICS) -> pd.DataFrame:
    """Compara modelos pareados por semilla (misma partición)."""
    pairs = [(FOREST, LOGREG), (FOREST, BASELINE), (LOGREG, BASELINE)]
    rows = []
    for a, b in pairs:
        for metric in metric_names:
            wide = metrics.pivot(index="semilla", columns="modelo", values=metric)
            diff = wide[a] - wide[b]
            t_p = stats.ttest_rel(wide[a], wide[b]).pvalue
            try:
                w_p = stats.wilcoxon(wide[a], wide[b]).pvalue
            except ValueError:
                w_p = np.nan
            rows.append({
                "comparacion": f"{a} vs {b}", "metrica": metric,
                "media_diferencia": diff.mean(), "desv_diferencia": diff.std(ddof=1),
                "gana_en_ejecuciones": int((diff > 0).sum()), "n": len(diff),
                "p_t_pareada": t_p, "p_wilcoxon": w_p,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ejecuciones aleatorias del split
# ---------------------------------------------------------------------------
def run_random_splits(df: pd.DataFrame, run_dir: Path, seeds=RUN_SEEDS) -> tuple[pd.DataFrame, dict]:
    run_rows = []
    curves: dict[int, dict] = {}
    individual_dir = run_dir / "ejecuciones"
    individual_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        started = time.perf_counter()
        X_train, X_test, y_train, y_test = split_data(df, seed)
        fitted = {name: clone(model).fit(X_train, y_train) for name, model in make_models().items()}
        curves[seed] = {}
        for name, model in fitted.items():
            row = classification_metrics(name, model, X_test, y_test)
            row.update({"semilla": seed, "n_train": len(y_train), "n_test": len(y_test),
                        "prevalencia_prueba": float(y_test.mean())})
            run_rows.append(row)
            proba = model.predict_proba(X_test)[:, 1]
            curves[seed][name] = {"y": y_test.to_numpy(), "p": proba}
        plot_single_run(seed, fitted, X_test, y_test, individual_dir / f"semilla_{seed}.png")
        best = max((r for r in run_rows if r["semilla"] == seed), key=lambda r: r["average_precision"])
        logger.info(
            "Semilla %d | prevalencia prueba %.1f%% | mejor AP: %s (%.3f) | %.2fs",
            seed, 100 * y_test.mean(), best["modelo"], best["average_precision"], time.perf_counter() - started,
        )

    metrics = pd.DataFrame(run_rows)
    metrics.to_csv(run_dir / "metricas_ejecuciones.csv", index=False)
    plot_consolidated(curves, run_dir)
    plot_metric_boxplots(metrics, run_dir / "consolidado_metricas.png")
    return metrics, curves


def plot_single_run(seed: int, fitted: dict, X_test, y_test, path: Path) -> None:
    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 3)
    for col, name in enumerate(MODEL_NAMES):
        ax = fig.add_subplot(grid[0, col])
        ConfusionMatrixDisplay.from_estimator(fitted[name], X_test, y_test, cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name)
    ax_roc = fig.add_subplot(grid[1, 0])
    ax_pr = fig.add_subplot(grid[1, 1])
    for name in MODEL_NAMES:
        proba = fitted[name].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ax_roc.plot(fpr, tpr, color=COLORS[name], label=f"{name} (AUC {roc_auc_score(y_test, proba):.3f})")
        ax_pr.plot(recall, precision, color=COLORS[name], label=f"{name} (AP {average_precision_score(y_test, proba):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k:", lw=1)
    ax_roc.set(title="Curva ROC", xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
    ax_pr.set(title="Curva precisión-recall", xlabel="Recall", ylabel="Precisión", ylim=(0, 1.02))
    ax_roc.legend(fontsize=8)
    ax_pr.legend(fontsize=8)
    ax_roc.grid(alpha=0.25)
    ax_pr.grid(alpha=0.25)
    fig.suptitle(f"Ejecución con semilla {seed} (prueba: {len(y_test)} registros)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_consolidated(curves: dict, run_dir: Path) -> None:
    """ROC y precisión-recall de todas las ejecuciones juntas, con la curva promedio."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5))
    grid_fpr = np.linspace(0, 1, 201)
    grid_recall = np.linspace(0, 1, 201)
    for name in MODEL_NAMES:
        tprs, precisions = [], []
        for seed, per_model in curves.items():
            y, p = per_model[name]["y"], per_model[name]["p"]
            fpr, tpr, _ = roc_curve(y, p)
            ax_roc.plot(fpr, tpr, color=COLORS[name], alpha=0.18, lw=1)
            tprs.append(np.interp(grid_fpr, fpr, tpr))
            precision, recall, _ = precision_recall_curve(y, p)
            ax_pr.plot(recall, precision, color=COLORS[name], alpha=0.18, lw=1)
            precisions.append(np.interp(grid_recall, recall[::-1], precision[::-1]))
        ax_roc.plot(grid_fpr, np.mean(tprs, axis=0), color=COLORS[name], lw=2.5, label=name)
        ax_pr.plot(grid_recall, np.mean(precisions, axis=0), color=COLORS[name], lw=2.5, label=name)
    ax_roc.plot([0, 1], [0, 1], "k:", lw=1)
    ax_roc.set(title=f"ROC: {len(curves)} ejecuciones (curva gruesa = promedio)",
               xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
    ax_pr.set(title=f"Precisión-recall: {len(curves)} ejecuciones (curva gruesa = promedio)",
              xlabel="Recall", ylabel="Precisión", ylim=(0, 1.02))
    ax_roc.legend()
    ax_pr.legend()
    ax_roc.grid(alpha=0.25)
    ax_pr.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "consolidado_curvas.png", dpi=110)
    plt.close(fig)


def plot_metric_boxplots(metrics: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, metric in zip(axes.ravel(), METRICS):
        data = [metrics.loc[metrics["modelo"] == name, metric].to_numpy() for name in MODEL_NAMES]
        box = ax.boxplot(data, patch_artist=True, tick_labels=["Base", "Log.", "RF"])
        for patch, name in zip(box["boxes"], MODEL_NAMES):
            patch.set_facecolor(COLORS[name])
            patch.set_alpha(0.35)
        for i, name in enumerate(MODEL_NAMES, start=1):
            ax.scatter(np.full(len(data[i - 1]), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(data[i - 1])),
                       data[i - 1], color=COLORS[name], s=18, zorder=3)
        ax.set_title(metric)
        ax.grid(alpha=0.25)
    axes.ravel()[-1].axis("off")
    fig.suptitle(f"Métricas en prueba sobre {metrics['semilla'].nunique()} ejecuciones aleatorias")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Configuraciones de hiperparámetros con validación cruzada
# ---------------------------------------------------------------------------
def hyperparameter_configs() -> list[dict]:
    configs = []
    for leaf, depth in [(1, None), (4, None), (10, None), (4, 5), (10, 5)]:
        label = f"RF hojas={leaf}, profundidad={'sin límite' if depth is None else depth}"
        if (leaf, depth) == (4, None):
            label += " (notebook)"
        configs.append({
            "familia": FOREST, "configuracion": label,
            "parametros": {"min_samples_leaf": leaf, "max_depth": depth},
            "modelo": RandomForestClassifier(n_estimators=250, min_samples_leaf=leaf, max_depth=depth,
                                             class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        })
    for c in [0.01, 0.1, 1, 10]:
        label = f"LR C={c}" + (" (notebook)" if c == 1 else "")
        configs.append({
            "familia": LOGREG, "configuracion": label, "parametros": {"C": c},
            "modelo": make_pipeline(StandardScaler(), LogisticRegression(
                C=c, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        })
    return configs


def run_cv_configs(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES]
    y = df[TARGET]
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "balanced_accuracy": "balanced_accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }
    configs = hyperparameter_configs()
    rows = []
    for i, cfg in enumerate(configs, start=1):
        started = time.perf_counter()
        scores = cross_validate(cfg["modelo"], X, y, cv=cv, scoring=scoring, n_jobs=-1)
        for fold in range(CV_SPLITS):
            row = {"familia": cfg["familia"], "configuracion": cfg["configuracion"], "pliegue": fold + 1,
                   "parametros": json.dumps(cfg["parametros"])}
            row.update({m: scores[f"test_{m}"][fold] for m in CV_METRICS})
            rows.append(row)
        ap = scores["test_average_precision"]
        logger.info("[%d/%d] %-42s AP=%.3f ± %.3f | ROC AUC=%.3f | %.1fs", i, len(configs), cfg["configuracion"],
                    ap.mean(), ap.std(ddof=1), scores["test_roc_auc"].mean(), time.perf_counter() - started)
    return pd.DataFrame(rows)


def cv_summary(cv_results: pd.DataFrame) -> pd.DataFrame:
    grouped = cv_results.groupby(["familia", "configuracion", "parametros"], sort=False)[CV_METRICS]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def cv_paired_tests(cv_results: pd.DataFrame) -> pd.DataFrame:
    """Cada configuración contra la configuración del notebook de su familia, por pliegue."""
    rows = []
    references = {FOREST: "RF hojas=4, profundidad=sin límite (notebook)", LOGREG: "LR C=1 (notebook)"}
    for family, ref in references.items():
        sub = cv_results[cv_results["familia"] == family]
        ref_scores = sub[sub["configuracion"] == ref].set_index("pliegue")
        for config in sub["configuracion"].unique():
            if config == ref:
                continue
            other = sub[sub["configuracion"] == config].set_index("pliegue")
            for metric in ["average_precision", "roc_auc"]:
                diff = other[metric] - ref_scores[metric]
                rows.append({
                    "familia": family, "configuracion": config, "referencia": ref, "metrica": metric,
                    "media_diferencia": diff.mean(), "desv_diferencia": diff.std(ddof=1),
                    "pliegues_mejores": int((diff > 0).sum()), "n": len(diff),
                    "p_t_pareada": stats.ttest_rel(other[metric], ref_scores[metric]).pvalue,
                })
    return pd.DataFrame(rows)


def plot_cv_configs(summary: pd.DataFrame, cv_results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, family in zip(axes, [FOREST, LOGREG]):
        sub = summary[summary["familia"] == family].reset_index(drop=True)
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub["average_precision_mean"], xerr=sub["average_precision_std"],
                color=COLORS[family], alpha=0.75, capsize=4)
        for i, row in sub.iterrows():
            x_text = row["average_precision_mean"] + row["average_precision_std"] + 0.015
            ax.text(x_text, i, f"ROC AUC {row['roc_auc_mean']:.3f}", va="center", fontsize=9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["configuracion"])
        ax.invert_yaxis()
        ax.set_xlabel("Average precision (media ± desv. est., 5 pliegues)")
        ax.set_title(family)
        ax.set_xlim(0, 0.6)
        ax.grid(alpha=0.25, axis="x")
    fig.suptitle("Configuraciones de hiperparámetros con la misma validación cruzada")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Persistencia e historial
# ---------------------------------------------------------------------------
def append_history(rows: pd.DataFrame) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    history = pd.concat([pd.read_csv(HISTORY_PATH), rows], ignore_index=True) if HISTORY_PATH.exists() else rows
    history.to_csv(HISTORY_PATH, index=False)


def show_history() -> None:
    if not HISTORY_PATH.exists():
        print("Aún no hay corridas registradas.")
        return
    h = pd.read_csv(HISTORY_PATH)
    summary = h.groupby("run_id").agg(fecha=("fecha", "first"), experimentos=("experimento", lambda s: ", ".join(sorted(s.unique()))), filas=("modelo", "size"))
    print(summary.to_string())


def show_run(run_id: str) -> None:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        print(f"No existe la corrida {run_id}. Use --historial para ver las disponibles.")
        return
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    print(f"Corrida {run_id} ({config['fecha']})\n")
    for name in ["resumen_estadistico.csv", "pruebas_pareadas.csv", "configuraciones_cv_resumen.csv"]:
        path = run_dir / name
        if path.exists():
            print(f"== {name}")
            print(pd.read_csv(path).round(3).to_string(index=False), "\n")


# ---------------------------------------------------------------------------
# Punto de entrada
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experimentos de evaluación de clasificadores.")
    parser.add_argument("--tarea", choices=["ejecuciones", "configuraciones", "todo"], default="todo")
    parser.add_argument("--historial", action="store_true")
    parser.add_argument("--mostrar", metavar="RUN_ID")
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
    started = time.perf_counter()

    data_path = find_data_file()
    df = load_data(data_path)
    config = {
        "run_id": run_id,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "tarea": args.tarea,
        "datos": data_path.name,
        "registros": len(df),
        "prevalencia": float(df[TARGET].mean()),
        "variables": FEATURES,
        "semillas_ejecuciones": RUN_SEEDS,
        "test_size": TEST_SIZE,
        "umbral": THRESHOLD,
        "cv_splits": CV_SPLITS,
        "cv_random_state": RANDOM_STATE,
        "python": sys.version.split()[0],
        "plataforma": platform.platform(),
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "log": log_path.name,
    }
    logger.info("Corrida %s | tarea=%s | %d registros, prevalencia %.1f%%", run_id, args.tarea, len(df), 100 * df[TARGET].mean())

    frames = []
    if args.tarea in ("ejecuciones", "todo"):
        logger.info("[Ejecuciones] %d semillas, split estratificado %.0f%%/%.0f%%", len(RUN_SEEDS), 100 * (1 - TEST_SIZE), 100 * TEST_SIZE)
        metrics, _ = run_random_splits(df, run_dir)
        summary = summarize(metrics)
        summary.to_csv(run_dir / "resumen_estadistico.csv", index=False)
        pairs = paired_tests(metrics)
        pairs.to_csv(run_dir / "pruebas_pareadas.csv", index=False)
        logger.info("\n%s", summary[summary["metrica"].isin(["average_precision", "roc_auc", "recall", "f1"])]
                    .round(3).to_string(index=False))
        logger.info("Pruebas pareadas (average precision):\n%s",
                    pairs[pairs["metrica"] == "average_precision"].round(4).to_string(index=False))
        m = metrics.assign(experimento="ejecuciones", run_id=run_id, fecha=config["fecha"])
        frames.append(m)

    if args.tarea in ("configuraciones", "todo"):
        logger.info("[Configuraciones] %d configuraciones, validación cruzada %d pliegues, semilla %d",
                    len(hyperparameter_configs()), CV_SPLITS, RANDOM_STATE)
        cv_results = run_cv_configs(df)
        cv_results.to_csv(run_dir / "configuraciones_cv_pliegues.csv", index=False)
        summary = cv_summary(cv_results)
        summary.to_csv(run_dir / "configuraciones_cv_resumen.csv", index=False)
        paired = cv_paired_tests(cv_results)
        paired.to_csv(run_dir / "configuraciones_cv_pruebas.csv", index=False)
        plot_cv_configs(summary, cv_results, run_dir / "configuraciones_cv.png")
        logger.info("\n%s", summary[["configuracion", "average_precision_mean", "average_precision_std", "roc_auc_mean"]]
                    .round(3).to_string(index=False))
        m = cv_results.assign(experimento="configuraciones_cv", run_id=run_id, fecha=config["fecha"])
        frames.append(m)

    config["duracion_segundos"] = round(time.perf_counter() - started, 1)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    append_history(pd.concat(frames, ignore_index=True))
    logger.info("Resultados en %s (%.1fs)", run_dir, config["duracion_segundos"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

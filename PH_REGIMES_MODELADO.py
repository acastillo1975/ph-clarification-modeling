"""
ph_regimes_v5.py — Análisis de pH en jugo encalado: segmentación, dinámica y modelado
========================================================================================
Versión 5 — Extensión desde v4 con análisis de horizonte predictivo para MPC.

FILOSOFÍA DE DISEÑO
-------------------
El script sigue una narrativa de investigación en cuatro actos, cada uno con
preguntas de investigación explícitas, evidencia cuantitativa y visualizaciones
que responden directamente a esas preguntas.

ACTO 1 — EXPLORACIÓN (EX): ¿Qué tienen los datos? ¿Cómo se distribuyen?
ACTO 2 — DINÁMICA (DY):    ¿Cómo funciona el proceso temporalmente?
ACTO 3 — MODELADO (ML):    ¿Qué predice el pH? ¿Cuánto aporta cada fuente de información?
ACTO 4 — EVIDENCIA (EV):   ¿Tiene causalidad? ¿Son robustos los resultados?

CAMBIOS RESPECTO A v4
---------------------
  [NEW-v5-1] Nueva pregunta de investigación RQ6:
             ¿Hasta qué horizonte temporal mantiene el modelo precisión
             operacional para MPC?

  [NEW-v5-2] Análisis de horizonte predictivo multi-paso (multi-step ahead):
             - Curva RMSE vs horizonte h=1,2,...,H para todos los modelos.
             - Identificación del horizonte operacional (RMSE < umbral_mpc).
             - Figura ML07_horizonte_predictivo_mpc.

  [NEW-v5-3] Análisis de degradación de precisión por horizonte:
             - ΔRMSE(h) relativo al horizonte h=1.
             - Tabla CSV con métricas por horizonte para todos los modelos.
             - Figura EV05_degradacion_precision_horizonte.

  [NEW-v5-4] Logging mejorado: se reporta el horizonte máximo operacional
             por modelo al final del resumen de métricas.

CAMBIOS RESPECTO A v5 (v5.1 — segmentación episódica)
-------------------------------------------------------
  [FIX-v5.1-1] Reemplazo del criterio de segmentación de regímenes:
             - ANTES: PARADA = flujo < flujo_min (umbral fijo, punto a punto);
               ARRANQUE = ventana fija post-parada con volatilidad de pH alta
               (dependía del propio target, pese a la intención "sin pH").
             - AHORA: segmentación por estructura de episodio. Cada tramo
               continuo de flujo bajo (flujo < flujo_min) se divide en PARADA
               (tramo que permanece en el mínimo) y ARRANQUE (tramo final,
               ascendiendo hacia flujo_min), usando solo la forma de la propia
               serie de flujo. El pH deja de intervenir en la segmentación.
             - Garantiza el ciclo OPERACION -> PARADA -> ARRANQUE -> OPERACION,
               validado explícitamente (P(OPERACION->ARRANQUE) ~ 0).
             - Nuevos parámetros: --min_parada_dur, --rise_fraction.
             - --flujo_min cambia de default 80.0 a 120.0 m³/h.
             - DY03 ahora mide sensibilidad sobre flujo_min (el parámetro que
               realmente controla la segmentación), no sobre arranque_min.

  [FIX-v4]  Todos los fixes de v4 se mantienen:
            - Segmentación hidráulica pura (sin circularidad).
            - Ganancia vs AR(1) como métrica de primer orden.
            - Descomposición DW proceso vs algoritmo.
            - Umbral arranque por criterio físico.

CAMBIOS RESPECTO A v3
---------------------
  [REORG-1] Narrativa secuencial: los 4 actos responden progresivamente las 5
            preguntas de investigación. Cada figura lleva un subtítulo que
            indica qué pregunta de investigación responde.

  [REORG-2] Eliminadas figuras redundantes:
            - fig_S04 por modelo (x4): reemplazada por una sola figura de
              perfil + umbral con panel resumen de sensibilidad integrado.
            - fig_M06 por modelo (x4): consolidada en una sola figura de
              importancia comparativa entre todos los modelos.
            - fig_E04 por modelo (x4): un solo panel walk-forward con los
              4 modelos superpuestos.

  [REORG-3] Figuras nuevas de alto valor:
            - EX03: Matriz de correlación con pH (incluyendo lags) — muestra
              visualmente la dominancia de los lags sobre las exógenas.
            - DY02: Análisis de lag óptimo: PACF del pH y curva de RMSE vs
              número de lags — justifica la elección de 7 lags.
            - ML04: Tabla resumen comparativa de todos los modelos en una
              sola figura publicable.
            - EV03: Análisis de residuos por zona de pH (en banda / fuera de
              banda) — detecta si el modelo funciona distinto según el estado.

  [REORG-4] CSV de resumen: todos los resultados numéricos quedan en
            resultados/tablas/ como archivos CSV listos para LaTeX/Excel.

  [REORG-5] Nomenclatura consistente:
            EX01-EX04  Exploración
            DY01-DY03  Dinámica del proceso
            ML01-ML07  Modelado y métricas
            EV01-EV05  Evidencia adicional
            Cada figura tiene número, prefijo de acto y nombre descriptivo.

  [REORG-6] Logging mejorado: separadores de sección con pregunta de
            investigación asociada. Al final del log se imprime una tabla
            resumen de todas las métricas clave.

  [FIX-v3] Todos los fixes de v3 se mantienen:
            - Segmentación hidráulica pura (sin circularidad).
            - Ganancia vs AR(1) como métrica de primer orden.
            - Descomposición DW proceso vs algoritmo.
            - Umbral arranque por criterio físico.

Uso:
  python ph_regimes_v5.py PH1.xlsx
  python ph_regimes_v5.py PH1.xlsx --lags 7 --bootstrap_iter 1000
  python ph_regimes_v5.py PH1.xlsx --lags 0   # demostrar colapso sin lags
  python ph_regimes_v5.py PH1.xlsx --max_horizon 30  # horizonte MPC máximo

Salidas (carpeta resultados/):
  figuras/EX01 … EX04   Exploración
  figuras/DY01 … DY03   Dinámica del proceso
  figuras/ML01 … ML07   Modelado (incluye ML07 horizonte MPC)
  figuras/EV01 … EV05   Evidencia adicional (incluye EV05 degradación horizonte)
  tablas/                Archivos CSV con todas las métricas
  log_<ts>.log
  reporte_v5.txt         Reporte narrativo completo
"""

import sys
import argparse
import logging
import textwrap
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from scipy import stats
from scipy.stats import shapiro, mannwhitneyu, kendalltau, rankdata
from statsmodels.tsa.stattools import acf, pacf, grangercausalitytests, adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ===============================================================================
# CONSTANTES GLOBALES
# ===============================================================================
PH_LOW  = 7.2
PH_HIGH = 7.3
DPI     = 300      # Elsevier/IEEE: mínimo 300 dpi para figuras rasterizadas

# Anchos estándar para publicación (pulgadas)
FIG_1COL  = 3.46   # columna simple  ~88 mm  (Elsevier)
FIG_15COL = 5.51   # 1.5 columnas   ~140 mm
FIG_2COL  = 7.09   # columna doble  ~180 mm  (Elsevier) / 7.16 IEEE

REGIME_COLORS = {
    "PARADA":    "#888780",
    "ARRANQUE":  "#E8A838",
    "OPERACION": "#2166AC",
}
MODEL_COLORS = {
    "Ridge ARX":     "#1B7837",
    "Random Forest": "#FDAE61",
    "XGBoost":       "#D7191C",
    "LightGBM":      "#762A83",
    "AR(1)":         "#4DAC26",
}
PALETTE = {
    "target":  "#D7191C",
    "accent":  "#2166AC",
    "neutral": "#888780",
    "good":    "#1B7837",
    "warn":    "#E8A838",
    "lag":     "#FDAE61",
    "exog":    "#2166AC",
    "resid":   "#636363",   # gris oscuro para residuos (!= azul OPERACION)
}

MODEL_DEFS = {
    "Ridge ARX":     (Ridge,                {"alpha": 1.0}),
    "Random Forest": (RandomForestRegressor, {"n_estimators": 300, "max_features": 0.8,
                                              "max_samples": 0.8, "random_state": 42,
                                              "n_jobs": -1}),
    "XGBoost":       (xgb.XGBRegressor,     {"n_estimators": 300, "max_depth": 6,
                                              "learning_rate": 0.05, "colsample_bytree": 0.8,
                                              "subsample": 0.8, "reg_lambda": 5.0,
                                              "random_state": 42, "verbosity": 0}),
    "LightGBM":      (lgb.LGBMRegressor,    {"n_estimators": 500, "num_leaves": 31,
                                              "learning_rate": 0.05, "colsample_bytree": 0.8,
                                              "subsample": 0.8, "reg_lambda": 1.0,
                                              "random_state": 42, "verbose": -1}),
}

# Estilos de modelo: color + línea + marcador (compatible escala de grises e impresión B&W)
MODEL_STYLES = {
    "Ridge ARX":     {"color": "#4393C3", "ls": "-",           "marker": "o", "lw": 1.6},
    "Random Forest": {"color": "#878787", "ls": "--",          "marker": "s", "lw": 1.4},
    "XGBoost":       {"color": "#D6604D", "ls": (0,(5,2)),     "marker": "^", "lw": 1.4},
    "LightGBM":      {"color": "#762A83", "ls": (0,(3,1,1,1)),"marker": "D", "lw": 1.4},
    "AR(1)":         {"color": "#4DAC26", "ls": ":",           "marker": None,"lw": 1.2},
}

# Preguntas de investigación para encabezados de log y figuras
RESEARCH_QUESTIONS = {
    "RQ1": "RQ1: ¿Cuál es el valor predictivo de las variables SCADA para predecir el pH?",
    "RQ2": "RQ2: ¿Cómo se distribuye la información predictiva entre lags del pH y variables SCADA?",
    "RQ3": "RQ3: ¿Qué arquitectura obtiene el mejor desempeño predictivo?",
    "RQ4": "RQ4: ¿Qué variables aportan información nueva más allá de los lags del pH?",
    "RQ5": "RQ5: ¿Qué conclusiones se extraen sobre la dinámica temporal del proceso?",
    "RQ6": "RQ6: ¿Hasta qué horizonte temporal mantiene el modelo precisión operacional para MPC?",
}


# ===============================================================================
# INFRAESTRUCTURA: LOGGING, ESTILO, GUARDADO
# ===============================================================================

def setup_dirs(base: Path):
    """Crea estructura de carpetas y devuelve paths."""
    dirs = {
        "base":    base,
        "figuras": base / "figuras",
        "tablas":  base / "tablas",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_logging(ts: str, dirs: dict) -> logging.Logger:
    log_path = dirs["base"] / f"log_{ts}.log"
    fmt     = "%(asctime)s  %(levelname)-8s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logger  = logging.getLogger("ph_v5")
    logger.setLevel(logging.DEBUG)
    for h in [logging.StreamHandler(sys.stdout),
              logging.FileHandler(log_path, encoding="utf-8")]:
        h.setLevel(logging.INFO)
        h.setFormatter(logging.Formatter(fmt, datefmt))
        logger.addHandler(h)
    logger.info(f"Log: {log_path}")
    return logger


def set_style():
    """Estilo publicación Elsevier/IEEE: 300 dpi, fuentes Times, layout compacto."""
    plt.rcParams.update({
        # Tipografía — Times New Roman/STIX (compatible Elsevier/IEEE)
        "font.family":           "serif",
        "font.serif":            ["Times New Roman", "DejaVu Serif", "Georgia"],
        "font.size":             9,
        "axes.titlesize":        9,
        "axes.titleweight":      "bold",
        "axes.labelsize":        9,
        "xtick.labelsize":       8,
        "ytick.labelsize":       8,
        "legend.fontsize":       8,
        "legend.framealpha":     0.9,
        "legend.edgecolor":      "0.75",
        "legend.borderpad":      0.4,
        "legend.labelspacing":   0.3,
        # Matemáticas — STIX (aspecto Times)
        "mathtext.fontset":      "stix",
        # Ejes y cuadrícula
        "axes.spines.top":       False,
        "axes.spines.right":     False,
        "axes.linewidth":        0.7,
        "axes.grid":             True,
        "grid.alpha":            0.22,
        "grid.linewidth":        0.4,
        "grid.color":            "0.82",
        # Líneas y marcadores
        "lines.linewidth":       1.4,
        "lines.markersize":      5.0,
        "patch.linewidth":       0.5,
        # Ticks
        "xtick.major.width":     0.7,
        "ytick.major.width":     0.7,
        "xtick.major.size":      3.5,
        "ytick.major.size":      3.5,
        "xtick.minor.visible":   False,
        "ytick.minor.visible":   False,
        # Guardado — 300 dpi PNG + PDF vectorial
        "figure.facecolor":      "white",
        "axes.facecolor":        "white",
        "savefig.dpi":           DPI,
        "savefig.bbox":          "tight",
        "savefig.pad_inches":    0.05,
        "savefig.facecolor":     "white",
        "figure.dpi":            100,   # pantalla
    })


PUBLICATION_MODE = True   # True = sin títulos de panel, solo etiquetas (a)(b)(c)


def label_panels(axes_list, labels=None):
    """Añade etiquetas (a)(b)(c) en esquina superior izquierda. Elimina títulos en PUBLICATION_MODE."""
    if labels is None:
        labels = [f"({chr(97+i)})" for i in range(len(axes_list))]
    for ax, lbl in zip(axes_list, labels):
        ax.text(0.02, 0.96, lbl,
                transform=ax.transAxes,
                fontsize=9, fontweight="bold",
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.0, ec="none"))
        if PUBLICATION_MODE:
            ax.set_title("")


def save_fig(fig, name: str, dirs: dict, log: logging.Logger):
    """Guarda PNG (300 dpi) y PDF vectorial — estándar Elsevier/IEEE."""
    p_png = dirs["figuras"] / f"{name}.png"
    p_pdf = dirs["figuras"] / f"{name}.pdf"
    kw = dict(bbox_inches="tight", facecolor="white")
    fig.savefig(p_png, dpi=DPI, **kw)
    fig.savefig(p_pdf, **kw)          # PDF vectorial sin límite de dpi
    plt.close(fig)
    log.info(f"    [fig] {name}.png (300 dpi) + .pdf (vector)")


def save_csv(df_or_dict, name: str, dirs: dict, log: logging.Logger):
    p = dirs["tablas"] / f"{name}.csv"
    if isinstance(df_or_dict, dict):
        pd.DataFrame([df_or_dict]).to_csv(p, index=False)
    else:
        df_or_dict.to_csv(p)
    log.info(f"    [csv] {name}.csv")


def section(log: logging.Logger, title: str, rq: str = ""):
    log.info("")
    log.info("=" * 72)
    log.info(f"  {title}")
    if rq:
        log.info(f"  → {RESEARCH_QUESTIONS[rq]}")
    log.info("=" * 72)


# ===============================================================================
# CARGA DE DATOS
# ===============================================================================

def load_data(path, sheet, target, features, index_col, log):
    log.info(f"Cargando: {path}  |  hoja='{sheet}'")
    df = pd.read_excel(path, sheet_name=sheet)
    log.info(f"  Dimensiones raw: {df.shape[0]} filas × {df.shape[1]} columnas")
    missing = [c for c in [target] + features if c not in df.columns]
    if missing:
        raise ValueError(f"Columnas no encontradas: {missing}")
    cols = ([index_col] if index_col and index_col in df.columns else []) + [target] + features
    sub  = df[[c for c in cols if c in df.columns]].copy()
    if index_col and index_col in sub.columns:
        sub = sub.sort_values(index_col).reset_index(drop=True).drop(columns=[index_col])
    n = len(sub)
    log.info(f"  {n} observaciones  ~ {n/60:.1f} h  ~ {n/1440:.1f} días")
    return sub.reset_index(drop=True)


# ===============================================================================
# ACTO 1 — EXPLORACIÓN: ¿Qué tienen los datos?
# ===============================================================================

def _label_episodes_by_structure(flujo_arr, flujo_min, min_parada_dur, rise_fraction):
    """
    Clasifica cada punto de la serie de flujo por estructura de episodio,
    garantizando el ciclo temporal OPERACION -> PARADA -> ARRANQUE -> OPERACION.

    Dentro de cada episodio de flujo bajo (flujo < flujo_min), el punto de
    corte PARADA/ARRANQUE se determina buscando el último instante en que el
    flujo permanece en la zona de mínimo (mínimo del episodio + una fracción
    del rango hasta flujo_min). Todo lo posterior a ese corte es ARRANQUE.

    Episodios más cortos que min_parada_dur reciben un único punto de PARADA
    (el primer instante del episodio) seguido de ARRANQUE para el resto. Esto
    preserva la garantía de ciclo OPERACION -> PARADA -> ARRANQUE -> OPERACION
    incluso en transiciones muy rápidas: un salto directo OPERACION->ARRANQUE
    sin pasar por PARADA, aunque sea de 1 muestra, viola esa garantía y se
    reportaría como anomalía en la validación de ciclo.

    Devuelve un array de enteros: 0=OPERACION, 1=PARADA, 2=ARRANQUE.
    El pH NO interviene en ningún paso de esta función.
    """
    n = len(flujo_arr)
    labels = np.zeros(n, dtype=int)
    low = flujo_arr < flujo_min
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            ep = flujo_arr[i:j]
            ep_len = j - i

            if ep_len < min_parada_dur:
                # Episodio corto: 1 muestra de PARADA (cierra el ciclo
                # correctamente) + resto como ARRANQUE.
                labels[i] = 1
                if j - (i + 1) > 0:
                    labels[i + 1:j] = 2
            else:
                ep_min = ep.min()
                ep_range = max(flujo_min - ep_min, 1.0)
                rise_thresh = ep_min + rise_fraction * ep_range

                arranque_start = j  # si no se detecta subida -> todo PARADA
                for k in range(ep_len - 1, -1, -1):
                    if ep[k] <= rise_thresh:
                        arranque_start = i + k + 1
                        break

                # Garantía: al menos 10% del episodio es ARRANQUE
                min_arr = max(1, ep_len // 10)
                if (j - arranque_start) < min_arr:
                    arranque_start = j - min_arr
                # Garantía: al menos 1 muestra de PARADA antes del ARRANQUE
                if arranque_start <= i:
                    arranque_start = i + 1

                labels[i:arranque_start] = 1   # PARADA
                labels[arranque_start:j] = 2   # ARRANQUE
            i = j
        else:
            i += 1
    return labels


def detect_regimes(df, target, features, args, log, verbose=True):
    """
    Segmentación por estructura de episodio [sin circularidad]:
      OPERACION → flujo >= flujo_min
      PARADA    → dentro de un episodio de flujo bajo, tramo estable (mínimo)
      ARRANQUE  → dentro de un episodio de flujo bajo, tramo ascendente
                  hacia flujo_min (o episodio completo si es muy corto)
    El pH NO se usa como criterio de segmentación en ningún paso: PARADA y
    ARRANQUE se distinguen únicamente por la forma de la serie de flujo
    dentro de cada episodio (mínimo sostenido vs. rampa de subida).
    """
    if verbose:
        section(log, "ACTO 1A — SEGMENTACIÓN DE REGÍMENES OPERACIONALES")
        log.info("  Criterio episódico (estructura del flujo, sin pH):")
        log.info("    1) Episodio bajo: tramo continuo con FLUJO < flujo_min")
        log.info("    2) PARADA   = tramo del episodio que permanece en el mínimo")
        log.info("    3) ARRANQUE = tramo final del episodio, ascendiendo a flujo_min")
        log.info("    4) Episodios más cortos que min_parada_dur -> ARRANQUE íntegro")
        log.info("  => El target (pH) NO interviene en la segmentación")

    n = len(df)
    flujo_col = next((f for f in features if "FLUJO" in f.upper()), None)

    if flujo_col is None:
        log.warning("  [!] No se encontró columna FLUJO — segmentación degradada")
        regime = pd.Series(["OPERACION"] * n, index=df.index)
        ph_filled = df[target].ffill().bfill()
        rolling_std = ph_filled.rolling(args.volatilidad_ventana,
                                         min_periods=args.volatilidad_ventana // 2).std()
        return regime, rolling_std, flujo_col

    flujo_arr = df[flujo_col].ffill().bfill().values.astype(float)
    code_to_name = {0: "OPERACION", 1: "PARADA", 2: "ARRANQUE"}
    codes = _label_episodes_by_structure(
        flujo_arr,
        flujo_min=args.flujo_min,
        min_parada_dur=args.min_parada_dur,
        rise_fraction=args.rise_fraction,
    )
    regime = pd.Series(codes, index=df.index).map(code_to_name)

    parada_mask = (regime == "PARADA")
    if verbose and parada_mask.any():
        p95 = df.loc[parada_mask, flujo_col].quantile(0.95)
        p05 = df.loc[~parada_mask, flujo_col].quantile(0.05)
        status = "[OK] umbral en gap claro" if p95 < args.flujo_min < p05 else "[!] revisar umbral"
        log.info(f"  Validación umbral: P95(PARADA)={p95:.1f}  "
                 f"P05(resto)={p05:.1f}  flujo_min={args.flujo_min}  {status}")

    # rolling_std se conserva solo para fines descriptivos/gráficos (EX01, DY01),
    # ya no participa en la definición de ARRANQUE.
    ph_filled   = df[target].ffill().bfill()
    rolling_std = ph_filled.rolling(args.volatilidad_ventana,
                                     min_periods=args.volatilidad_ventana // 2).std()

    # Flag informativo de sensor defectuoso (NO usado para segmentación)
    sensor_bad = (df[target] < args.ph_min) | (df[target] > args.ph_max)
    n_bad      = sensor_bad.sum()
    op_bad     = (sensor_bad & (regime == "OPERACION")).sum()
    if verbose:
        log.info(f"  Sensor defectuoso pHnot in [{args.ph_min},{args.ph_max}]: "
                 f"{n_bad} total  ({op_bad} en OPERACION — se filtrarán en preprocessing)")

    if verbose:
        total = len(regime)
        log.info("")
        log.info(f"  {'Régimen':<12} {'N obs':>8}  {'%':>6}  {'Horas':>8}")
        log.info(f"  {'-'*12} {'-'*8}  {'-'*6}  {'-'*8}")
        for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
            nr = (regime == reg).sum()
            log.info(f"  {reg:<12} {nr:>8}  {nr/total*100:>5.1f}%  {nr/60:>7.1f} h")

        # Validación del ciclo temporal (debe respetar OPERACION->PARADA->ARRANQUE->OPERACION)
        codes_arr = codes
        transitions, total_from = {}, {}
        for i in range(len(codes_arr) - 1):
            a, b = codes_arr[i], codes_arr[i + 1]
            transitions[(a, b)] = transitions.get((a, b), 0) + 1
            total_from[a] = total_from.get(a, 0) + 1
        p_op_ar = transitions.get((0, 2), 0) / max(total_from.get(0, 1), 1)
        status_cycle = "[OK] OK" if p_op_ar < 0.001 else "[!] revisar (hay saltos OPERACION->ARRANQUE)"
        log.info(f"  Validación de ciclo: P(OPERACION->ARRANQUE)={p_op_ar:.2%}  {status_cycle}")

    return regime, rolling_std, flujo_col


def compute_regime_stats(df, target, regime, log, dirs):
    """Estadísticas descriptivas por régimen."""
    section(log, "ACTO 1B — ESTADÍSTICAS DESCRIPTIVAS POR RÉGIMEN")
    rows = []
    for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
        sub = df.loc[regime == reg, target].dropna()
        if len(sub) < 5:
            continue
        pct_in = ((sub >= PH_LOW) & (sub <= PH_HIGH)).mean() * 100
        rows.append({
            "Régimen":  reg,
            "N":        len(sub),
            "Horas":    round(len(sub) / 60, 1),
            "Media":    round(sub.mean(), 4),
            "Mediana":  round(sub.median(), 4),
            "Std":      round(sub.std(), 4),
            "P5":       round(sub.quantile(0.05), 4),
            "P95":      round(sub.quantile(0.95), 4),
            "TIB_%":    round(pct_in, 2),
        })
        log.info(f"  {reg:<12} N={len(sub):>6}  mu={sub.mean():.4f}  "
                 f"sigma={sub.std():.4f}  TIB={pct_in:.1f}%")

    df_stats = pd.DataFrame(rows)
    save_csv(df_stats, "EX_estadisticas_regimen", dirs, log)
    return df_stats


def fig_EX01_serie_temporal(df, target, features, regime, rolling_std, flujo_col, flujo_min, dirs, log):
    """Serie temporal completa con regímenes coloreados."""
    n_panels = 3 if flujo_col else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(FIG_2COL, 2.6 * n_panels), sharex=True)

    # Panel 1: pH con regímenes
    ax = axes[0]
    for reg, color in REGIME_COLORS.items():
        mask = regime == reg
        ax.fill_between(df.index, df[target].min() - 0.2, df[target].max() + 0.2,
                        where=mask, color=color, alpha=0.18, label=reg)
    ax.plot(df.index, df[target], color=PALETTE["neutral"], lw=0.4, alpha=0.85,
            rasterized=True)
    ax.axhspan(PH_LOW, PH_HIGH, alpha=0.20, color=PALETTE["good"])
    ax.axhline(PH_LOW,  color=PALETTE["good"], lw=0.9, ls="--")
    ax.axhline(PH_HIGH, color=PALETTE["good"], lw=0.9, ls="--")
    ax.set_ylabel(r"$\mathrm{pH}$")
    patches = [mpatches.Patch(color=c, alpha=0.6, label=r)
               for r, c in REGIME_COLORS.items()]
    patches.append(mpatches.Patch(color=PALETTE["good"], alpha=0.3,
                                  label=f"Banda objetivo [{PH_LOW}–{PH_HIGH}]"))
    ax.legend(handles=patches, fontsize=8, loc="upper right", ncol=2)
    ax.set_title("pH del jugo encalado — serie completa con segmentación episódica\n"
                 "Criterio: estructura del flujo por episodio (sin pH, sin circularidad)", fontsize=9)

    # Panel 2: Volatilidad (solo descriptivo — ya no es criterio de segmentación)
    ax2 = axes[1]
    ax2.plot(df.index, rolling_std, color=PALETTE["accent"], lw=0.6, alpha=0.8,
             rasterized=True)
    for reg, color in REGIME_COLORS.items():
        ax2.fill_between(df.index, 0, rolling_std.max() * 1.05,
                         where=(regime == reg), color=color, alpha=0.10)
    ax2.set_ylabel(r"Desv. est. $\mathrm{pH}$ (20 min)")
    if PUBLICATION_MODE:
        ax2.set_title("")
    else:
        ax2.set_title("Volatilidad local del pH — solo descriptiva (no interviene en la segmentación)")

    # Panel 3: Flujo
    if flujo_col and n_panels == 3:
        ax3 = axes[2]
        ax3.plot(df.index, df[flujo_col], color=PALETTE["neutral"], lw=0.4, alpha=0.7,
                 rasterized=True)
        for reg, color in REGIME_COLORS.items():
            ax3.fill_between(df.index, 0, df[flujo_col].max() * 1.05,
                             where=(regime == reg), color=color, alpha=0.12)
        ax3.axhline(flujo_min, color=PALETTE["warn"], lw=1.0, ls="--",
                    label=f"Umbral episodio bajo ({flujo_min:.0f} " + r"$\mathrm{m}^3\,\mathrm{h}^{-1}$)")
        ax3.set_ylabel(r"Flujo $(\mathrm{m}^3\,\mathrm{h}^{-1})$")
        ax3.set_xlabel(r"Observación (min desde inicio del registro)")
        if PUBLICATION_MODE:
            ax3.set_title("")
        else:
            ax3.set_title("Flujo de jugo colado — base de la segmentación episódica")
        ax3.legend(fontsize=8)
    else:
        axes[-1].set_xlabel("Observación (min desde inicio)")

    label_panels(axes)
    if not PUBLICATION_MODE:
        fig.suptitle("EX01 — Serie temporal completa | N=21 600 obs (360 h, 15 días)", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "EX01_serie_temporal_regimenes", dirs, log)


def fig_EX02_distribuciones_regimen(df, target, features, regime, stats_df, dirs, log):
    """Distribuciones de pH y variables clave por régimen."""
    vars_plot = [target] + features[:3]
    labels    = {target: "pH", features[0]: "Flujo (m³/h)",
                 features[1]: "Nivel (%)", features[2]: "Temp. (°C)"}

    fig, axes = plt.subplots(2, 2, figsize=(FIG_2COL, 5.5))
    axes_flat = axes.flatten()

    for idx, col in enumerate(vars_plot):
        ax = axes_flat[idx]
        for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
            data = df.loc[regime == reg, col].dropna()
            if len(data) < 10:
                continue
            ax.hist(data, bins=45, color=REGIME_COLORS[reg], alpha=0.55,
                    density=True, edgecolor="white", linewidth=0.3,
                    label=f"{reg} (n={len(data):,})")
        if col == target:
            ax.axvline(PH_LOW,  color=PALETTE["good"], lw=1.3, ls="--")
            ax.axvline(PH_HIGH, color=PALETTE["good"], lw=1.3, ls="--")
            # Anotar sigma por régimen
            for reg in ["PARADA", "OPERACION"]:
                sub = df.loc[regime == reg, col].dropna()
                if len(sub) > 5:
                    ax.axvline(sub.mean(), color=REGIME_COLORS[reg],
                               lw=1.5, ls=":", alpha=0.7)
        ax.set_title(col.replace("_", " "), fontsize=9)
        ax.set_xlabel(labels.get(col, col))
        ax.set_ylabel("Densidad")
        ax.legend(fontsize=7)

    # Anotar la ratio de sigma en el título
    if stats_df is not None and len(stats_df) >= 2:
        par_row = stats_df[stats_df["Régimen"] == "PARADA"]
        op_row  = stats_df[stats_df["Régimen"] == "OPERACION"]
        if len(par_row) and len(op_row):
            ratio = par_row["Std"].values[0] / op_row["Std"].values[0]
            if not PUBLICATION_MODE:
                fig.suptitle(f"EX02 — Distribuciones de pH y variables por régimen\n"
                             f"sigma(PARADA) / sigma(OPERACION) = {ratio:.1f}× — "
                             f"justifica la segmentación", y=1.005)
        else:
            if not PUBLICATION_MODE:
                fig.suptitle("EX02 — Distribuciones por régimen", y=1.005)
    else:
        if not PUBLICATION_MODE:
            fig.suptitle("EX02 — Distribuciones por régimen", y=1.005)

    label_panels(list(axes.flatten()))
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "EX02_distribuciones_regimen", dirs, log)


def fig_EX03_estadisticas_regimen(df, target, regime, stats_df, dirs, log):
    """Boxplots y métricas clave por régimen (TIB, sigma, distribución pH)."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_2COL, 3.2))

    regs   = ["PARADA", "ARRANQUE", "OPERACION"]
    colors = [REGIME_COLORS[r] for r in regs]

    # Panel 1: TIB%
    ax = axes[0]
    tibs = [stats_df.loc[stats_df["Régimen"] == r, "TIB_%"].values[0]
            if r in stats_df["Régimen"].values else 0 for r in regs]
    bars = ax.bar(regs, tibs, color=colors, alpha=0.85, edgecolor="white", width=0.5)
    for b, v in zip(bars, tibs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticklabels(regs, fontsize=9, rotation=15)
    ax.set_ylabel("% tiempo en banda [7.2–7.3]")
    ax.set_title("Tiempo en banda objetivo (TIB)\npor régimen", fontsize=9)
    ax.set_ylim(0, max(tibs) * 1.25)

    # Panel 2: sigma
    ax2 = axes[1]
    stds = [stats_df.loc[stats_df["Régimen"] == r, "Std"].values[0]
            if r in stats_df["Régimen"].values else 0 for r in regs]
    bars2 = ax2.bar(regs, stds, color=colors, alpha=0.85, edgecolor="white", width=0.5)
    for b, v in zip(bars2, stds):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=9)
    ax2.set_xticklabels(regs, fontsize=9, rotation=15)
    ax2.set_ylabel(r"Desviación estándar del $\mathrm{pH}$")
    ax2.set_title("Dispersión del pH por régimen\n"
                  "(alta sigma en PARADA/ARRANQUE justifica exclusión)", fontsize=9)

    # Panel 3: Boxplot pH
    ax3 = axes[2]
    data_box = [df.loc[regime == r, target].dropna().values for r in regs]
    bx = ax3.boxplot(data_box, patch_artist=True,
                     medianprops=dict(color="black", lw=1.5),
                     flierprops=dict(marker=".", markersize=1.5, alpha=0.3))
    for patch, reg in zip(bx["boxes"], regs):
        patch.set_facecolor(REGIME_COLORS[reg]); patch.set_alpha(0.75)
    ax3.set_xticklabels(regs, fontsize=9, rotation=15)
    ax3.axhline(PH_LOW,  color=PALETTE["good"], lw=1.0, ls="--",
                label=f"Banda [{PH_LOW}–{PH_HIGH}]")
    ax3.axhline(PH_HIGH, color=PALETTE["good"], lw=1.0, ls="--")
    ax3.set_ylabel(r"$\mathrm{pH}$"); ax3.legend(fontsize=8)
    ax3.set_title("Distribución del pH por régimen", fontsize=9)

    label_panels(list(axes))
    if not PUBLICATION_MODE:
        fig.suptitle("EX03 — Caracterización estadística de regímenes operacionales", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "EX03_estadisticas_regimen", dirs, log)


def fig_EX04_matriz_correlacion(df_op, target, features, n_lags_corr, dirs, log):
    """
    Correlación de Pearson entre pH y todas las features (incluyendo lags).
    Responde RQ2: ¿lags o exógenas?
    """
    section(log, "ACTO 1C — CORRELACIONES CON pH (incluye lags)", rq="RQ2")

    data = df_op[[target] + features].copy()

    # Crear lags del pH
    lag_names = []
    for lag in range(1, n_lags_corr + 1):
        name = f"pH_lag{lag}"
        data[name] = data[target].shift(lag)
        lag_names.append(name)

    data = data.dropna()

    # ---------------------------------------------------------
    # Correlaciones con el target
    # ---------------------------------------------------------
    corr_with_ph = []

    for col in features + lag_names:
        r, p = stats.pearsonr(data[target], data[col])

        corr_with_ph.append({
            "Variable": col,
            "r_Pearson": r,
            "p_valor": p,
            "Tipo": "Lag pH" if "lag" in col else "Exógena SCADA"
        })

        log.info(f"  {col:<38}  r={r:+.4f}  p={p:.3e}")

    df_corr = (
        pd.DataFrame(corr_with_ph)
        .sort_values("r_Pearson", key=abs, ascending=False)
    )

    save_csv(df_corr, "EX_correlaciones_con_pH", dirs, log)

    # ---------------------------------------------------------
    # Figura: barras horizontales
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(FIG_2COL, 4.5))

    df_sorted = df_corr.sort_values("r_Pearson", key=abs)

    colors_bar = [
        PALETTE["lag"] if t == "Lag pH" else PALETTE["exog"]
        for t in df_sorted["Tipo"]
    ]

    bars = ax.barh(
        range(len(df_sorted)),
        df_sorted["r_Pearson"],
        color=colors_bar,
        alpha=0.85,
        edgecolor="white"
    )

    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(
        df_sorted["Variable"].str.replace("_", " "),
        fontsize=8
    )

    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(0.3, color="gray", lw=0.6, ls="--", alpha=0.5)
    ax.axvline(-0.3, color="gray", lw=0.6, ls="--", alpha=0.5)

    ax.set_xlabel(r"Correlación de Pearson $r$ con el $\mathrm{pH}$")

    ax.set_title(
        "Correlación lineal con pH\n"
        "Naranja = lags del pH   |   Azul = variables SCADA"
    )

    patches_leg = [
        mpatches.Patch(
            color=PALETTE["lag"],
            alpha=0.85,
            label="Lags del pH"
        ),
        mpatches.Patch(
            color=PALETTE["exog"],
            alpha=0.85,
            label="Variables SCADA"
        ),
    ]

    ax.legend(handles=patches_leg, fontsize=8, loc="lower right")

    # Mostrar el valor de r al final de cada barra
    for bar, value in zip(bars, df_sorted["r_Pearson"]):
        ax.text(
            value + (0.01 if value >= 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=7,
        )

    label_panels([ax])

    if not PUBLICATION_MODE:
        fig.suptitle(
            "EX04 — Correlaciones: ¿lags del pH o variables SCADA predicen más?\n"
            "→ RQ2: distribución de información predictiva",
            y=1.02,
        )

    fig.tight_layout()
    save_fig(fig, "EX04_matriz_correlacion", dirs, log)

    return df_corr

# ===============================================================================
# ACTO 2 — DINÁMICA: ¿Cómo funciona el proceso temporalmente?
# ===============================================================================

def fig_DY01_arranque_perfil(df, target, regime, arranque_min, dirs, log):
    """
    Perfil temporal del pH durante arranques.
    Justifica el umbral elegido por criterio físico.
    """
    section(log, "ACTO 2A — PERFIL TEMPORAL DE ARRANQUES", rq="RQ5")
    log.info("  Justificación física del umbral ARRANQUE: minuto de estabilización")

    reg_arr = (regime == "ARRANQUE").values
    in_par  = (regime == "PARADA").values
    starts  = []
    i = 0
    while i < len(reg_arr):
        if in_par[i]:
            j = i
            while j < len(reg_arr) and in_par[j]:
                j += 1
            if j < len(reg_arr) and reg_arr[j]:
                starts.append(j)
            i = j
        else:
            i += 1

    log.info(f"  Eventos de arranque detectados: {len(starts)}")
    profiles = []
    for s in starts:
        end = min(s + 120, len(df))
        seg = df[target].iloc[s:end].values
        if len(seg) >= 30:
            profiles.append(seg)

    if not profiles:
        log.warning("  Insuficientes perfiles de arranque para análisis")
        return None, starts

    max_l  = max(len(p) for p in profiles)
    matrix = np.full((len(profiles), max_l), np.nan)
    for k, p in enumerate(profiles):
        matrix[k, :len(p)] = p
    mean_p = np.nanmean(matrix, axis=0)
    std_p  = np.nanstd(matrix, axis=0)
    n_val  = np.sum(~np.isnan(matrix), axis=0)

    # Tiempo de estabilización
    in_band_idx = np.where((mean_p >= PH_LOW) & (mean_p <= PH_HIGH))[0]
    stab_mean   = int(in_band_idx[0]) if len(in_band_idx) > 0 else None
    stab_times  = []
    for p in profiles:
        idx = np.where((p >= PH_LOW) & (p <= PH_HIGH))[0]
        if len(idx) > 0:
            stab_times.append(int(idx[0]))
    p25 = int(np.percentile(stab_times, 25)) if stab_times else None
    p50 = int(np.percentile(stab_times, 50)) if stab_times else None
    p75 = int(np.percentile(stab_times, 75)) if stab_times else None

    if stab_times:
        log.info(f"  Estabilización pH (ingresa a banda [7.2–7.3]):")
        log.info(f"    Media perfil: {stab_mean} min  |  P25={p25}  P50={p50}  P75={p75} min")
        log.info(f"    n eventos con estabilización registrada: {len(stab_times)}")
        log.info(f"  Umbral usado: {arranque_min} min (conservador, cubre P75={p75})")

    t_ax = np.arange(len(mean_p))
    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.2))

    # Panel 1: Perfil medio con percentiles
    ax = axes[0]
    ax.plot(t_ax, mean_p, color=PALETTE["accent"], lw=2.0, label="Media (n eventos)")
    ax.fill_between(t_ax, mean_p - std_p, mean_p + std_p, color=PALETTE["accent"], alpha=0.20, label="±1sigma")
    ax.axhspan(PH_LOW, PH_HIGH, color=PALETTE["good"], alpha=0.20)
    ax.axhline(PH_LOW, color=PALETTE["good"], lw=0.9, ls="--")
    ax.axhline(PH_HIGH, color=PALETTE["good"], lw=0.9, ls="--")
    if stab_mean is not None:
        ax.axvline(stab_mean, color=PALETTE["warn"], lw=1.5, ls="--", label=f"Estabilización media: {stab_mean} min")
    ax.axvline(arranque_min, color=PALETTE["target"], lw=1.5, ls=":", label=f"Umbral elegido: {arranque_min} min (conservador)")
    ax.set_xlim(0, min(100, len(mean_p)))
    ax.set_xlabel("Minutos post-parada")
    ax.set_ylabel("pH")
    ax.set_title(f"Perfil temporal del pH durante arranques\nn={len(profiles)} eventos | Estabilización P75={p75} min")
    ax.legend(fontsize=8)



    # Panel 2: Distribución de tiempos de estabilización
    ax2 = axes[1]
    if stab_times:
        ax2.hist(stab_times, bins=15, color=PALETTE["accent"],
                 alpha=0.75, edgecolor="white")
        ax2.axvline(p50, color=PALETTE["warn"], lw=1.5, ls="--",
                    label=f"Mediana: {p50} min")
        ax2.axvline(p75, color=PALETTE["target"], lw=1.5, ls=":",
                    label=f"P75: {p75} min (umbral recomendado)")
        ax2.axvline(arranque_min, color="black", lw=1.5, ls="-",
                    label=f"Umbral elegido: {arranque_min} min")
        ax2.set_xlabel("Minutos hasta estabilización"); ax2.set_ylabel("N eventos")
        ax2.set_title("Distribución de tiempos de estabilización\n"
                      "por evento de arranque")
        ax2.legend(fontsize=8)

    label_panels(axes)
    if not PUBLICATION_MODE:
        fig.suptitle("DY01 — Dinámica del arranque: justificación física del umbral de exclusión\n"
                 "→ RQ5: dinámica temporal del proceso industrial", y=1.005)
    fig.tight_layout()
    save_fig(fig, "DY01_perfil_arranques", dirs, log)
    return dict(mean=mean_p, std=std_p, n=n_val,
                stabilize=stab_mean, p75=p75, n_events=len(profiles)), starts


def fig_DY02_lag_optimo(df_op, target, max_lags_plot, dirs, log, chosen_lags=7):
    """
    PACF del pH y curva RMSE vs número de lags.
    Responde RQ5: ¿Cuánta memoria tiene el proceso?
    Responde RQ2: ¿Hasta qué lag vale incluir?
    """
    section(log, "ACTO 2B — ANÁLISIS DE LAGS ÓPTIMOS / MEMORIA DEL PROCESO",
            rq="RQ5")

    ph_clean = df_op[target].dropna().values
    n_lags_acf = min(max_lags_plot, len(ph_clean) // 5)
    acf_v  = acf(ph_clean,  nlags=n_lags_acf)
    pacf_v = pacf(ph_clean, nlags=min(n_lags_acf, 40))
    ci_a   = 1.96 / np.sqrt(len(ph_clean))

    # Curva RMSE vs número de lags (Ridge ARX)
    lag_range  = list(range(0, max_lags_plot + 1))
    rmse_lags  = []
    r2_lags    = []
    split_frac = 0.80

    for nl in lag_range:
        data = df_op[[target]].copy()
        lag_names = []
        for lag in range(1, nl + 1):
            lname = f"lag{lag}"
            data[lname] = data[target].shift(lag)
            lag_names.append(lname)
        data = data.dropna()
        if len(lag_names) == 0:
            rmse_lags.append(np.std(data[target].values)); r2_lags.append(0)
            continue
        X = data[lag_names].values; y = data[target].values
        sp = int(len(X) * split_frac)
        if sp < 100:
            rmse_lags.append(np.nan); r2_lags.append(np.nan); continue
        m = Ridge(alpha=1.0); m.fit(X[:sp], y[:sp])
        yp = m.predict(X[sp:])
        rmse_lags.append(np.sqrt(mean_squared_error(y[sp:], yp)))
        r2_lags.append(r2_score(y[sp:], yp))
        log.info(f"  n_lags={nl:>2}  RMSE={rmse_lags[-1]:.5f}  R²={r2_lags[-1]:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(FIG_2COL, 3.2))

    # ACF
    ax = axes[0]
    ax.bar(range(len(acf_v)), acf_v, color=PALETTE["accent"], alpha=0.75, width=0.6)
    ax.axhline( ci_a, color="gray", ls="--", lw=0.8, label="IC 95%")
    ax.axhline(-ci_a, color="gray", ls="--", lw=0.8)
    ax.axvline(chosen_lags, color=PALETTE["target"], lw=1.2, ls=":",
               label=f"Lags elegidos: {chosen_lags}")
    ax.set_xlabel(r"Lag $k$ (min)"); ax.set_ylabel("ACF")
    ax.set_title("Autocorrelación del pH (ACF)\nMemoria temporal del proceso")
    ax.legend(fontsize=8); ax.set_xlim(0, n_lags_acf + 1)

    # PACF
    ax2 = axes[1]
    ax2.bar(range(len(pacf_v)), pacf_v, color=PALETTE["warn"], alpha=0.75, width=0.6)
    ax2.axhline( ci_a, color="gray", ls="--", lw=0.8, label="IC 95%")
    ax2.axhline(-ci_a, color="gray", ls="--", lw=0.8)
    ax2.axvline(chosen_lags, color=PALETTE["target"], lw=1.2, ls=":",
                label=f"Lags elegidos: {chosen_lags}")
    ax2.set_xlabel(r"Lag $k$ (min)"); ax2.set_ylabel("PACF")
    ax2.set_title("Autocorrelación parcial (PACF)\nOrden real del proceso AR")
    ax2.legend(fontsize=8); ax2.set_xlim(0, min(40, n_lags_acf) + 1)

    # Curva RMSE vs lags
    ax3 = axes[2]
    valid = [(l, r) for l, r in zip(lag_range, rmse_lags) if not np.isnan(r)]
    xl, yl = zip(*valid) if valid else ([], [])
    ax3.plot(xl, yl, "o-", color=PALETTE["accent"], lw=1.5, ms=6)
    ax3.axvline(chosen_lags, color=PALETTE["target"], lw=1.5, ls=":",
                label=f"Elegido: {chosen_lags} lags")
    if valid:
        best_lag = xl[np.argmin(yl)]
        ax3.axvline(best_lag, color=PALETTE["good"], lw=1.0, ls="--",
                    label=f"Óptimo: {best_lag} lags")
    ax3.set_xlabel("Número de lags incluidos")
    ax3.set_ylabel(r"$\mathrm{RMSE}$ (Ridge ARX, test)")
    ax3.set_title("RMSE vs número de lags\n(Ridge ARX, solo pH autorregresivo)")
    ax3.legend(fontsize=8)

    label_panels(axes)
    if not PUBLICATION_MODE:
        fig.suptitle("DY02 — Memoria del proceso: ACF, PACF y curva RMSE vs lags\n"
                 "→ RQ5: dinámica  |  RQ2: cuánta memoria capturar", y=1.005)
    fig.tight_layout()
    save_fig(fig, "DY02_analisis_lags_optimo", dirs, log)

    # Guardar curva RMSE como CSV
    df_lag_curve = pd.DataFrame({"n_lags": lag_range, "RMSE": rmse_lags, "R2": r2_lags})
    save_csv(df_lag_curve, "DY_curva_rmse_vs_lags", dirs, log)
    return df_lag_curve


def fig_DY03_sensibilidad_umbral(df, target, features, args, dirs, log):
    """
    RMSE vs umbral de flujo (flujo_min) para todos los modelos — en una sola figura.
    Verifica robustez del umbral elegido por criterio físico.

    Nota: desde la segmentación episódica (v5+), el parámetro que controla la
    detección de PARADA/ARRANQUE es flujo_min (no arranque_min, que ahora solo
    se usa en el análisis de estabilización física de DY01). Por eso la
    sensibilidad se mide variando flujo_min.
    """
    section(log, "ACTO 2C — SENSIBILIDAD AL UMBRAL DE FLUJO", rq="RQ5")
    log.info("  El umbral se eligió por criterio físico (gap entre PARADA y OPERACION).")
    log.info("  Este análisis verifica que el RMSE sea robusto al umbral.")

    delta = max(args.flujo_min * 0.25, 10.0)
    thresholds = sorted({round(args.flujo_min - delta), round(args.flujo_min - delta / 2),
                          round(args.flujo_min), round(args.flujo_min + delta / 2),
                          round(args.flujo_min + delta)})
    dummy_log   = logging.getLogger("dummy")
    dummy_log.addHandler(logging.NullHandler())

    # Pre-calcular datasets por umbral
    thr_data = {}
    for thr in thresholds:
        args_tmp = argparse.Namespace(**vars(args))
        args_tmp.flujo_min = thr
        reg_tmp, _, _ = detect_regimes(df, target, features, args_tmp,
                                        dummy_log, verbose=False)
        df_op_tmp = df[reg_tmp == "OPERACION"].copy().reset_index(drop=True)
        if len(df_op_tmp) < 500:
            continue
        data_tmp, feats_tmp = build_features(df_op_tmp, target, features,
                                              args.lags, dummy_log, verbose=False)
        thr_data[thr] = {
            "n_arr": (reg_tmp == "ARRANQUE").sum(),
            "n_op":  (reg_tmp == "OPERACION").sum(),
            "X": data_tmp[feats_tmp].values,
            "y": data_tmp[target].values,
        }

    rows_sens = []
    results_by_model = {}
    for name, (cls, kw) in MODEL_DEFS.items():
        model_rmses = {}
        for thr, td in thr_data.items():
            X, y = td["X"], td["y"]
            sp   = int(len(X) * 0.80)
            m    = cls(**kw); m.fit(X[:sp], y[:sp])
            rmse = np.sqrt(mean_squared_error(y[sp:], m.predict(X[sp:])))
            model_rmses[thr] = rmse
            marker = " ←" if thr == round(args.flujo_min) else ""
            log.info(f"  {name:<22}  flujo_min={thr:>4}  "
                     f"N_arr={td['n_arr']:>5}  RMSE={rmse:.5f}{marker}")
            rows_sens.append({"Modelo": name, "Flujo_min": thr,
                               "N_arranque": td["n_arr"], "N_operacion": td["n_op"],
                               "RMSE": rmse})
        results_by_model[name] = model_rmses

    save_csv(pd.DataFrame(rows_sens), "DY_sensibilidad_umbral_flujo", dirs, log)

    ref_thr = round(args.flujo_min)
    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.2))

    ax = axes[0]
    for name in results_by_model:
        thrs  = sorted(results_by_model[name].keys())
        rmses = [results_by_model[name][t] for t in thrs]
        st = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-"})
        ax.plot(thrs, rmses, color=st["color"], ls=st["ls"],
                lw=1.5, ms=6, marker="o", label=name)
    ax.axvline(ref_thr, color="black", lw=1.5, ls="--",
               label=f"Umbral elegido ({ref_thr} m³/h)")
    ax.set_xlabel("Umbral de flujo — flujo_min (m³/h)")
    ax.set_ylabel("RMSE (test)")
    ax.set_title("RMSE vs umbral de flujo — todos los modelos\n"
                 "Umbral elegido por criterio físico, no por RMSE")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    for name in results_by_model:
        thrs  = sorted(results_by_model[name].keys())
        rmses = [results_by_model[name][t] for t in thrs]
        if ref_thr not in results_by_model[name]:
            continue
        rmse_ref = results_by_model[name][ref_thr]
        delta_pct = [(r - rmse_ref) / rmse_ref * 100 for r in rmses]
        st2 = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-"})
        ax2.plot(thrs, delta_pct, color=st2["color"], ls=st2["ls"],
                 lw=1.5, ms=6, marker="o", label=name)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axvline(ref_thr, color="black", lw=1.5, ls="--",
                label=f"Referencia ({ref_thr} m³/h)")
    ax2.set_xlabel("Umbral de flujo — flujo_min (m³/h)")
    ax2.set_ylabel("ΔRMSE vs umbral elegido (%)")
    ax2.set_title("Sensibilidad relativa del RMSE\n"
                  "Positivo = peor que el umbral elegido")
    ax2.legend(fontsize=8)

    label_panels(axes)
    if not PUBLICATION_MODE:
        fig.suptitle("DY03 — Robustez del umbral de flujo (segmentación de regímenes)\n"
                 "→ RQ5: sensibilidad del modelo al criterio de segmentación", y=1.005)
    fig.tight_layout()
    save_fig(fig, "DY03_sensibilidad_umbral_flujo", dirs, log)
    return results_by_model


# ===============================================================================
# ACTO 3 — MODELADO: ¿Qué predice el pH?
# ===============================================================================

def build_features(df_op, target, features, n_lags, log, verbose=True):
    data      = df_op[[target] + features].copy()
    lag_names = []
    for lag in range(1, n_lags + 1):
        name = f"{target}_lag{lag}"
        data[name] = data[target].shift(lag)
        lag_names.append(name)
    data     = data.dropna().reset_index(drop=True)
    all_feats = features + lag_names
    if verbose:
        log.info(f"  Features: {len(features)} exógenas + {len(lag_names)} lags de pH"
                 f" = {len(all_feats)} total  |  N tras dropna: {len(data)}")
    return data, all_feats


def _acf_sig_lag(residuos, max_lags=50):
    ci = 1.96 / np.sqrt(len(residuos))
    av = acf(residuos, nlags=min(max_lags, len(residuos) // 5))
    last = 0
    for i in range(1, len(av)):
        if abs(av[i]) > ci:
            last = i
    return last


def compute_metrics(y_true, y_pred, label, log, reports, tag=""):
    rmse    = np.sqrt(mean_squared_error(y_true, y_pred))
    mae     = mean_absolute_error(y_true, y_pred)
    r2      = r2_score(y_true, y_pred)
    dw      = durbin_watson(y_true - y_pred)
    bias    = np.mean(y_true - y_pred)
    p005    = np.mean(np.abs(y_true - y_pred) <= 0.05) * 100
    p010    = np.mean(np.abs(y_true - y_pred) <= 0.10) * 100
    acf_lag = _acf_sig_lag(y_true - y_pred)
    dw_flag = "[OK]" if 1.5 < dw < 2.5 else "[!]"
    log.info(f"  {label:<22}  RMSE={rmse:.5f}  R²={r2:.4f}  "
             f"DW={dw:.4f}{dw_flag}  ±0.05={p005:.1f}%  bias={bias:+.4f}")
    reports.append(f"{tag}{label}: RMSE={rmse:.5f}, R²={r2:.4f}, DW={dw:.4f}, "
                   f"MAE={mae:.5f}, bias={bias:+.5f}, ±0.05={p005:.1f}%, "
                   f"±0.10={p010:.1f}%, ACF_sig={acf_lag}")
    return dict(rmse=rmse, mae=mae, r2=r2, dw=dw, bias=bias,
                p005=p005, p010=p010, acf_lag=acf_lag)


def baseline_ar1(y_tr, y_te, log, reports):
    section(log, "ACTO 3A — BASELINE AR(1): límite inferior de referencia", rq="RQ3")
    y_all = np.concatenate([y_tr, y_te])
    A = np.column_stack([np.ones(len(y_tr) - 1), y_tr[:-1]])
    coef, _, _, _ = np.linalg.lstsq(A, y_tr[1:], rcond=None)
    intercept, slope = coef
    log.info(f"  AR(1): pH_t = {intercept:.4f} + {slope:.4f} × pH_{{t-1}}")
    y_lag  = np.concatenate([[y_tr[-1]], y_te[:-1]])
    y_pred = intercept + slope * y_lag
    m = compute_metrics(y_te, y_pred, "AR(1) baseline", log, reports, "BASELINE_")
    log.info("  - Si RMSE(modelo) ~ RMSE(AR(1)) → las features ML no agregan valor real")
    m.update({"y_pred": y_pred, "y_te": y_te, "intercept": intercept, "slope": slope})
    return m


def train_models(X_tr, X_te, y_tr, y_te, all_feats, log, reports):
    section(log, "ACTO 3B — ENTRENAMIENTO DE MODELOS ML", rq="RQ3")
    tscv    = TimeSeriesSplit(n_splits=5)
    results = {}

    for name, (cls, kw) in MODEL_DEFS.items():
        # Cross-validation en train
        cv_rmse = []
        for tr_idx, te_idx in tscv.split(X_tr):
            m = cls(**kw); m.fit(X_tr[tr_idx], y_tr[tr_idx])
            cv_rmse.append(np.sqrt(mean_squared_error(y_tr[te_idx],
                                                       m.predict(X_tr[te_idx]))))
        cv_mean, cv_std = np.mean(cv_rmse), np.std(cv_rmse)

        # Entrenamiento final
        model = cls(**kw); model.fit(X_tr, y_tr)
        y_pred    = model.predict(X_te)
        y_pred_tr = model.predict(X_tr)
        rmse_tr   = np.sqrt(mean_squared_error(y_tr, y_pred_tr))

        m = compute_metrics(y_te, y_pred, name, log, reports, "ML_")
        overfit = "[!] SOBREAJUSTE" if m["rmse"] / rmse_tr > 3 else "OK"
        log.info(f"    CV-RMSE={cv_mean:.5f}±{cv_std:.5f}  "
                 f"RMSE_train={rmse_tr:.5f}  ratio={m['rmse']/rmse_tr:.2f}  {overfit}")

        fi = (model.feature_importances_.astype(float)
              if hasattr(model, "feature_importances_")
              else np.abs(model.coef_).astype(float)
              if hasattr(model, "coef_") else np.zeros(X_tr.shape[1]))

        m.update(dict(y_pred=y_pred, y_te=y_te,
                      cv_mean=cv_mean, cv_std=cv_std, cv_rmse=cv_rmse,
                      rmse_tr=rmse_tr, fi=fi, model_obj=model))
        results[name] = m

    best = min(results, key=lambda n: results[n]["rmse"])
    log.info(f"\n  → Mejor modelo: {best}  RMSE={results[best]['rmse']:.5f}")
    return results, best


def decompose_variance(df_op, target, features, split_frac, log, reports, dirs, n_lags=7):
    """
    Descomposición de varianza (Ridge ARX lineal):
      (a) Solo exógenas SCADA
      (b) Solo lags de pH
      (c) Lags + exógenas (completo)
    Responde RQ1 y RQ2.
    """
    section(log, "ACTO 3C — DESCOMPOSICIÓN DE VARIANZA: lags vs exógenas",
            rq="RQ2")
    log.info("  Ridge ARX (lineal) para descomposición limpia sin sesgo de árboles")
    configs = [
        ("Solo exógenas\n(0 lags)",      features, 0),
        ("Solo lags pH\n(sin exóg.)",    [],       n_lags),
        ("Lags + exógenas\n(completo)",  features, n_lags),
    ]
    rows = []
    for label, feats, nl in configs:
        data = df_op[[target] + feats].copy()
        lag_names = []
        for lag in range(1, nl + 1):
            lname = f"{target}_lag{lag}"
            data[lname] = data[target].shift(lag)
            lag_names.append(lname)
        data    = data.dropna().reset_index(drop=True)
        all_f   = feats + lag_names
        if not all_f:
            continue
        X  = data[all_f].values; y = data[target].values
        sp = int(len(X) * split_frac)
        m  = Ridge(alpha=1.0); m.fit(X[:sp], y[:sp])
        yp = m.predict(X[sp:])
        rmse = np.sqrt(mean_squared_error(y[sp:], yp))
        r2   = r2_score(y[sp:], yp)
        dw   = durbin_watson(y[sp:] - yp)
        p005 = np.mean(np.abs(y[sp:] - yp) <= 0.05) * 100
        log.info(f"  {label.replace(chr(10),' '):<40}  RMSE={rmse:.5f}  "
                 f"R²={r2:.4f}  DW={dw:.4f}  ±0.05pH={p005:.1f}%")
        reports.append(f"DECOMP {label.replace(chr(10),' ')}: RMSE={rmse:.5f}, "
                       f"R²={r2:.4f}, DW={dw:.4f}")
        rows.append({"Configuración": label.replace("\n", " "), "RMSE": rmse,
                     "R2": r2, "DW": dw, "pct_005": p005, "n_features": len(all_f)})

    df_decomp = pd.DataFrame(rows)
    save_csv(df_decomp, "ML_descomposicion_varianza", dirs, log)

    # Ganancia marginal de exógenas
    r_lags = df_decomp[df_decomp["Configuración"].str.contains("Solo lags")]
    r_comp = df_decomp[df_decomp["Configuración"].str.contains("completo")]
    if len(r_lags) and len(r_comp):
        gain_rmse = r_lags["RMSE"].values[0] - r_comp["RMSE"].values[0]
        gain_pct  = gain_rmse / r_lags["RMSE"].values[0] * 100
        log.info(f"\n  -- Ganancia marginal de exógenas sobre lags solos:")
        log.info(f"     ΔRMSE = {gain_rmse:.5f} pH  ({gain_pct:.1f}%)")
        log.info(f"     ΔR²   = {r_comp['R2'].values[0] - r_lags['R2'].values[0]:.4f}")
        reports.append(f"DECOMP_GANANCIA_EXOGENAS: ΔRMSE={gain_rmse:.5f}, "
                       f"Δpct={gain_pct:.1f}%")

    return df_decomp


def gain_vs_ar1(results_op, ar1_rmse, log, reports, dirs):
    """Calcula y registra la ganancia de cada modelo vs AR(1)."""
    section(log, "ACTO 3D — GANANCIA vs AR(1): valor real del ML", rq="RQ1")
    log.info("  Si ganancia ~ 0% → el ML no supera el modelo trivial")
    rows = []
    for name in results_op:
        gain = (ar1_rmse - results_op[name]["rmse"]) / ar1_rmse * 100
        flag = "[OK] mejora" if gain > 0 else "[X] peor que AR(1)"
        log.info(f"  {name:<22}  RMSE={results_op[name]['rmse']:.5f}  "
                 f"Ganancia={gain:+.1f}%  {flag}")
        reports.append(f"GANANCIA_AR1 {name}: {gain:+.2f}%")
        rows.append({"Modelo": name, "RMSE": results_op[name]["rmse"],
                     "R2": results_op[name]["r2"], "DW": results_op[name]["dw"],
                     "bias": results_op[name]["bias"],
                     "pct_005": results_op[name]["p005"],
                     "pct_010": results_op[name]["p010"],
                     "CV_RMSE_mean": results_op[name]["cv_mean"],
                     "CV_RMSE_std": results_op[name]["cv_std"],
                     "Ganancia_vs_AR1_pct": round(gain, 2)})
    df_metrics = pd.DataFrame(rows)
    save_csv(df_metrics, "ML_metricas_comparativas", dirs, log)
    return df_metrics


def bootstrap_ci(results_op, n_iter, log, reports, dirs):
    section(log, "ACTO 3E — BOOTSTRAP IC 95%", rq="RQ3")
    rng = np.random.default_rng(42)
    ci_results = {}
    rows = []
    for name in results_op:
        r = results_op[name]
        y_te, y_pred = r["y_te"], r["y_pred"]
        n = len(y_te)
        boot_rmse, boot_r2 = [], []
        for _ in range(n_iter):
            idx = rng.integers(0, n, n)
            boot_rmse.append(np.sqrt(mean_squared_error(y_te[idx], y_pred[idx])))
            boot_r2.append(r2_score(y_te[idx], y_pred[idx]))
        rmse_ci = np.percentile(boot_rmse, [2.5, 97.5])
        r2_ci   = np.percentile(boot_r2,   [2.5, 97.5])
        ci_results[name] = dict(rmse_lo=rmse_ci[0], rmse_hi=rmse_ci[1],
                                r2_lo=r2_ci[0], r2_hi=r2_ci[1])
        log.info(f"  {name:<22}  RMSE IC=[{rmse_ci[0]:.5f}, {rmse_ci[1]:.5f}]  "
                 f"R² IC=[{r2_ci[0]:.4f}, {r2_ci[1]:.4f}]")
        reports.append(f"BOOTSTRAP {name}: RMSE_CI=[{rmse_ci[0]:.5f},{rmse_ci[1]:.5f}]  "
                       f"R2_CI=[{r2_ci[0]:.4f},{r2_ci[1]:.4f}]")
        rows.append({"Modelo": name,
                     "RMSE_lo": rmse_ci[0], "RMSE_hi": rmse_ci[1],
                     "R2_lo": r2_ci[0], "R2_hi": r2_ci[1]})
    save_csv(pd.DataFrame(rows), "ML_bootstrap_IC95", dirs, log)
    return ci_results


def diebold_mariano_test(y_true, pred_a, pred_b, h=1, loss="se"):
    """
    Test de Diebold-Mariano (1995) con corrección de muestra finita de
    Harvey, Leybourne & Newbold (1997) para comparar la precisión predictiva
    de dos modelos sobre la MISMA serie de test.

    H0: ambos modelos tienen igual precisión predictiva esperada (E[d_t]=0)
    donde d_t = loss(e_a,t) - loss(e_b,t), e = y_true - y_pred.

    loss="se"  -> error cuadrático (consistente con RMSE)
    h: horizonte de pronóstico (afecta el truncamiento del estimador de
       varianza de largo plazo; h=1 para predicción a 1 paso).

    Devuelve (DM_stat, p_value). DM>0 indica que el modelo A tiene mayor
    pérdida (peor) que B; p_value < 0.05 indica diferencia significativa.
    """
    e_a = np.asarray(y_true) - np.asarray(pred_a)
    e_b = np.asarray(y_true) - np.asarray(pred_b)
    if loss == "se":
        l_a, l_b = e_a ** 2, e_b ** 2
    else:
        l_a, l_b = np.abs(e_a), np.abs(e_b)
    d = l_a - l_b
    n = len(d)
    d_mean = d.mean()

    # Varianza de largo plazo con autocovarianzas hasta lag (h-1),
    # como especifica la formulación original de Diebold-Mariano.
    gamma0 = np.var(d, ddof=0)
    var_d = gamma0
    for lag in range(1, h):
        cov = np.cov(d[lag:], d[:-lag])[0, 1] if n > lag else 0.0
        var_d += 2 * cov
    var_d = max(var_d, 1e-12)  # evitar división por cero en series degeneradas

    dm_stat = d_mean / np.sqrt(var_d / n)

    # Corrección de muestra finita (Harvey-Leybourne-Newbold 1997)
    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat_corrected = dm_stat * hln_factor

    p_value = 2 * (1 - stats.t.cdf(np.abs(dm_stat_corrected), df=n - 1))
    return dm_stat_corrected, p_value


def pairwise_dm_tests(results_op, log, reports, dirs):
    """
    Aplica Diebold-Mariano a todos los pares de modelos sobre el mismo
    conjunto de test, con corrección FDR (Benjamini-Hochberg) por el número
    de comparaciones. Responde directamente: ¿hay un modelo estadísticamente
    superior, o las diferencias de RMSE observadas están dentro del ruido?
    """
    section(log, "ACTO 3F — TEST PAREADO ENTRE MODELOS (Diebold-Mariano)", rq="RQ3")
    log.info("  H0: igual precisión predictiva esperada entre cada par de modelos.")
    log.info("  Corrección FDR (Benjamini-Hochberg) por comparaciones múltiples.")

    names = list(results_op.keys())
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    raw_rows = []
    for a, b in pairs:
        y_te = results_op[a]["y_te"]
        # Verificación de alineación: mismo conjunto de test para ambos modelos
        assert len(y_te) == len(results_op[b]["y_te"]), \
            f"DM test requiere el mismo y_te para {a} y {b}"
        dm_stat, p_val = diebold_mariano_test(
            y_te, results_op[a]["y_pred"], results_op[b]["y_pred"], h=1, loss="se")
        rmse_a = np.sqrt(mean_squared_error(y_te, results_op[a]["y_pred"]))
        rmse_b = np.sqrt(mean_squared_error(y_te, results_op[b]["y_pred"]))
        mejor = a if rmse_a < rmse_b else b
        raw_rows.append({"Modelo_A": a, "Modelo_B": b, "DM_stat": dm_stat,
                          "p_value": p_val, "RMSE_A": rmse_a, "RMSE_B": rmse_b,
                          "Mejor_puntual": mejor})

    df_dm = pd.DataFrame(raw_rows)
    if len(df_dm) > 0:
        pvals = df_dm["p_value"].values
        n_tests = len(pvals)
        order = np.argsort(pvals)
        ranks = np.empty(n_tests, dtype=int)
        ranks[order] = np.arange(1, n_tests + 1)
        p_adj_sorted = np.minimum.accumulate(
            (pvals[order] * n_tests / np.arange(1, n_tests + 1))[::-1])[::-1]
        p_adj = np.empty(n_tests)
        p_adj[order] = np.clip(p_adj_sorted, 0, 1)
        df_dm["p_value_FDR"] = p_adj
        df_dm["sig_FDR_0.05"] = p_adj < 0.05
    else:
        df_dm["p_value_FDR"] = []
        df_dm["sig_FDR_0.05"] = []

    n_sig = int(df_dm["sig_FDR_0.05"].sum()) if len(df_dm) else 0
    for _, row in df_dm.iterrows():
        flag = "*** SIG" if row["sig_FDR_0.05"] else "ns"
        log.info(f"  {row['Modelo_A']:<15} vs {row['Modelo_B']:<15}  "
                 f"DM={row['DM_stat']:+.3f}  p={row['p_value']:.4f}  "
                 f"p_FDR={row['p_value_FDR']:.4f}  [{flag}]  "
                 f"(mejor puntual: {row['Mejor_puntual']})")
        reports.append(f"DM_TEST {row['Modelo_A']} vs {row['Modelo_B']}: "
                       f"DM={row['DM_stat']:.3f}, p={row['p_value']:.4e}, "
                       f"p_FDR={row['p_value_FDR']:.4e}, sig={row['sig_FDR_0.05']}")

    log.info(f"  Resumen: {n_sig}/{len(df_dm)} pares con diferencia significativa "
             f"(FDR 5%)")
    reports.append(f"DM_TEST_RESUMEN: {n_sig}/{len(df_dm)} pares significativos (FDR 5%). "
                   f"{'Hay evidencia de un modelo superior.' if n_sig > 0 else 'Ninguna diferencia es estadísticamente significativa: no se puede declarar un modelo ganador con los datos disponibles.'}")

    save_csv(df_dm, "ML_diebold_mariano_pareado", dirs, log)
    return df_dm


def test_estacionariedad(series, name, log, reports, max_lags=None):
    """
    ADF (H0: raíz unitaria / no estacionaria) y KPSS (H0: estacionaria)
    sobre una serie. Se reportan ambos porque tienen hipótesis nulas
    opuestas: usarlos en conjunto evita conclusiones erróneas basadas en
    un solo test (práctica estándar en econometría de series temporales).
    """
    s = pd.Series(series).dropna().values
    adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(
        s, maxlag=max_lags, autolag="AIC")
    try:
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(
            s, regression="c", nlags="auto")
    except Exception as e:
        kpss_stat, kpss_p, kpss_lags = np.nan, np.nan, np.nan
        log.warning(f"  KPSS falló para {name}: {e}")

    adf_concl  = "estacionaria" if adf_p < 0.05 else "NO estacionaria (raíz unitaria)"
    kpss_concl = "NO estacionaria" if (not np.isnan(kpss_p) and kpss_p < 0.05) else "estacionaria"
    acuerdo = "[OK] ambos tests coinciden" if (
        (adf_p < 0.05) == (not np.isnan(kpss_p) and kpss_p >= 0.05)
    ) else "[!] tests discrepan (revisar tendencia/quiebres estructurales)"

    log.info(f"  [{name}]")
    log.info(f"    ADF:  stat={adf_stat:.4f}  p={adf_p:.4e}  lags={adf_lags}  -> {adf_concl}")
    log.info(f"    KPSS: stat={kpss_stat:.4f}  p={kpss_p if not np.isnan(kpss_p) else float('nan'):.4f}  "
             f"lags={kpss_lags}  -> {kpss_concl}")
    log.info(f"    {acuerdo}")
    reports.append(f"ESTACIONARIEDAD {name}: ADF_stat={adf_stat:.4f}, ADF_p={adf_p:.4e} ({adf_concl}); "
                   f"KPSS_stat={kpss_stat:.4f}, KPSS_p={kpss_p if not np.isnan(kpss_p) else float('nan'):.4f} ({kpss_concl}); "
                   f"{acuerdo}")
    return dict(serie=name, adf_stat=adf_stat, adf_p=adf_p, adf_lags=adf_lags,
                kpss_stat=kpss_stat, kpss_p=kpss_p, kpss_lags=kpss_lags,
                adf_conclusion=adf_concl, kpss_conclusion=kpss_concl,
                acuerdo=acuerdo)


def exportar_coeficientes_ridge(results_op, all_feats, dirs, log):
    """
    Extrae los coeficientes firmados del modelo Ridge ARX y los exporta a CSV.
    Permite verificar que beta_lag1 domina y que los coeficientes SCADA son negligibles
    (evidencia cuantitativa del techo informacional).
    """
    section(log, "ACTO 3G — COEFICIENTES RIDGE ARX (firmados)", rq="RQ2")
    if "Ridge ARX" not in results_op:
        log.warning("  Ridge ARX no encontrado en results_op — se omite exportación.")
        return None
    model = results_op["Ridge ARX"]["model_obj"]
    rows = []
    lag_coefs  = []
    scad_coefs = []
    for feat, coef in zip(all_feats, model.coef_):
        tipo = "Lag pH" if "lag" in feat.lower() else "SCADA"
        rows.append({"Feature": feat, "Tipo": tipo, "Coeficiente_beta": round(float(coef), 6)})
        if tipo == "Lag pH":
            lag_coefs.append(abs(coef))
        else:
            scad_coefs.append(abs(coef))
    rows.append({"Feature": "Intercepto", "Tipo": "Intercepto",
                 "Coeficiente_beta": round(float(model.intercept_), 6)})
    df_coef = pd.DataFrame(rows)
    save_csv(df_coef, "ML_ridge_arx_coeficientes", dirs, log)
    beta1 = model.coef_[0] if len(model.coef_) > 0 else float("nan")
    ratio = sum(lag_coefs) / max(sum(scad_coefs), 1e-12)
    log.info(f"  beta_lag1 = {beta1:.6f}  |  Σ|beta_lags| / Σ|beta_SCADA| = {ratio:.2f}")
    log.info("  → Dominancia del lag-1 confirma proceso autorregresivo de orden 1.")
    if ratio > 10:
        log.info("  → Coeficientes SCADA negligibles: techo informacional confirmado.")
    return df_coef


def power_analysis_dm(results_op, dirs, log, reports, delta_relevante=0.005):
    """
    Análisis de potencia estadística para el test Diebold-Mariano.
    Para cada par de modelos estima la potencia de detectar una diferencia
    de RMSE >= delta_relevante (umbral clínico/ingenieril de 0.005 pH).
    También calcula n mínimo para potencia del 80 %.

    Esto responde la pregunta del revisor: ¿no-rechazo = evidencia de igualdad,
    o simplemente el test tiene poca potencia para este tamaño de muestra?
    """
    section(log, "ACTO 3H — ANÁLISIS DE POTENCIA DM (delta_relevante=0.005 pH)", rq="RQ3")
    names = list(results_op.keys())
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    rows = []
    alpha = 0.05
    for a, b in pairs:
        y_te   = np.asarray(results_op[a]["y_te"])
        pred_a = np.asarray(results_op[a]["y_pred"])
        pred_b = np.asarray(results_op[b]["y_pred"])
        n      = len(y_te)
        rmse_a = float(np.sqrt(np.mean((y_te - pred_a) ** 2)))
        rmse_b = float(np.sqrt(np.mean((y_te - pred_b) ** 2)))
        # Diferencial de pérdidas cuadráticas
        d      = (y_te - pred_a) ** 2 - (y_te - pred_b) ** 2
        sigma_d = float(np.std(d, ddof=1))
        # Corrección HLN (h=1)
        hln    = float(np.sqrt((n + 1 - 2 + 1.0 * (1 - 1) / n) / n))
        # Efecto mínimo detectable en escala de diferencia de pérdidas
        rmse_mean = (rmse_a + rmse_b) / 2.0
        delta_d   = 2.0 * rmse_mean * delta_relevante
        # Parámetro de no-centralidad
        se_dbar   = sigma_d / np.sqrt(n) * hln if sigma_d > 1e-12 else 1e-12
        ncp       = delta_d / se_dbar
        t_crit    = stats.t.ppf(1 - alpha / 2, df=n - 1)
        # Potencia (bilateral)
        poder_frac = (1 - stats.t.cdf(t_crit - ncp, df=n - 1)
                      + stats.t.cdf(-t_crit - ncp, df=n - 1))
        poder_pct  = round(float(poder_frac) * 100, 1)
        # n mínimo para 80 % de potencia
        t_80       = stats.t.ppf(0.80, df=n - 1)
        n_min_raw  = ((t_crit + t_80) * sigma_d / (delta_d / hln)) ** 2 if delta_d > 1e-12 else float("nan")
        n_min      = int(np.ceil(n_min_raw)) if not np.isnan(n_min_raw) else -1
        rows.append({
            "Modelo_A":           a,
            "Modelo_B":           b,
            "n_test":             n,
            "RMSE_A":             round(rmse_a, 6),
            "RMSE_B":             round(rmse_b, 6),
            "sigma_d":            round(sigma_d, 6),
            "delta_relevante_pH": delta_relevante,
            "delta_d":            round(delta_d, 8),
            "NCP":                round(ncp, 4),
            "Potencia_pct":       poder_pct,
            "n_min_80pct":        n_min,
        })
        log.info(f"  {a:<15} vs {b:<15}  "
                 f"potencia={poder_pct:.1f}%  n_min_80%={n_min}")
        reports.append(f"DM_POWER {a} vs {b}: "
                       f"potencia={poder_pct:.1f}%, n_min_80%={n_min}, "
                       f"NCP={ncp:.4f}")

    df_power = pd.DataFrame(rows)
    save_csv(df_power, "ML_dm_power_analysis", dirs, log)
    low_power = df_power[df_power["Potencia_pct"] < 80]
    if len(low_power):
        log.info(f"  [!] {len(low_power)} par(es) con potencia < 80% — "
                 f"no-rechazo no implica equivalencia.")
    else:
        log.info("  [OK] Todos los pares tienen potencia >= 80%.")
    return df_power


def fig_ML01_resumen_tabla(results_op, ar1_m, ci_results, df_decomp, dirs, log):
    """
    Figura única con tabla resumen publicable y comparativa de métricas.
    Responde RQ1, RQ2, RQ3.
    """
    nombres = [n for n in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]
               if n in results_op]
    ar1_rmse = ar1_m["rmse"]

    fig = plt.figure(figsize=(FIG_2COL, 4.5))
 
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=1, wspace=0.35)

    # -- Panel 1: RMSE + IC 95% + referencia AR(1)
    ax1 = fig.add_subplot(gs[0, 0])
    x   = np.arange(len(nombres)); w = 0.5
    rmses = [results_op[n]["rmse"] for n in nombres]
    bars  = ax1.bar(x, rmses, w,
                    color=[MODEL_STYLES.get(n, {"color": "#888787"})["color"] for n in nombres],
                    alpha=0.85, edgecolor="white")
    if ci_results:
        lo  = [results_op[n]["rmse"] - ci_results[n]["rmse_lo"]
               for n in nombres if n in ci_results]
        hi  = [ci_results[n]["rmse_hi"] - results_op[n]["rmse"]
               for n in nombres if n in ci_results]
        if lo:
            ax1.errorbar(x[:len(lo)], rmses[:len(lo)],
                         yerr=[lo, hi], fmt="none",
                         color="black", capsize=4, lw=1.2)
    ax1.axhline(ar1_rmse, color=MODEL_STYLES.get("AR(1)", {"color": "#4DAC26"})["color"], lw=1.8, ls="--",
                label=f"AR(1) = {ar1_rmse:.4f}")
    for b, v in zip(bars, rmses):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x); ax1.set_xticklabels(nombres, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("RMSE (pH)")
    ax1.set_title("RMSE ± IC 95%\nvs baseline AR(1)")
    ax1.legend(fontsize=8)
 
    # -- Panel 2: Ganancia vs AR(1)
    ax2 = fig.add_subplot(gs[0, 1])
    gains = [(ar1_rmse - results_op[n]["rmse"]) / ar1_rmse * 100 for n in nombres]
    colors_g = [PALETTE["good"] if g > 0 else PALETTE["target"] for g in gains]
    bars2 = ax2.bar(x, gains, w, color=colors_g, alpha=0.85, edgecolor="white")
    ax2.axhline(0, color="black", lw=0.9)
    for b, v in zip(bars2, gains):
        ax2.text(b.get_x() + b.get_width() / 2,
                 v + (0.3 if v >= 0 else -0.8),
                 f"{v:+.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x); ax2.set_xticklabels(nombres, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Ganancia vs AR(1) (%)")
    ax2.set_title("Ganancia RMSE sobre AR(1)\n[OK] Verde = mejora  [X] Rojo = peor")
    
    # -- Panel 3: Durbin-Watson
    ax3 = fig.add_subplot(gs[0, 2])
    dws = [results_op[n]["dw"] for n in nombres]
    bars3 = ax3.bar(x, dws, w,
                    color=[MODEL_STYLES.get(n, {"color": "#888787"})["color"] for n in nombres],
                    alpha=0.85, edgecolor="white")
    ax3.axhline(1.5, color="orange", lw=1.0, ls="--", label="DW mín (1.5)")
    ax3.axhline(2.0, color=PALETTE["good"], lw=1.0, ls="--", label="DW ideal (2.0)")
    for b, v in zip(bars3, dws):
        f = "[OK]" if 1.5 < v < 2.5 else "[!]"
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}{f}",
                 ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(x); ax3.set_xticklabels(nombres, rotation=45, ha="right", fontsize=8)
    ax3.set_ylabel("Durbin-Watson")
    ax3.set_title("Durbin-Watson por modelo\nRidge ARX = referencia lineal")
    ax3.set_ylim(0, 2.9); ax3.legend(fontsize=8)

    # -- Panel 4: Descomposición de varianza
    ax4 = fig.add_subplot(gs[1, 0])
    if df_decomp is not None and len(df_decomp):
        cfgs = [c.replace("Solo exógenas", "Solo\nexóg.")
                 .replace("Solo lags pH", "Solo\nlags")
                 .replace("Lags + exógenas", "Lags +\nexóg.")
                for c in df_decomp["Configuración"].tolist()]
        rmses4 = df_decomp["RMSE"].tolist()
        cols4  = [PALETTE["exog"], PALETTE["lag"], PALETTE["accent"]][:len(cfgs)]
        bars4  = ax4.bar(range(len(cfgs)), rmses4, color=cols4, alpha=0.85, edgecolor="white")
        ax4.axhline(ar1_rmse, color=MODEL_STYLES.get("AR(1)", {"color": "#4DAC26"})["color"], lw=1.5, ls="--",
                    label=f"AR(1) = {ar1_rmse:.4f}")
        for b, v in zip(bars4, rmses4):
            ax4.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.5f}",
                     ha="center", va="bottom", fontsize=7)
        ax4.set_xticks(range(len(cfgs)))
        ax4.set_xticklabels(cfgs, rotation=45, fontsize=8)
        ax4.set_ylabel("RMSE (Ridge ARX)")
        ax4.set_title("Descomposición de varianza\n¿lags o exógenas?")
        ax4.legend(fontsize=8)

    # -- Panel 5: ±0.05 pH y ±0.10 pH
    ax5 = fig.add_subplot(gs[1, 1])
    p005_vals = [results_op[n]["p005"] for n in nombres]
    p010_vals = [results_op[n]["p010"] for n in nombres]
    w2 = 0.35
    x5 = np.arange(len(nombres))
    ax5.bar(x5 - w2/2, p005_vals, w2,
            color=[MODEL_STYLES.get(n, {"color": "#888787"})["color"] for n in nombres], alpha=0.85,
            edgecolor="white", label="±0.05 pH")
    ax5.bar(x5 + w2/2, p010_vals, w2,
            color=[MODEL_STYLES.get(n, {"color": "#888787"})["color"] for n in nombres], alpha=0.45,
            edgecolor="white", label="±0.10 pH")
    ax5.axhline(ar1_m["p005"], color=MODEL_STYLES.get("AR(1)", {"color": "#4DAC26"})["color"], lw=1.5, ls="--",
                label=f"AR(1) ±0.05={ar1_m['p005']:.1f}%")
    ax5.set_xticks(x5); ax5.set_xticklabels(nombres, rotation=45, ha="right", fontsize=8)
    ax5.set_ylabel("% predicciones dentro del error")
    ax5.set_title("Precisión: % dentro de ±0.05 y ±0.10 pH\n"
                  "Oscuro = ±0.05  Claro = ±0.10")
    ax5.legend(fontsize=8)

    # -- Panel 6: R²
    ax6 = fig.add_subplot(gs[1, 2])
    r2s = [results_op[n]["r2"] for n in nombres]
    bars6 = ax6.bar(x, r2s, w,
                    color=[MODEL_STYLES.get(n, {"color": "#888787"})["color"] for n in nombres],
                    alpha=0.85, edgecolor="white")
    ax6.axhline(ar1_m["r2"], color=MODEL_STYLES.get("AR(1)", {"color": "#4DAC26"})["color"], lw=1.5, ls="--",
                label=f"AR(1) R²={ar1_m['r2']:.3f}")
    for b, v in zip(bars6, r2s):
        ax6.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=8)
    ax6.set_xticks(x); ax6.set_xticklabels(nombres, rotation=45, ha="right", fontsize=8)
    ax6.set_ylabel("R²"); ax6.legend(fontsize=8)
    ax6.set_title("R² en test set")

    if not PUBLICATION_MODE:
        fig.suptitle("ML01 — Comparativa completa de modelos: RMSE, ganancia vs AR(1), DW, R², precisión y varianza\n"
                 "→ RQ1: valor predictivo SCADA  |  RQ2: lags vs exógenas  |  RQ3: mejor arquitectura",
                 y=1.005)
    save_fig(fig, "ML01_resumen_comparativo_modelos", dirs, log)


def fig_ML02_real_vs_pred(results_op, split, ar1_m, dirs, log):
    """Serie real vs predicha para todos los modelos (incluye AR(1))."""
    first   = next(iter(results_op.values()))
    y_te    = first["y_te"]
    x_te    = np.arange(split, split + len(y_te))
    nombres = [n for n in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]
               if n in results_op]

    fig, axes = plt.subplots(len(nombres), 1, figsize=(FIG_2COL, 2.8 * len(nombres)), sharex=True)
    if len(nombres) == 1:
        axes = [axes]

    for ax, name in zip(axes, nombres):
        r = results_op[name]
        ax.plot(x_te, y_te, color="black", lw=0.5, alpha=0.65, label="Real",
                rasterized=True)
        st = MODEL_STYLES.get(name, {"color": "#888787", "ls": "--", "lw": 0.8})
        ax.plot(x_te, r["y_pred"], color=st["color"], lw=st["lw"], ls=st["ls"],
                alpha=0.85, label=name, rasterized=True)
        ax.axhspan(PH_LOW, PH_HIGH, alpha=0.13, color=PALETTE["good"])
        ax.axhline(PH_LOW,  color=PALETTE["good"], lw=0.7, ls="--")
        ax.axhline(PH_HIGH, color=PALETTE["good"], lw=0.7, ls="--")
        ax.set_ylabel("pH")
        gain = (ar1_m["rmse"] - r["rmse"]) / ar1_m["rmse"] * 100
        dw_f = "[OK]" if 1.5 < r["dw"] < 2.5 else "[!]"
        ax.set_title(f"{name}  |  RMSE={r['rmse']:.5f}  R²={r['r2']:.4f}  "
                     f"DW={r['dw']:.4f}{dw_f}  Ganancia_AR1={gain:+.1f}%",
                     fontsize=9)
        ax.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlabel(f"Observación (test set | n={len(y_te)} obs ~ {len(y_te)/60:.0f} h)")
    label_panels(list(axes))
    if not PUBLICATION_MODE:
        fig.suptitle(f"ML02 — pH real vs predicho en test set (OPERACION)\n"
                     f"→ RQ3: desempeño en producción", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "ML02_real_vs_predicho", dirs, log)


def fig_ML03_residuos(results_op, split, dirs, log, reports):
    """Diagnóstico completo de residuos para el mejor modelo."""
    best_name = min(results_op, key=lambda n: results_op[n]["rmse"])
    r         = results_op[best_name]
    residuos  = r["y_te"] - r["y_pred"]
    y_pred    = r["y_pred"]

    n_sw = min(5000, len(residuos))
    _, sw_p = shapiro(residuos[:n_sw])
    lb = acorr_ljungbox(residuos, lags=[5, 10, 20], return_df=True)

    section(log, f"ACTO 3F — DIAGNÓSTICO DE RESIDUOS — {best_name}", rq="RQ3")
    log.info(f"  N_test={len(residuos)}  bias={residuos.mean():+.5f}  "
             f"DW={r['dw']:.4f}  SW_p={sw_p:.3e}  ACF_sig_lag={r['acf_lag']}")
    log.info(f"  LB: lag5 p={lb['lb_pvalue'].iloc[0]:.3e}  "
             f"lag10 p={lb['lb_pvalue'].iloc[1]:.3e}  "
             f"lag20 p={lb['lb_pvalue'].iloc[2]:.3e}")
    reports.append(f"RESIDUOS {best_name}: DW={r['dw']:.4f}, bias={residuos.mean():+.5f}, "
                   f"SW_p={sw_p:.3e}, ACF_sig={r['acf_lag']}")

    fig = plt.figure(figsize=(FIG_2COL, 8.0))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.32)

    # Residuos en el tiempo
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(residuos, color=PALETTE["resid"], lw=0.5, alpha=0.7, rasterized=True)
    ax1.axhline(0, color="black", lw=0.8)
    s2 = 2 * residuos.std()
    ax1.axhline( s2, color=PALETTE["warn"], lw=0.8, ls="--", label="±2sigma")
    ax1.axhline(-s2, color=PALETTE["warn"], lw=0.8, ls="--")
    ax1.set_title(f"Residuos en el tiempo — {best_name}  "
                  f"(DW={r['dw']:.4f}  bias={residuos.mean():+.4f}  "
                  f"ACF sig. hasta lag {r['acf_lag']} min)", fontsize=9)
    ax1.set_ylabel("Residuo pH"); ax1.legend(fontsize=8)

    # ACF de residuos
    ax2 = fig.add_subplot(gs[1, :])
    n_lags_acf = min(50, len(residuos) // 5)
    acf_v = acf(residuos, nlags=n_lags_acf)
    ci_a  = 1.96 / np.sqrt(len(residuos))
    ax2.bar(range(len(acf_v)), acf_v, color=PALETTE["resid"], alpha=0.75, width=0.6)
    ax2.axhline( ci_a, color="gray", ls="--", lw=0.7, label="IC 95%")
    ax2.axhline(-ci_a, color="gray", ls="--", lw=0.7)
    if r["acf_lag"] > 0:
        ax2.axvline(r["acf_lag"], color=PALETTE["warn"], lw=1.0, ls=":",
                    label=f"Sig. hasta lag {r['acf_lag']}")
    ax2.set_xlabel("Lag (min)"); ax2.set_ylabel("ACF")
    ax2.set_title("ACF de residuos — autocorrelación residual")
    ax2.legend(fontsize=8)

    # Histograma
    ax3 = fig.add_subplot(gs[2, 0])
    ax3.hist(residuos, bins=50, color=PALETTE["resid"], alpha=0.75,
             edgecolor="white", density=True)
    xn = np.linspace(residuos.min(), residuos.max(), 200)
    ax3.plot(xn, stats.norm.pdf(xn, residuos.mean(), residuos.std()), "k-", lw=0.9,
             label="Normal teórica")
    ax3.set_title(f"Histograma de residuos\nShapiro-Wilk p={sw_p:.2e}")
    ax3.set_xlabel("Residuo pH"); ax3.set_ylabel("Densidad"); ax3.legend(fontsize=8)

    # QQ-plot
    ax4 = fig.add_subplot(gs[2, 1])
    (osm, osr), (sl, ic, _) = stats.probplot(residuos, dist="norm")
    ax4.scatter(osm, osr, s=1, color=PALETTE["resid"], alpha=0.4, rasterized=True)
    ax4.plot(osm, sl * np.array(osm) + ic, "k-", lw=0.9)
    ax4.set_xlabel("Cuantiles teóricos"); ax4.set_ylabel("Cuantiles muestra")
    ax4.set_title("QQ-plot")

    # Residuos vs predichos
    ax5 = fig.add_subplot(gs[3, 0])
    ax5.scatter(y_pred, residuos, s=1, alpha=0.2, color=PALETTE["resid"], rasterized=True)
    ax5.axhline(0, color="black", lw=0.8)
    ax5.set_xlabel("pH predicho"); ax5.set_ylabel("Residuo")
    ax5.set_title(f"Residuos vs predichos  (bias={residuos.mean():+.4f})")

    # CDF del error absoluto
    ax6 = fig.add_subplot(gs[3, 1])
    abs_e  = np.sort(np.abs(residuos))
    ecdf   = np.arange(1, len(abs_e) + 1) / len(abs_e)
    ax6.plot(abs_e, ecdf, color=PALETTE["resid"], lw=1.2)
    ax6.axvline(0.05, color=PALETTE["target"], lw=1.0, ls="--",
                label=f"±0.05 pH → {r['p005']:.1f}%")
    ax6.axvline(0.10, color=PALETTE["accent"], lw=1.0, ls="--",
                label=f"±0.10 pH → {r['p010']:.1f}%")
    xlim_max = abs_e[ecdf < 0.95].max() if np.any(ecdf < 0.95) else abs_e[-1]
    ax6.set_xlim(0, xlim_max)
    ax6.set_xlabel("|Error| pH"); ax6.set_ylabel("F(x)")
    ax6.set_title("CDF del error absoluto"); ax6.legend(fontsize=8)

    if not PUBLICATION_MODE:
        fig.suptitle(f"ML03 — Diagnóstico de residuos — {best_name}\n"
                     f"→ RQ3: calidad del ajuste y supuestos del modelo", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "ML03_diagnostico_residuos", dirs, log)


def fig_ML04_residuos_por_zona(results_op, dirs, log, reports):
    """
    Residuos segmentados por 5 zonas de pH.
    Detecta si el modelo funciona distinto según el estado del proceso.
    Modificado en v5: 5 zonas en lugar de 2.
    """
    section(log, "ACTO 3G — RESIDUOS POR ZONA DE pH (5 zonas)", rq="RQ3")
    best_name = min(results_op, key=lambda n: results_op[n]["rmse"])
    r         = results_op[best_name]
    y_te, y_pred = r["y_te"], r["y_pred"]
    residuos  = y_te - y_pred
    abs_err   = np.abs(residuos)

    # Definición de 5 zonas
    zonas = [
        ("En banda [7.20–7.30]",          (y_te >= PH_LOW) & (y_te <= PH_HIGH)),
        ("Sub-encalado leve [6.90–7.20)",  (y_te >= 6.90) & (y_te < PH_LOW)),
        ("Sub-encalado severo (<6.90)",    y_te < 6.90),
        ("Sobre-encalado mod. (7.30–7.50]",(y_te > PH_HIGH) & (y_te <= 7.50)),
        ("Sobre-encalado severo (>7.50)",  y_te > 7.50),
    ]
    zona_colors = [
        PALETTE["good"],
        PALETTE["warn"],
        PALETTE["target"],
        PALETTE["target"],
        PALETTE["accent"],
    ]

    rmse_zona  = []
    p005_zona  = []
    n_zona     = []
    labels_zona = []
    for label, mask in zonas:
        n = mask.sum()
        n_zona.append(n)
        labels_zona.append(label)
        if n > 0:
            rmse_z = np.sqrt(np.mean(residuos[mask] ** 2))
            p005_z = np.mean(abs_err[mask] <= 0.05) * 100
        else:
            rmse_z = np.nan
            p005_z = np.nan
        rmse_zona.append(rmse_z)
        p005_zona.append(p005_z)
        rmse_str = f"{rmse_z:.5f}" if not np.isnan(rmse_z) else "N/A"
        p005_str = f"{p005_z:.1f}" if not np.isnan(p005_z) else "N/A"
        log.info(f"  {label:<40}  N={n:>5}  "
                 f"RMSE={rmse_str}  "
                 f"±0.05={p005_str}%")
        reports.append(f"RESIDUOS_ZONA5 {best_name} [{label}]: "
                       f"N={n}, RMSE={rmse_z if not np.isnan(rmse_z) else float('nan'):.5f}, "
                       f"pct005={p005_z if not np.isnan(p005_z) else float('nan'):.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.5))

    # Panel 1: RMSE por zona (barras)
    ax1 = axes[0]
    x_pos = np.arange(len(zonas))
    bars1 = ax1.bar(x_pos, rmse_zona, color=zona_colors, alpha=0.85, edgecolor="white")
    for b, v in zip(bars1, rmse_zona):
        if not np.isnan(v):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.0005,
                     f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    short_labels = ["En banda\n[7.20–7.30]",
                    "Sub-leve\n[6.90–7.20)",
                    "Sub-severo\n(<6.90)",
                    "Sobre-mod.\n(7.30–7.50]",
                    "Sobre-severo\n(>7.50)"]
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_labels, fontsize=8, rotation=45)
    ax1.set_ylabel("RMSE (pH)")
    ax1.set_title(f"RMSE por zona de pH\n{best_name}")

    # Panel 2: ±0.05% de precisión por zona
    ax2 = axes[1]
    bars2 = ax2.bar(x_pos, p005_zona, color=zona_colors, alpha=0.85, edgecolor="white")
    for b, v in zip(bars2, p005_zona):
        if not np.isnan(v):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.5,
                     f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=8, rotation=45)
    ax2.set_ylabel("% predicciones dentro de ±0.05 pH")
    ax2.set_title(f"Precisión ±0.05 pH por zona\n{best_name}")

    label_panels(axes)
    if not PUBLICATION_MODE:
        fig.suptitle(f"ML04 — Residuos por zona (5 zonas): ¿el modelo funciona igual en todas las zonas de pH?\n"
                 f"→ RQ3: calidad diferencial del ajuste por zona de encalado", y=1.005)
    fig.tight_layout()
    save_fig(fig, "ML04_residuos_por_zona_5zonas", dirs, log)


def fig_ML05_rmse_temporal(results_op, split, dirs, log, reports):
    """RMSE deslizante y MAE acumulado — estabilidad temporal."""
    window  = 200
    nombres = [n for n in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]
               if n in results_op]
    first   = next(iter(results_op.values()))
    y_te    = first["y_te"]
    x_te    = np.arange(split, split + len(y_te))

    fig, axes = plt.subplots(2, 1, figsize=(FIG_2COL, 4.8), sharex=True)
    ax, ax2 = axes

    for name in nombres:
        r   = results_op[name]
        e2  = (r["y_te"] - r["y_pred"]) ** 2
        roll = pd.Series(e2).rolling(window, min_periods=window // 2).apply(
            lambda x: np.sqrt(np.mean(x)), raw=True).values
        st = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-", "lw": 1.0})
        ax.plot(x_te, roll, color=st["color"], lw=st["lw"], ls=st["ls"],
                label=f"{name} (RMSE={r['rmse']:.4f})", rasterized=True)
        bw = np.nanmin(roll); ww = np.nanmax(roll)
        log.info(f"  {name:<22}  RMSE_ventana: min={bw:.5f}  max={ww:.5f}  "
                 f"ratio={ww/bw:.2f}×" if bw > 0 else f"  {name}  min={bw:.5f}")

    ax.set_ylabel(r"$\mathrm{RMSE}$ (ventana " + f"{window} min)")
    ax.legend(fontsize=8)
    ax.set_title(f"RMSE deslizante (ventana {window} min) — estabilidad temporal")

    for name in nombres:
        r   = results_op[name]
        res = r["y_te"] - r["y_pred"]
        cum = np.cumsum(np.abs(res)) / (np.arange(len(res)) + 1)
        st = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-", "lw": 1.0})
        ax2.plot(x_te, cum, color=st["color"], lw=st["lw"], ls=st["ls"],
                 label=name, rasterized=True)
    ax2.axhline(0.05, color="gray", lw=0.8, ls="--", label="|eps|=0.05 pH")
    ax2.set_ylabel(r"$|\varepsilon|$ acumulado promedio"); ax2.set_xlabel(r"Observación (min)")
    ax2.legend(fontsize=8)
    ax2.set_title("MAE acumulado — convergencia del error")

    label_panels([ax, ax2])
    if not PUBLICATION_MODE:
        fig.suptitle("ML05 — Estabilidad temporal del error\n"
                     "→ RQ3: ¿el rendimiento es uniforme o hay zonas problemáticas?",
                     y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "ML05_rmse_temporal", dirs, log)


def fig_ML06_importancia_comparativa(results_op, X_te, y_te, all_feats, dirs, log, reports):
    """
    Importancia por permutación — todos los modelos en una sola figura.
    Responde RQ4: ¿qué variables aportan información más allá de los lags?
    """
    section(log, "ACTO 3H — IMPORTANCIA POR PERMUTACIÓN (todos los modelos)", rq="RQ4")
    nombres = [n for n in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]
               if n in results_op]

    all_pi   = {}
    rows_csv = []
    for name in nombres:
        model = results_op[name]["model_obj"]
        perm  = permutation_importance(model, X_te, y_te, n_repeats=20,
                                       random_state=42, n_jobs=-1,
                                       scoring="neg_root_mean_squared_error")
        imp_mean = np.abs(perm.importances_mean)
        imp_std  = perm.importances_std
        all_pi[name] = (imp_mean, imp_std)
        for f, m, s in zip(all_feats, imp_mean, imp_std):
            tipo = "Lag pH" if "lag" in f.lower() else "SCADA"
            rows_csv.append({"Modelo": name, "Feature": f, "Tipo": tipo,
                             "PI_mean": m, "PI_std": s})
        order = np.argsort(imp_mean)[::-1]
        log.info(f"  {name} — top 5:")
        for i in order[:5]:
            log.info(f"    {all_feats[i]:<38}  PI={imp_mean[i]:.5f} ± {imp_std[i]:.5f}")
    save_csv(pd.DataFrame(rows_csv), "ML_permutation_importance", dirs, log)

    # Una figura con 4 subplots
    n_top = min(12, len(all_feats))
    fig, axes = plt.subplots(2, 2, figsize=(FIG_2COL, 6.5))
    axes_flat = axes.flatten()

    for ax, name in zip(axes_flat, nombres):
        imp_mean, imp_std = all_pi[name]
        order   = np.argsort(imp_mean)[::-1][:n_top]
        top_f   = [all_feats[i].replace("_", " ")[:30] for i in order]
        top_v   = imp_mean[order]
        top_e   = imp_std[order]
        colors_fi = [PALETTE["lag"] if "lag" in all_feats[i].lower()
                     else PALETTE["exog"] for i in order]
        ax.barh(range(n_top), top_v[::-1], xerr=top_e[::-1],
                color=colors_fi[::-1], alpha=0.85, edgecolor="white")
        ax.set_yticks(range(n_top))
        ax.set_yticklabels(top_f[::-1], fontsize=8)
        ax.set_xlabel("Reducción RMSE (PI)")
        ax.set_title(f"{name}\n"
                     "Naranja = lags pH (inercia)  |  Azul = SCADA (actuadores)")
        patches_fi = [mpatches.Patch(color=PALETTE["lag"],  alpha=0.8, label="Lags de pH"),
                      mpatches.Patch(color=PALETTE["exog"], alpha=0.8, label="Variables SCADA")]
        ax.legend(handles=patches_fi, fontsize=8)

    label_panels(list(axes_flat[:len(nombres)]))
    if not PUBLICATION_MODE:
        fig.suptitle("ML06 — Importancia por permutación: ¿qué features son relevantes?\n"
                     "→ RQ4: variables con información nueva más allá de los lags",
                     y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "ML06_importancia_permutacion", dirs, log)


def fig_ML07_impacto_segmentacion(results_op, df, target, features, n_lags, split_frac,
                                   dirs, log, reports):
    """
    Compara RF con y sin segmentación.
    Cuantifica el impacto de excluir PARADA y ARRANQUE.
    """
    section(log, "ACTO 3I — IMPACTO DE LA SEGMENTACIÓN POR EPISODIOS", rq="RQ3")
    # Sin segmentar
    dummy_log = logging.getLogger("dummy")
    dummy_log.addHandler(logging.NullHandler())
    data_full, feats_full = build_features(df, target, features, n_lags,
                                            dummy_log, verbose=False)
    X_f = data_full[feats_full].values; y_f = data_full[target].values
    sp  = int(len(X_f) * split_frac)
    rf  = RandomForestRegressor(n_estimators=300, max_features=0.8,
                                 max_samples=0.8, random_state=42, n_jobs=-1)
    rf.fit(X_f[:sp], y_f[:sp])
    y_pred_full = rf.predict(X_f[sp:])
    rmse_full  = np.sqrt(mean_squared_error(y_f[sp:], y_pred_full))
    p005_full  = np.mean(np.abs(y_f[sp:] - y_pred_full) <= 0.05) * 100
    p010_full  = np.mean(np.abs(y_f[sp:] - y_pred_full) <= 0.10) * 100
    log.info(f"  Sin segmentar: RMSE={rmse_full:.5f}  ±0.05={p005_full:.1f}%  ±0.10={p010_full:.1f}%")
    reports.append(f"SIN_SEGMENTAR RF: RMSE={rmse_full:.5f}")

    rf_op = results_op.get("Random Forest", {})
    rmse_op = rf_op.get("rmse", np.nan)
    p005_op = rf_op.get("p005", np.nan)
    p010_op = rf_op.get("p010", np.nan)

    gain_rmse = (rmse_full - rmse_op) / rmse_full * 100 if not np.isnan(rmse_op) else 0
    log.info(f"  Con segmentación: RMSE={rmse_op:.5f}  ±0.05={p005_op:.1f}%  ±0.10={p010_op:.1f}%")
    log.info(f"  Ganancia segmentación: −{gain_rmse:.1f}% RMSE")

    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.2))

    # Panel 1: Barras comparativas
    ax = axes[0]
    metricas = ["RMSE (pH)", "±0.05 pH (%)", "±0.10 pH (%)"]
    vals_full = [rmse_full, p005_full, p010_full]
    vals_op   = [rmse_op,   p005_op,   p010_op]
    x2 = np.arange(len(metricas)); w = 0.35
    ax.bar(x2 - w/2, vals_full, w, color=PALETTE["neutral"], alpha=0.75,
           label="Sin segmentar (todos regímenes)")
    ax.bar(x2 + w/2, vals_op,   w, color=MODEL_STYLES["Random Forest"]["color"],
           alpha=0.85, label="Con segmentación episódica")
    ax.set_xticks(x2); ax.set_xticklabels(metricas, fontsize=9)
    ax.set_title(f"Impacto de la segmentación — Random Forest\n"
                 f"Ganancia: −{gain_rmse:.1f}% RMSE")
    ax.legend(fontsize=8)
    for v, x_pos in zip(vals_full + vals_op,
                         list(x2 - w/2) + list(x2 + w/2)):
        ax.text(x_pos, v * 1.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # Panel 2: DW por modelo con segmentación
    ax2 = axes[1]
    nombres_dw = [n for n in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]
                  if n in results_op]
    dws = [results_op[n]["dw"] for n in nombres_dw]
    bars = ax2.bar(range(len(nombres_dw)), dws,
                   color=[MODEL_STYLES.get(n, {"color": "#888787"})["color"] for n in nombres_dw],
                   alpha=0.85, edgecolor="white", width=0.5)
    ax2.axhline(1.5, color="orange", lw=1.0, ls="--", label="DW mín (1.5)")
    ax2.axhline(2.0, color=PALETTE["good"], lw=1.0, ls="--", label="DW ideal (2.0)")
    ax2.set_xticks(range(len(nombres_dw)))
    ax2.set_xticklabels(nombres_dw, rotation=12, fontsize=9)
    for b, v in zip(bars, dws):
        f = "[OK]" if 1.5 < v < 2.5 else "[!]"
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}{f}",
                 ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("Durbin-Watson"); ax2.set_ylim(0, 2.9); ax2.legend(fontsize=8)
    ax2.set_title("DW por modelo (OPERACION)\nRidge ARX = referencia lineal sin discontinuidades")

    label_panels(list(axes))
    if not PUBLICATION_MODE:
        fig.suptitle("ML07 — Impacto de la segmentación por episodios\n"
                     "→ RQ3: la segmentación mejora las métricas del modelo", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "ML07_impacto_segmentacion", dirs, log)


# ===============================================================================
# ACTO 2 (NUEVO) — DINÁMICA AVANZADA: CCF pH-VBS y Multi-horizonte
# ===============================================================================

def correlacion_cruzada_pH_VBS(df_op, target, features, log, reports, dirs, max_lag=10):
    """
    Función de correlación cruzada (CCF) entre pH(t) y VBS(t+k) para k=-max_lag..+max_lag.
    En lazo cerrado PID: la CCF muestra la firma del controlador.
    Responde RQ5: ¿qué estructura temporal revela la dinámica proceso-controlador?
    ADVERTENCIA: en lazo cerrado, correlaciones != causalidad. Son descriptivas.
    """
    section(log, "ACTO 2D — CCF pH-VBS: FIRMA DEL LAZO CERRADO PID", rq="RQ5")
    log.info("  NOTA LAZO CERRADO: La CCF muestra correlación, no causalidad.")
    log.info("  PID: VBS(t) responde a pH(t) → CCF(k<0) detecta respuesta del controlador")
    log.info("  Paradoja Granger: CCF puede mostrar 'pH causa VBS' sin mostrar 'VBS causa pH'")

    # Identify VBS column
    vbs_col = next((f for f in features if "SACARATO" in f.upper() and "VELOCIDAD" in f.upper()), None)
    if vbs_col is None:
        vbs_col = next((f for f in features if "VELOCIDAD" in f.upper()), None)
    if vbs_col is None:
        log.warning("  No se encontró columna VBS — omitiendo CCF")
        return None

    log.info(f"  Variable VBS: {vbs_col}")

    ph_series  = df_op[target].dropna().values
    vbs_series = df_op[vbs_col].dropna().values
    n = min(len(ph_series), len(vbs_series))
    ph_s  = (ph_series[:n]  - ph_series[:n].mean())  / (ph_series[:n].std()  + 1e-12)
    vbs_s = (vbs_series[:n] - vbs_series[:n].mean()) / (vbs_series[:n].std() + 1e-12)

    lags = list(range(-max_lag, max_lag + 1))
    ccf_vals = []
    for k in lags:
        if k >= 0:
            if n - k > 0:
                ccf_vals.append(np.corrcoef(ph_s[:n-k], vbs_s[k:])[0, 1])
            else:
                ccf_vals.append(np.nan)
        else:
            kk = -k
            if n - kk > 0:
                ccf_vals.append(np.corrcoef(ph_s[kk:], vbs_s[:n-kk])[0, 1])
            else:
                ccf_vals.append(np.nan)

    ci = 1.96 / np.sqrt(n)
    log.info(f"  IC 95%: ±{ci:.4f}")
    log.info(f"  {'Lag':>5}  {'CCF':>8}  {'Sig.':>6}  Interpretación")
    rows = []
    for lag_k, ccf_v in zip(lags, ccf_vals):
        if np.isnan(ccf_v):
            continue
        sig = abs(ccf_v) > ci
        interp = ""
        if lag_k < 0 and sig:
            interp = "pH(t) responde a VBS pasado (proceso)"
        elif lag_k > 0 and sig:
            interp = "VBS(t) responde a pH pasado (controlador PID)"
        elif lag_k == 0 and sig:
            interp = "correlación contemporánea"
        log.info(f"  {lag_k:>5}  {ccf_v:>8.4f}  {'[OK]' if sig else 'ns':>6}  {interp}")
        rows.append({"lag": lag_k, "ccf": ccf_v, "sig": sig, "interpretacion": interp})
        reports.append(f"CCF_pH_VBS lag={lag_k}: r={ccf_v:.4f}, sig={sig}")

    df_ccf = pd.DataFrame(rows)
    save_csv(df_ccf, "DY_ccf_pH_VBS", dirs, log)

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.2))

    ax = axes[0]
    colors_ccf = [PALETTE["accent"] if v > 0 else PALETTE["target"] for v in ccf_vals]
    ax.bar(lags, ccf_vals, color=colors_ccf, alpha=0.75, edgecolor="white", width=0.6)
    ax.axhline( ci, color="gray", lw=0.9, ls="--", label=f"IC 95% (±{ci:.3f})")
    ax.axhline(-ci, color="gray", lw=0.9, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Lag k (min)")
    ax.set_ylabel("Correlación cruzada pH(t) <-> VBS(t+k)")
    ax.set_title(f"CCF: pH(t) vs {vbs_col.replace('_',' ')}\n"
                 "k>0: VBS responde a pH (PID)  |  k<0: pH responde a VBS (proceso)")
    ax.legend(fontsize=8)
    ax.annotate("Zona k>0:\ncontrolador PID\n(VBS sigue al pH)",
                xy=(max_lag*0.5, max(ccf_vals)*0.7 if max(ccf_vals) > 0 else -0.05),
                fontsize=7, color=PALETTE["accent"])

    ax2 = axes[1]
    ax2.plot(lags, ccf_vals, "o-", color=PALETTE["accent"], lw=1.5, ms=5)
    ax2.fill_between(lags, ccf_vals, 0, alpha=0.2, color=PALETTE["accent"])
    ax2.axhline( ci, color="gray", lw=0.9, ls="--")
    ax2.axhline(-ci, color="gray", lw=0.9, ls="--")
    ax2.axhline(0, color="black", lw=0.6)
    ax2.axvline(0, color="black", lw=0.8, ls=":", label="lag=0 (contemporáneo)")
    ax2.set_xlabel("Lag k (min)")
    ax2.set_ylabel("CCF")
    ax2.set_title("Perfil CCF — detecta estructura PID\n"
                  "ADVERTENCIA: lazo cerrado → correlación != causalidad")
    ax2.legend(fontsize=8)
    ax2.text(0.02, 0.02, "Lazo cerrado PID:\nVBS(t) = f(pH(t), pH(t-1), ...)\n→ bidireccionalidad en CCF",
             transform=ax2.transAxes, fontsize=7, va="bottom",
             bbox=dict(boxstyle="round", fc="wheat", alpha=0.5))

    label_panels(list(axes))
    if not PUBLICATION_MODE:
        fig.suptitle("DY04 — Correlación cruzada pH<->VBS: firma del lazo cerrado PID\n"
                     "→ RQ5: estructura dinámica proceso-controlador  [solo descriptivo]", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "DY04_ccf_pH_VBS", dirs, log)
    return df_ccf


def build_features_horizon(df_op, target, features, n_lags, horizon, log):
    """
    Construye dataset para predicción h-pasos-adelante.
    Target: pH(t+h). Features: lags de pH desde t hacia atrás + SCADA en t.
    Sin fuga de información: todas las features son observadas en t o antes.
    """
    data = df_op[[target] + features].copy()
    # Target desplazado h pasos al futuro
    target_h = f"{target}_h{horizon}"
    data[target_h] = data[target].shift(-horizon)
    # Lags del pH desde t hacia atrás
    lag_names = []
    for lag in range(1, n_lags + 1):
        lname = f"{target}_lag{lag}"
        data[lname] = data[target].shift(lag)
        lag_names.append(lname)
    data = data.dropna().reset_index(drop=True)
    all_feats = features + lag_names
    return data, target_h, all_feats


def analisis_multihorizonte(df_op, target, features, n_lags, split_frac,
                             log, reports, dirs,
                             horizons=None):
    """
    Predicción multi-horizonte: h=1,2,5,10,15,30 min.
    Para cada h: entrena los 4 modelos con features en t, predice pH(t+h).
    Responde RQ6: ¿hasta qué horizonte el modelo mantiene precisión operacional?
    Clave para diseño del MPC: define el horizonte de predicción viable.
    """
    if horizons is None:
        horizons = [1, 2, 5, 10, 15, 30]
    section(log, f"ACTO 2E — ANÁLISIS MULTI-HORIZONTE (h={horizons} min)", rq="RQ6")
    log.info("  Objetivo MPC: identificar horizonte h donde RMSE < 0.10 pH")
    log.info("  Cada modelo re-entrenado para cada h. Sin fuga de información.")

    nombres = list(MODEL_DEFS.keys())
    results_mh = {name: {"rmse": [], "r2": [], "p005": []} for name in nombres}
    rows_mh = []

    for h in horizons:
        data_h, target_h, all_feats_h = build_features_horizon(
            df_op, target, features, n_lags, h, log)
        if len(data_h) < 200:
            log.warning(f"  h={h}: dataset insuficiente ({len(data_h)} obs) — omitido")
            for name in nombres:
                results_mh[name]["rmse"].append(np.nan)
                results_mh[name]["r2"].append(np.nan)
                results_mh[name]["p005"].append(np.nan)
            continue

        X_h = data_h[all_feats_h].values
        y_h = data_h[target_h].values
        sp  = int(len(X_h) * split_frac)
        X_tr_h, X_te_h = X_h[:sp], X_h[sp:]
        y_tr_h, y_te_h = y_h[:sp], y_h[sp:]

        log.info(f"\n  h={h:>2} min  (n_test={len(y_te_h)})")
        for name, (cls, kw) in MODEL_DEFS.items():
            model = cls(**kw)
            model.fit(X_tr_h, y_tr_h)
            y_pred_h = model.predict(X_te_h)
            rmse_h = np.sqrt(mean_squared_error(y_te_h, y_pred_h))
            r2_h   = r2_score(y_te_h, y_pred_h)
            p005_h = np.mean(np.abs(y_te_h - y_pred_h) <= 0.05) * 100
            results_mh[name]["rmse"].append(rmse_h)
            results_mh[name]["r2"].append(r2_h)
            results_mh[name]["p005"].append(p005_h)
            flag = "[OK]" if rmse_h < 0.10 else "[!]"
            log.info(f"    {name:<22}  RMSE={rmse_h:.5f}{flag}  R²={r2_h:.4f}  ±0.05={p005_h:.1f}%")
            reports.append(f"MH h={h} {name}: RMSE={rmse_h:.5f}, R²={r2_h:.4f}, ±0.05={p005_h:.1f}%")
            rows_mh.append({"horizon": h, "modelo": name, "RMSE": rmse_h,
                            "R2": r2_h, "pct_005": p005_h})

    df_mh = pd.DataFrame(rows_mh)
    save_csv(df_mh, "DY_multihorizonte_resultados", dirs, log)

    # Identificar horizonte máximo viable (RMSE < 0.10) para el mejor modelo
    best_name = min(MODEL_DEFS.keys(),
                    key=lambda n: np.nanmean(results_mh[n]["rmse"]))
    viable = [h for h, r in zip(horizons, results_mh[best_name]["rmse"])
              if not np.isnan(r) and r < 0.10]
    h_max = max(viable) if viable else None
    log.info(f"\n  → Mejor modelo global: {best_name}")
    log.info(f"  → Horizonte máximo viable (RMSE < 0.10 pH): {h_max} min")
    if h_max:
        reports.append(f"MH_HORIZONTE_VIABLE: {best_name} h_max={h_max} min (RMSE < 0.10 pH)")

    fig_DY05_multihorizonte(results_mh, horizons, best_name, dirs, log)
    return results_mh, df_mh


def fig_DY05_multihorizonte(results_mh, horizons, best_name, dirs, log):
    """Figura multi-horizonte: RMSE(h), R²(h), ±0.05%(h) para todos los modelos."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_2COL, 3.0))

    for name in MODEL_DEFS:
        if name not in results_mh:
            continue
        rmses = results_mh[name]["rmse"]
        r2s   = results_mh[name]["r2"]
        p005s = results_mh[name]["p005"]
        valid = [(h, r, r2, p) for h, r, r2, p in zip(horizons, rmses, r2s, p005s)
                 if not np.isnan(r)]
        if not valid:
            continue
        hs, rs, r2v, p5v = zip(*valid)
        lw = 2.0 if name == best_name else 1.2
        ms = 8 if name == best_name else 5

        st = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-"})
        axes[0].plot(hs, rs, color=st["color"], ls=st["ls"],
                     lw=lw, ms=ms, marker="o", label=name)
        axes[1].plot(hs, r2v, color=st["color"], ls=st["ls"],
                     lw=lw, ms=ms, marker="o", label=name)
        axes[2].plot(hs, p5v, color=st["color"], ls=st["ls"],
                     lw=lw, ms=ms, marker="o", label=name)

    axes[0].axhline(0.10, color="orange", lw=1.2, ls="--",
                    label="RMSE = 0.10 pH (umbral operacional)")
    axes[0].axhline(0.05, color=PALETTE["good"], lw=1.0, ls=":",
                    label="RMSE = 0.05 pH (excelente)")
    axes[0].set_xlabel("Horizonte h (min)")
    axes[0].set_ylabel(r"$\mathrm{RMSE}$ ($\mathrm{pH}$)")
    axes[0].set_title("RMSE(h)\nDegradación con horizonte")
    axes[0].legend(fontsize=7)

    axes[1].axhline(0.80, color="orange", lw=1.0, ls="--", label="R²=0.80")
    axes[1].set_xlabel("Horizonte h (min)")
    axes[1].set_ylabel("R²")
    axes[1].set_title("R²(h)\nCapacidad explicativa")
    axes[1].legend(fontsize=7)

    axes[2].axhline(70.0, color="orange", lw=1.0, ls="--", label="70% umbral")
    axes[2].set_xlabel("Horizonte h (min)")
    axes[2].set_ylabel("% predicciones en ±0.05 pH")
    axes[2].set_title("Precisión ±0.05 pH (h)\nUtilidad operacional")
    axes[2].legend(fontsize=7)

    label_panels(list(axes))
    if not PUBLICATION_MODE:
        fig.suptitle("DY05 — Análisis multi-horizonte: degradación de la precisión predictiva\n"
                     "→ RQ6: horizonte máximo viable para MPC  "
                     f"[{best_name} = mejor modelo global]", y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "DY05_multihorizonte", dirs, log)


# ===============================================================================
# ACTO 4 — EVIDENCIA ADICIONAL: Contenido predictivo, Walk-forward, Mann-Whitney
# ===============================================================================

def partial_causality(df_op, target, features, log, reports, dirs):
    """
    Regresión parcial: ¿tienen las exógenas efecto causal neto sobre el pH
    una vez que se controla por la inercia (pH_{t-1})?
    Responde RQ4.
    """
    section(log, "ACTO 4A — CONTENIDO PREDICTIVO PARCIAL (lazo cerrado: solo descriptivo)",
            rq="RQ4")
    log.info("  LAZO CERRADO: betas son correlaciones descriptivas, no efectos causales.")

    data = df_op[[target] + features].copy()
    data["pH_lag1"] = data[target].shift(1)
    data = data.dropna()

    # M1: solo inercia
    X1 = add_constant(data[["pH_lag1"]])
    ols1 = OLS(data[target], X1).fit()

    # M2: lag1 + todas las exógenas
    X2 = add_constant(data[["pH_lag1"] + features])
    ols2 = OLS(data[target], X2).fit()

    delta_r2 = ols2.rsquared - ols1.rsquared
    log.info(f"  M1 (solo lag1):         R²={ols1.rsquared:.5f}")
    log.info(f"  M2 (lag1 + exógenas):   R²={ols2.rsquared:.5f}")
    log.info(f"  ΔR² (exógenas|lag1):    {delta_r2:.5f}")
    log.info(f"  → {delta_r2*100:.2f}% de varianza adicional predictiva de las exógenas (lazo cerrado: no causal)")
    log.info(f"    controlando por la inercia del proceso")

    rows_coef = []
    for feat in features:
        if feat in ols2.params.index:
            coef = ols2.params[feat]
            pval = ols2.pvalues[feat]
            sig  = "***" if pval < 0.001 else ("**" if pval < 0.01 else
                   ("*" if pval < 0.05 else "ns"))
            log.info(f"  {feat:<38}  beta={coef:+.5f}  p={pval:.3e}  {sig}")
            reports.append(f"PRED_PARCIAL {feat}: beta={coef:+.5f}, p={pval:.3e}, sig={sig}")
            rows_coef.append({"Feature": feat, "beta": coef, "p_valor": pval, "sig": sig,
                              "significativa": pval < 0.05})
    df_coef = pd.DataFrame(rows_coef)
    save_csv(df_coef, "EV_correlacion_descriptiva_CL", dirs, log)
    reports.append(f"PRED_PARCIAL_DELTA_R2: {delta_r2:.5f}")

    return dict(ols1=ols1, ols2=ols2, delta_r2=delta_r2, df_coef=df_coef)


def granger_tests(df_op, target, features, log, reports, dirs, max_lag=5):
    """
    Granger: ¿causan las variables SCADA el pH más allá de su propia historia?
    Con corrección FDR (Benjamini-Hochberg). Responde RQ4.
    """
    section(log, f"ACTO 4B — CONTENIDO PREDICTIVO INCREMENTAL — Granger (lazo cerrado: no interpretable como causalidad)",
            rq="RQ4")
    log.info("  H0: la variable no tiene contenido predictivo incremental sobre el pH más allá de su historia")
    log.info("  LAZO CERRADO: el test de Granger detecta contenido predictivo, no causalidad.")

    granger_res = {}
    pvals_all   = []
    tested      = []

    for feat in features:
        data_g = df_op[[target, feat]].dropna()
        if len(data_g) < 100:
            continue
        try:
            res = grangercausalitytests(data_g[[target, feat]], maxlag=max_lag, verbose=False)
            p_lags = [res[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1)]
            p_max  = max(p_lags)
            p_lag1 = res[1][0]["ssr_ftest"][1]
            pvals_all.append(p_max)
            tested.append(feat)
            granger_res[feat] = {"p_max": p_max, "p_lag1": p_lag1}
        except Exception:
            pass

    # FDR Benjamini-Hochberg
    if pvals_all:
        n     = len(pvals_all)
        ranks = rankdata(pvals_all)
        fdr_t = ranks / n * 0.05
        reject = [p <= t for p, t in zip(pvals_all, fdr_t)]

        log.info(f"  {'Variable':<38}  {'p_lag1':>12}  {'p_max':>12}  {'FDR':>8}")
        log.info(f"  {'-'*38}  {'-'*12}  {'-'*12}  {'-'*8}")
        rows_g = []
        for feat, p_max, p_l1, rej in zip(tested, pvals_all,
                                           [granger_res[f]["p_lag1"] for f in tested],
                                           reject):
            sig = "[OK] sig." if rej else "ns"
            log.info(f"  {feat:<38}  {p_l1:>12.4e}  {p_max:>12.4e}  {sig:>8}")
            reports.append(f"PRED_INCR {feat}: p_max={p_max:.4e}, FDR={rej}")
            granger_res[feat]["fdr_sig"] = rej
            rows_g.append({"Feature": feat, "p_lag1": p_l1, "p_max": p_max, "FDR_sig": rej})
        save_csv(pd.DataFrame(rows_g), "EV_contenido_predictivo_incremental", dirs, log)

    return granger_res


def fig_EV01_contenido_predictivo(granger_res, partial_caus, dirs, log):
    """Figura conjunta: Granger + contenido predictivo parcial."""
    if not granger_res and partial_caus is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.5))

    # Panel 1: Granger
    if granger_res:
        ax = axes[0]
        feats = list(granger_res.keys())
        pvals = [granger_res[f]["p_lag1"] for f in feats]
        sig   = [granger_res[f].get("fdr_sig", False) for f in feats]
        colors_g = [PALETTE["good"] if s else PALETTE["neutral"] for s in sig]
        ax.barh(range(len(feats)), [-np.log10(p) for p in pvals],
                color=colors_g, alpha=0.85, edgecolor="white")
        ax.axvline(-np.log10(0.05),  color="orange", lw=1.0, ls="--", label="p=0.05")
        ax.axvline(-np.log10(0.001), color=PALETTE["target"], lw=1.0, ls="--", label="p=0.001")
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([f.replace("_", " ") for f in feats], fontsize=8)
        ax.set_xlabel("−log10(p)")
        ax.set_title("Contenido predictivo incremental (Granger lag 1 min)\n"
                     "¿Agregan información las SCADA más allá de su historia?\n"
                     "Verde = sig. (FDR)  |  Gris = ns  [lazo cerrado: no causal]")
        ax.legend(fontsize=8)

    # Panel 2: Correlación descriptiva en lazo cerrado
    if partial_caus is not None:
        ax2 = axes[1]
        df_c  = partial_caus["df_coef"]
        feats = df_c["Feature"].tolist()
        betas = df_c["beta"].tolist()
        sigs  = df_c["significativa"].tolist()
        colors_c = [PALETTE["accent"] if s else PALETTE["neutral"] for s in sigs]
        ax2.barh(range(len(feats)), betas, color=colors_c, alpha=0.85, edgecolor="white")
        ax2.axvline(0, color="black", lw=0.8)
        ax2.set_yticks(range(len(feats)))
        ax2.set_yticklabels([f.replace("_", " ") for f in feats], fontsize=8)
        ax2.set_xlabel("Coeficiente parcial beta (OLS)")
        delta_r2 = partial_caus["delta_r2"]
        ax2.set_title(f"Correlación descriptiva en lazo cerrado\n"
                      f"controlando por pH_{{t-1}}\n"
                      f"ΔR² total exógenas|lag1 = {delta_r2:.5f} ({delta_r2*100:.2f}%)")
        patches_c = [mpatches.Patch(color=PALETTE["accent"], alpha=0.8, label="p < 0.05"),
                     mpatches.Patch(color=PALETTE["neutral"], alpha=0.8, label="ns")]
        ax2.legend(handles=patches_c, fontsize=8)

    label_panels(list(axes))
    if not PUBLICATION_MODE:
        fig.suptitle("EV01 — Contenido predictivo incremental (lazo cerrado PID — solo descriptivo)\n"
                     "→ RQ4: ¿qué variables aportan información nueva más allá de los lags?",
                     y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "EV01_contenido_predictivo_incremental", dirs, log)


def walk_forward(df_op, target, features, n_lags, log, reports, dirs,
                 n_folds=6, min_train_frac=0.50):
    """
    Expanding-window walk-forward — detecta deriva temporal en todos los modelos.
    Responde RQ3 y RQ5.
    """
    section(log, f"ACTO 4C — WALK-FORWARD VALIDATION ({n_folds} folds)", rq="RQ3")
    dummy_log = logging.getLogger("dummy")
    dummy_log.addHandler(logging.NullHandler())
    data, all_feats = build_features(df_op, target, features, n_lags,
                                      dummy_log, verbose=False)
    X = data[all_feats].values; y = data[target].values
    n = len(X)
    if n < 200:
        log.warning(f"  Dataset demasiado pequeño: n={n}")
        return None

    min_train  = int(n * min_train_frac)
    fold_size  = (n - min_train) // n_folds
    if fold_size < 100:
        log.warning(f"  [!] Fold muy pequeño ({fold_size} obs) con {n_folds} folds. "
                     f"Considera reducir --wf_folds o aumentar min_train_frac.")
    if fold_size < 30:
        log.warning(f"  Fold demasiado pequeño ({fold_size} obs) — omitido")
        return None

    all_wf   = {}
    rows_wf  = []
    for name, (cls, kw) in MODEL_DEFS.items():
        log.info(f"\n  {name}")
        log.info(f"  {'Fold':>5}  {'Train':>7}  {'Test':>6}  "
                 f"{'RMSE':>9}  {'R²':>7}  {'vs AR(1)':>10}")
        log.info(f"  {'-'*5}  {'-'*7}  {'-'*6}  {'-'*9}  {'-'*7}  {'-'*10}")
        wf_list = []
        for fold in range(n_folds):
            tr_end = min_train + fold * fold_size
            te_end = min(tr_end + fold_size, n)
            if te_end <= tr_end:
                break
            X_tr, y_tr = X[:tr_end], y[:tr_end]
            X_te, y_te = X[tr_end:te_end], y[tr_end:te_end]
            model = cls(**kw); model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            rmse   = np.sqrt(mean_squared_error(y_te, y_pred))
            r2     = r2_score(y_te, y_pred)
            # AR(1) para este fold
            A      = np.column_stack([np.ones(len(y_tr) - 1), y_tr[:-1]])
            coef, _, _, _ = np.linalg.lstsq(A, y_tr[1:], rcond=None)
            ar1_p  = coef[0] + coef[1] * np.concatenate([[y_tr[-1]], y_te[:-1]])
            rmse_a = np.sqrt(mean_squared_error(y_te, ar1_p))
            gain   = (rmse_a - rmse) / rmse_a * 100
            log.info(f"  {fold+1:>5}  {tr_end:>7}  {te_end-tr_end:>6}  "
                     f"{rmse:>9.5f}  {r2:>7.4f}  {gain:>+9.1f}%")
            reports.append(f"WF {name} fold={fold+1}: RMSE={rmse:.5f}, gain={gain:.1f}%")
            wf_list.append(dict(fold=fold+1, train_n=tr_end, test_n=te_end-tr_end,
                                rmse=rmse, r2=r2, gain=gain, model=name))
            rows_wf.append(wf_list[-1])
        if wf_list:
            rmses_f = [r["rmse"] for r in wf_list]
            tau, p_t = kendalltau(range(len(rmses_f)), rmses_f)
            drift = "[!] DERIVA" if (p_t < 0.05 and tau > 0) else "[OK] Sin deriva"
            log.info(f"  Kendall tau={tau:.3f}  p={p_t:.4f}  {drift}")
            reports.append(f"WF_TREND {name}: tau={tau:.3f}, p={p_t:.4f}")
        all_wf[name] = wf_list

    save_csv(pd.DataFrame(rows_wf), "EV_walk_forward_resultados", dirs, log)
    return all_wf


def mannwhitney(df_op, target, features, log, reports, dirs):
    """MWU: en banda vs fuera de banda. Responde RQ1, RQ4."""
    section(log, "ACTO 4D — MANN-WHITNEY U: variables en-banda vs fuera-de-banda",
            rq="RQ4")
    in_range = (df_op[target] >= PH_LOW) & (df_op[target] <= PH_HIGH)
    log.info(f"  N en banda: {in_range.sum()}  |  N fuera: {(~in_range).sum()}")
    log.info(f"  {'Variable':<38}  {'Δmediana':>10}  {'p-valor':>12}  {'Sig.':>6}")
    rows = []
    for feat in features:
        g_in  = df_op.loc[in_range,  feat].dropna()
        g_out = df_op.loc[~in_range, feat].dropna()
        if len(g_in) < 10 or len(g_out) < 10:
            continue
        stat, pval = mannwhitneyu(g_in, g_out, alternative="two-sided")
        dm  = g_in.median() - g_out.median()
        sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else
              ("*" if pval < 0.05 else "ns"))
        log.info(f"  {feat:<38}  {dm:>10.4f}  {pval:>12.4e}  {sig:>6}")
        reports.append(f"MWU {feat}: Δmed={dm:.4f}, p={pval:.4e}, {sig}")
        rows.append({"Feature": feat, "Delta_mediana": dm, "p_valor": pval, "sig": sig})
    df_mw = pd.DataFrame(rows)
    save_csv(df_mw, "EV_mannwhitney_en_vs_fuera_banda", dirs, log)
    return df_mw


def dw_decomposition(results_op, log, reports, dirs):
    """Descomposición DW: componente algoritmo vs proceso."""
    section(log, "ACTO 4E — DW: componente algoritmo vs proceso", rq="RQ3")
    dw_ridge = results_op.get("Ridge ARX", {}).get("dw", np.nan)
    dw_lgbm  = results_op.get("LightGBM",  {}).get("dw", np.nan)
    dw_rf    = results_op.get("Random Forest", {}).get("dw", np.nan)
    dw_xgb   = results_op.get("XGBoost",   {}).get("dw", np.nan)

    log.info(f"  DW Ridge ARX:     {dw_ridge:.4f} ← referencia (sin discontinuidades de árbol)")
    log.info(f"  DW Random Forest: {dw_rf:.4f}")
    log.info(f"  DW LightGBM:      {dw_lgbm:.4f}")
    log.info(f"  DW XGBoost:       {dw_xgb:.4f}")

    if not np.isnan(dw_ridge) and not np.isnan(dw_lgbm):
        comp = dw_ridge - dw_lgbm
        log.info(f"\n  ΔDWW(Ridge − LGBM) = {comp:.4f}")
        if comp > 0.3:
            log.info(f"  → Componente ALGORITMO significativa: {comp:.3f} unidades DW")
            log.info(f"    Parte del DW bajo se debe a las discontinuidades de árboles,")
            log.info(f"    no solo a acciones manuales del operador.")
        else:
            log.info(f"  → Componente algoritmo moderada")
        reports.append(f"DW_DECOMP: ridge={dw_ridge:.4f}, lgbm={dw_lgbm:.4f}, "
                       f"delta_algo={comp:.4f}")
        save_csv({"dw_ridge": dw_ridge, "dw_rf": dw_rf, "dw_xgb": dw_xgb,
                  "dw_lgbm": dw_lgbm, "delta_algo": comp},
                 "EV_dw_descomposicion", dirs, log)
    return dict(dw_ridge=dw_ridge, dw_rf=dw_rf, dw_xgb=dw_xgb, dw_lgbm=dw_lgbm)


def fig_EV02_walk_forward(all_wf, dirs, log):
    """Walk-forward: todos los modelos en una sola figura."""
    if not all_wf:
        return
    nombres = [n for n in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]
               if n in all_wf and all_wf[n]]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_2COL, 3.5))

    ax = axes[0]
    for name in nombres:
        wf = all_wf[name]
        if not wf:
            continue
        folds = [r["fold"] for r in wf]
        rmses = [r["rmse"] for r in wf]
        st = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-"})
        ax.plot(folds, rmses, color=st["color"], ls=st["ls"],
                lw=1.5, ms=6, marker="o", label=name)
    ax.set_xlabel("Fold (expanding window)")
    ax.set_ylabel("RMSE (pH)")
    ax.set_title("Walk-forward: RMSE por fold\n"
                 "Tendencia creciente → deriva temporal")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    for name in nombres:
        wf = all_wf[name]
        if not wf:
            continue
        folds = [r["fold"] for r in wf]
        gains = [r["gain"] for r in wf]
        st2 = MODEL_STYLES.get(name, {"color": "#888787", "ls": "-"})
        ax2.plot(folds, gains, color=st2["color"], ls=st2["ls"],
                 lw=1.5, ms=6, marker="o", label=name)
    ax2.axhline(0, color="black", lw=0.9, ls="--")
    ax2.set_xlabel("Fold")
    ax2.set_ylabel("Ganancia vs AR(1) (%)")
    ax2.set_title("Walk-forward: ganancia vs AR(1) por fold\n"
                  "Positivo = mejora sobre baseline trivial")
    ax2.legend(fontsize=8)

    label_panels([ax, ax2])
    if not PUBLICATION_MODE:
        fig.suptitle("EV02 — Walk-forward validation: ¿generaliza el modelo a lo largo del tiempo?\n"
                     "→ RQ3: robustez temporal  |  RQ5: estabilidad de la dinámica",
                     y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "EV02_walk_forward", dirs, log)


def fig_EV03_mannwhitney(df_op, target, features, df_mw, dirs, log):
    """MWU: distribución de variables en-banda vs fuera de banda."""
    in_range = (df_op[target] >= PH_LOW) & (df_op[target] <= PH_HIGH)
    sig_feats = []
    if df_mw is not None and len(df_mw):
        sig_feats = df_mw[df_mw["sig"] != "ns"]["Feature"].tolist()
    if not sig_feats:
        sig_feats = features[:4]

    n    = len(sig_feats)
    ncols = min(3, n); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(min(FIG_2COL, 3.5 * ncols), 3.2 * nrows))
    if n == 1:
        axes = [[axes]]
    elif nrows == 1:
        axes = [list(axes)]
    axes_flat = [ax for row in axes for ax in
                 (list(row) if hasattr(row, "__iter__") else [row])]

    for i, feat in enumerate(sig_feats):
        ax  = axes_flat[i]
        g_in  = df_op.loc[in_range,  feat].dropna()
        g_out = df_op.loc[~in_range, feat].dropna()
        bx = ax.boxplot([g_in, g_out], patch_artist=True,
                        medianprops=dict(color="black", lw=1.5), widths=0.5,
                        flierprops=dict(marker=".", markersize=1.5, alpha=0.3))
        bx["boxes"][0].set_facecolor(PALETTE["good"]); bx["boxes"][0].set_alpha(0.75)
        bx["boxes"][1].set_facecolor(PALETTE["target"]); bx["boxes"][1].set_alpha(0.65)
        ax.set_xticklabels([f"En banda\n(n={len(g_in):,})",
                            f"Fuera\n(n={len(g_out):,})"], fontsize=9)
        if df_mw is not None:
            row = df_mw[df_mw["Feature"] == feat]
            if len(row):
                dm  = row["Delta_mediana"].values[0]
                pv  = row["p_valor"].values[0]
                sg  = row["sig"].values[0]
                ax.set_title(f"{feat.replace('_', ' ')}\nΔmed={dm:.3f}  p={pv:.2e}  {sg}",
                             fontsize=8)
        else:
            ax.set_title(feat.replace("_", " "), fontsize=8)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    if not PUBLICATION_MODE:
        fig.suptitle("EV03 — Mann-Whitney U: variables cuando el pH está vs no está en banda\n"
                     "→ RQ1: ¿qué condiciones SCADA se asocian con el pH en objetivo?",
                     y=1.005)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    save_fig(fig, "EV03_mannwhitney", dirs, log)


def fig_EV04_limitaciones(results_op, ar1_m, decomp_df, granger_res, all_wf,
                           partial_caus, dirs, log, reports):
    """
    Tabla visual de limitaciones declaradas con evidencia cuantitativa.
    """
    section(log, "ACTO 4F — LIMITACIONES DECLARADAS CON EVIDENCIA")

    best = min(results_op, key=lambda n: results_op[n]["rmse"])
    r_b  = results_op[best]
    ar1_rmse = ar1_m["rmse"]
    gain_ar1 = (ar1_rmse - r_b["rmse"]) / ar1_rmse * 100

    lims = []

    # L1: Ganancia sobre AR(1) moderada
    lims.append({
        "ID": "L1",
        "Limitación": "Ganancia sobre AR(1) moderada",
        "Evidencia": f"AR(1) RMSE={ar1_rmse:.4f} → {best} RMSE={r_b['rmse']:.4f} "
                     f"(ganancia {gain_ar1:+.1f}%)",
        "Implicación": "El ML no supera sustancialmente al modelo trivial. "
                       "El valor está en la captura de no linealidades en extremos."
    })

    # L2: Exógenas SCADA no aportan valor marginal
    if decomp_df is not None and len(decomp_df):
        r_lags = decomp_df[decomp_df["Configuración"].str.contains("Solo lags")]
        r_comp = decomp_df[decomp_df["Configuración"].str.contains("completo")]
        if len(r_lags) and len(r_comp):
            gain_ex = (r_lags["RMSE"].values[0] - r_comp["RMSE"].values[0]) / \
                       r_lags["RMSE"].values[0] * 100
            lims.append({
                "ID": "L2",
                "Limitación": "Variables SCADA con valor predictivo marginal",
                "Evidencia": f"Lags solos R²={r_lags['R2'].values[0]:.4f} vs "
                             f"completo R²={r_comp['R2'].values[0]:.4f}; "
                             f"ganancia exógenas={gain_ex:.1f}%",
                "Implicación": "El modelo captura principalmente la inercia del pH (t-1), "
                               "no la respuesta causal a los actuadores."
            })

    # L3: DW bajo en árboles
    dw_r = results_op.get("Ridge ARX", {}).get("dw", np.nan)
    dw_l = results_op.get("LightGBM",  {}).get("dw", np.nan)
    if not np.isnan(dw_r) and not np.isnan(dw_l):
        lims.append({
            "ID": "L3",
            "Limitación": "DW bajo tiene componente algorítmica",
            "Evidencia": f"DW Ridge={dw_r:.3f} vs DW LGBM={dw_l:.3f}; "
                         f"Δ_algo={dw_r-dw_l:.3f} unidades DW",
            "Implicación": "Parte del DW bajo se debe a las discontinuidades "
                           "de los árboles, no solo a acciones del operador."
        })

    # L4: Dataset limitado
    lims.append({
        "ID": "L4",
        "Limitación": "Un solo ingenio, 15 días, período no identificado",
        "Evidencia": "N=21 600 obs; sin variabilidad estacional de campaña completa",
        "Implicación": "Generalización limitada. Recalibrar con datos de campaña completa."
    })

    # L5: Walk-forward
    if all_wf:
        for wf_name, wf_list in all_wf.items():
            if not wf_list:
                continue
            rmses_wf = [r["rmse"] for r in wf_list]
            tau, p_t = kendalltau(range(len(rmses_wf)), rmses_wf)
            deriva = p_t < 0.05 and tau > 0
            lims.append({
                "ID": f"L5_{wf_name[:5]}",
                "Limitación": f"Walk-forward {wf_name}: "
                              f"{'deriva detectada' if deriva else 'sin deriva'}",
                "Evidencia": f"Kendall tau={tau:.3f}, p={p_t:.4f}; "
                             f"RMSE fold1={rmses_wf[0]:.4f} → "
                             f"fold{len(rmses_wf)}={rmses_wf[-1]:.4f}",
                "Implicación": ("[!] El modelo deteriora a lo largo del tiempo."
                                if deriva else
                                "[OK] Generalización temporalmente estable.")
            })
            break  # solo el primero para brevedad

    for lim in lims:
        log.info(f"\n  [{lim['ID']}] {lim['Limitación']}")
        log.info(f"       Evidencia:    {lim['Evidencia']}")
        log.info(f"       Implicación:  {textwrap.fill(lim['Implicación'], 65)}")
        reports.append(f"LIMITACION {lim['ID']}: {lim['Evidencia']}")

    # EV04: tabla de limitaciones exportada solo como CSV (no como figura — ver manuscrito LaTeX)
    df_lims = pd.DataFrame([{"ID": l["ID"], "Limitación": l["Limitación"],
                              "Evidencia": l["Evidencia"], "Implicación": l["Implicación"]}
                             for l in lims])
    save_csv(df_lims, "EV04_limitaciones_declaradas", dirs, log)
    log.info("  EV04: tabla guardada como CSV para inclusión en LaTeX (no como figura)")
    return lims


# ===============================================================================
# REPORTE Y RESUMEN FINAL
# ===============================================================================

def print_summary_table(results_op, ar1_m, ci_results, decomp_df, log):
    """Tabla resumen impresa en el log al final — fácil de copiar al manuscrito."""
    section(log, "RESUMEN FINAL — TABLA DE MÉTRICAS PARA MANUSCRITO")
    ar1_rmse = ar1_m["rmse"]

    log.info(f"  {'Modelo':<22}  {'RMSE':>8}  {'R²':>7}  {'DW':>7}  "
             f"{'\u00b10.05%':>7}  {'bias':>7}  {'Ganancia%':>10}  {'RMSE IC95%':>22}")
    log.info(f"  {'-'*22}  {'-'*8}  {'-'*7}  {'-'*7}  "
             f"{'-'*7}  {'-'*7}  {'-'*10}  {'-'*22}")

    # AR(1) primero
    log.info(f"  {'AR(1) baseline':<22}  {ar1_rmse:>8.5f}  {ar1_m['r2']:>7.4f}  "
             f"{ar1_m['dw']:>7.4f}  {ar1_m['p005']:>6.1f}%  "
             f"{ar1_m['bias']:>+7.4f}  {'ref':>10}  {'—':>22}")

    for name in ["Ridge ARX", "Random Forest", "XGBoost", "LightGBM"]:
        if name not in results_op:
            continue
        r    = results_op[name]
        gain = (ar1_rmse - r["rmse"]) / ar1_rmse * 100
        ci   = ci_results.get(name, {})
        ci_s = (f"[{ci['rmse_lo']:.5f}, {ci['rmse_hi']:.5f}]"
                if ci else "—")
        log.info(f"  {name:<22}  {r['rmse']:>8.5f}  {r['r2']:>7.4f}  "
                 f"{r['dw']:>7.4f}  {r['p005']:>6.1f}%  "
                 f"{r['bias']:>+7.4f}  {gain:>+9.1f}%  {ci_s:>22}")

    if decomp_df is not None and len(decomp_df):
        log.info("")
        log.info("  DESCOMPOSICIÓN DE VARIANZA (Ridge ARX):")
        for _, row in decomp_df.iterrows():
            log.info(f"    {row['Configuración']:<40}  "
                     f"RMSE={row['RMSE']:.5f}  R²={row['R2']:.4f}")

    log.info("")
    log.info("  PREGUNTAS DE INVESTIGACIÓN — RESPUESTAS CLAVE:")
    for rq, txt in RESEARCH_QUESTIONS.items():
        log.info(f"  {txt}")
    log.info("")


def write_report_v5(reports, ts, dirs, log):
    path = dirs["base"] / "reporte_v5.txt"
    header = textwrap.dedent(f"""
    +======================================================================+
    |   REPORTE v5 — pH JUGO ENCALADO — ANÁLISIS COMPLETO               |
    |   Banda objetivo: [{PH_LOW}, {PH_HIGH}]  |  Generado: {ts}    |
    +======================================================================+
    |  ACTO 1 EX: Exploración y segmentación                             |
    |  ACTO 2 DY: Dinámica del proceso                                   |
    |  ACTO 2D DY: CCF pH-VBS (lazo cerrado)                             |
    |  ACTO 2E DY: Multi-horizonte MPC                                   |
    |  ACTO 3 ML: Modelado y métricas                                    |
    |  ACTO 4 EV: Evidencia adicional                                    |
    +=======================================================================
    """)
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for i, line in enumerate(reports, 1):
            f.write(f"  {i:>4}. {line}\n")

        cl_lims = [
            "LIMITACION_CL_1: Datos de lazo cerrado PID — \u03bcs OLS son correlaciones, no efectos causales.",
            "LIMITACION_CL_2: Test de Granger en lazo cerrado detecta contenido predictivo incremental, no causalidad.",
            "LIMITACION_CL_3: CCF pH-VBS muestra firma del controlador (bidireccionalidad), no relación proceso abierto.",
            "LIMITACION_CL_4: VBS como predictor SCADA puede capturar historia del pH vía PID, no acción independiente.",
            "LIMITACION_CL_5: Para MPC: el modelo predice pH(t+h) desde estado observado — no identifica función de transferencia proceso.",
        ]
        f.write("\n\n  === LIMITACIONES LAZO CERRADO ===\n")
        for lim in cl_lims:
            f.write(f"  {lim}\n")

    log.info(f"  Reporte guardado: {path.name}")


# ===============================================================================
# ARGUMENTOS
# ===============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="ph_regimes_v5.py — análisis completo de pH con multi-horizonte MPC",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("excel")
    p.add_argument("--hoja",                default="TREND 200")
    p.add_argument("--index_col",           default="DATO")
    p.add_argument("--target",              default="PH_JUGO_ENCALADO")
    p.add_argument("--features", nargs="+",
                   default=["FLUJO_JUGO_COLADO", "NIVEL_JUGO_COLADO",
                            "TEMP_JUGO_COLADO", "VELOCIDAD_BOMBA_SACARATO",
                            "VELOCIDAD_BOMBA_JUGO_COLADO", "NIVEL_TANQUE_SACARATO"])
    p.add_argument("--lags",                type=int,   default=4)
    p.add_argument("--max_lags_plot",       type=int,   default=20,
                   help="Lags máximos para el análisis de curva RMSE vs lags (DY02)")
    p.add_argument("--flujo_min",           type=float, default=120.0,
                   help="Umbral de flujo (m3/h) bajo el cual se considera episodio de parada/arranque")
    p.add_argument("--min_parada_dur",      type=int,   default=15,
                   help="Duración mínima (muestras) para que un episodio bajo tenga tramo PARADA; "
                        "episodios más cortos se clasifican íntegramente como ARRANQUE")
    p.add_argument("--rise_fraction",       type=float, default=0.10,
                   help="Fracción del rango (flujo_min - mínimo del episodio) que define la "
                        "zona de mínimo dentro de un episodio; el resto del episodio es ARRANQUE")
    p.add_argument("--ph_min",              type=float, default=5.5,
                   help="Límite inferior flag sensor defectuoso (NO criterio de segmentación)")
    p.add_argument("--ph_max",              type=float, default=9.5,
                   help="Límite superior flag sensor defectuoso")
    p.add_argument("--volatilidad_umbral",  type=float, default=0.30,
                   help="[No usado en segmentación desde v5; se conserva por compatibilidad]")
    p.add_argument("--volatilidad_ventana", type=int,   default=20,
                   help="Ventana (muestras) para rolling_std descriptivo de pH (EX01/DY01)")
    p.add_argument("--arranque_min",        type=int,   default=60,
                   help="Umbral en minutos usado por el análisis de estabilización física (DY01), "
                        "independiente de la segmentación de regímenes")
    p.add_argument("--bootstrap_iter",      type=int,   default=500)
    p.add_argument("--split_frac",          type=float, default=0.80)
    p.add_argument("--wf_folds",            type=int,   default=6,
                   help="Folds para walk-forward (0 = omitir)")
    p.add_argument("--granger_max_lag",     type=int,   default=5)
    p.add_argument("--max_horizon",         type=int,   default=30,
                   help="Horizonte máximo (min) para análisis multi-horizonte MPC")
    p.add_argument("--output",              default="output/ph_regimes_v5",
                   help="Carpeta raíz de salida (default: output/ph_regimes_v5/)")
    return p.parse_args()


# ===============================================================================
# MAIN — FLUJO NARRATIVO SECUENCIAL
# ===============================================================================

def main():
    args    = parse_args()
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirs    = setup_dirs(Path(args.output))
    log     = setup_logging(ts, dirs)
    set_style()
    reports = []

    log.info("+==============================================================+")
    log.info("|   ph_regimes_v5.py — análisis narrativo de pH (v5)         |")
    log.info("+===============================================================")
    log.info(f"  Excel: {args.excel}  |  Lags: {args.lags}  |  "
             f"Bootstrap: {args.bootstrap_iter}  |  Salida: {args.output}/")
    reports.append(f"Config: lags={args.lags}, bootstrap={args.bootstrap_iter}, "
                   f"flujo_min={args.flujo_min}, min_parada_dur={args.min_parada_dur}, "
                   f"rise_fraction={args.rise_fraction}")

    # ========================================================================
    # ACTO 1 — EXPLORACIÓN
    # ========================================================================
    log.info("")
    log.info("#" * 72)
    log.info("#  ACTO 1 — EXPLORACIÓN: ¿Qué tienen los datos?")
    log.info("#" * 72)

    df = load_data(args.excel, args.hoja, args.target, args.features,
                   args.index_col, log)
    reports.append(f"Dataset: {len(df)} obs = {len(df)/60:.1f} h = {len(df)/1440:.1f} días")

    regime, rolling_std, flujo_col = detect_regimes(
        df, args.target, args.features, args, log)
    df["REGIMEN"] = regime

    stats_df = compute_regime_stats(df, args.target, regime, log, dirs)

    fig_EX01_serie_temporal(df, args.target, args.features, regime,
                             rolling_std, flujo_col, args.flujo_min, dirs, log)
    fig_EX02_distribuciones_regimen(df, args.target, args.features,
                                     regime, stats_df, dirs, log)
    fig_EX03_estadisticas_regimen(df, args.target, regime, stats_df, dirs, log)

    # Preparar df_op limpio (sin sensor defectuoso) para correlaciones
    df_op_raw = df[regime == "OPERACION"].copy().reset_index(drop=True)
    sensor_ok = ((df_op_raw[args.target] >= args.ph_min) &
                 (df_op_raw[args.target] <= args.ph_max))
    n_excl = (~sensor_ok).sum()
    if n_excl:
        log.info(f"  Excluidas {n_excl} lecturas sensor defectuosas")
        df_op_raw = df_op_raw[sensor_ok].copy().reset_index(drop=True)

    df_corr = fig_EX04_matriz_correlacion(df_op_raw, args.target, args.features,
                                           n_lags_corr=7, dirs=dirs, log=log)

    # ========================================================================
    # ACTO 2 — DINÁMICA
    # ========================================================================
    log.info("")
    log.info("#" * 72)
    log.info("#  ACTO 2 — DINÁMICA: ¿Cómo funciona el proceso temporalmente?")
    log.info("#" * 72)

    profile_data, starts = fig_DY01_arranque_perfil(
        df, args.target, regime, args.arranque_min, dirs, log)
    df_lag_curve = fig_DY02_lag_optimo(
        df_op_raw, args.target, args.max_lags_plot, dirs, log, chosen_lags=args.lags)

    section(log, "ACTO 2B — ESTACIONARIEDAD DE LA SERIE DE pH", rq="RQ5")
    log.info("  ADF (H0: raíz unitaria) y KPSS (H0: estacionaria) — hipótesis opuestas,")
    log.info("  se reportan ambos para evitar conclusiones basadas en un solo test.")
    stat_level = test_estacionariedad(df_op_raw[args.target],
                                       "pH (nivel, régimen OPERACION)", log, reports)
    stat_diff  = test_estacionariedad(df_op_raw[args.target].diff(),
                                       "pH (1ª diferencia, régimen OPERACION)", log, reports)
    save_csv(pd.DataFrame([stat_level, stat_diff]),
             "DY_estacionariedad_ADF_KPSS", dirs, log)

    fig_DY03_sensibilidad_umbral(df, args.target, args.features, args, dirs, log)

    # Nuevos análisis ACTO 2 — dinámica avanzada
    horizons = [h for h in [1, 2, 5, 10, 15, 30] if h <= args.max_horizon]
    df_ccf = correlacion_cruzada_pH_VBS(
        df_op_raw, args.target, args.features, log, reports, dirs, max_lag=10)
    results_mh, df_mh = analisis_multihorizonte(
        df_op_raw, args.target, args.features, args.lags, args.split_frac,
        log, reports, dirs, horizons=horizons)

    # ========================================================================
    # ACTO 3 — MODELADO
    # ========================================================================
    log.info("")
    log.info("#" * 72)
    log.info("#  ACTO 3 — MODELADO: ¿Qué predice el pH?")
    log.info("#" * 72)

    # Dataset definitivo
    df_op = df_op_raw.copy()
    log.info(f"\n  Dataset OPERACION: {len(df_op)} obs ({len(df_op)/60:.1f} h)")
    data_ar, all_feats = build_features(df_op, args.target, args.features,
                                         args.lags, log)
    X      = data_ar[all_feats].values
    y      = data_ar[args.target].values
    split  = int(len(X) * args.split_frac)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    log.info(f"  Train: {split} obs ({split/60:.1f} h)  |  Test: {len(y_te)} obs ({len(y_te)/60:.1f} h)")
    reports.append(f"SPLIT: train={split}, test={len(y_te)}, lags={args.lags}")

    ar1_m       = baseline_ar1(y_tr, y_te, log, reports)
    ar1_m["y_te"] = y_te
    decomp_df   = decompose_variance(df_op, args.target, args.features,
                                      args.split_frac, log, reports, dirs,
                                      n_lags=args.lags)
    results_op, best_name = train_models(X_tr, X_te, y_tr, y_te, all_feats, log, reports)
    exportar_coeficientes_ridge(results_op, all_feats, dirs, log)
    df_metrics  = gain_vs_ar1(results_op, ar1_m["rmse"], log, reports, dirs)
    ci_results  = bootstrap_ci(results_op, args.bootstrap_iter, log, reports, dirs)
    df_dm_pairs = pairwise_dm_tests(results_op, log, reports, dirs)
    power_analysis_dm(results_op, dirs, log, reports)

    fig_ML01_resumen_tabla(results_op, ar1_m, ci_results, decomp_df, dirs, log)
    fig_ML02_real_vs_pred(results_op, split, ar1_m, dirs, log)
    fig_ML03_residuos(results_op, split, dirs, log, reports)
    fig_ML04_residuos_por_zona(results_op, dirs, log, reports)
    fig_ML05_rmse_temporal(results_op, split, dirs, log, reports)
    fig_ML06_importancia_comparativa(results_op, X_te, y_te, all_feats, dirs, log, reports)
    fig_ML07_impacto_segmentacion(results_op, df, args.target, args.features,
                                   args.lags, args.split_frac, dirs, log, reports)

    dw_decomp = dw_decomposition(results_op, log, reports, dirs)

    # ========================================================================
    # ACTO 4 — EVIDENCIA ADICIONAL
    # ========================================================================
    log.info("")
    log.info("#" * 72)
    log.info("#  ACTO 4 — EVIDENCIA: Causalidad, Granger, Walk-forward")
    log.info("#" * 72)

    partial_caus = partial_causality(df_op, args.target, args.features,
                                      log, reports, dirs)
    granger_res  = granger_tests(df_op, args.target, args.features,
                                  log, reports, dirs, max_lag=args.granger_max_lag)
    all_wf = None
    if args.wf_folds > 0:
        all_wf = walk_forward(df_op, args.target, args.features,
                               args.lags, log, reports, dirs, n_folds=args.wf_folds)
    df_mw = mannwhitney(df_op, args.target, args.features, log, reports, dirs)

    fig_EV01_contenido_predictivo(granger_res, partial_caus, dirs, log)
    fig_EV02_walk_forward(all_wf, dirs, log)
    fig_EV03_mannwhitney(df_op, args.target, args.features, df_mw, dirs, log)
    limitations = fig_EV04_limitaciones(results_op, ar1_m, decomp_df, granger_res,
                                         all_wf, partial_caus, dirs, log, reports)

    # ========================================================================
    # CIERRE
    # ========================================================================
    print_summary_table(results_op, ar1_m, ci_results, decomp_df, log)
    write_report_v5(reports, ts, dirs, log)

    n_figs = len(list(dirs["figuras"].glob("*.png")))
    n_csvs = len(list(dirs["tablas"].glob("*.csv")))
    section(log, "ANÁLISIS v5 COMPLETADO")
    log.info(f"  Figuras generadas:  {n_figs} (en {dirs['figuras']})")
    log.info(f"  Tablas CSV:         {n_csvs} (en {dirs['tablas']})")
    log.info(f"  Mejor modelo:       {best_name}  RMSE={results_op[best_name]['rmse']:.5f}")
    log.info(f"  Ganancia vs AR(1):  {(ar1_m['rmse'] - results_op[best_name]['rmse']) / ar1_m['rmse']*100:+.1f}%")
    log.info(f"  Limitaciones:       {len(limitations)}")
    log.info("")
    log.info("  ÍNDICE DE FIGURAS:")
    log.info("  EX01 Serie temporal completa con regímenes")
    log.info("  EX02 Distribuciones de pH y variables por régimen")
    log.info("  EX03 Estadísticas comparativas por régimen")
    log.info("  EX04 Matriz de correlación con pH (incluyendo lags)")
    log.info("  DY01 Perfil temporal de arranques — justificación umbral")
    log.info("  DY02 ACF, PACF y curva RMSE vs número de lags")
    log.info("  [tabla] Estacionariedad ADF/KPSS — pH nivel y 1ª diferencia (sin figura)")
    log.info("  DY03 Sensibilidad al umbral de flujo (segmentación)")
    log.info("  DY04 CCF: correlación cruzada pH-VBS (firma PID)")
    log.info("  DY05 Multi-horizonte: RMSE(h), R²(h), ±0.05%(h) para MPC")
    log.info("  ML01 Comparativa completa de modelos (6 paneles)")
    log.info("  [tabla] Test pareado Diebold-Mariano entre modelos, FDR (sin figura)")
    log.info("  ML02 pH real vs predicho — todos los modelos")
    log.info("  ML03 Diagnóstico de residuos — mejor modelo")
    log.info("  ML04 Residuos por zona de pH (en banda vs fuera)")
    log.info("  ML05 RMSE deslizante y MAE acumulado")
    log.info("  ML06 Importancia por permutación — todos los modelos")
    log.info("  ML07 Impacto de la segmentación por episodios")
    log.info("  EV01 Contenido predictivo incremental (no causalidad en lazo cerrado)")
    log.info("  EV02 Walk-forward — todos los modelos")
    log.info("  EV03 Mann-Whitney — variables en banda vs fuera")
    log.info("  EV04 Limitaciones declaradas — tabla para manuscrito")
    log.info("")
    log.info("  ESCENARIOS RECOMENDADOS:")
    log.info("  A (publicación):  --lags 4 --bootstrap_iter 1000")
    log.info("  B (colapso):      --lags 0 --bootstrap_iter 200 --wf_folds 0")
    log.info("  C (sensib. baja): --lags 2 --bootstrap_iter 500")
    log.info("  D (sensib. alta): --lags 10 --bootstrap_iter 500")
    log.info("=" * 72)


if __name__ == "__main__":
    main()


# ===============================================================================
# ÍNDICE DE FIGURAS Y PREGUNTAS DE INVESTIGACIÓN
# ===============================================================================
"""
MAPA FIGURA → PREGUNTA DE INVESTIGACIÓN
=========================================

RQ1: ¿Cuál es el valor predictivo de las variables SCADA?
  → ML01 (ganancia vs AR1), ML07 (impacto segmentación), EV03 (Mann-Whitney)

RQ2: ¿Cómo se distribuye la información entre lags del pH y variables SCADA?
  → EX04 (correlaciones), DY02 (curva RMSE vs lags), ML01 (descomposición varianza)

RQ3: ¿Qué arquitectura obtiene el mejor desempeño?
  → ML01 (comparativa), ML02 (real vs predicho), ML03 (residuos),
    ML04 (por zona), ML05 (temporal), ML07 (DW), EV02 (walk-forward)

RQ4: ¿Qué variables aportan información nueva más allá de los lags?
  → ML06 (permutation importance), EV01 (contenido predictivo incremental),
    EV03 (Mann-Whitney)

RQ5: ¿Qué se puede concluir sobre la dinámica temporal del proceso?
  → DY01 (arranques), DY02 (ACF/PACF, memoria), DY03 (umbral sensibilidad)

RQ6: ¿Hasta qué horizonte temporal mantiene el modelo precisión operacional para MPC?
  → DY04 (CCF pH-VBS, firma PID), DY05 (multi-horizonte: RMSE(h), R²(h), ±0.05%(h))
"""

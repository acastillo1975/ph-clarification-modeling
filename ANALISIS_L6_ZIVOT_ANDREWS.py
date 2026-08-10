"""
Analisis Fase 4 - L6: test de quiebre estructural (Zivot-Andrews) sobre la
serie de pH en regimen OPERACION, replicando exactamente el preprocesamiento
de scripts/PH_REGIMES_MODELADO.py (load_data + detect_regimes, args default).
"""
import sys
import logging
from pathlib import Path
from argparse import Namespace

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import ZivotAndrews

sys.path.insert(0, str(Path(__file__).resolve().parent))
import PH_REGIMES_MODELADO as ph  # noqa: E402

EXCEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "PH1.xlsx"

log = logging.getLogger("L6")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(sys.stdout))

# Defaults identicos a parse_args() en PH_REGIMES_MODELADO.py
args = Namespace(
    hoja="TREND 200",
    index_col="DATO",
    target="PH_JUGO_ENCALADO",
    features=["FLUJO_JUGO_COLADO", "NIVEL_JUGO_COLADO",
              "TEMP_JUGO_COLADO", "VELOCIDAD_BOMBA_SACARATO",
              "VELOCIDAD_BOMBA_JUGO_COLADO", "NIVEL_TANQUE_SACARATO"],
    lags=4,
    flujo_min=120.0,
    min_parada_dur=15,
    rise_fraction=0.10,
    ph_min=5.5,
    ph_max=9.5,
    volatilidad_umbral=0.30,
    volatilidad_ventana=20,
    arranque_min=60,
)

print("Cargando datos...")
df = ph.load_data(EXCEL_PATH, args.hoja, args.target, args.features, args.index_col, log)

print("Detectando regimenes (identico a main())...")
regime, rolling_std, flujo_col = ph.detect_regimes(df, args.target, args.features, args, log, verbose=True)
df["REGIMEN"] = regime

df_op_raw = df[regime == "OPERACION"].copy().reset_index(drop=True)
sensor_ok = (df_op_raw[args.target] >= args.ph_min) & (df_op_raw[args.target] <= args.ph_max)
n_excl = (~sensor_ok).sum()
if n_excl:
    print(f"Excluidas {n_excl} lecturas sensor defectuoso")
    df_op_raw = df_op_raw[sensor_ok].copy().reset_index(drop=True)

serie = df_op_raw[args.target].dropna().values
print(f"\nSerie pH (nivel, OPERACION): n={len(serie)}")

# --- Reconfirmar ADF / KPSS (deben coincidir con L6 ya reportado) ---
adf_stat, adf_p, adf_lags, *_ = adfuller(serie, autolag="AIC")
kpss_stat, kpss_p, kpss_lags, _ = kpss(serie, regression="c", nlags="auto")
print(f"\nADF:  stat={adf_stat:.4f}  p={adf_p:.4e}  lags={adf_lags}")
print(f"KPSS: stat={kpss_stat:.4f}  p={kpss_p:.4f}  lags={kpss_lags}")

# --- Zivot-Andrews: raiz unitaria permitiendo un quiebre estructural ---
print("\n" + "=" * 70)
print("ZIVOT-ANDREWS (raiz unitaria con quiebre estructural endogeno)")
print("=" * 70)
for trend in ["c", "t", "ct"]:
    za = ZivotAndrews(serie, trend=trend, method="aic")
    print(f"\n[trend={trend}]")
    print(f"  Estadistico ZA: {za.stat:.4f}")
    print(f"  p-valor:        {za.pvalue:.4e}")
    for k, v in za.critical_values.items():
        print(f"  Valor critico {k}: {v:.4f}")
    concl = "RECHAZA H0 (estacionaria con quiebre)" if za.pvalue < 0.05 else "NO rechaza H0 (raiz unitaria incluso permitiendo quiebre)"
    print(f"  Conclusion: {concl}")
    print(za.summary())

# Guardar resultados a CSV para trazabilidad
out = []
for trend in ["c", "t", "ct"]:
    za = ZivotAndrews(serie, trend=trend, method="aic")
    out.append(dict(trend=trend, za_stat=za.stat, za_pvalue=za.pvalue, n=len(serie)))
outdf = pd.DataFrame(out)
outdir = Path("output"); outdir.mkdir(exist_ok=True)
outpath = outdir / "L6_zivot_andrews_resultado.csv"
outdf.to_csv(outpath, index=False)
print(f"\nGuardado: {outpath}")

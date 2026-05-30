"""
============================================================
TORNEO DE MODELOS ML — OPTIMIZACIÓN DE RIEGO (TRIGO)
============================================================
Variable objetivo: agua_optima_mm (mm/día de riego necesario)

Pipeline:
  1. Carga y construcción de variable objetivo
  2. Feature engineering
  3. Preprocesamiento (nulos, OHE, escalado)
  4. Torneo 3 modelos:
       - Ridge                    → lineal
       - SVR (RBF)                → no lineal / kernel
       - HistGradientBoosting     → ensamble de árboles (≈ XGBoost)
  5. Evaluación y declaración automática del ganador

Dependencias: pandas, numpy, scikit-learn, matplotlib, openpyxl
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
import time
warnings.filterwarnings("ignore")

# tqdm para barra de progreso — usa fallback si no está instalado
try:
    from tqdm import tqdm
except ImportError:
    class tqdm:                                      # noqa: F811
        """Fallback: imprime progreso con barra ASCII si tqdm no está."""
        def __init__(self, iterable=None, total=None, desc="",
                     unit="it", ncols=70, bar_format=None, **kw):
            self._it    = list(iterable) if iterable is not None else []
            self._total = total or len(self._it)
            self._desc  = desc
            self._unit  = unit
            self._n     = 0
        def __iter__(self):
            for item in self._it:
                self._n += 1
                pct = int(self._n / self._total * 100)
                bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
                print(f"\r  {self._desc}: [{bar}] {self._n}/{self._total} {self._unit}",
                      end="", flush=True)
                yield item
            print()   # salto de línea al terminar

from sklearn.preprocessing     import StandardScaler, OneHotEncoder
from sklearn.compose           import ColumnTransformer
from sklearn.pipeline          import Pipeline
from sklearn.impute             import SimpleImputer
from sklearn.linear_model      import Ridge
from sklearn.svm               import SVR
from sklearn.ensemble          import HistGradientBoostingRegressor
from sklearn.metrics           import (mean_absolute_error,
                                       mean_squared_error,
                                       r2_score)
from sklearn.inspection        import permutation_importance
from sklearn.model_selection   import train_test_split

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────
ARCHIVO    = r"C:\Users\myste\Downloads\dataset_trigo_municipios_con_ciclos_final_final2.xlsx"#"dataset_trigo_municipios_con_ciclos_final_final2.xlsx"
MUESTRA    = 80_000          # filas para SVR (lento en >100k)
SEED       = 42
SALIDA_PNG = "torneo_resultados.png"
SALIDA_IMP = "importancia_features.png"
SALIDA_CSV = "dataset_con_objetivo.csv"


# Cronómetro global — arranca aquí
_t_inicio_global = time.time()

# ============================================================
# 1. CARGA Y CONSTRUCCIÓN DE VARIABLE OBJETIVO
# ============================================================
print("=" * 62)
print("  CARGANDO DATASET")
print("=" * 62)
df = pd.read_excel(ARCHIVO)
print(f"  Filas: {len(df):,}  |  Columnas: {df.shape[1]}")

df.replace(-999,   np.nan, inplace=True)
df.replace(-999.0, np.nan, inplace=True)

# ── Precipitación efectiva (USDA FAO-56) ──
def precip_efectiva_usda(P):
    P = np.asarray(P, dtype=float)
    return np.clip(
        np.where(P <= 0,    0.0,
        np.where(P <= 8.3,  0.70 * P,
        np.where(P <= 25.0, 0.82 * P - 0.91,
        np.where(P <= 76.2, 0.63 * P + 2.54,
                             0.54 * P + 16.5)))),
        0, None
    )

df["precip_efectiva"] = precip_efectiva_usda(df["PRECTOTCORR"])
df["deficit_hidrico"] = df["etc"] - df["precip_efectiva"]
factor_suelo = 1.0 - np.clip(df["GWETROOT"], 0.0, 0.9)
df["agua_optima_mm"] = np.where(
    df["deficit_hidrico"] > 0,
    df["deficit_hidrico"] * factor_suelo,
    0.0
)

TARGET = "agua_optima_mm"
print(f"\n  Variable objetivo → '{TARGET}'")
print(f"    Media   : {df[TARGET].mean():.3f} mm/día")
print(f"    Mediana : {df[TARGET].median():.3f} mm/día")
print(f"    Máximo  : {df[TARGET].max():.3f} mm/día")
print(f"    % ceros : {(df[TARGET]==0).mean()*100:.1f}%")


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 62)
print("  FEATURE ENGINEERING")
print("=" * 62)

if {"T2M_MAX", "T2M_MIN"}.issubset(df.columns):
    df["amplitud_termica"] = df["T2M_MAX"] - df["T2M_MIN"]

df.sort_values(["Municipio", "fecha_hora"], inplace=True)

df["et0_ma7"]   = (df.groupby("Municipio")["et0"]
                     .transform(lambda x: x.rolling(7*24, min_periods=1).mean()))
df["prec_ac3d"] = (df.groupby("Municipio")["PRECTOTCORR"]
                     .transform(lambda x: x.rolling(3*24, min_periods=1).sum()))

for lag, tag in [(24, "1d"), (72, "3d")]:
    df[f"et0_lag{tag}"] = (df.groupby("Municipio")["et0"]
                             .transform(lambda x, l=lag: x.shift(l)))
    df[f"T2M_lag{tag}"] = (df.groupby("Municipio")["T2M"]
                             .transform(lambda x, l=lag: x.shift(l)))

df.reset_index(drop=True, inplace=True)
print(f"  Shape tras feature engineering: {df.shape}")


# ============================================================
# 3. DEFINICIÓN DE FEATURES
# ============================================================
EXCLUIR = {
    "fecha", "fecha_hora",
    "et0", "etc",
    "precip_efectiva", "deficit_hidrico",
    TARGET,
    "Año", "dia_global", "dia_ciclo_daily",
}

CATEGORICAS = ["Municipio", "etapa_fenologica"]

NUMERICAS = [
    c for c in df.columns
    if c not in EXCLUIR
    and c not in CATEGORICAS
    and df[c].dtype in [np.float64, np.int64, float, int]
]

print(f"\n  Numéricas  ({len(NUMERICAS)}): {NUMERICAS}")
print(f"  Categóricas ({len(CATEGORICAS)}): {CATEGORICAS}")


# ============================================================
# 4. PREPROCESAMIENTO
# ============================================================
print("\n" + "=" * 62)
print("  PREPROCESAMIENTO")
print("=" * 62)

df.dropna(subset=[TARGET] + CATEGORICAS, inplace=True)

X = df[NUMERICAS + CATEGORICAS].copy()
y = df[TARGET].values

nulos = X.isnull().sum()
nulos = nulos[nulos > 0]
if len(nulos):
    print(f"  Nulos detectados (se imputarán):\n{nulos}")
else:
    print("  Sin nulos en features ✓")

# Numéricas: mediana + StandardScaler
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

# Categóricas: moda + OHE
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe",     OneHotEncoder(drop="first", sparse_output=False,
                              handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_pipe, NUMERICAS),
    ("cat", cat_pipe, CATEGORICAS),
], remainder="drop")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)
print(f"\n  Train : {len(X_train):,}  |  Test : {len(X_test):,}")

X_train_t = preprocessor.fit_transform(X_train)
X_test_t  = preprocessor.transform(X_test)
print(f"  Features tras OHE + escalado: {X_train_t.shape[1]}")

rng   = np.random.RandomState(SEED)
idx_s = rng.choice(len(X_train_t), size=min(MUESTRA, len(X_train_t)), replace=False)
X_svr, y_svr = X_train_t[idx_s], y_train[idx_s]
print(f"  Submuestra SVR: {len(X_svr):,} filas")


# ============================================================
# 5. MODELOS
# ============================================================
modelos = {
    "Ridge (lineal)": {
        "modelo":  Ridge(alpha=1.0),
        "usa_svr": False,
    },
    "SVR RBF (kernel)": {
        "modelo":  SVR(kernel="rbf", C=10, epsilon=0.1, gamma="scale"),
        "usa_svr": True,
    },
    "HistGradientBoosting (ensamble)": {
        "modelo":  HistGradientBoostingRegressor(
                       max_iter          = 400,
                       learning_rate     = 0.05,
                       max_depth         = 6,
                       min_samples_leaf  = 20,
                       l2_regularization = 0.1,
                       random_state      = SEED,
                   ),
        "usa_svr": False,
    },
}


# ============================================================
# 6. ENTRENAMIENTO Y EVALUACIÓN
# ============================================================
print("\n" + "=" * 62)
print("  TORNEO DE MODELOS")
print("=" * 62)

resultados = {}

# tqdm sobre la lista de modelos para barra de progreso por modelo
for nombre, cfg in tqdm(modelos.items(),
                        desc="  Modelos",
                        total=len(modelos),
                        unit="modelo",
                        ncols=70,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]"):

    print(f"\n  ── {nombre} ──")
    modelo = cfg["modelo"]
    X_fit  = X_svr    if cfg["usa_svr"] else X_train_t
    y_fit  = y_svr    if cfg["usa_svr"] else y_train

    # ── Cronómetro individual ──
    _t0 = time.time()
    modelo.fit(X_fit, y_fit)
    _t_fit = time.time() - _t0

    _t1 = time.time()
    y_pred = np.clip(modelo.predict(X_test_t), 0, None)
    _t_pred = time.time() - _t1

    _t_total_modelo = _t_fit + _t_pred

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mask = y_test > 0.01
    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100

    resultados[nombre] = {"modelo": modelo, "y_pred": y_pred,
                          "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape,
                          "t_fit": _t_fit, "t_pred": _t_pred,
                          "t_total": _t_total_modelo}

    print(f"    MAE  = {mae:.4f} mm")
    print(f"    RMSE = {rmse:.4f} mm")
    print(f"    R²   = {r2:.4f}")
    print(f"    MAPE = {mape:.2f}%")
    print(f"    ⏱  Entrenamiento : {_t_fit:>7.1f} s")
    print(f"    ⏱  Predicción    : {_t_pred:>7.1f} s")
    print(f"    ⏱  Total modelo  : {_t_total_modelo:>7.1f} s")


# ============================================================
# 7. GRÁFICAS (equivalente visual a matriz de confusión)
# ============================================================
print("\n" + "=" * 62)
print("  GENERANDO GRÁFICAS")
print("=" * 62)

COLORES = {
    "Ridge (lineal)":                  "#534AB7",
    "SVR RBF (kernel)":                "#1D9E75",
    "HistGradientBoosting (ensamble)": "#E8593C",
}

fig = plt.figure(figsize=(20, 15))
fig.patch.set_facecolor("#F8F7F4")
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)
fig.suptitle("TORNEO DE MODELOS ML — Optimización de Riego (Trigo)",
             fontsize=15, fontweight="bold", y=0.99)

for col_idx, (nombre, res) in enumerate(resultados.items()):
    y_pred = res["y_pred"]
    color  = COLORES[nombre]
    resid  = y_test - y_pred

    # Fila 0 — Real vs Predicho
    ax0 = fig.add_subplot(gs[0, col_idx])
    ax0.scatter(y_test, y_pred, alpha=0.12, s=4, color=color)
    lim = max(y_test.max(), y_pred.max())
    ax0.plot([0, lim], [0, lim], "k--", lw=1.3, label="Ideal")
    ax0.set_title(nombre, fontsize=10, fontweight="bold")
    ax0.set_xlabel("Real (mm/día)", fontsize=9)
    ax0.set_ylabel("Predicho (mm/día)", fontsize=9)
    ax0.text(0.04, 0.91, f"R² = {res['R2']:.4f}",
             transform=ax0.transAxes, fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))
    ax0.legend(fontsize=7)

    # Fila 1 — Residuales
    ax1 = fig.add_subplot(gs[1, col_idx])
    ax1.scatter(y_pred, resid, alpha=0.12, s=4, color=color)
    ax1.axhline(0, color="black", lw=1.5, ls="--")
    ax1.set_xlabel("Predicción (mm/día)", fontsize=9)
    ax1.set_ylabel("Residual (mm/día)", fontsize=9)
    ax1.set_title(f"Residuales — {nombre.split('(')[0].strip()}", fontsize=10)
    ax1.text(0.04, 0.91, f"RMSE = {res['RMSE']:.4f}",
             transform=ax1.transAxes, fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))

    # Fila 2 — Histograma |error|
    ax2 = fig.add_subplot(gs[2, col_idx])
    ax2.hist(np.abs(resid), bins=60, color=color, alpha=0.85, edgecolor="none")
    ax2.set_xlabel("|Error| (mm/día)", fontsize=9)
    ax2.set_ylabel("Frecuencia", fontsize=9)
    ax2.set_title(f"|Error| — {nombre.split('(')[0].strip()}", fontsize=10)
    ax2.text(0.48, 0.87,
             f"MAE  = {res['MAE']:.4f}\nMAPE = {res['MAPE']:.1f}%",
             transform=ax2.transAxes, fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))

plt.savefig(SALIDA_PNG, dpi=140, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"  Guardado: {SALIDA_PNG}")


# ============================================================
# 8. IMPORTANCIA DE FEATURES — permutation_importance (HGB)
#    Se aplica sobre submuestra del test (5 000 filas) para
#    mantener tiempo razonable; n_repeats=5 da buena estabilidad
# ============================================================
hgb_key = "HistGradientBoosting (ensamble)"
if hgb_key in resultados:
    print(f"  Calculando permutation_importance para {hgb_key}...")
    hgb_model = resultados[hgb_key]["modelo"]

    # Submuestra del test para acelerar el cálculo
    MUESTRA_PERM = 5_000
    rng_perm = np.random.RandomState(SEED)
    idx_perm = rng_perm.choice(len(X_test_t),
                                size=min(MUESTRA_PERM, len(X_test_t)),
                                replace=False)
    X_perm = X_test_t[idx_perm]
    y_perm = y_test[idx_perm]

    _t_perm = time.time()
    perm_result = permutation_importance(
        hgb_model, X_perm, y_perm,
        n_repeats=5,
        random_state=SEED,
        n_jobs=-1,
        scoring="r2",
    )
    print(f"  ⏱  permutation_importance: {time.time() - _t_perm:.1f} s")

    imp = perm_result.importances_mean

    cat_names     = (preprocessor.named_transformers_["cat"]
                                  .named_steps["ohe"]
                                  .get_feature_names_out(CATEGORICAS))
    feature_names = NUMERICAS + list(cat_names)
    n             = min(len(imp), len(feature_names))

    feat_imp = (pd.Series(imp[:n], index=feature_names[:n])
                  .sort_values(ascending=False)
                  .head(20))

    fig2, ax = plt.subplots(figsize=(10, 7))
    fig2.patch.set_facecolor("#F8F7F4")
    cols_imp = ["#E8593C" if i < 5 else "#F5C4B3" for i in range(len(feat_imp))]
    feat_imp.plot(kind="barh", ax=ax, color=cols_imp[::-1])
    ax.set_title("Top 20 Features — HistGradientBoosting (permutation importance)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Reducción media en R² al permutar la feature", fontsize=10)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(SALIDA_IMP, dpi=140, bbox_inches="tight",
                facecolor=fig2.get_facecolor())
    plt.close()
    print(f"  Guardado: {SALIDA_IMP}")


# ============================================================
# 9. TABLA Y DECLARACIÓN AUTOMÁTICA DEL GANADOR
# ============================================================
print("\n" + "=" * 62)
print("  TABLA COMPARATIVA")
print("=" * 62)

tabla = pd.DataFrame({
    nombre: {
        "MAE (mm)":  f"{res['MAE']:.4f}",
        "RMSE (mm)": f"{res['RMSE']:.4f}",
        "R²":        f"{res['R2']:.4f}",
        "MAPE (%)":  f"{res['MAPE']:.2f}",
    }
    for nombre, res in resultados.items()
}).T
print(tabla.to_string())

r2_scores   = {n: r["R2"]   for n, r in resultados.items()}
rmse_scores = {n: r["RMSE"] for n, r in resultados.items()}
mae_scores  = {n: r["MAE"]  for n, r in resultados.items()}

ganador  = max(r2_scores, key=r2_scores.get)
perdedor = [n for n in resultados if n != ganador]

r2_gan   = r2_scores[ganador]
rmse_gan = rmse_scores[ganador]
mae_gan  = mae_scores[ganador]

b = "═" * 62
print(f"\n╔{b}╗")
print(f"║{'  🏆  DECLARACIÓN DEL GANADOR':^62}║")
print(f"╠{b}╣")
g_label = f"✅ MODELO GANADOR : {ganador}"
print(f"║  {g_label:<60}║")
print(f"║     R²   = {r2_gan:.4f}  ← métrica principal{' '*20}║")
print(f"║     RMSE = {rmse_gan:.4f} mm{' '*38}║")
print(f"║     MAE  = {mae_gan:.4f} mm{' '*38}║")
print(f"╠{b}╣")
for p in perdedor:
    diff = r2_gan - r2_scores[p]
    linea = f"❌ {p:<32}  R²={r2_scores[p]:.4f}  (Δ R² -{diff:.4f})"
    print(f"║  {linea:<60}║")
print(f"╠{b}╣")
print(f"║  📌 Métrica: R² — fracción de varianza explicada{' '*12}║")
print(f"║     Rango 0 (nulo) → 1 (perfecto). Independiente{' '*11}║")
print(f"║     de escala, ideal para comparar tipos distintos{' '*10}║")
print(f"║     de modelos sobre el mismo problema.{' '*21}║")
print(f"╚{b}╝")

# ── Tabla de tiempos por modelo ──
print(f"\n{'─'*62}")
print(f"  ⏱  TIEMPOS POR MODELO")
print(f"{'─'*62}")
print(f"  {'Modelo':<38} {'Entrena':>8} {'Predice':>8} {'Total':>8}")
print(f"  {'─'*38} {'─'*8} {'─'*8} {'─'*8}")
for n, r in resultados.items():
    print(f"  {n:<38} {r['t_fit']:>7.1f}s {r['t_pred']:>7.1f}s {r['t_total']:>7.1f}s")
print(f"{'─'*62}")


# ============================================================
# 10. GUARDAR DATASET CON PREDICCIONES DEL GANADOR
# ============================================================
df_out = df[NUMERICAS + CATEGORICAS + [TARGET]].copy()
df_out["prediccion_ganador"] = np.nan
df_out.loc[X_test.index, "prediccion_ganador"] = resultados[ganador]["y_pred"]
df_out.to_csv(SALIDA_CSV, index=False)
print(f"\n  Dataset con predicciones guardado: {SALIDA_CSV}")

# ── Tiempo total del script ──
_t_total_global = time.time() - _t_inicio_global
_mins  = int(_t_total_global // 60)
_segs  = _t_total_global % 60
print(f"\n{'─'*62}")
print(f"  ⏱  TIEMPO TOTAL DEL SCRIPT : {_mins}m {_segs:.1f}s  ({_t_total_global:.1f}s)")
print(f"{'─'*62}")
print("\n✅  Pipeline completo.\n")

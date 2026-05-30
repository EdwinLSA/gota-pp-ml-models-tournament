# gota-pp-ml-models-tournament

Framework de *benchmarking* que pone a competir tres modelos de Machine Learning para predecir la **necesidad de riego del trigo** (mm/día) a partir de datos meteorológicos de NASA POWER. Los tres modelos se entrenan y evalúan bajo las mismas condiciones, y el script declara automáticamente al ganador según el R².

---

## 🎯 Objetivo

Predecir la variable `agua_optima_mm`: los **milímetros de riego por día** que un cultivo de trigo necesita para cubrir su déficit hídrico, considerando la precipitación efectiva y la humedad del suelo.

La variable objetivo no viene en el dataset: se **construye** a partir de la evapotranspiración del cultivo (`etc`), la precipitación efectiva (modelo USDA FAO-56) y la humedad de la zona radicular (`GWETROOT`):

```
precip_efectiva  = f_USDA(PRECTOTCORR)              # modelo FAO-56 por tramos
deficit_hidrico  = etc - precip_efectiva
factor_suelo     = 1 - clip(GWETROOT, 0, 0.9)
agua_optima_mm   = max(deficit_hidrico, 0) * factor_suelo
```

---

## 🏆 Los tres competidores

| Modelo | Tipo | Notas |
|--------|------|-------|
| **Ridge** | Lineal regularizado | Línea base rápida (`alpha=1.0`) |
| **SVR (RBF)** | Kernel / no lineal | Entrena sobre una submuestra (lento en >100k filas) |
| **HistGradientBoosting** | Ensamble de árboles | Equivalente a XGBoost, suele ser el ganador |

El modelo con mayor **R²** sobre el conjunto de test es declarado ganador automáticamente.

---

## 🔧 Pipeline

1. **Carga** del dataset Excel y construcción de la variable objetivo.
2. **Feature engineering**:
   - Amplitud térmica (`T2M_MAX - T2M_MIN`).
   - Medias y acumulados móviles por municipio (`et0_ma7`, `prec_ac3d`).
   - Variables retardadas (*lags*) de 1 y 3 días de `et0` y `T2M`.
3. **Preprocesamiento**:
   - Numéricas → imputación por mediana + `StandardScaler`.
   - Categóricas (`Municipio`, `etapa_fenologica`) → imputación por moda + `OneHotEncoder`.
   - *Split* train/test 80/20.
4. **Torneo**: entrenamiento, predicción y cronometraje de cada modelo.
5. **Evaluación** con MAE, RMSE, R² y MAPE.
6. **Importancia de features** vía `permutation_importance` sobre el modelo HGB.
7. **Declaración del ganador** y exportación de resultados.

---

## 📊 Métricas

- **MAE** — error absoluto medio (mm).
- **RMSE** — raíz del error cuadrático medio (mm).
- **R²** — métrica principal para elegir al ganador (fracción de varianza explicada).
- **MAPE** — error porcentual medio (solo sobre objetivos > 0.01 mm).

---

## 📁 Archivos generados

| Archivo | Descripción |
|---------|-------------|
| `torneo_resultados.png` | Cuadrícula 3×3: Real vs Predicho, residuales e histograma de error por modelo |
| `importancia_features.png` | Top 20 features más importantes (HistGradientBoosting) |
| `dataset_con_objetivo.csv` | Dataset con la variable objetivo y las predicciones del ganador |

---

## ▶️ Uso

### Requisitos

```bash
pip install pandas numpy scikit-learn matplotlib openpyxl tqdm
```

> `tqdm` es opcional — el script incluye un *fallback* en ASCII si no está instalado.

### Configuración

Edita la ruta del dataset y los parámetros al inicio del script:

```python
ARCHIVO    = r"C:\ruta\a\dataset_trigo_municipios_con_ciclos_final_final2.xlsx"
MUESTRA    = 80_000          # filas para entrenar el SVR
SEED       = 42
```

El dataset de entrada debe contener al menos las columnas:
`PRECTOTCORR`, `etc`, `et0`, `GWETROOT`, `T2M`, `T2M_MAX`, `T2M_MIN`,
`Municipio`, `etapa_fenologica`, `fecha_hora`.

### Ejecución

```bash
python "torneo_riego (2).py"
```

---

## ⚙️ Detalles técnicos

- Los valores `-999` se tratan como nulos (convención NASA POWER).
- Las predicciones se recortan a `>= 0` (no tiene sentido un riego negativo).
- El SVR se entrena sobre una submuestra (`MUESTRA`) por su coste computacional.
- La importancia de features se calcula sobre 5 000 filas del test con `n_repeats=5`.
- Semilla fija (`SEED = 42`) para reproducibilidad.

---

## 📦 Dependencias

`pandas` · `numpy` · `scikit-learn` · `matplotlib` · `openpyxl` · `tqdm` *(opcional)*

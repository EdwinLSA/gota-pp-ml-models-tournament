"""
================================================================================
EXPLORADOR / VERIFICADOR DE DATASET  —  ¿Es e-commerce de Mercado Libre Brasil?
================================================================================
Problema detectado en la carga original:

    df = pd.read_csv(ruta)
    -> Index(['DATETIME|SIT_SITE_ID|ITE_SUPERMARKET_FLAG|...', 'Unnamed: 1', ...])

Todo el encabezado quedó en UNA sola columna porque el archivo NO está separado
por comas sino por PIPES ("|"). Las columnas 'Unnamed: N' son ruido de celdas
vacías al final de algunas filas. La carga correcta es:

    df = pd.read_csv(ruta, sep="|", encoding="utf-8", low_memory=False)

Este script:
  1. Carga el CSV detectando separador y encoding automáticamente.
  2. Hace la exploración descriptiva básica (shape, tipos, nulos, rangos).
  3. Ejecuta 10 PRUEBAS FORENSES para decidir si el dataset corresponde a
     e-commerce de Mercado Libre en BRASIL (site MLB), y devuelve un veredicto
     con puntaje y evidencia de cada prueba.

Uso:
    python explorar_meli_brasil.py
    python explorar_meli_brasil.py "C:\\ruta\\a\\otro_archivo.csv"

Dependencias: pandas, numpy
================================================================================
"""

import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ CONFIG ---
RUTA = r"C:\Users\loed2001\OneDrive - NIQ\Desktop\Curso PY\Practicas.py\tipos\Mercado_libre\CSV BRazil xxample data.csv"

NROWS      = None      # p.ej. 200_000 para probar rápido con un subconjunto
MUESTRA_PT = 3_000     # filas de títulos a inspeccionar en el test de idioma
ANCHO      = 80

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 100)


def banner(txt, char="="):
    print("\n" + char * ANCHO)
    print(txt)
    print(char * ANCHO)


# ============================================================================ #
# 1. CARGA ROBUSTA                                                             #
# ============================================================================ #
def detectar_separador(ruta, encoding):
    """Cuenta candidatos en la primera línea y devuelve el más frecuente."""
    with open(ruta, "r", encoding=encoding, errors="replace") as f:
        cabecera = f.readline()
    conteos = {sep: cabecera.count(sep) for sep in ["|", ";", "\t", ",", "^"]}
    sep = max(conteos, key=conteos.get)
    return (sep if conteos[sep] > 0 else ","), conteos


def cargar(ruta, nrows=None):
    """Carga el CSV probando encodings y detectando el separador real."""
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta}")

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            sep, conteos = detectar_separador(ruta, encoding)
            df = pd.read_csv(
                ruta,
                sep=sep,
                encoding=encoding,
                nrows=nrows,
                low_memory=False,
                dtype={"ITE_ATT_EAN": "string", "GTIN_VALUE": "string",
                       "SHP_ADD_ZIP_CODE": "string"},
            )
            print(f"[OK] encoding={encoding!r}  separador={sep!r}  "
                  f"conteos_cabecera={conteos}")
            break
        except UnicodeDecodeError:
            continue
    else:
        raise RuntimeError("No se pudo decodificar el archivo con utf-8/latin-1.")

    # Limpieza: columnas 'Unnamed' totalmente vacías + espacios en nombres
    vacias = [c for c in df.columns
              if str(c).startswith("Unnamed") and df[c].isna().all()]
    if vacias:
        df = df.drop(columns=vacias)
        print(f"[OK] Se eliminaron {len(vacias)} columnas 'Unnamed' vacías.")

    df.columns = [str(c).strip() for c in df.columns]
    return df


# ============================================================================ #
# 2. EXPLORACIÓN DESCRIPTIVA                                                   #
# ============================================================================ #
def explorar(df):
    banner("2. EXPLORACIÓN DESCRIPTIVA")
    print(f"Filas: {len(df):,}   Columnas: {df.shape[1]}")
    print(f"Memoria: {df.memory_usage(deep=True).sum() / 1024**2:,.1f} MB")

    print("\n--- Columnas, tipo, % nulos y cardinalidad ---")
    resumen = pd.DataFrame({
        "dtype":     df.dtypes.astype(str),
        "%_nulos":   (df.isna().mean() * 100).round(2),
        "n_unicos":  df.nunique(dropna=True),
        "ejemplo":   [df[c].dropna().iloc[0] if df[c].notna().any() else None
                      for c in df.columns],
    })
    print(resumen.to_string())

    # Rango temporal
    if "DATETIME" in df.columns:
        fechas = pd.to_datetime(df["DATETIME"], errors="coerce")
        if fechas.notna().any():
            print(f"\nRango temporal: {fechas.min()}  →  {fechas.max()}"
                  f"   ({fechas.dt.date.nunique()} días distintos)")

    # Métricas de negocio
    print("\n--- Métricas de negocio (si existen) ---")
    for col in ["BID_QUANTITY_OK", "PRICEUSD", "PRICELC", "GMV_USD_GROSS",
                "GMV_LC_GROSS", "GMVEBILLABLE", "ORDERSBILLABLE", "SI_GROSS"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            print(f"  {col:<18} suma={s.sum():>18,.2f}   media={s.mean():>12,.2f}"
                  f"   máx={s.max():>14,.2f}")

    # Distribuciones clave
    for col in ["SIT_SITE_ID", "CAT_CATEG_NAME_L1", "SHP_ADD_STATE_NAME",
                "SHP_PICKING_TYPE_ID", "CLASIFICACION_VENDEDOR",
                "SEGMENTO", "ITE_SUPERMARKET_FLAG"]:
        if col in df.columns:
            print(f"\n--- Top 10 · {col} ---")
            print(df[col].value_counts(dropna=False).head(10).to_string())


# ============================================================================ #
# 3. PRUEBAS FORENSES: ¿Mercado Libre? ¿Brasil?                                #
# ============================================================================ #
ESQUEMA_MELI = [
    "SIT_SITE_ID", "ITE_ITEM_ID", "ITE_ITEM_TITLE", "ITE_DOM_DOMAIN_ID",
    "CRT_PURCHASE_ID", "ORD_ORDER_ID", "ITE_SUPERMARKET_FLAG",
    "CAT_CATEG_ID_L1", "CAT_CATEG_NAME_L1", "ITE_ATT_EAN", "ITE_ATT_BRAND",
    "BID_QUANTITY_OK", "ITE_FULL_UNIT_PRICE", "SHP_PICKING_TYPE_ID",
    "SHP_ADD_STATE_NAME", "SHP_ADD_ZIP_CODE", "GMV_USD_GROSS", "GMV_LC_GROSS",
    "GMVEBILLABLE", "ORDERSBILLABLE", "SI_GROSS", "CLASIFICACION_VENDEDOR",
]

# Los 26 estados + Distrito Federal de Brasil (nombres tal como los envía Meli)
ESTADOS_BR = {
    "acre", "alagoas", "amapa", "amazonas", "bahia", "ceara", "distrito federal",
    "espirito santo", "goias", "maranhao", "mato grosso", "mato grosso do sul",
    "minas gerais", "para", "paraiba", "parana", "pernambuco", "piaui",
    "rio de janeiro", "rio grande do norte", "rio grande do sul", "rondonia",
    "roraima", "santa catarina", "sao paulo", "sergipe", "tocantins",
}

# Estados/provincias de los otros grandes sites de Meli (control negativo)
ESTADOS_NO_BR = {
    "buenos aires", "capital federal", "cordoba", "santa fe", "mendoza",   # MLA
    "ciudad de mexico", "jalisco", "nuevo leon", "estado de mexico",       # MLM
    "region metropolitana", "valparaiso", "biobio",                        # MLC
    "bogota d.c.", "antioquia", "valle del cauca", "cundinamarca",         # MCO
}

# Palabras exclusivas de cada idioma (evitando cognados compartidos)
PT_TOKENS = {"não", "com", "você", "peças", "grátis", "preço", "até", "também",
             "folhas", "água", "cerveja", "leite", "açúcar", "manteiga", "sabão",
             "óleo", "feijão", "fralda", "higiênico", "unidades", "caixa",
             "tamanho", "cor", "lâmina", "amaciante", "refrigerante", "café",
             "limpeza", "cabelo", "corporal", "sabonete", "papel", "pó"}
ES_TOKENS = {"con", "usted", "piezas", "gratis", "precio", "hasta", "también",
             "hojas", "agua", "cerveza", "leche", "azúcar", "mantequilla",
             "jabón", "aceite", "frijol", "pañal", "higiénico", "unidades",
             "caja", "tamaño", "color", "suavizante", "refresco", "café",
             "limpieza", "cabello", "corporal", "papel", "polvo"}


def norm(s):
    """minúsculas + sin acentos, para comparar nombres de estados."""
    s = str(s).strip().lower()
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


def _res(nombre, ok, puntos, maximo, evidencia):
    # ok=None -> prueba no evaluable (columna ausente/vacía): no suma ni resta.
    # bool() explícito porque numpy.bool_(False) no es el singleton False.
    return {"prueba": nombre, "ok": None if ok is None else bool(ok),
            "puntos": int(puntos), "max": int(maximo), "evidencia": evidencia}


# Sites de Mercado Libre por país (para saber "de dónde" es el archivo)
SITES_MELI = {"MLB": "Brasil", "MLA": "Argentina", "MLM": "México",
              "MLC": "Chile", "MCO": "Colombia", "MPE": "Perú",
              "MLU": "Uruguay", "MLV": "Venezuela", "MEC": "Ecuador",
              "MBO": "Bolivia", "MPY": "Paraguay", "MCR": "Costa Rica"}


def test_site_format(df):
    """¿Los site_id son códigos de Mercado Libre (MLB/MLA/MLM/MCO/...)?"""
    if "SIT_SITE_ID" not in df.columns:
        return _res("SIT_SITE_ID usa códigos de site Meli", None, 0, 0,
                    "columna ausente")
    s = df["SIT_SITE_ID"].astype("string").str.strip().str.upper()
    pct = s.isin(SITES_MELI).mean()
    return _res("SIT_SITE_ID usa códigos de site Meli", pct >= 0.95,
                round(10 * pct), 10,
                f"{pct:.1%} son sites Meli válidos · valores: "
                f"{s.value_counts().head(4).to_dict()}")


def test_esquema(df):
    """¿El layout de columnas es el del data-share de Mercado Libre?"""
    presentes = [c for c in ESQUEMA_MELI if c in df.columns]
    pct = len(presentes) / len(ESQUEMA_MELI)
    faltan = [c for c in ESQUEMA_MELI if c not in df.columns]
    return _res("Esquema de columnas Meli (SIT/ITE/CAT/CRT/ORD/SHP/GMV)",
                pct >= 0.80, round(15 * pct), 15,
                f"{len(presentes)}/{len(ESQUEMA_MELI)} columnas canónicas presentes"
                + (f" · faltan: {faltan}" if faltan else ""))


def test_site_id(df):
    """SIT_SITE_ID identifica el país: MLB=Brasil, MLA=Argentina, MLM=México..."""
    if "SIT_SITE_ID" not in df.columns:
        return _res("SIT_SITE_ID = MLB (Brasil)", None, 0, 0, "columna ausente")
    vc = df["SIT_SITE_ID"].astype("string").str.upper().value_counts(dropna=False)
    pct_mlb = vc.get("MLB", 0) / max(len(df), 1)
    return _res("SIT_SITE_ID = MLB (Brasil)", pct_mlb >= 0.95,
                round(20 * pct_mlb), 20,
                f"{pct_mlb:.2%} de las filas son MLB · valores: {vc.head(5).to_dict()}")


def test_ids_mlb(df):
    """Los IDs de ítem y de dominio de Meli Brasil empiezan con 'MLB'."""
    hits, detalle = [], []
    for col, patron in [("ITE_ITEM_ID", r"^MLB\s*\d+"),
                        ("ITE_DOM_DOMAIN_ID", r"^MLB-"),
                        ("CAT_CATEG_ID_L1", r"^MLB\d+")]:
        if col in df.columns:
            s = df[col].astype("string").str.strip().str.upper()
            pct = s.str.match(patron, na=False).mean()
            hits.append(pct)
            ej = s.dropna().iloc[0] if s.notna().any() else "—"
            detalle.append(f"{col}: {pct:.1%} (ej. {ej})")
    if not hits:
        return _res("IDs con prefijo MLB", None, 0, 0, "columnas ausentes")
    prom = float(np.mean(hits))
    return _res("IDs con prefijo MLB (item / domain / categoría)",
                prom >= 0.90, round(15 * prom), 15, " · ".join(detalle))


def test_moneda_brl(df):
    """PRICELC/PRICEUSD debe dar el tipo de cambio de la moneda local (BRL≈5-6)."""
    if not {"PRICEUSD", "PRICELC"}.issubset(df.columns):
        return _res("Moneda local = BRL (real)", None, 0, 0, "columnas ausentes")
    usd = pd.to_numeric(df["PRICEUSD"], errors="coerce")
    lc  = pd.to_numeric(df["PRICELC"],  errors="coerce")
    m   = (usd > 0.5) & (lc > 0)
    if m.sum() < 30:
        return _res("Moneda local = BRL (real)", None, 0, 0, "datos insuficientes")
    fx = (lc[m] / usd[m]).median()
    rangos = {"BRL (Brasil)": (4.0, 7.0), "ARS (Argentina)": (150, 1500),
              "MXN (México)": (15, 25), "CLP (Chile)": (700, 1100),
              "COP (Colombia)": (3000, 5000)}
    cual = next((k for k, (lo, hi) in rangos.items() if lo <= fx <= hi), "desconocida")
    ok = cual.startswith("BRL")
    return _res("Moneda local = BRL (real)", ok, 15 if ok else 0, 15,
                f"FX mediano PRICELC/PRICEUSD = {fx:,.2f} → {cual} "
                f"(n={int(m.sum()):,})")


def test_estados(df):
    """SHP_ADD_STATE_NAME debe listar estados brasileños."""
    if "SHP_ADD_STATE_NAME" not in df.columns:
        return _res("Estados de destino brasileños", None, 0, 0, "columna ausente")
    s = df["SHP_ADD_STATE_NAME"].dropna().map(norm)
    if s.empty:
        return _res("Estados de destino brasileños", None, 0, 0, "columna vacía")
    pct_br = s.isin(ESTADOS_BR).mean()
    pct_no = s.isin(ESTADOS_NO_BR).mean()
    top = df["SHP_ADD_STATE_NAME"].value_counts().head(5).to_dict()
    return _res("Estados de destino brasileños", pct_br >= 0.80,
                round(15 * pct_br), 15,
                f"{pct_br:.1%} coinciden con los 27 estados de Brasil · "
                f"{pct_no:.1%} con otros sites Meli · top: {top}")


def test_cep(df):
    """CEP brasileño: 8 dígitos (01001-000 → 01001000); ARG/MEX/CHL usan 4-5."""
    if "SHP_ADD_ZIP_CODE" not in df.columns:
        return _res("Código postal = CEP brasileño (8 dígitos)", None, 0, 0,
                    "columna ausente")
    z = (df["SHP_ADD_ZIP_CODE"].astype("string")
         .str.replace(r"\D", "", regex=True).dropna())
    z = z[z.str.len() > 0]
    if z.empty:
        return _res("Código postal = CEP brasileño (8 dígitos)", None, 0, 0,
                    "columna vacía")
    pct8 = (z.str.len() == 8).mean()
    largos = z.str.len().value_counts().head(4).to_dict()
    return _res("Código postal = CEP brasileño (8 dígitos)", pct8 >= 0.80,
                round(10 * pct8), 10,
                f"{pct8:.1%} con 8 dígitos · longitudes: {largos} · ej. {z.iloc[0]}")


def test_idioma(df):
    """Títulos y categorías en portugués (no español)."""
    cols = [c for c in ["ITE_ITEM_TITLE", "CAT_CATEG_NAME_L1", "CAT_CATEG_NAME_L2"]
            if c in df.columns]
    if not cols:
        return _res("Idioma portugués en títulos/categorías", None, 0, 0,
                    "columnas ausentes")
    txt = (df[cols].astype("string").fillna("")
           .agg(" ".join, axis=1).head(MUESTRA_PT).str.lower())
    palabras = re.findall(r"[a-záàâãéêíóôõúüçñ]+", " ".join(txt))
    pt = sum(w in PT_TOKENS for w in palabras)
    es = sum(w in ES_TOKENS for w in palabras)
    # Señal ortográfica: ã/õ/ç son de portugués; ñ/¿/¡ de español
    blob = " ".join(txt)
    ch_pt = sum(blob.count(c) for c in "ãõç")
    ch_es = sum(blob.count(c) for c in "ñ¿¡")
    ok = (pt > es) and (ch_pt >= ch_es)
    ratio = pt / max(pt + es, 1)
    return _res("Idioma portugués en títulos/categorías", ok,
                round(10 * ratio) if ok else 0, 10,
                f"tokens PT={pt} vs ES={es} · caracteres ã/õ/ç={ch_pt} vs ñ/¿/¡={ch_es}")


def test_ean(df):
    """Prefijo GS1 789/790 = productos registrados en Brasil."""
    col = "ITE_ATT_EAN" if "ITE_ATT_EAN" in df.columns else \
          ("GTIN_VALUE" if "GTIN_VALUE" in df.columns else None)
    if col is None:
        return _res("EAN/GTIN con prefijo GS1 Brasil (789/790)", None, 0, 0,
                    "columna ausente")
    e = (df[col].astype("string").str.replace(r"\D", "", regex=True).dropna())
    e = e[e.str.len().isin([8, 12, 13, 14])]
    if len(e) < 30:
        return _res("EAN/GTIN con prefijo GS1 Brasil (789/790)", None, 0, 0,
                    "sin EAN válidos suficientes")
    e13 = e.str.zfill(13)
    pct_br = e13.str.startswith(("789", "790")).mean()
    top = e13.str[:3].value_counts().head(5).to_dict()
    # Umbral bajo a propósito: el catálogo incluye marcas importadas.
    return _res("EAN/GTIN con prefijo GS1 Brasil (789/790)", pct_br >= 0.30,
                round(10 * min(pct_br / 0.6, 1)), 10,
                f"{pct_br:.1%} con prefijo BR · prefijos top: {top} (n={len(e13):,})")


def test_logistica(df):
    """Vocabulario logístico propio de Mercado Envíos."""
    if "SHP_PICKING_TYPE_ID" not in df.columns:
        return _res("Modos logísticos de Mercado Envíos", None, 0, 0,
                    "columna ausente")
    esperados = {"fulfillment", "cross_docking", "drop_off", "xd_drop_off",
                 "self_service", "flex"}
    vals = set(df["SHP_PICKING_TYPE_ID"].dropna().astype(str).str.lower().unique())
    inter = vals & esperados
    ok = len(inter) >= 2
    return _res("Modos logísticos de Mercado Envíos", ok, 5 if ok else 0, 5,
                f"valores: {sorted(vals)[:8]} · coinciden: {sorted(inter)}")


def test_metricas_meli(df):
    """Métricas internas del data-share Meli: GMV, SI, billable, supermarket."""
    marcadores = ["GMVEBILLABLE", "GMVEBILLABLELC", "ORDERSBILLABLE", "SIEBILLABLE",
                  "SI_GROSS", "GMV_USD_GROSS", "ITE_SUPERMARKET_FLAG",
                  "CLASIFICACION_VENDEDOR", "ZIP_CODE_PLUS_SUPER_FLAG"]
    presentes = [c for c in marcadores if c in df.columns]
    pct = len(presentes) / len(marcadores)
    return _res("Métricas propietarias Meli (GMV/SI/billable/supermarket)",
                pct >= 0.7, round(5 * pct), 5,
                f"{len(presentes)}/{len(marcadores)}: {presentes}")


# Cada prueba aporta evidencia sobre UNA de las dos preguntas:
#   "meli"   -> ¿el origen es Mercado Libre?
#   "brasil" -> ¿el país es Brasil?
PRUEBAS = [
    (test_esquema,       "meli"),
    (test_site_format,   "meli"),
    (test_logistica,     "meli"),
    (test_metricas_meli, "meli"),
    (test_site_id,       "brasil"),
    (test_ids_mlb,       "brasil"),
    (test_moneda_brl,    "brasil"),
    (test_estados,       "brasil"),
    (test_cep,           "brasil"),
    (test_idioma,        "brasil"),
    (test_ean,           "brasil"),
]


def veredicto(df):
    banner("3. PRUEBAS FORENSES · ¿Es e-commerce de Mercado Libre BRASIL?")
    puntos = {"meli": [0, 0], "brasil": [0, 0]}      # dim -> [obtenidos, posibles]

    for prueba, dim in PRUEBAS:
        r = prueba(df)
        icono = {True: "✔", False: "✖", None: "—"}[r["ok"]]
        print(f"\n{icono}  [{dim.upper():<6}] {r['prueba']}  "
              f"[{r['puntos']}/{r['max']}]")
        print(f"   evidencia: {r['evidencia']}")
        puntos[dim][0] += r["puntos"]
        puntos[dim][1] += r["max"]

    s_meli = 100 * puntos["meli"][0]   / max(puntos["meli"][1], 1)
    s_br   = 100 * puntos["brasil"][0] / max(puntos["brasil"][1], 1)

    # ¿De qué site parece ser realmente el archivo?
    site = None
    if "SIT_SITE_ID" in df.columns and df["SIT_SITE_ID"].notna().any():
        site = str(df["SIT_SITE_ID"].astype("string").str.upper().mode().iloc[0])

    banner(f"VEREDICTO  —  ¿Mercado Libre?: {s_meli:5.1f}/100   "
           f"|   ¿Brasil?: {s_br:5.1f}/100")
    if s_meli >= 70 and s_br >= 80:
        print("✅ SÍ: es data de e-commerce de MERCADO LIBRE BRASIL (site MLB).")
    elif s_meli >= 70 and s_br < 50:
        pais = SITES_MELI.get(site, "otro país")
        print(f"🟠 ES Mercado Libre, pero NO Brasil: el site dominante es "
              f"{site} ({pais}).")
    elif s_meli >= 70:
        print("🟡 Es Mercado Libre y hay señales de Brasil, pero alguna no cierra.\n"
              "   Revisá las pruebas ✖ del bloque BRASIL (moneda, estados, CEP, "
              "idioma, EAN):\n"
              "   puede ser un archivo multi-país o un parseo incorrecto.")
    elif s_br >= 70:
        print("🟠 Los datos son de Brasil, pero el layout NO es el de Mercado Libre.")
    else:
        print("❌ NO hay evidencia de que sea Mercado Libre Brasil.")

    print("\nLas pruebas '—' no se pudieron evaluar (columna ausente o vacía): "
          "no suman ni restan.")
    return {"score_meli": s_meli, "score_brasil": s_br, "site": site}


# ============================================================================ #
# MAIN                                                                         #
# ============================================================================ #
def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else RUTA
    banner(f"1. CARGA · {os.path.basename(ruta)}")
    df = cargar(ruta, nrows=NROWS)
    print(f"Shape: {df.shape}")
    print(f"Columnas: {list(df.columns)}")

    explorar(df)
    veredicto(df)
    return df


if __name__ == "__main__":
    df = main()

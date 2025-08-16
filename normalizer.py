# ===============
# Imports & Setup
# ===============
import os
import re
import unicodedata
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 120)

# Paths
BASE_DIR = Path(".")
INPUT_CSV = BASE_DIR / "input.csv"
if not INPUT_CSV.exists():
    alt = list(Path("/mnt/data").glob("*.csv")) if Path("/mnt/data").exists() else []
    alt = [p for p in alt if "outputs" not in str(p).lower()]
    if alt:
        INPUT_CSV = alt[0]
OUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def save_step(df, step_name):
    existing = sorted([p for p in OUT_DIR.glob("[0-9][0-9]_*.csv")])
    next_idx = (int(existing[-1].name.split("_")[0]) + 1) if existing else 0
    fname = f"{next_idx:02d}_{step_name}.csv"
    path = OUT_DIR / fname
    df.to_csv(path, index=False)
    print(f"✅ Guardado: {path}")
    return path

def summary(df, title="Resumen"):
    print(f"\n—— {title} ——")
    print(f"Forma (filas, cols): {df.shape}")
    print("Nulos por columna (top 10):")
    print(df.isna().sum().sort_values(ascending=False).head(10))
    dup_count = df.duplicated().sum()
    print(f"Duplicados exactos: {dup_count}")

# -----------------------------------
# funciones de normalización / helpers
# -----------------------------------
def to_snake(name: str) -> str:
    s = str(name).strip()
    s = ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
    s = s.replace("-", "_").replace(" ", "_").replace(",", "_").replace("/", "_")
    s = "_".join([p for p in s.lower().split("_") if p])
    return s

def normalize_name_key(name):
    """Crear clave normalizada para detectar duplicados por nombre."""
    if pd.isna(name):
        return ""
    s = str(name).strip().lower()
    # quitar acentos
    s = ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
    # eliminar caracteres no alfabéticos (permitir espacios)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    # colapsar espacios múltiples y trim
    s = re.sub(r"\s+", " ", s).strip()
    return s

def clean_sex(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower()
    if s in ("m", "male", "masculino", "hombre", "man"):
        return "male"
    if s in ("f", "female", "femenino", "mujer", "woman"):
        return "female"
    if s.startswith("m"):
        return "male"
    if s.startswith("f"):
        return "female"
    return np.nan

def clean_number_from_text(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() in ("n/a", "na", "none", "nan"):
        return np.nan
    s = s.replace("_", "").replace(" ", "").replace("$", "")
    if (s.count(",") > 0) and (s.count(".") == 0):
        s = s.replace(",", ".")
    s = re.sub(r"[^\d\.\-]", "", s)
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except Exception:
        return np.nan

def clean_survived(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, np.integer)):
        return int(x)
    s = str(x).strip().lower()
    if s in ("1", "y", "yes", "true", "t"):
        return 1
    if s in ("0", "n", "no", "false", "f"):
        return 0
    if "surv" in s:
        return 1
    if "die" in s or "died" in s:
        return 0
    return np.nan

# ============================
# CARGA CSV
# ============================
if not INPUT_CSV.exists():
    raise FileNotFoundError("No se encontró ningún CSV de entrada en 'input.csv' ni en /mnt/data.")
print(f"Usando INPUT: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV, dtype=str)
summary(df, "Cargado desde input.csv (raw)")
save_step(df, "00_raw")

# -----------------------------------
# Estandarizar nombres de columnas
# -----------------------------------
df.columns = [to_snake(c) for c in df.columns]
print("Columnas estandarizadas:", df.columns.tolist())

# -----------------------------------
# DEDUPE por Name (primero normalizar nombre)
# -----------------------------------
# localizar posible columna de nombre
name_candidates = ["name", "nombre", "full_name"]
name_col = next((c for c in name_candidates if c in df.columns), None)

if name_col:
    print(f"Se encontró columna de nombre: '{name_col}'. Normalizando clave y eliminando duplicados...")
    df["_name_key"] = df[name_col].apply(normalize_name_key)
    before = df.shape[0]
    # eliminar duplicados manteniendo la primera aparición
    df = df.drop_duplicates(subset=["_name_key"], keep="first").reset_index(drop=True)
    after = df.shape[0]
    print(f"Duplicados eliminados por nombre: {before - after}")
    # opcional: eliminar columna helper (si quieres conservar el nombre original no la borres)
    df = df.drop(columns=["_name_key"])
    save_step(df, "00_dedup_by_name")
else:
    print("No se encontró una columna de 'name'/'nombre' para deduplicar. Se omite este paso.")

# -----------------------------------
# identificar columnas de interés (sex, age, survived, fare)
# -----------------------------------
cols = set(df.columns)
candidates = {
    "sex": ["sex", "gender", "sexo"],
    "age": ["age", "edad"],
    "survived": ["survived", "survival", "sobrevivio", "sobrevivió"],
    "fare": ["fare", "precio", "tarifa", "fare_usd"]
}

selected = {}
for key, alt in candidates.items():
    found = next((c for c in alt if c in cols), None)
    if found:
        selected[key] = found

# buscar por substring si no encontrado exactamente
for key in candidates:
    if key not in selected:
        for c in df.columns:
            if key in c:
                selected[key] = c
                break

print("Columnas mapeadas:", selected)

needed = ["sex", "survived", "fare"]
missing = [k for k in needed if k not in selected]
if missing:
    print(f"⚠ Faltan columnas necesarias: {missing}. El script seguirá intentando, pero revisa tu CSV.")

# construir df reducido
reduced = pd.DataFrame()
for key in ["sex", "age", "survived", "fare"]:
    if key in selected:
        reduced[key] = df[selected[key]]
    else:
        reduced[key] = np.nan

# -----------------------------------
# normalizaciones por columna
# -----------------------------------
reduced["sex"] = reduced["sex"].apply(clean_sex)
reduced["age"] = reduced["age"].apply(lambda x: pd.to_numeric(x, errors="coerce"))
reduced["fare"] = reduced["fare"].apply(clean_number_from_text)
reduced["survived"] = reduced["survived"].apply(clean_survived)

summary(reduced, "Después de limpieza básica (antes de imputar)")

# imputaciones (mediana)
if reduced["age"].notna().sum() > 0:
    age_median = reduced["age"].median()
    reduced["age"] = reduced["age"].fillna(age_median)
    print(f"Edad faltante imputada con mediana: {age_median}")
else:
    print("⚠ No hay valores numéricos en 'age' para calcular mediana; se dejan NaN")

if reduced["fare"].notna().sum() > 0:
    fare_median = reduced["fare"].median()
    reduced["fare"] = reduced["fare"].fillna(fare_median)
    print(f"Fare faltante imputado con mediana: {fare_median}")
else:
    print("⚠ No hay valores numéricos en 'fare' para calcular mediana; se dejan NaN")

reduced["survived"] = reduced["survived"].apply(lambda x: int(x) if not pd.isna(x) else np.nan)

# eliminar filas donde sex o survived sean NaN (opcional)
before = reduced.shape[0]
reduced = reduced.dropna(subset=["sex", "survived"])
after = reduced.shape[0]
print(f"Filas eliminadas por falta de sex/survived: {before - after}")

summary(reduced, "Resultado final (normalizado)")

# guardar resultado final
save_step(reduced, "01_normalized_minimal")

print("Proceso completado. Archivo normalizado guardado en outputs/ con prefijo numérico.")

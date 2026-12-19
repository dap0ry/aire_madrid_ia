"""Configuración central del proyecto.

Aquí viven todas las rutas, URLs y constantes del dominio para que ningún otro
módulo tenga "números mágicos" ni rutas escritas a mano. Si se quiere cambiar
de años, de estaciones o de contaminante objetivo, se toca solo este archivo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- #
# Rutas
# --------------------------------------------------------------------------- #
RAIZ_PROYECTO: Final[Path] = Path(__file__).resolve().parent.parent
DIR_DATOS: Final[Path] = RAIZ_PROYECTO / "data"
DIR_CRUDOS: Final[Path] = DIR_DATOS / "raw"
DIR_PROCESADOS: Final[Path] = DIR_DATOS / "processed"
RUTA_DATASET: Final[Path] = DIR_PROCESADOS / "dataset_aire_madrid.parquet"
RUTA_MUESTRA: Final[Path] = DIR_DATOS / "sample_data.parquet"
DIR_MODELOS: Final[Path] = RAIZ_PROYECTO / "modelos"
DIR_DOCS: Final[Path] = RAIZ_PROYECTO / "docs"
DIR_WEB_MODELO: Final[Path] = RAIZ_PROYECTO / "web" / "modelo"

# --------------------------------------------------------------------------- #
# Fuentes de datos reales
# --------------------------------------------------------------------------- #
# Portal de datos abiertos del Ayuntamiento de Madrid (CKAN, licencia CC BY 4.0)
URL_CKAN_PAQUETE: Final[str] = "https://datos.madrid.es/api/3/action/package_show"
ID_DATASET_HORARIO: Final[str] = "201200-0-calidad-aire-horario"
ID_DATASET_ESTACIONES: Final[str] = "212629-0-estaciones-control-aire"
DOMINIO_DATOS_MADRID: Final[str] = "https://datos.madrid.es/"

# Open-Meteo Historical Weather API (reanálisis ERA5 / ERA5-Land, sin clave)
URL_OPEN_METEO: Final[str] = "https://archive-api.open-meteo.com/v1/archive"
ZONA_HORARIA: Final[str] = "Europe/Madrid"
# Nota: "boundary_layer_height" (altura de la capa límite) sería muy útil para el
# NO2, pero en Open-Meteo viene vacía de enero a junio de 2024 en Madrid
# (comprobado el 01/12/2026). Imputar medio año sería inventar datos: se descarta.
VARIABLES_METEO: Final[tuple[str, ...]] = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
)

# --------------------------------------------------------------------------- #
# Alcance del estudio
# --------------------------------------------------------------------------- #
ANIOS: Final[tuple[int, ...]] = (2023, 2024)
CODIGO_MUNICIPIO_MADRID: Final[int] = 28079000

# Magnitudes del intérprete oficial de ficheros (Anexo II)
MAGNITUDES: Final[dict[int, str]] = {7: "no", 8: "no2", 14: "o3"}
FLAG_VALIDO: Final[str] = "V"
HORAS_POR_DIA: Final[int] = 24

# Estaciones que miden a la vez NO, NO2 y O3 (código corto del Ayuntamiento)
ESTACIONES: Final[tuple[int, ...]] = (8, 16, 17, 18, 24, 27, 35, 39, 49, 54, 58, 59, 60)

# Límite físico: el ICA nacional descarta como erróneo NO2 > 1000 µg/m3
VALOR_MAXIMO_PLAUSIBLE: Final[float] = 1000.0

# --------------------------------------------------------------------------- #
# Ingesta HTTP
# --------------------------------------------------------------------------- #
TIMEOUT_SEGUNDOS: Final[float] = 60.0
MAX_INTENTOS: Final[int] = 5
ESPERA_MIN_SEGUNDOS: Final[float] = 1.0
ESPERA_MAX_SEGUNDOS: Final[float] = 30.0
MAX_PETICIONES_SIMULTANEAS: Final[int] = 4
CODIGOS_TRANSITORIOS: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})

# --------------------------------------------------------------------------- #
# ETL
# --------------------------------------------------------------------------- #
LIMITE_INTERPOLACION_HORAS: Final[int] = 3

COLUMNAS_CONTAMINANTES: Final[tuple[str, ...]] = ("no2", "no", "o3")
COLUMNAS_METEO: Final[tuple[str, ...]] = (
    "temperatura",
    "humedad",
    "precipitacion",
    "presion",
    "viento_vel",
    "viento_dir",
    "radiacion",
)
RENOMBRE_METEO: Final[dict[str, str]] = dict(zip(VARIABLES_METEO, COLUMNAS_METEO, strict=True))

# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
OBJETIVO: Final[str] = "no2"
VENTANA_HORAS: Final[int] = 24
HORIZONTE_HORAS: Final[int] = 3

# Partición temporal (sin barajar: así el test es "el futuro")
INICIO_VALIDACION: Final[str] = "2024-01-01"
INICIO_TEST: Final[str] = "2024-07-01"
FIN_DATOS: Final[str] = "2025-01-01"

# Columnas de la secuencia que entra al modelo (orden fijo, la web usa el mismo)
COLUMNAS_SECUENCIA: Final[tuple[str, ...]] = (
    "no2",
    "no",
    "o3",
    "temperatura",
    "humedad",
    "precipitacion",
    "presion",
    "viento_vel",
    "viento_sin",
    "viento_cos",
    "radiacion",
)
COLUMNAS_CALENDARIO: Final[tuple[str, ...]] = (
    "hora_sin",
    "hora_cos",
    "diasem_sin",
    "diasem_cos",
    "fin_semana",
    "mes_sin",
    "mes_cos",
)

# Índice de Calidad del Aire nacional para NO2 (BOE-A-2020-10426), µg/m3
BANDAS_ICA_NO2: Final[tuple[tuple[float, str], ...]] = (
    (40.0, "Buena"),
    (90.0, "Razonablemente buena"),
    (120.0, "Regular"),
    (230.0, "Desfavorable"),
    (340.0, "Muy desfavorable"),
    (1000.0, "Extremadamente desfavorable"),
)

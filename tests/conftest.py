"""Fixtures compartidas por toda la suite.

Ojo: los datos que se fabrican aquí son SOLO para probar el código (formas,
huecos, casos frontera). El proyecto trabaja con datos reales; los tests no
dependen de internet ni de los ficheros descargados.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
import pytest

from src.config import COLUMNAS_CALENDARIO, COLUMNAS_SECUENCIA
from src.ingesta.esquemas import ConfigEntrenamiento
from src.modelos.arquitectura import EstadisticasNormalizacion, construir_modelo, fijar_semillas
from src.modelos.entrenamiento import ejecutar_entrenamiento
from src.procesamiento.etl_pipeline import anadir_variables_derivadas, tipar_columnas

ESTACIONES_PRUEBA = (8, 16)
SEMILLA = 1234
RAIZ = Path(__file__).resolve().parent.parent

FILAS_ESTACIONES_CSV = [
    "CODIGO;CODIGO_CORTO;ESTACION;DIRECCION;COD_TIPO;NOM_TIPO;LONGITUD;LATITUD",
    "28079008;8;Escuelas Aguirre;C/ Alcalá;UT;Urbana tráfico;-3.6823158;40.4215533",
    "28079016;16;Arturo  Soria;C/ Arturo Soria;UF;Urbana fondo;-3.6392422;40.4400457",
]


def crear_dataset_prueba(inicio: str, fin: str, estaciones: tuple[int, ...] = ESTACIONES_PRUEBA) -> pd.DataFrame:
    """Dataset con el mismo esquema que el del ETL (valores de prueba con ciclo diario)."""
    rng = np.random.default_rng(0)
    horas = pd.date_range(inicio, fin, freq="h", inclusive="left")
    partes = []
    for i, codigo in enumerate(estaciones):
        n = len(horas)
        ciclo = np.sin(2 * np.pi * horas.hour.to_numpy() / 24)
        partes.append(
            pd.DataFrame(
                {
                    "estacion": codigo,
                    "fecha_hora": horas,
                    "no2": 30 + 15 * ciclo + rng.normal(0, 3, n) + 5 * i,
                    "no": np.clip(10 + 8 * ciclo + rng.normal(0, 2, n), 0, None),
                    "o3": 50 - 20 * ciclo + rng.normal(0, 4, n),
                    "temperatura": 15 + 8 * ciclo,
                    "humedad": 60 - 10 * ciclo,
                    "precipitacion": rng.exponential(0.05, n),
                    "presion": 940 + rng.normal(0, 3, n),
                    "viento_vel": rng.uniform(0, 20, n),
                    "viento_dir": rng.uniform(0, 360, n),
                    "radiacion": np.clip(400 * ciclo, 0, None),
                    "nombre": f"Estación {codigo}",
                    "tipo": "UT" if i == 0 else "UF",
                    "latitud": 40.42,
                    "longitud": -3.68,
                }
            )
        )
    return tipar_columnas(anadir_variables_derivadas(pd.concat(partes, ignore_index=True)), estaciones)


def fila_madrid(estacion: int, magnitud: int, dia: int, valores: list[str], flags: list[str]) -> dict[str, str]:
    """Una fila con el formato de los CSV horarios del Ayuntamiento."""
    fila = {
        "PROVINCIA": "28",
        "MUNICIPIO": "079",
        "ESTACION": str(estacion),
        "MAGNITUD": str(magnitud),
        "PUNTO_MUESTREO": f"28079{estacion:03d}_{magnitud}_8",
        "ANO": "2024",
        "MES": "01",
        "DIA": f"{dia:02d}",
    }
    for h in range(24):
        fila[f"H{h + 1:02d}"] = valores[h]
        fila[f"V{h + 1:02d}"] = flags[h]
    return fila


def respuesta_meteo(inicio: str, horas: int, repetir_ultima: bool = False) -> dict[str, Any]:
    """JSON con la forma exacta de Open-Meteo /v1/archive."""
    tiempos = [t.strftime("%Y-%m-%dT%H:%M") for t in pd.date_range(inicio, periods=horas, freq="h")]
    if repetir_ultima:
        tiempos.append(tiempos[-1])
    n = len(tiempos)
    return {
        "latitude": 40.4,
        "longitude": -3.7,
        "timezone": "Europe/Madrid",
        "utc_offset_seconds": 3600,
        "hourly": {
            "time": tiempos,
            "temperature_2m": [10.0] * n,
            "relative_humidity_2m": [70.0] * n,
            "precipitation": [0.0] * n,
            "surface_pressure": [940.0] * n,
            "wind_speed_10m": [5.0] * n,
            "wind_direction_10m": [180.0] * n,
            "shortwave_radiation": [0.0] * n,
        },
    }


def zip_madrid(filas: list[dict[str, str]]) -> bytes:
    """ZIP en memoria con un CSV mensual como los del portal."""
    texto = io.StringIO()
    escritor = csv.DictWriter(texto, fieldnames=list(filas[0]), delimiter=";")
    escritor.writeheader()
    escritor.writerows(filas)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archivo:
        archivo.writestr("Anio24/ene_mo24.csv", texto.getvalue())
        archivo.writestr("Anio24/ene_mo24.txt", "se ignora")
    return buffer.getvalue()


@pytest.fixture
def filas_madrid() -> list[dict[str, str]]:
    """Tres días de NO2, NO y O3 para dos estaciones + una fila fuera de alcance."""
    filas = []
    for estacion in ESTACIONES_PRUEBA:
        for dia in (1, 2, 3):
            for magnitud in (7, 8, 14):
                valores = [str(10 + h + magnitud) for h in range(24)]
                flags = ["V"] * 24
                if estacion == 8 and magnitud == 8 and dia == 2:
                    flags[5] = "N"  # una hora no válida
                    valores[6] = "-1"  # ruido negativo del analizador
                filas.append(fila_madrid(estacion, magnitud, dia, valores, flags))
    filas.append(fila_madrid(99, 8, 1, ["1"] * 24, ["V"] * 24))  # estación fuera del estudio
    return filas


@pytest.fixture
def dir_crudos(tmp_path: Path, filas_madrid: list[dict[str, str]]) -> Path:
    """Árbol ``data/raw`` completo y pequeño para probar el ETL de punta a punta."""
    crudos = tmp_path / "raw"
    (crudos / "madrid").mkdir(parents=True)
    (crudos / "meteo").mkdir()
    (crudos / "madrid" / "calidad_aire_horario_2024.zip").write_bytes(zip_madrid(filas_madrid))
    (crudos / "estaciones_calidad_aire.csv").write_text("\n".join(FILAS_ESTACIONES_CSV), encoding="utf-8-sig")
    for codigo in ESTACIONES_PRUEBA:
        registro = {"estacion": codigo, "anio": 2024, "respuesta": respuesta_meteo("2024-01-01", 72, True)}
        (crudos / "meteo" / f"meteo_{codigo:02d}_2024.json").write_text(json.dumps(registro), encoding="utf-8")
    return crudos


@pytest.fixture(scope="session")
def dataset_prueba() -> pd.DataFrame:
    """Dataset de prueba que cubre train (dic-2023), val (ene-jun 2024) y test (jul-2024)."""
    return crear_dataset_prueba("2023-12-20", "2024-07-10")


@pytest.fixture(scope="session")
def ruta_parquet_sesion(tmp_path_factory: pytest.TempPathFactory, dataset_prueba: pd.DataFrame) -> Path:
    """Parquet compartido por toda la sesión (se escribe una sola vez)."""
    ruta = tmp_path_factory.mktemp("datos_sesion") / "dataset.parquet"
    dataset_prueba.to_parquet(ruta, index=False)
    return ruta


@pytest.fixture(scope="session")
def muestra_real() -> pd.DataFrame:
    """Recorte REAL incluido en el repo (``data/sample_data.parquet``)."""
    from src.config import ESTACIONES
    from src.procesamiento.etl_pipeline import cargar_dataset

    return cargar_dataset(RAIZ / "data" / "sample_data.parquet", ESTACIONES)


@pytest.fixture(scope="module")
def modelo_pequeno() -> keras.Model:
    """Red con ventana de 8 horas y 2 estaciones, con semilla fija."""
    fijar_semillas(SEMILLA)
    n_variables = len(COLUMNAS_SECUENCIA)
    estadisticas = EstadisticasNormalizacion(
        media=np.zeros(n_variables, dtype=np.float32),
        varianza=np.ones(n_variables, dtype=np.float32),
        media_objetivo=30.0,
        desviacion_objetivo=10.0,
    )
    return construir_modelo((8, n_variables), len(COLUMNAS_CALENDARIO) + 2, 3, estadisticas)


@pytest.fixture(scope="session")
def entrenamiento_rapido(tmp_path_factory: pytest.TempPathFactory, ruta_parquet_sesion: Path) -> dict[str, Any]:
    """Un entrenamiento corto de verdad (2 épocas) reutilizado por varios tests."""
    base = tmp_path_factory.mktemp("entrenamiento")
    config = ConfigEntrenamiento(epocas=2, tamano_lote=64, paciencia=1, semilla=SEMILLA)
    metadatos = ejecutar_entrenamiento(
        config,
        ruta_dataset=ruta_parquet_sesion,
        dir_modelos=base / "modelos",
        dir_docs=base / "docs",
        estaciones=ESTACIONES_PRUEBA,
    )
    return {"metadatos": metadatos, "dir_modelos": base / "modelos", "dir_docs": base / "docs", "config": config}

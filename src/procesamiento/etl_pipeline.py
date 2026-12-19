"""ETL: de los ficheros crudos descargados a un Parquet limpio y tipado.

Pasos (cada uno es una función pequeña y pura salvo la lectura y la escritura):

1. ``iterar_filas_zip``: generador que recorre los CSV mensuales de cada ZIP sin
   descomprimir nada en disco.
2. ``validar_filas``: valida cada fila con Pydantic y cuenta incidencias con un
   ``Counter``.
3. ``expandir_horas`` + ``tabla_larga``: de formato ancho (H01..H24) a una fila
   por hora, acumulando columnas en un ``defaultdict``.
4. ``a_formato_ancho`` + ``completar_rejilla``: una columna por contaminante y
   una fila por estación y hora, con los huecos explícitos.
5. ``leer_meteo`` + ``unir_fuentes``: ``merge`` con la meteorología y con la
   ficha de cada estación.
6. ``imputar_huecos``: interpolación de huecos cortos por estación.
7. ``anadir_variables_derivadas`` + ``tipar_columnas``: viento en seno/coseno,
   calendario, ``category`` y ``float32``.
8. Exportación a Parquet e informes (``groupby``, PCA con ``np.linalg``).

Uso::

    python -m src.procesamiento.etl_pipeline
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import zipfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.config import (
    COLUMNAS_CONTAMINANTES,
    COLUMNAS_METEO,
    COLUMNAS_SECUENCIA,
    DIR_CRUDOS,
    DIR_DOCS,
    ESTACIONES,
    FLAG_VALIDO,
    HORAS_POR_DIA,
    LIMITE_INTERPOLACION_HORAS,
    MAGNITUDES,
    RENOMBRE_METEO,
    RUTA_DATASET,
    RUTA_MUESTRA,
)
from src.ingesta.cliente_api import leer_estaciones
from src.ingesta.esquemas import MeteoEstacion, RegistroDiarioMadrid
from src.procesamiento.analisis import resumen_pca
from src.procesamiento.caracteristicas import codificar_viento

logger = logging.getLogger(__name__)

TipoLectura = tuple[int, int, int, int, int, int, float]
DIAS_MUESTRA = 10
INICIO_MUESTRA = "2024-11-01"
COMPONENTES_PCA = 3


# --------------------------------------------------------------------------- #
# 1-3. Lectura en streaming, validación y paso a formato largo
# --------------------------------------------------------------------------- #
def iterar_filas_zip(ruta_zip: Path) -> Iterator[dict[str, str]]:
    """Recorre (sin cargar todo en memoria) las filas de los CSV de un ZIP.

    Args:
        ruta_zip: ZIP anual del Ayuntamiento.

    Yields:
        Cada fila como diccionario ``columna -> texto``.
    """
    with zipfile.ZipFile(ruta_zip) as archivo:
        nombres = sorted(n for n in archivo.namelist() if n.lower().endswith(".csv"))
        for nombre in nombres:
            with archivo.open(nombre) as binario:
                texto = io.TextIOWrapper(binario, encoding="utf-8-sig", newline="")
                yield from csv.DictReader(texto, delimiter=";")


def _registro_desde_fila(fila: dict[str, str]) -> RegistroDiarioMadrid:
    """Construye (y valida) el modelo Pydantic de una fila del CSV."""
    horas = range(1, HORAS_POR_DIA + 1)
    return RegistroDiarioMadrid.model_validate(
        {
            "estacion": fila["ESTACION"],
            "magnitud": fila["MAGNITUD"],
            "punto_muestreo": fila["PUNTO_MUESTREO"],
            "ano": fila["ANO"],
            "mes": fila["MES"],
            "dia": fila["DIA"],
            "valores": [fila[f"H{h:02d}"] for h in horas],
            "validaciones": [fila[f"V{h:02d}"] for h in horas],
        }
    )


def validar_filas(
    filas: Iterable[dict[str, str]],
    estaciones: Collection[int],
    magnitudes: Collection[int],
    contador: Counter[str],
) -> Iterator[RegistroDiarioMadrid]:
    """Filtra por alcance del estudio y valida cada fila con Pydantic.

    Args:
        filas: Filas crudas (por ejemplo, de ``iterar_filas_zip``).
        estaciones: Estaciones que entran en el estudio.
        magnitudes: Magnitudes que entran en el estudio.
        contador: ``Counter`` donde se apuntan las incidencias (se modifica:
            es el único efecto lateral y está documentado).

    Yields:
        Registros válidos.
    """
    for fila in filas:
        if int(fila["ESTACION"]) not in estaciones or int(fila["MAGNITUD"]) not in magnitudes:
            contador["filas_fuera_de_alcance"] += 1
            continue
        try:
            registro = _registro_desde_fila(fila)
        except ValidationError as error:
            contador["filas_rechazadas_pydantic"] += 1
            logger.debug("Fila rechazada: %s", error)
            continue
        contador["filas_aceptadas"] += 1
        contador.update(f"horas_flag_{flag}" for flag in registro.validaciones)
        yield registro


def expandir_horas(registros: Iterable[RegistroDiarioMadrid]) -> Iterator[TipoLectura]:
    """Convierte cada registro diario en 24 lecturas horarias.

    Las horas con código distinto de ``V`` pasan a ``NaN``: el propio
    Ayuntamiento las marca como no válidas.

    Yields:
        Tuplas ``(estacion, magnitud, año, mes, día, hora 0-23, valor)``.
        ``H01`` (de 00:00 a 01:00) se guarda como hora 0.
    """
    for r in registros:
        for hora, (valor, flag) in enumerate(zip(r.valores, r.validaciones, strict=True)):
            dato = float(valor) if (valor is not None and flag == FLAG_VALIDO) else np.nan
            yield r.estacion, r.magnitud, r.ano, r.mes, r.dia, hora, dato


def tabla_larga(lecturas: Iterable[TipoLectura]) -> pd.DataFrame:
    """Acumula las lecturas en columnas y crea un DataFrame en formato largo.

    Returns:
        DataFrame con ``estacion, magnitud, fecha_hora, valor``.
    """
    nombres = ("estacion", "magnitud", "ano", "mes", "dia", "hora", "valor")
    columnas: defaultdict[str, list[float]] = defaultdict(list)
    for lectura in lecturas:
        for nombre, dato in zip(nombres, lectura, strict=True):
            columnas[nombre].append(dato)
    if not columnas:
        raise ValueError("No hay lecturas: revisa estaciones y magnitudes")
    tabla = pd.DataFrame(columnas)
    fechas = pd.to_datetime(
        tabla[["ano", "mes", "dia"]].astype(int).rename(columns={"ano": "year", "mes": "month", "dia": "day"}),
        errors="raise",
    )
    tabla["fecha_hora"] = fechas + pd.to_timedelta(tabla["hora"], unit="h")
    tabla["estacion"] = tabla["estacion"].astype(int)
    tabla["magnitud"] = tabla["magnitud"].astype(int)
    return tabla.loc[:, ["estacion", "magnitud", "fecha_hora", "valor"]]


# --------------------------------------------------------------------------- #
# 4. Formato ancho y rejilla horaria completa
# --------------------------------------------------------------------------- #
def a_formato_ancho(larga: pd.DataFrame, magnitudes: dict[int, str] = MAGNITUDES) -> pd.DataFrame:
    """Una columna por contaminante (``no2``, ``no``, ``o3``).

    Los valores ligeramente negativos (ruido del analizador cerca de cero) se
    recortan a 0.
    """
    unica = larga.drop_duplicates(subset=["estacion", "magnitud", "fecha_hora"], keep="first")
    ancha = unica.pivot(index=["estacion", "fecha_hora"], columns="magnitud", values="valor")
    ancha = ancha.rename(columns=magnitudes).reset_index()
    ancha.columns.name = None
    contaminantes = [c for c in magnitudes.values() if c in ancha.columns]
    ancha[contaminantes] = ancha[contaminantes].clip(lower=0.0)
    return ancha


def completar_rejilla(df: pd.DataFrame, estaciones: Sequence[int]) -> pd.DataFrame:
    """Garantiza una fila por estación y hora (los huecos quedan como NaN).

    Es lo que permite después cortar ventanas por posición sabiendo que dos
    filas seguidas están separadas exactamente una hora.
    """
    horas = pd.date_range(df["fecha_hora"].min(), df["fecha_hora"].max(), freq="h")
    indice = pd.MultiIndex.from_product([list(estaciones), horas], names=["estacion", "fecha_hora"])
    return df.set_index(["estacion", "fecha_hora"]).reindex(indice).reset_index()


# --------------------------------------------------------------------------- #
# 5. Meteorología y fusiones
# --------------------------------------------------------------------------- #
def tabla_meteo(registro: MeteoEstacion) -> pd.DataFrame:
    """Convierte la respuesta validada de Open-Meteo en un DataFrame."""
    horarias = registro.respuesta.hourly.model_dump()
    tabla = pd.DataFrame(horarias).rename(columns=RENOMBRE_METEO)
    tabla["fecha_hora"] = pd.to_datetime(tabla.pop("time"), format="%Y-%m-%dT%H:%M", errors="raise")
    tabla.insert(0, "estacion", registro.estacion)
    return tabla


def leer_meteo(rutas: Iterable[Path]) -> pd.DataFrame:
    """Lee y valida todos los JSON de meteorología descargados.

    Al pedir en hora local, el día del cambio de hora de octubre repite una
    hora: nos quedamos con la primera, igual que hace el Ayuntamiento.
    """
    tablas = [tabla_meteo(MeteoEstacion.model_validate_json(r.read_text(encoding="utf-8"))) for r in rutas]
    meteo = pd.concat(tablas, ignore_index=True)
    return meteo.drop_duplicates(subset=["estacion", "fecha_hora"], keep="first")


def tabla_estaciones(ruta_csv: Path, estaciones: Collection[int]) -> pd.DataFrame:
    """Ficha de las estaciones del estudio (nombre, tipo y coordenadas)."""
    filas = [e.model_dump() for e in leer_estaciones(ruta_csv) if e.codigo_corto in estaciones]
    ficha = pd.DataFrame(filas).rename(columns={"codigo_corto": "estacion"})
    return ficha.loc[:, ["estacion", "nombre", "tipo", "latitud", "longitud"]]


def unir_fuentes(contaminacion: pd.DataFrame, meteo: pd.DataFrame, estaciones: pd.DataFrame) -> pd.DataFrame:
    """Une contaminación + meteorología + ficha de estación.

    ``validate`` hace que pandas lance un error si la relación no es la
    esperada (por ejemplo, si hubiera dos fichas para la misma estación).
    """
    con_meteo = contaminacion.merge(meteo, on=["estacion", "fecha_hora"], how="left", validate="one_to_one")
    return con_meteo.merge(estaciones, on="estacion", how="left", validate="many_to_one")


# --------------------------------------------------------------------------- #
# 6-7. Imputación, variables derivadas y tipos
# --------------------------------------------------------------------------- #
def imputar_huecos(df: pd.DataFrame, columnas: Sequence[str], limite: int = LIMITE_INTERPOLACION_HORAS) -> pd.DataFrame:
    """Interpola huecos cortos dentro de cada estación.

    Solo rellena huecos de como mucho ``limite`` horas y solo entre dos datos
    reales (``limit_area='inside'``). Los huecos largos se quedan en NaN y las
    ventanas que los toquen se descartan: preferimos perder muestras a
    inventarnos medio día de contaminación.

    Returns:
        Copia del DataFrame con los huecos cortos rellenos (no muta la entrada).
    """
    resultado = df.sort_values(["estacion", "fecha_hora"]).reset_index(drop=True)
    cols = list(columnas)
    resultado.loc[:, cols] = resultado.groupby("estacion", observed=True)[cols].transform(
        lambda serie: serie.interpolate(method="linear", limit=limite, limit_area="inside")
    )
    return resultado


def anadir_variables_derivadas(df: pd.DataFrame) -> pd.DataFrame:
    """Añade viento en seno/coseno y columnas de calendario para los informes."""
    resultado = df.copy()
    seno, coseno = codificar_viento(resultado["viento_dir"].to_numpy())
    resultado["viento_sin"] = seno
    resultado["viento_cos"] = coseno
    resultado["hora"] = resultado["fecha_hora"].dt.hour.astype("int8")
    resultado["dia_semana"] = resultado["fecha_hora"].dt.day_of_week.astype("int8")
    resultado["mes"] = resultado["fecha_hora"].dt.month.astype("int8")
    return resultado


def tipar_columnas(df: pd.DataFrame, estaciones: Sequence[int]) -> pd.DataFrame:
    """Tipos explícitos: ``category`` para códigos y ``float32`` para medidas."""
    resultado = df.copy()
    resultado["estacion"] = pd.Categorical(resultado["estacion"], categories=list(estaciones))
    resultado["tipo"] = resultado["tipo"].astype("category")
    resultado["nombre"] = resultado["nombre"].astype("category")
    medidas = [*COLUMNAS_CONTAMINANTES, *COLUMNAS_METEO, "viento_sin", "viento_cos", "latitud", "longitud"]
    resultado[medidas] = resultado[medidas].astype("float32")
    return resultado


# --------------------------------------------------------------------------- #
# 8. Informes (groupby) y exportación
# --------------------------------------------------------------------------- #
def perfil_horario(df: pd.DataFrame) -> pd.DataFrame:
    """NO2 medio por hora del día y tipo de estación (split-apply-combine)."""
    return df.groupby(["tipo", "hora"], observed=True)["no2"].mean().unstack("tipo").round(1)


def resumen_estaciones(df: pd.DataFrame) -> pd.DataFrame:
    """Estadísticos de NO2 por estación y porcentaje de horas sin dato."""
    agrupado = df.groupby(["estacion", "nombre", "tipo"], observed=True)["no2"]
    resumen = agrupado.agg(media="mean", p95=lambda s: s.quantile(0.95), maximo="max")
    resumen["pct_huecos"] = agrupado.apply(lambda s: 100.0 * s.isna().mean())
    return resumen.round(1).reset_index()


def extraer_muestra(df: pd.DataFrame, inicio: str = INICIO_MUESTRA, dias: int = DIAS_MUESTRA) -> pd.DataFrame:
    """Recorte pequeño y real del dataset para el repositorio y los tests."""
    desde = pd.Timestamp(inicio)
    hasta = desde + pd.Timedelta(days=dias)
    mascara = (df["fecha_hora"] >= desde) & (df["fecha_hora"] < hasta)
    return df.loc[mascara].reset_index(drop=True)


def construir_dataset(dir_crudos: Path, estaciones: Sequence[int], contador: Counter[str]) -> pd.DataFrame:
    """Encadena todos los pasos del ETL sobre los ficheros de ``dir_crudos``."""
    zips = sorted((dir_crudos / "madrid").glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No hay ZIP en {dir_crudos / 'madrid'}: ejecuta antes la ingesta")
    filas = chain.from_iterable(iterar_filas_zip(z) for z in zips)
    registros = validar_filas(filas, set(estaciones), set(MAGNITUDES), contador)
    contaminacion = completar_rejilla(a_formato_ancho(tabla_larga(expandir_horas(registros))), estaciones)
    meteo = leer_meteo(sorted((dir_crudos / "meteo").glob("meteo_*.json")))
    ficha = tabla_estaciones(dir_crudos / "estaciones_calidad_aire.csv", estaciones)
    unido = unir_fuentes(contaminacion, meteo, ficha)
    contador["horas_totales"] = len(unido)
    for columna in COLUMNAS_CONTAMINANTES:
        contador[f"huecos_{columna}_antes"] = int(unido[columna].isna().sum())
    imputado = imputar_huecos(unido, [*COLUMNAS_CONTAMINANTES, *COLUMNAS_METEO])
    for columna in COLUMNAS_CONTAMINANTES:
        contador[f"huecos_{columna}_despues"] = int(imputado[columna].isna().sum())
    return tipar_columnas(anadir_variables_derivadas(imputado), estaciones)


def guardar_informes(df: pd.DataFrame, contador: Counter[str], dir_docs: Path) -> dict[str, Any]:
    """Escribe en ``docs/`` los informes de calidad de datos, groupby y PCA."""
    dir_docs.mkdir(parents=True, exist_ok=True)
    perfil_horario(df).to_csv(dir_docs / "perfil_horario_no2.csv")
    resumen_estaciones(df).to_csv(dir_docs / "resumen_estaciones.csv", index=False)
    columnas_pca = list(COLUMNAS_SECUENCIA)
    informe: dict[str, Any] = {
        "calidad_datos": dict(contador.most_common()),
        "pca": resumen_pca(df, columnas_pca, COMPONENTES_PCA),
    }
    (dir_docs / "informe_etl.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    return informe


def ejecutar_etl(
    dir_crudos: Path = DIR_CRUDOS,
    ruta_salida: Path = RUTA_DATASET,
    ruta_muestra: Path = RUTA_MUESTRA,
    dir_docs: Path = DIR_DOCS,
    estaciones: Sequence[int] = ESTACIONES,
) -> pd.DataFrame:
    """ETL completo: lee ``data/raw``, escribe el Parquet y los informes."""
    contador: Counter[str] = Counter()
    dataset = construir_dataset(dir_crudos, estaciones, contador)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(ruta_salida, index=False)
    extraer_muestra(dataset).to_parquet(ruta_muestra, index=False)
    guardar_informes(dataset, contador, dir_docs)
    logger.info("Dataset: %d filas x %d columnas -> %s", *dataset.shape, ruta_salida)
    return dataset


def cargar_dataset(ruta: Path = RUTA_DATASET, estaciones: Sequence[int] = ESTACIONES) -> pd.DataFrame:
    """Lee el Parquet del ETL y restaura los tipos.

    Parquet guarda bien ``category`` con textos, pero una categoría de enteros
    (el código de estación) vuelve como ``int64``: la recategorizamos aquí.
    """
    dataset = pd.read_parquet(ruta)
    dataset["estacion"] = pd.Categorical(dataset["estacion"].astype(int), categories=list(estaciones))
    return dataset


def main(argv: Sequence[str] | None = None) -> None:
    """Punto de entrada de la línea de comandos."""
    parser = argparse.ArgumentParser(description="ETL de calidad del aire + meteorología.")
    parser.add_argument("--crudos", type=Path, default=DIR_CRUDOS)
    parser.add_argument("--salida", type=Path, default=RUTA_DATASET)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ejecutar_etl(args.crudos, args.salida)


if __name__ == "__main__":  # pragma: no cover
    main()

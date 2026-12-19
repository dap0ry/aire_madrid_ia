"""Del Parquet limpio a tensores para el modelo (ventanas deslizantes).

Cada muestra es:

* ``secuencia``: las últimas ``V`` horas de contaminación + meteo, ``(V, F)``.
* ``contexto``: calendario de la última hora observada + estación, ``(C,)``.
* ``objetivo``: NO2 de las ``H`` horas siguientes, ``(H,)``.

La partición train/val/test es temporal y "con purga": una ventana solo entra
en un bloque si toda ella (entrada y objetivo) cae dentro de ese bloque. Así
ninguna hora del futuro se cuela en el entrenamiento (sin *data leakage*).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from src.config import (
    COLUMNAS_CALENDARIO,
    COLUMNAS_SECUENCIA,
    ESTACIONES,
    FIN_DATOS,
    HORIZONTE_HORAS,
    INICIO_TEST,
    INICIO_VALIDACION,
    OBJETIVO,
    VENTANA_HORAS,
)
from src.procesamiento.caracteristicas import matriz_contexto

T = TypeVar("T")
UNA_HORA = np.timedelta64(1, "h")


@dataclass(frozen=True)
class Ventanas:
    """Conjunto de muestras listo para Keras.

    Attributes:
        secuencia: ``(N, V, F)`` float32.
        contexto: ``(N, C)`` float32.
        objetivo: ``(N, H)`` float32 (µg/m3).
        inicio: ``(N,)`` primera hora de la ventana de entrada.
        fin_objetivo: ``(N,)`` última hora que se predice.
        estacion: ``(N,)`` código de estación.
    """

    secuencia: npt.NDArray[np.float32]
    contexto: npt.NDArray[np.float32]
    objetivo: npt.NDArray[np.float32]
    inicio: npt.NDArray[np.datetime64]
    fin_objetivo: npt.NDArray[np.datetime64]
    estacion: npt.NDArray[np.int64]

    def __len__(self) -> int:
        """Número de muestras ``N``."""
        return int(self.objetivo.shape[0])

    def filtrar(self, mascara: npt.NDArray[np.bool_]) -> Ventanas:
        """Devuelve un nuevo ``Ventanas`` con las filas donde ``mascara`` es True."""
        return Ventanas(
            secuencia=self.secuencia[mascara],
            contexto=self.contexto[mascara],
            objetivo=self.objetivo[mascara],
            inicio=self.inicio[mascara],
            fin_objetivo=self.fin_objetivo[mascara],
            estacion=self.estacion[mascara],
        )


def ventanas_deslizantes(elementos: Iterable[T], tamano: int) -> Iterator[tuple[T, ...]]:
    """Generador de ventanas deslizantes sobre un flujo (``deque`` con ``maxlen``).

    Sirve para datos que llegan de uno en uno (monitorización en tiempo real):
    solo guarda en memoria los ``tamano`` últimos elementos.

    Args:
        elementos: Flujo de entrada de longitud desconocida.
        tamano: Tamaño de la ventana (>= 1).

    Yields:
        Tuplas con los ``tamano`` últimos elementos, en orden.
    """
    if tamano < 1:
        raise ValueError("El tamaño de ventana debe ser >= 1")
    buffer: deque[T] = deque(maxlen=tamano)
    for elemento in elementos:
        buffer.append(elemento)
        if len(buffer) == tamano:
            yield tuple(buffer)


def ventanas_de_estacion(
    tabla: pd.DataFrame,
    estacion: int,
    ventana: int = VENTANA_HORAS,
    horizonte: int = HORIZONTE_HORAS,
    estaciones: Sequence[int] = ESTACIONES,
) -> Ventanas:
    """Corta todas las ventanas de una estación de forma vectorizada.

    Args:
        tabla: Filas de UNA estación, ordenadas y con una fila por hora.
        estacion: Código corto de la estación.
        ventana: Horas de historia ``V``.
        horizonte: Horas a predecir ``H``.
        estaciones: Orden de estaciones para el one-hot.

    Returns:
        ``Ventanas`` sin ningún NaN (las ventanas con huecos se descartan).
    """
    fechas = tabla["fecha_hora"].to_numpy(dtype="datetime64[ns]")
    if len(fechas) > 1 and np.any(np.diff(fechas) != UNA_HORA):
        raise ValueError("Las filas deben ser horas consecutivas (usa completar_rejilla)")
    datos = tabla.loc[:, list(COLUMNAS_SECUENCIA)].to_numpy(dtype=np.float32)  # (T, F)
    objetivo = tabla[OBJETIVO].to_numpy(dtype=np.float32)  # (T,)
    n = len(tabla) - ventana - horizonte + 1
    if n <= 0:
        return _ventanas_vacias(ventana, len(COLUMNAS_SECUENCIA), horizonte, len(estaciones))
    secuencia = sliding_window_view(datos, (ventana, datos.shape[1]))[:n, 0]  # (n, V, F)
    salida = sliding_window_view(objetivo[ventana:], horizonte)[:n]  # (n, H)
    ultima_observada = fechas[ventana - 1 : ventana - 1 + n]
    contexto = matriz_contexto(ultima_observada, estacion, estaciones)
    completas = np.isfinite(secuencia).all(axis=(1, 2)) & np.isfinite(salida).all(axis=1)
    return Ventanas(
        secuencia=np.ascontiguousarray(secuencia[completas]),
        contexto=contexto[completas],
        objetivo=np.ascontiguousarray(salida[completas]),
        inicio=fechas[:n][completas],
        fin_objetivo=fechas[ventana - 1 + horizonte : ventana - 1 + horizonte + n][completas],
        estacion=np.full(int(completas.sum()), estacion, dtype=np.int64),
    )


def _ventanas_vacias(ventana: int, n_variables: int, horizonte: int, n_estaciones: int) -> Ventanas:
    """``Ventanas`` sin filas pero con las formas correctas."""
    n_contexto = len(COLUMNAS_CALENDARIO) + n_estaciones
    return Ventanas(
        secuencia=np.empty((0, ventana, n_variables), dtype=np.float32),
        contexto=np.empty((0, n_contexto), dtype=np.float32),
        objetivo=np.empty((0, horizonte), dtype=np.float32),
        inicio=np.empty(0, dtype="datetime64[ns]"),
        fin_objetivo=np.empty(0, dtype="datetime64[ns]"),
        estacion=np.empty(0, dtype=np.int64),
    )


def concatenar(partes: Sequence[Ventanas]) -> Ventanas:
    """Une varias ``Ventanas`` (por ejemplo, una por estación)."""
    return Ventanas(
        secuencia=np.concatenate([p.secuencia for p in partes]),
        contexto=np.concatenate([p.contexto for p in partes]),
        objetivo=np.concatenate([p.objetivo for p in partes]),
        inicio=np.concatenate([p.inicio for p in partes]),
        fin_objetivo=np.concatenate([p.fin_objetivo for p in partes]),
        estacion=np.concatenate([p.estacion for p in partes]),
    )


def construir_ventanas(
    dataset: pd.DataFrame,
    ventana: int = VENTANA_HORAS,
    horizonte: int = HORIZONTE_HORAS,
    estaciones: Sequence[int] = ESTACIONES,
) -> Ventanas:
    """Ventanas de todas las estaciones del dataset."""
    partes = [
        ventanas_de_estacion(grupo.sort_values("fecha_hora"), cast(int, codigo), ventana, horizonte, estaciones)
        for codigo, grupo in dataset.groupby("estacion", observed=True)
    ]
    if not partes:
        raise ValueError("El dataset está vacío")
    return concatenar(partes)


def particion_temporal(
    ventanas: Ventanas,
    inicio_validacion: str = INICIO_VALIDACION,
    inicio_test: str = INICIO_TEST,
    fin: str = FIN_DATOS,
) -> dict[str, Ventanas]:
    """Reparte en train/val/test por fechas, purgando las ventanas frontera.

    Returns:
        Diccionario con las claves ``train``, ``val`` y ``test``.
    """
    cortes = [np.datetime64(c, "ns") for c in (inicio_validacion, inicio_test, fin)]
    limites = {
        "train": (ventanas.inicio.min(), cortes[0]),
        "val": (cortes[0], cortes[1]),
        "test": (cortes[1], cortes[2]),
    }
    return {
        nombre: ventanas.filtrar((ventanas.inicio >= desde) & (ventanas.fin_objetivo < hasta))
        for nombre, (desde, hasta) in limites.items()
    }


def prediccion_persistencia(secuencia: npt.NDArray[np.float32], horizonte: int) -> npt.NDArray[np.float32]:
    """Modelo de referencia ingenuo: "dentro de h horas habrá el NO2 de ahora".

    Args:
        secuencia: ``(N, V, F)``.
        horizonte: ``H``.

    Returns:
        ``(N, H)`` con el último NO2 observado repetido.
    """
    indice = list(COLUMNAS_SECUENCIA).index(OBJETIVO)
    ultimo = secuencia[:, -1, indice]  # (N,)
    return np.repeat(ultimo[:, np.newaxis], horizonte, axis=1)

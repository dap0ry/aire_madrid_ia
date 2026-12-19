"""Variables derivadas que comparten el entrenamiento y la web.

Estas funciones tienen su gemelo exacto en ``web/preprocesado.js``. Si se
cambia una fórmula aquí hay que cambiarla allí (y el script
``scripts/verificar_tfjs.mjs`` lo detecta comparando ambos resultados), porque
si no aparecería el *train-serve skew* que vimos en la sesión 13.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

HORAS_DIA = 24
DIAS_SEMANA = 7
MESES_ANIO = 12
PRIMER_DIA_FIN_DE_SEMANA = 5  # pandas: lunes = 0 ... sábado = 5

ArrayF32 = npt.NDArray[np.float32]


def codificar_viento(direccion_grados: npt.ArrayLike) -> tuple[ArrayF32, ArrayF32]:
    """Pasa la dirección del viento a seno y coseno.

    Así 359° y 1° quedan juntos (en grados "brutos" parecerían opuestos).

    Args:
        direccion_grados: Direcciones en grados, forma ``(N,)``.

    Returns:
        Tupla ``(seno, coseno)``, cada una de forma ``(N,)``.
    """
    radianes = np.deg2rad(np.asarray(direccion_grados, dtype=np.float64))
    return np.sin(radianes).astype(np.float32), np.cos(radianes).astype(np.float32)


def _ciclo(valores: npt.NDArray[np.float64], periodo: int) -> tuple[ArrayF32, ArrayF32]:
    """Codificación cíclica genérica (seno, coseno) de un valor con periodo dado."""
    angulo = 2.0 * np.pi * valores / periodo
    return np.sin(angulo).astype(np.float32), np.cos(angulo).astype(np.float32)


def matriz_calendario(fechas: Sequence[np.datetime64] | npt.NDArray[np.datetime64] | pd.DatetimeIndex) -> ArrayF32:
    """Variables de calendario de cada instante.

    Args:
        fechas: Instantes (hora local de Madrid), forma ``(N,)``.

    Returns:
        Matriz ``(N, 7)`` con columnas ``hora_sin, hora_cos, diasem_sin,
        diasem_cos, fin_semana, mes_sin, mes_cos`` (orden de
        ``config.COLUMNAS_CALENDARIO``).
    """
    indice = pd.DatetimeIndex(np.asarray(fechas, dtype="datetime64[ns]"))
    hora = indice.hour.to_numpy(dtype=np.float64)
    dia_semana = indice.day_of_week.to_numpy(dtype=np.float64)
    mes = indice.month.to_numpy(dtype=np.float64) - 1.0
    hora_sin, hora_cos = _ciclo(hora, HORAS_DIA)
    dia_sin, dia_cos = _ciclo(dia_semana, DIAS_SEMANA)
    mes_sin, mes_cos = _ciclo(mes, MESES_ANIO)
    fin_semana = (dia_semana >= PRIMER_DIA_FIN_DE_SEMANA).astype(np.float32)
    return np.column_stack([hora_sin, hora_cos, dia_sin, dia_cos, fin_semana, mes_sin, mes_cos]).astype(np.float32)


def one_hot_estacion(estacion: int, estaciones: Sequence[int], n_filas: int) -> ArrayF32:
    """Codificación one-hot de la estación repetida en ``n_filas`` filas.

    Args:
        estacion: Código corto de la estación.
        estaciones: Lista ordenada de estaciones conocidas por el modelo.
        n_filas: Número de filas a generar.

    Returns:
        Matriz ``(n_filas, len(estaciones))``.

    Raises:
        ValueError: Si la estación no está en la lista.
    """
    if estacion not in estaciones:
        raise ValueError(f"Estación {estacion} desconocida para el modelo")
    matriz = np.zeros((n_filas, len(estaciones)), dtype=np.float32)
    matriz[:, list(estaciones).index(estacion)] = 1.0
    return matriz


def matriz_contexto(
    fechas: Sequence[np.datetime64] | npt.NDArray[np.datetime64] | pd.DatetimeIndex,
    estacion: int,
    estaciones: Sequence[int],
) -> ArrayF32:
    """Entrada de contexto del modelo: calendario + estación.

    Returns:
        Matriz ``(N, 7 + E)`` siendo ``E`` el número de estaciones.
    """
    calendario = matriz_calendario(fechas)
    return np.hstack([calendario, one_hot_estacion(estacion, estaciones, len(calendario))])

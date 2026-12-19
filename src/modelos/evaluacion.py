"""Métricas del modelo y traducción de concentraciones al Índice de Calidad del Aire."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from src.config import BANDAS_ICA_NO2

DECIMALES = 3
LIMITES_ICA = np.array([limite for limite, _ in BANDAS_ICA_NO2[:-1]], dtype=np.float64)
NOMBRES_ICA: tuple[str, ...] = tuple(nombre for _, nombre in BANDAS_ICA_NO2)


def categoria_ica(no2: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Índice de la categoría ICA (0 = Buena ... 5 = Extremadamente desfavorable).

    Bandas del BOE-A-2020-10426 para NO2 horario: 0-40, 41-90, 91-120,
    121-230, 231-340 y 341-1000 µg/m3. ``searchsorted`` lo hace vectorizado.

    Args:
        no2: Concentraciones en µg/m3, cualquier forma.

    Returns:
        Array de enteros con la misma forma.
    """
    return np.searchsorted(LIMITES_ICA, np.asarray(no2, dtype=np.float64), side="left")


def nombres_categoria(indices: npt.ArrayLike) -> list[str]:
    """Nombre legible de cada índice de categoría."""
    return [NOMBRES_ICA[int(i)] for i in np.asarray(indices).ravel()]


def metricas_por_horizonte(
    real: npt.NDArray[np.float32], prediccion: npt.NDArray[np.float32]
) -> dict[str, list[float]]:
    """MAE y RMSE para cada hora del horizonte.

    Args:
        real: ``(N, H)``.
        prediccion: ``(N, H)``.

    Returns:
        ``{"mae": [H valores], "rmse": [H valores]}``.

    Raises:
        ValueError: Si las formas no coinciden o no hay muestras.
    """
    if real.shape != prediccion.shape or real.size == 0:
        raise ValueError(f"Formas incompatibles: {real.shape} vs {prediccion.shape}")
    error = prediccion.astype(np.float64) - real.astype(np.float64)
    return {
        "mae": np.round(np.abs(error).mean(axis=0), DECIMALES).tolist(),
        "rmse": np.round(np.sqrt((error**2).mean(axis=0)), DECIMALES).tolist(),
    }


def acierto_categoria(real: npt.ArrayLike, prediccion: npt.ArrayLike) -> float:
    """Fracción de horas en las que la categoría ICA predicha es la real."""
    return float(np.mean(categoria_ica(real) == categoria_ica(prediccion)))


def informe_comparado(
    real: npt.NDArray[np.float32],
    prediccion_modelo: npt.NDArray[np.float32],
    prediccion_referencia: npt.NDArray[np.float32],
    nombre_referencia: str = "persistencia",
) -> dict[str, Any]:
    """Compara el modelo con un modelo de referencia hora a hora.

    Returns:
        Diccionario con métricas de ambos y la mejora relativa del MAE (%).
    """
    modelo = metricas_por_horizonte(real, prediccion_modelo)
    referencia = metricas_por_horizonte(real, prediccion_referencia)
    mejora = [
        round(100.0 * (r - m) / r, 1) if r else 0.0 for m, r in zip(modelo["mae"], referencia["mae"], strict=True)
    ]
    return {
        "muestras": int(real.shape[0]),
        "modelo": modelo,
        nombre_referencia: referencia,
        "mejora_mae_pct": mejora,
        "acierto_categoria_ica_modelo": round(acierto_categoria(real, prediccion_modelo), DECIMALES),
        f"acierto_categoria_ica_{nombre_referencia}": round(acierto_categoria(real, prediccion_referencia), DECIMALES),
    }


def bandas_para_web() -> list[dict[str, Any]]:
    """Bandas del ICA en un formato cómodo para JavaScript."""
    limites: Sequence[float] = [limite for limite, _ in BANDAS_ICA_NO2]
    return [{"hasta": limite, "nombre": nombre} for limite, nombre in zip(limites, NOMBRES_ICA, strict=True)]

"""Análisis exploratorio con álgebra lineal de NumPy (PCA por SVD).

Sirve para responder con números a "¿cuánta información redundante hay entre
las variables?". Todo está vectorizado: nada de bucles sobre filas.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

ArrayF64 = npt.NDArray[np.float64]
DECIMALES = 4
MIN_FILAS = 2  # la varianza muestral divide entre N - 1


@dataclass(frozen=True)
class ResultadoPCA:
    """Resultado de un PCA.

    Attributes:
        componentes: Direcciones principales, forma ``(k, F)`` (filas ortonormales).
        varianza: Varianza explicada por cada componente, forma ``(k,)``.
        proporcion: Fracción de la varianza total de cada componente, ``(k,)``.
    """

    componentes: ArrayF64
    varianza: ArrayF64
    proporcion: ArrayF64


def estandarizar(matriz: npt.ArrayLike) -> ArrayF64:
    """Resta la media y divide por la desviación de cada columna (broadcasting).

    Args:
        matriz: Datos de forma ``(N, F)``.

    Returns:
        Matriz ``(N, F)`` con media 0 y desviación 1 por columna. Las columnas
        constantes se dejan a 0 en lugar de dividir por cero.
    """
    datos = np.asarray(matriz, dtype=np.float64)
    media = datos.mean(axis=0, keepdims=True)  # (1, F)
    desviacion = datos.std(axis=0, ddof=1, keepdims=True)  # (1, F)
    desviacion = np.where(desviacion == 0.0, 1.0, desviacion)
    return (datos - media) / desviacion


def pca_svd(matriz: npt.ArrayLike, k: int) -> ResultadoPCA:
    """PCA mediante descomposición en valores singulares (``np.linalg.svd``).

    Si ``Xc = U S Vt`` es la SVD de los datos centrados, las filas de ``Vt``
    son las componentes principales y ``S**2 / (N - 1)`` sus varianzas.

    Args:
        matriz: Datos ``(N, F)`` con ``N > 1``.
        k: Número de componentes (``1 <= k <= F``).

    Returns:
        ``ResultadoPCA`` con las ``k`` primeras componentes.

    Raises:
        ValueError: Si ``k`` está fuera de rango o hay menos de dos filas.
    """
    datos = np.asarray(matriz, dtype=np.float64)
    n_filas, n_columnas = datos.shape
    if n_filas < MIN_FILAS or not 1 <= k <= n_columnas:
        raise ValueError(f"PCA imposible con forma {datos.shape} y k={k}")
    centrados = datos - datos.mean(axis=0)
    _, valores_singulares, vt = np.linalg.svd(centrados, full_matrices=False)
    varianza = valores_singulares**2 / (n_filas - 1)
    return ResultadoPCA(componentes=vt[:k], varianza=varianza[:k], proporcion=(varianza / varianza.sum())[:k])


def autovalores_correlacion(matriz: npt.ArrayLike) -> ArrayF64:
    """Autovalores de la matriz de correlación, de mayor a menor (``np.linalg.eigvalsh``).

    La correlación se calcula como ``Z.T @ Z / (N - 1)`` con los datos
    estandarizados (producto de matrices, sin bucles). Su traza es el número
    de variables no constantes: si unos pocos autovalores se llevan casi todo,
    hay mucha redundancia entre variables.
    """
    estandar = estandarizar(matriz)  # (N, F)
    correlacion = estandar.T @ estandar / (estandar.shape[0] - 1)  # (F, F)
    return np.linalg.eigvalsh(correlacion)[::-1]


def resumen_pca(df: pd.DataFrame, columnas: Sequence[str], k: int) -> dict[str, Any]:
    """PCA de las variables estandarizadas, listo para guardar en JSON."""
    completas = df.loc[:, list(columnas)].dropna().to_numpy(dtype=np.float64)
    estandar = estandarizar(completas)
    pca = pca_svd(estandar, k)
    return {
        "variables": list(columnas),
        "filas_usadas": int(len(completas)),
        "proporcion_varianza": np.round(pca.proporcion, DECIMALES).tolist(),
        "proporcion_acumulada": np.round(np.cumsum(pca.proporcion), DECIMALES).tolist(),
        "autovalores_correlacion": np.round(autovalores_correlacion(estandar), DECIMALES).tolist(),
        "cargas_componente_1": dict(zip(columnas, np.round(pca.componentes[0], DECIMALES).tolist(), strict=True)),
    }

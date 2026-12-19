"""Arquitectura de la red (Keras 3, Functional API con dos entradas).

Esquema::

    secuencia (V, F)                      contexto (C,)
          |                                    |
    Normalization                         Dense(16, relu)
    Conv1D(32, k=3, relu)                      |
    BatchNormalization                         |
    Conv1D(32, k=3, relu)                      |
    Flatten                                    |
          +---------------- Concatenate -------+
                                |
                    Dense(64, relu) + BatchNormalization + Dropout
                    Dense(32, relu)
                    Dense(H) -> Rescaling -> NO2 en µg/m3, forma (H,)

* La rama de secuencia aprende patrones temporales de las últimas horas
  (subidas en hora punta, efecto del viento...).
* La rama de contexto aporta "cuándo y dónde": hora, día, mes y estación.
* ``Normalization`` (entrada) y ``Rescaling`` (salida) van DENTRO del modelo:
  así la web le pasa valores en bruto y recibe µg/m3, sin repetir fórmulas.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import keras
import numpy as np
import numpy.typing as npt
from keras import layers

FILTROS_CONV = 32
KERNEL_CONV = 3
UNIDADES_CONTEXTO = 16
UNIDADES_OCULTA_1 = 64
UNIDADES_OCULTA_2 = 32
DROPOUT_DEFECTO = 0.3
TASA_APRENDIZAJE_DEFECTO = 1e-3
VARIANZA_MINIMA = 1e-6


@dataclass(frozen=True)
class EstadisticasNormalizacion:
    """Estadísticos calculados SOLO con el conjunto de entrenamiento.

    Attributes:
        media: Media de cada variable de la secuencia, forma ``(F,)``.
        varianza: Varianza de cada variable, forma ``(F,)``.
        media_objetivo: Media del NO2 objetivo (escalar, µg/m3).
        desviacion_objetivo: Desviación típica del NO2 objetivo (escalar).
    """

    media: npt.NDArray[np.float32]
    varianza: npt.NDArray[np.float32]
    media_objetivo: float
    desviacion_objetivo: float

    @classmethod
    def desde_datos(
        cls, secuencia: npt.NDArray[np.float32], objetivo: npt.NDArray[np.float32]
    ) -> EstadisticasNormalizacion:
        """Calcula los estadísticos de forma vectorizada.

        Args:
            secuencia: ``(N, V, F)`` del conjunto de entrenamiento.
            objetivo: ``(N, H)`` del conjunto de entrenamiento.
        """
        planas = secuencia.reshape(-1, secuencia.shape[-1]).astype(np.float64)  # (N*V, F)
        varianza = np.maximum(planas.var(axis=0), VARIANZA_MINIMA)
        return cls(
            media=planas.mean(axis=0).astype(np.float32),
            varianza=varianza.astype(np.float32),
            media_objetivo=float(objetivo.mean()),
            desviacion_objetivo=float(objetivo.std()),
        )


def fijar_semillas(semilla: int) -> None:
    """Fija todas las semillas para que dos ejecuciones den lo mismo.

    ``keras.utils.set_random_seed`` fija Python, NumPy y el backend; además
    se activan las operaciones deterministas de TensorFlow.
    """
    os.environ["PYTHONHASHSEED"] = str(semilla)
    random.seed(semilla)
    np.random.seed(semilla)
    keras.utils.set_random_seed(semilla)
    import tensorflow as tf  # import local: solo hace falta aquí

    tf.config.experimental.enable_op_determinism()


def construir_modelo(
    forma_secuencia: tuple[int, int],
    n_contexto: int,
    horizonte: int,
    estadisticas: EstadisticasNormalizacion,
    dropout: float = DROPOUT_DEFECTO,
) -> keras.Model:
    """Construye la red con la Functional API.

    Args:
        forma_secuencia: ``(V, F)``: horas de historia y variables por hora.
        n_contexto: ``C``: número de variables de contexto.
        horizonte: ``H``: horas que se predicen.
        estadisticas: Estadísticos de entrenamiento para normalizar.
        dropout: Fracción de neuronas que se apagan al entrenar.

    Returns:
        Modelo con entradas ``[(B, V, F), (B, C)]`` y salida ``(B, H)`` en µg/m3.
    """
    entrada_secuencia = keras.Input(shape=forma_secuencia, name="secuencia")
    entrada_contexto = keras.Input(shape=(n_contexto,), name="contexto")

    x = layers.Normalization(axis=-1, mean=estadisticas.media, variance=estadisticas.varianza, name="normalizacion")(
        entrada_secuencia
    )
    x = layers.Conv1D(FILTROS_CONV, KERNEL_CONV, activation="relu", name="conv_1")(x)
    x = layers.BatchNormalization(name="bn_conv_1")(x)
    x = layers.Conv1D(FILTROS_CONV, KERNEL_CONV, activation="relu", name="conv_2")(x)
    x = layers.Flatten(name="aplanar")(x)

    c = layers.Dense(UNIDADES_CONTEXTO, activation="relu", name="denso_contexto")(entrada_contexto)

    h = layers.Concatenate(name="concatenar")([x, c])
    h = layers.Dense(UNIDADES_OCULTA_1, activation="relu", name="oculta_1")(h)
    h = layers.BatchNormalization(name="bn_oculta_1")(h)
    h = layers.Dropout(dropout, name="dropout_1")(h)
    h = layers.Dense(UNIDADES_OCULTA_2, activation="relu", name="oculta_2")(h)
    h = layers.Dense(horizonte, activation="linear", name="salida_estandarizada")(h)
    salida = layers.Rescaling(
        scale=estadisticas.desviacion_objetivo, offset=estadisticas.media_objetivo, name="no2_ugm3"
    )(h)
    return keras.Model(inputs=[entrada_secuencia, entrada_contexto], outputs=salida, name="predictor_no2")


def compilar_modelo(modelo: keras.Model, tasa_aprendizaje: float = TASA_APRENDIZAJE_DEFECTO) -> keras.Model:
    """Compila con Adam, pérdida MSE y métricas MAE y RMSE (en µg/m3).

    Usamos MSE porque castiga más los errores grandes: fallar un pico de
    contaminación es peor que fallar por poco una hora tranquila.
    """
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=tasa_aprendizaje),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae"), keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return modelo

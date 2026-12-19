"""Entrenamiento con ``model.fit`` y callbacks de producción.

Callbacks (sesión 11):

* ``EarlyStopping``: para cuando ``val_loss`` deja de mejorar y recupera los
  mejores pesos (freno al sobreajuste).
* ``ModelCheckpoint``: guarda en disco el mejor modelo visto hasta el momento.
* ``ReduceLROnPlateau``: si la validación se estanca, baja la tasa de
  aprendizaje a la mitad.
* ``CSVLogger``: deja el historial época a época en un CSV.

Uso::

    python -m src.modelos.entrenamiento --epocas 40 --tamano-lote 256
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import keras
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from src.config import (
    COLUMNAS_CALENDARIO,
    COLUMNAS_SECUENCIA,
    DIR_DOCS,
    DIR_MODELOS,
    ESTACIONES,
    RAIZ_PROYECTO,
    RUTA_DATASET,
)
from src.ingesta.esquemas import ConfigEntrenamiento
from src.modelos.arquitectura import (
    EstadisticasNormalizacion,
    compilar_modelo,
    construir_modelo,
    fijar_semillas,
)
from src.modelos.evaluacion import informe_comparado
from src.procesamiento.etl_pipeline import cargar_dataset
from src.procesamiento.ventanas import (
    Ventanas,
    construir_ventanas,
    particion_temporal,
    prediccion_persistencia,
)

matplotlib.use("Agg")  # sin ventanas: funciona en servidores y en los tests
logger = logging.getLogger(__name__)

NOMBRE_MODELO = "modelo_no2.keras"
NOMBRE_PESOS = "modelo_no2.weights.h5"
NOMBRE_MEJOR = "mejor_modelo.keras"
NOMBRE_METADATOS = "metadatos_entrenamiento.json"
FACTOR_REDUCCION_LR = 0.5
LR_MINIMA = 1e-5
CODIGO_ERROR_CONFIG = 2


def entradas_modelo(ventanas: Ventanas) -> dict[str, npt.NDArray[np.float32]]:
    """Entradas con el nombre de cada ``keras.Input``."""
    return {"secuencia": ventanas.secuencia, "contexto": ventanas.contexto}


def crear_callbacks(dir_modelos: Path, paciencia: int) -> list[keras.callbacks.Callback]:
    """Callbacks de control del ciclo de vida del entrenamiento."""
    dir_modelos.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(dir_modelos / NOMBRE_MEJOR, monitor="val_loss", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=FACTOR_REDUCCION_LR, patience=max(1, paciencia // 2), min_lr=LR_MINIMA
        ),
        keras.callbacks.CSVLogger(str(dir_modelos / "historial.csv")),
    ]


def entrenar(
    modelo: keras.Model,
    particiones: dict[str, Ventanas],
    config: ConfigEntrenamiento,
    callbacks: Sequence[keras.callbacks.Callback],
) -> dict[str, list[float]]:
    """Lanza ``model.fit`` con validación y devuelve el historial."""
    historial = modelo.fit(
        entradas_modelo(particiones["train"]),
        particiones["train"].objetivo,
        validation_data=(entradas_modelo(particiones["val"]), particiones["val"].objetivo),
        epochs=config.epocas,
        batch_size=config.tamano_lote,
        shuffle=True,
        callbacks=list(callbacks),
        verbose=2,
    )
    return {clave: [float(v) for v in valores] for clave, valores in historial.history.items()}


def evaluar(modelo: keras.Model, ventanas: Ventanas, horizonte: int) -> dict[str, Any]:
    """Métricas del modelo frente a la persistencia en un conjunto."""
    prediccion = modelo.predict(entradas_modelo(ventanas), verbose=0)
    persistencia = prediccion_persistencia(ventanas.secuencia, horizonte)
    return informe_comparado(ventanas.objetivo, prediccion, persistencia)


def guardar_curvas(historial: dict[str, list[float]], ruta: Path) -> Path:
    """Dibuja pérdida y MAE de train frente a validación.

    Si la curva de validación sube mientras la de train baja, hay sobreajuste;
    la línea vertical marca la época que se queda (mejor ``val_loss``).
    """
    epocas = np.arange(1, len(historial["loss"]) + 1)
    mejor = int(np.argmin(historial["val_loss"])) + 1
    figura, ejes = plt.subplots(1, 2, figsize=(11, 4))
    for eje, metrica, titulo in ((ejes[0], "loss", "Pérdida (MSE)"), (ejes[1], "mae", "MAE (µg/m³)")):
        eje.plot(epocas, historial[metrica], label="entrenamiento", color="#1f5f8b")
        eje.plot(epocas, historial[f"val_{metrica}"], label="validación", color="#d1495b")
        eje.axvline(mejor, color="grey", linestyle="--", linewidth=1, label=f"mejor época ({mejor})")
        eje.set_title(titulo)
        eje.set_xlabel("época")
        eje.grid(alpha=0.3)
        eje.legend()
    figura.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=120)
    plt.close(figura)
    return ruta


def guardar_modelo(modelo: keras.Model, dir_modelos: Path) -> dict[str, Path]:
    """Guarda el modelo completo (``.keras``) y solo los pesos (``.weights.h5``)."""
    dir_modelos.mkdir(parents=True, exist_ok=True)
    rutas = {"modelo": dir_modelos / NOMBRE_MODELO, "pesos": dir_modelos / NOMBRE_PESOS}
    modelo.save(rutas["modelo"])
    modelo.save_weights(rutas["pesos"])
    return rutas


def ruta_relativa(ruta: Path, raiz: Path = RAIZ_PROYECTO) -> str:
    """Ruta relativa a la raíz del proyecto (con ``/``), para no dejar rutas del equipo en los informes.

    Args:
        ruta: Ruta absoluta de un fichero generado.
        raiz: Carpeta respecto a la que se expresa (por defecto, la raíz del proyecto).

    Returns:
        La ruta relativa si ``ruta`` está dentro de ``raiz``; si no, solo el nombre del fichero.
    """
    return ruta.relative_to(raiz).as_posix() if ruta.is_relative_to(raiz) else ruta.name


def ejecutar_entrenamiento(
    config: ConfigEntrenamiento,
    ruta_dataset: Path = RUTA_DATASET,
    dir_modelos: Path = DIR_MODELOS,
    dir_docs: Path = DIR_DOCS,
    estaciones: Sequence[int] = ESTACIONES,
) -> dict[str, Any]:
    """Pipeline de entrenamiento completo: datos, modelo, fit, evaluación y guardado.

    Returns:
        Metadatos del entrenamiento (configuración, tamaños y métricas).
    """
    fijar_semillas(config.semilla)
    dataset = cargar_dataset(ruta_dataset, estaciones)
    ventanas = construir_ventanas(dataset, config.ventana, config.horizonte, estaciones)
    particiones = particion_temporal(ventanas)
    tamanos = {nombre: len(v) for nombre, v in particiones.items()}
    logger.info("Ventanas por conjunto: %s", tamanos)

    estadisticas = EstadisticasNormalizacion.desde_datos(particiones["train"].secuencia, particiones["train"].objetivo)
    modelo = construir_modelo(
        forma_secuencia=(config.ventana, len(COLUMNAS_SECUENCIA)),
        n_contexto=len(COLUMNAS_CALENDARIO) + len(estaciones),
        horizonte=config.horizonte,
        estadisticas=estadisticas,
        dropout=config.dropout,
    )
    compilar_modelo(modelo, config.tasa_aprendizaje)
    historial = entrenar(modelo, particiones, config, crear_callbacks(dir_modelos, config.paciencia))

    guardar_curvas(historial, dir_docs / "curvas.png")
    rutas = guardar_modelo(modelo, dir_modelos)
    metadatos: dict[str, Any] = {
        "config": config.model_dump(),
        "estaciones": list(estaciones),
        "columnas_secuencia": list(COLUMNAS_SECUENCIA),
        "columnas_calendario": list(COLUMNAS_CALENDARIO),
        "ventanas": tamanos,
        "epocas_entrenadas": len(historial["loss"]),
        "mejor_epoca": int(np.argmin(historial["val_loss"])) + 1,
        "parametros": int(modelo.count_params()),
        "validacion": evaluar(modelo, particiones["val"], config.horizonte),
        "test": evaluar(modelo, particiones["test"], config.horizonte),
        "rutas": {k: ruta_relativa(v) for k, v in rutas.items()},
    }
    texto = json.dumps(metadatos, indent=2, ensure_ascii=False)
    (dir_modelos / NOMBRE_METADATOS).write_text(texto, encoding="utf-8")
    (dir_docs / "metricas.json").write_text(texto, encoding="utf-8")
    return metadatos


def leer_config(argv: Sequence[str] | None = None) -> ConfigEntrenamiento:
    """Lee los hiperparámetros de la línea de comandos y los valida con Pydantic."""
    defecto = ConfigEntrenamiento()
    parser = argparse.ArgumentParser(description="Entrena el predictor de NO2.")
    parser.add_argument("--epocas", type=int, default=defecto.epocas)
    parser.add_argument("--tamano-lote", type=int, default=defecto.tamano_lote)
    parser.add_argument("--tasa-aprendizaje", type=float, default=defecto.tasa_aprendizaje)
    parser.add_argument("--dropout", type=float, default=defecto.dropout)
    parser.add_argument("--paciencia", type=int, default=defecto.paciencia)
    parser.add_argument("--semilla", type=int, default=defecto.semilla)
    parser.add_argument("--ventana", type=int, default=defecto.ventana)
    parser.add_argument("--horizonte", type=int, default=defecto.horizonte)
    args = parser.parse_args(argv)
    return ConfigEntrenamiento(**{clave: valor for clave, valor in vars(args).items()})


def main(argv: Sequence[str] | None = None) -> None:
    """Punto de entrada: valida la configuración y entrena."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = leer_config(argv)
    except ValidationError as error:
        print(f"Configuración no válida:\n{error}", file=sys.stderr)
        raise SystemExit(CODIGO_ERROR_CONFIG) from error
    metadatos = ejecutar_entrenamiento(config)
    logger.info("MAE test por hora: %s", metadatos["test"]["modelo"]["mae"])


if __name__ == "__main__":  # pragma: no cover
    main()

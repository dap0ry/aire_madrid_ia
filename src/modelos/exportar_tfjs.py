"""Exportador propio de Keras 3 al formato *Layers* de TensorFlow.js.

¿Por qué no ``tensorflowjs_converter``? El paquete ``tensorflowjs`` de pip
fija versiones antiguas (``protobuf==3.20``, ``packaging~=20.9``...) que chocan
con TensorFlow 2.22 / Keras 3: ``pip`` acaba retrocediendo a
``tensorflowjs 3.18``, que no entiende Keras 3. Como el formato de TF.js es
público y sencillo, lo generamos nosotros:

* ``model.json``: la topología (capas y cómo se conectan) en el formato que
  espera ``tf.loadLayersModel`` + el manifiesto de pesos.
* ``group1-shard1of1.bin``: todos los pesos en ``float32`` little-endian, uno
  detrás de otro, en el orden del manifiesto.

TF.js no tiene la capa ``Normalization`` de Keras. Se traduce a una
``BatchNormalization`` congelada que hace exactamente la misma cuenta:
``(x - media) / sqrt(varianza + epsilon)`` con ``gamma = 1`` y ``beta = 0``.

El script ``scripts/verificar_tfjs.mjs`` carga el resultado con TF.js en Node y
comprueba que predice lo mismo que Keras.

Uso::

    python -m src.modelos.exportar_tfjs
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import keras
import numpy as np
import numpy.typing as npt
import pandas as pd

from src.config import (
    COLUMNAS_CALENDARIO,
    COLUMNAS_CONTAMINANTES,
    COLUMNAS_METEO,
    COLUMNAS_SECUENCIA,
    DIR_DOCS,
    DIR_MODELOS,
    DIR_WEB_MODELO,
    ESTACIONES,
    INICIO_TEST,
    RUTA_DATASET,
)
from src.modelos.entrenamiento import NOMBRE_METADATOS, NOMBRE_MODELO, entradas_modelo
from src.modelos.evaluacion import bandas_para_web
from src.procesamiento.etl_pipeline import cargar_dataset
from src.procesamiento.ventanas import Ventanas, ventanas_de_estacion

logger = logging.getLogger(__name__)

NOMBRE_SHARD = "group1-shard1of1.bin"
EPSILON_KERAS = 1e-7  # keras.backend.epsilon(), el mínimo que usa Normalization
EPSILON_BN = 1e-7
ESTACIONES_MUESTRA = (8, 17, 49, 58)  # tráfico, fondo sur, Retiro y El Pardo
HORAS_ANTES_DEL_PICO = 48
HORAS_MUESTRA = 120
VENTANAS_REFERENCIA = 25
FORMATO_FECHA = "%Y-%m-%d %H:%M"

Pesos = list[tuple[str, npt.NDArray[np.float32]]]


# --------------------------------------------------------------------------- #
# Traducción capa a capa
# --------------------------------------------------------------------------- #
def _copiar(config: dict[str, Any], claves: Sequence[str]) -> dict[str, Any]:
    """Copia solo las claves que entiende TF.js (tuplas a listas)."""
    return {k: (list(config[k]) if isinstance(config[k], tuple) else config[k]) for k in claves if k in config}


def _pesos_normales(capa: keras.layers.Layer) -> Pesos:
    """Pesos de una capa tal cual, con nombre ``capa/variable``."""
    return [
        (f"{capa.name}/{v.name}", np.asarray(keras.ops.convert_to_numpy(v), dtype=np.float32)) for v in capa.weights
    ]


def _traducir_input(capa: keras.layers.Layer) -> tuple[str, dict[str, Any], Pesos]:
    config = capa.get_config()
    return (
        "InputLayer",
        {"batch_input_shape": list(config["batch_shape"]), "dtype": "float32", "sparse": False, "name": capa.name},
        [],
    )


def _traducir_normalizacion(capa: keras.layers.Layer) -> tuple[str, dict[str, Any], Pesos]:
    media = np.asarray(keras.ops.convert_to_numpy(capa.mean), dtype=np.float64).reshape(-1)
    varianza = np.asarray(keras.ops.convert_to_numpy(capa.variance), dtype=np.float64).reshape(-1)
    # Keras divide por max(sqrt(var), eps); BatchNorm divide por sqrt(var' + eps_bn)
    varianza_bn = np.maximum(varianza, EPSILON_KERAS**2) - EPSILON_BN
    if np.any(varianza_bn <= 0):
        raise ValueError("Hay variables casi constantes: no se puede traducir Normalization")
    config = {"name": capa.name, "axis": -1, "momentum": 0.99, "epsilon": EPSILON_BN, "center": True, "scale": True}
    pesos: Pesos = [
        (f"{capa.name}/gamma", np.ones_like(media, dtype=np.float32)),
        (f"{capa.name}/beta", np.zeros_like(media, dtype=np.float32)),
        (f"{capa.name}/moving_mean", media.astype(np.float32)),
        (f"{capa.name}/moving_variance", varianza_bn.astype(np.float32)),
    ]
    return "BatchNormalization", config, pesos


def _traductor_simple(
    clase: str, claves: Sequence[str]
) -> Callable[[keras.layers.Layer], tuple[str, dict[str, Any], Pesos]]:
    """Fábrica de traductores para capas que se copian casi tal cual."""

    def traducir(capa: keras.layers.Layer) -> tuple[str, dict[str, Any], Pesos]:
        config = _copiar(capa.get_config(), claves)
        config["name"] = capa.name
        return clase, config, _pesos_normales(capa)

    return traducir


TRADUCTORES: dict[str, Callable[[keras.layers.Layer], tuple[str, dict[str, Any], Pesos]]] = {
    "InputLayer": _traducir_input,
    "Normalization": _traducir_normalizacion,
    "Conv1D": _traductor_simple(
        "Conv1D",
        ("filters", "kernel_size", "strides", "padding", "data_format", "dilation_rate", "activation", "use_bias"),
    ),
    "BatchNormalization": _traductor_simple("BatchNormalization", ("axis", "momentum", "epsilon", "center", "scale")),
    "Flatten": _traductor_simple("Flatten", ("data_format",)),
    "Dense": _traductor_simple("Dense", ("units", "activation", "use_bias")),
    "Dropout": _traductor_simple("Dropout", ("rate",)),
    "Concatenate": _traductor_simple("Concatenate", ("axis",)),
    "Rescaling": _traductor_simple("Rescaling", ("scale", "offset")),
}


# --------------------------------------------------------------------------- #
# Conexiones entre capas
# --------------------------------------------------------------------------- #
def _historias(argumento: Any) -> list[list[Any]]:
    """Busca recursivamente los ``keras_history`` dentro de los argumentos de un nodo."""
    if isinstance(argumento, dict):
        if argumento.get("class_name") == "__keras_tensor__":
            capa, nodo, tensor = argumento["config"]["keras_history"]
            return [[capa, nodo, tensor, {}]]
        return [h for valor in argumento.values() for h in _historias(valor)]
    if isinstance(argumento, list | tuple):
        return [h for valor in argumento for h in _historias(valor)]
    return []


def _nodos_entrada(config_capa: dict[str, Any]) -> list[list[list[Any]]]:
    """Convierte los ``inbound_nodes`` de Keras 3 al formato de Keras 2 / TF.js."""
    return [_historias(nodo.get("args", [])) for nodo in config_capa.get("inbound_nodes", [])]


def _como_lista_de_salidas(valor: list[Any]) -> list[list[Any]]:
    """Keras 3 escribe una sola salida como ``[nombre, 0, 0]`` en vez de ``[[...]]``."""
    return [valor] if valor and isinstance(valor[0], str) else valor


def topologia_y_pesos(modelo: keras.Model) -> tuple[dict[str, Any], Pesos]:
    """Topología en formato TF.js y lista ordenada de pesos.

    Raises:
        ValueError: Si el modelo usa una capa sin traductor.
    """
    config_modelo = modelo.get_config()
    capas_tfjs: list[dict[str, Any]] = []
    pesos: Pesos = []
    for config_capa in config_modelo["layers"]:
        capa = modelo.get_layer(config_capa["name"])
        clase = type(capa).__name__
        if clase not in TRADUCTORES:
            raise ValueError(f"La capa {clase} no está soportada por el exportador")
        clase_tfjs, config_tfjs, pesos_capa = TRADUCTORES[clase](capa)
        capas_tfjs.append(
            {
                "class_name": clase_tfjs,
                "config": config_tfjs,
                "name": capa.name,
                "inbound_nodes": _nodos_entrada(config_capa),
            }
        )
        pesos.extend(pesos_capa)
    topologia = {
        "class_name": "Model",
        "config": {
            "name": modelo.name,
            "layers": capas_tfjs,
            "input_layers": _como_lista_de_salidas(config_modelo["input_layers"]),
            "output_layers": _como_lista_de_salidas(config_modelo["output_layers"]),
        },
        "keras_version": keras.__version__,
        "backend": "tensorflow",
    }
    return topologia, pesos


def exportar_modelo(modelo: keras.Model, dir_salida: Path) -> Path:
    """Escribe ``model.json`` y ``group1-shard1of1.bin`` en ``dir_salida``.

    Returns:
        Ruta del ``model.json``.
    """
    topologia, pesos = topologia_y_pesos(modelo)
    dir_salida.mkdir(parents=True, exist_ok=True)
    binario = b"".join(np.ascontiguousarray(valor, dtype="<f4").tobytes() for _, valor in pesos)
    (dir_salida / NOMBRE_SHARD).write_bytes(binario)
    manifiesto = [
        {
            "paths": [NOMBRE_SHARD],
            "weights": [{"name": nombre, "shape": list(valor.shape), "dtype": "float32"} for nombre, valor in pesos],
        }
    ]
    documento = {
        "format": "layers-model",
        "generatedBy": f"keras v{keras.__version__}",
        "convertedBy": "aire_madrid_ia/src/modelos/exportar_tfjs.py",
        "modelTopology": topologia,
        "weightsManifest": manifiesto,
    }
    ruta = dir_salida / "model.json"
    ruta.write_text(json.dumps(documento), encoding="utf-8")
    logger.info("Modelo TF.js: %d tensores de pesos, %.1f KB", len(pesos), len(binario) / 1024)
    return ruta


# --------------------------------------------------------------------------- #
# Recursos para la web: metadatos, muestra real y referencia
# --------------------------------------------------------------------------- #
COLUMNAS_CRUDAS = [*COLUMNAS_CONTAMINANTES, *COLUMNAS_METEO]


def tramo_con_pico(tabla: pd.DataFrame, horas: int = HORAS_MUESTRA, margen: int = HORAS_ANTES_DEL_PICO) -> pd.DataFrame:
    """Tramo continuo y sin huecos de una estación que contiene su pico de NO2.

    Args:
        tabla: Filas de una estación (una por hora, ordenadas).
        horas: Longitud del tramo.
        margen: Horas que se dejan antes del pico.
    """
    completas = tabla.dropna(subset=COLUMNAS_CRUDAS).reset_index(drop=True)
    for posicion in completas["no2"].to_numpy().argsort()[::-1]:
        inicio = max(0, int(posicion) - margen)
        tramo = completas.iloc[inicio : inicio + horas]
        consecutivas = tramo["fecha_hora"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
        if len(tramo) == horas and consecutivas:
            return tramo.reset_index(drop=True)
    raise ValueError("No hay ningún tramo continuo del tamaño pedido")


def filas_crudas(tramo: pd.DataFrame) -> list[dict[str, Any]]:
    """Filas en el formato del CSV que acepta la web."""
    salida = tramo.loc[:, ["fecha_hora", *COLUMNAS_CRUDAS]].copy()
    salida["fecha_hora"] = salida["fecha_hora"].dt.strftime(FORMATO_FECHA)
    salida[COLUMNAS_CRUDAS] = salida[COLUMNAS_CRUDAS].astype(float).round(2)
    return [{str(clave): valor for clave, valor in fila.items()} for fila in salida.to_dict(orient="records")]


def tramos_de_muestra(dataset: pd.DataFrame, estaciones: Sequence[int] = ESTACIONES_MUESTRA) -> dict[int, pd.DataFrame]:
    """Un tramo real por estación, sacado del periodo de TEST (datos que el modelo no vio)."""
    test = dataset.loc[dataset["fecha_hora"] >= pd.Timestamp(INICIO_TEST)]
    return {
        int(codigo): tramo_con_pico(test.loc[test["estacion"] == codigo].sort_values("fecha_hora"))
        for codigo in estaciones
    }


def muestra_web(tramos: dict[int, pd.DataFrame]) -> list[dict[str, Any]]:
    """Tramos en el formato de ``web/modelo/muestra.json``."""
    return [
        {
            "estacion": codigo,
            "nombre": str(tramo["nombre"].iloc[0]),
            "tipo": str(tramo["tipo"].iloc[0]),
            "filas": filas_crudas(tramo),
        }
        for codigo, tramo in tramos.items()
    ]


def referencia_keras(
    modelo: keras.Model,
    tramo: pd.DataFrame,
    estacion: int,
    config: dict[str, Any],
    estaciones: Sequence[int] = ESTACIONES,
    n: int = VENTANAS_REFERENCIA,
) -> dict[str, Any]:
    """Entradas y salidas de Keras para comparar con TF.js en Node."""
    ventanas: Ventanas = ventanas_de_estacion(tramo, estacion, config["ventana"], config["horizonte"], estaciones)
    primeras = ventanas.filtrar(np.arange(len(ventanas)) < n)
    prediccion = modelo.predict(entradas_modelo(primeras), verbose=0)
    return {
        "estacion": estacion,
        "filas": filas_crudas(tramo),
        "secuencia": primeras.secuencia.tolist(),
        "contexto": primeras.contexto.tolist(),
        "prediccion_keras": prediccion.tolist(),
    }


def metadatos_web(metadatos_entrenamiento: dict[str, Any], dataset: pd.DataFrame) -> dict[str, Any]:
    """Todo lo que la web necesita saber del modelo."""
    fichas = dataset.drop_duplicates("estacion").sort_values("estacion")
    estaciones = [
        {"codigo": int(cast(int, f.estacion)), "nombre": str(f.nombre), "tipo": str(f.tipo)}
        for f in fichas.itertuples()
    ]
    config = metadatos_entrenamiento["config"]
    return {
        "ventana": config["ventana"],
        "horizonte": config["horizonte"],
        "columnas_csv": ["fecha_hora", *COLUMNAS_CRUDAS],
        "columnas_secuencia": list(COLUMNAS_SECUENCIA),
        "columnas_calendario": list(COLUMNAS_CALENDARIO),
        "estaciones": estaciones,
        "bandas_ica": bandas_para_web(),
        "metricas_test": metadatos_entrenamiento["test"],
        "fuentes": {
            "contaminacion": "Ayuntamiento de Madrid, datos.madrid.es (CC BY 4.0)",
            "meteorologia": "Open-Meteo Historical Weather API, reanálisis ERA5 (CC BY 4.0)",
        },
    }


def exportar_todo(
    ruta_modelo: Path = DIR_MODELOS / NOMBRE_MODELO,
    ruta_metadatos: Path = DIR_MODELOS / NOMBRE_METADATOS,
    ruta_dataset: Path = RUTA_DATASET,
    dir_web: Path = DIR_WEB_MODELO,
    dir_docs: Path = DIR_DOCS,
    estaciones_muestra: Sequence[int] = ESTACIONES_MUESTRA,
) -> dict[str, Path]:
    """Exporta el modelo y los recursos de la web."""
    modelo = keras.models.load_model(ruta_modelo)
    metadatos = json.loads(ruta_metadatos.read_text(encoding="utf-8"))
    dataset = cargar_dataset(ruta_dataset, metadatos["estaciones"])
    rutas = {"modelo": exportar_modelo(modelo, dir_web)}

    tramos = tramos_de_muestra(dataset, estaciones_muestra)
    rutas["muestra"] = dir_web / "muestra.json"
    rutas["muestra"].write_text(json.dumps(muestra_web(tramos), ensure_ascii=False), encoding="utf-8")
    rutas["metadata"] = dir_web / "metadata.json"
    rutas["metadata"].write_text(
        json.dumps(metadatos_web(metadatos, dataset), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    codigo, tramo = next(iter(tramos.items()))
    referencia = referencia_keras(modelo, tramo, codigo, metadatos["config"], metadatos["estaciones"])
    rutas["referencia"] = dir_docs / "verificacion" / "referencia_keras.json"
    rutas["referencia"].parent.mkdir(parents=True, exist_ok=True)
    rutas["referencia"].write_text(json.dumps(referencia), encoding="utf-8")
    return rutas


def main(argv: Sequence[str] | None = None) -> None:
    """Punto de entrada de la línea de comandos."""
    parser = argparse.ArgumentParser(description="Exporta el modelo Keras a TensorFlow.js.")
    parser.add_argument("--modelo", type=Path, default=DIR_MODELOS / NOMBRE_MODELO)
    parser.add_argument("--salida", type=Path, default=DIR_WEB_MODELO)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for nombre, ruta in exportar_todo(ruta_modelo=args.modelo, dir_web=args.salida).items():
        logger.info("%s -> %s", nombre, ruta)


if __name__ == "__main__":  # pragma: no cover
    main()

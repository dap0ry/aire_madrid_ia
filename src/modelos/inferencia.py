"""Inferencia en Python: predicción a partir de un CSV y monitor en streaming.

Es el equivalente en servidor de lo que hace la web, útil para la demo de
"pruebas de resistencia": si el CSV trae un dato imposible, Pydantic lo para
antes de llegar al modelo.

Uso::

    python -m src.modelos.inferencia --csv docs/ejemplos/lecturas_validas.csv --estacion 8
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime, timedelta
from pathlib import Path

import keras
import numpy as np

from src.config import COLUMNAS_SECUENCIA, DIR_MODELOS
from src.ingesta.esquemas import LecturaHoraria
from src.modelos.entrenamiento import NOMBRE_METADATOS, NOMBRE_MODELO
from src.modelos.evaluacion import categoria_ica, nombres_categoria
from src.procesamiento.caracteristicas import codificar_viento, matriz_contexto
from src.procesamiento.ventanas import ventanas_deslizantes

UNA_HORA = timedelta(hours=1)
CODIGO_DATOS_INVALIDOS = 2


def comprobar_consecutivas(lecturas: Sequence[LecturaHoraria]) -> None:
    """Las lecturas deben ir de hora en hora, sin huecos ni repeticiones.

    Raises:
        ValueError: Indicando la primera posición que rompe la secuencia.
    """
    for i in range(1, len(lecturas)):
        if lecturas[i].fecha_hora - lecturas[i - 1].fecha_hora != UNA_HORA:
            raise ValueError(f"La lectura {i + 1} ({lecturas[i].fecha_hora}) no es la hora siguiente a la anterior")


def matriz_secuencia(lecturas: Sequence[LecturaHoraria]) -> np.ndarray:
    """Lecturas -> matriz ``(V, F)`` en el orden de ``COLUMNAS_SECUENCIA``."""
    seno, coseno = codificar_viento([lec.viento_dir for lec in lecturas])
    derivadas = {"viento_sin": seno, "viento_cos": coseno}
    columnas = [
        derivadas[c] if c in derivadas else np.array([getattr(lec, c) for lec in lecturas], dtype=np.float32)
        for c in COLUMNAS_SECUENCIA
    ]
    return np.column_stack(columnas).astype(np.float32)


class PredictorNO2:
    """Envuelve el modelo entrenado para predecir desde lecturas validadas.

    Args:
        modelo: Modelo Keras ya cargado.
        estaciones: Orden de estaciones con el que se entrenó (one-hot).
        ventana: Horas de historia que necesita el modelo.
    """

    def __init__(self, modelo: keras.Model, estaciones: Sequence[int], ventana: int) -> None:
        self.modelo = modelo
        self.estaciones = list(estaciones)
        self.ventana = ventana

    @classmethod
    def cargar(cls, dir_modelos: Path = DIR_MODELOS) -> PredictorNO2:
        """Carga el ``.keras`` y los metadatos guardados al entrenar."""
        metadatos = json.loads((dir_modelos / NOMBRE_METADATOS).read_text(encoding="utf-8"))
        modelo = keras.models.load_model(dir_modelos / NOMBRE_MODELO)
        return cls(modelo, metadatos["estaciones"], metadatos["config"]["ventana"])

    def predecir(self, lecturas: Sequence[LecturaHoraria], estacion: int) -> list[float]:
        """NO2 previsto (µg/m3) para las próximas horas.

        Args:
            lecturas: Al menos ``ventana`` lecturas consecutivas (se usan las últimas).
            estacion: Código corto de la estación.

        Raises:
            ValueError: Si faltan horas, no son consecutivas o la estación no existe.
        """
        if len(lecturas) < self.ventana:
            raise ValueError(f"Hacen falta {self.ventana} lecturas y hay {len(lecturas)}")
        ultimas = list(lecturas)[-self.ventana :]
        comprobar_consecutivas(ultimas)
        secuencia = matriz_secuencia(ultimas)[np.newaxis]  # (1, V, F)
        contexto = matriz_contexto([np.datetime64(ultimas[-1].fecha_hora)], estacion, self.estaciones)  # (1, C)
        salida = self.modelo.predict({"secuencia": secuencia, "contexto": contexto}, verbose=0)
        return [float(v) for v in salida[0]]

    def monitorizar(self, flujo: Iterable[LecturaHoraria], estacion: int) -> Iterator[tuple[datetime, list[float]]]:
        """Predicción continua: cada lectura nueva desplaza la ventana una hora."""
        for ventana in ventanas_deslizantes(flujo, self.ventana):
            yield ventana[-1].fecha_hora, self.predecir(ventana, estacion)


def leer_lecturas_csv(ruta: Path) -> list[LecturaHoraria]:
    """Lee un CSV (separado por comas) y valida cada fila con Pydantic."""
    with ruta.open(encoding="utf-8-sig", newline="") as fichero:
        return [LecturaHoraria.model_validate(fila) for fila in csv.DictReader(fichero)]


def formatear_prediccion(prediccion: Sequence[float]) -> list[str]:
    """Líneas legibles con valor y categoría del ICA."""
    categorias = nombres_categoria(categoria_ica(prediccion))
    return [f"+{h} h: {v:6.1f} µg/m3  ({c})" for h, (v, c) in enumerate(zip(prediccion, categorias, strict=True), 1)]


def main(argv: Sequence[str] | None = None, predictor: PredictorNO2 | None = None) -> None:
    """Punto de entrada: valida el CSV y muestra la predicción."""
    parser = argparse.ArgumentParser(description="Predice el NO2 de las próximas horas a partir de un CSV.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--estacion", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        lecturas = leer_lecturas_csv(args.csv)
        modelo = predictor or PredictorNO2.cargar()
        prediccion = modelo.predecir(lecturas, args.estacion)
    except ValueError as error:  # ValidationError de Pydantic hereda de ValueError
        print(f"Datos no válidos, no se ejecuta el modelo:\n{error}", file=sys.stderr)
        raise SystemExit(CODIGO_DATOS_INVALIDOS) from error
    print(f"Estación {args.estacion}, última hora {lecturas[-1].fecha_hora:%Y-%m-%d %H:%M}")
    print("\n".join(formatear_prediccion(prediccion)))


if __name__ == "__main__":  # pragma: no cover
    main()

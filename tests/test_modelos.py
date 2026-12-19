"""Tests del modelo: formas, valores finitos, determinismo, entrenamiento,
evaluación, exportación a TF.js e inferencia."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from pydantic import ValidationError

from src.config import COLUMNAS_CALENDARIO, COLUMNAS_SECUENCIA
from src.ingesta.esquemas import ConfigEntrenamiento, LecturaHoraria
from src.modelos import entrenamiento, inferencia
from src.modelos.arquitectura import EstadisticasNormalizacion, compilar_modelo, construir_modelo, fijar_semillas
from src.modelos.entrenamiento import crear_callbacks, guardar_curvas, guardar_modelo, leer_config, ruta_relativa
from src.modelos.evaluacion import (
    bandas_para_web,
    categoria_ica,
    informe_comparado,
    metricas_por_horizonte,
    nombres_categoria,
)
from src.modelos.exportar_tfjs import (
    NOMBRE_SHARD,
    _como_lista_de_salidas,
    _historias,
    exportar_modelo,
    exportar_todo,
    topologia_y_pesos,
    tramo_con_pico,
)
from src.modelos.inferencia import PredictorNO2, comprobar_consecutivas, leer_lecturas_csv
from tests.conftest import ESTACIONES_PRUEBA, crear_dataset_prueba

N_VARIABLES = len(COLUMNAS_SECUENCIA)
N_CONTEXTO = len(COLUMNAS_CALENDARIO) + len(ESTACIONES_PRUEBA)


def entradas_aleatorias(lote: int, ventana: int = 8, semilla: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(semilla)
    return {
        "secuencia": rng.normal(size=(lote, ventana, N_VARIABLES)).astype(np.float32),
        "contexto": rng.normal(size=(lote, N_CONTEXTO)).astype(np.float32),
    }


# --------------------------------------------------------------------------- #
# Arquitectura: formas, NaN/Inf y determinismo
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lote", [1, 16], ids=["lote_1", "lote_16"])
def test_forma_de_salida(modelo_pequeno: keras.Model, lote: int) -> None:
    # Arrange
    entradas = entradas_aleatorias(lote)
    # Act
    salida = modelo_pequeno(entradas, training=False)
    # Assert
    assert tuple(salida.shape) == (lote, 3)


def test_salida_sin_nan_ni_inf(modelo_pequeno: keras.Model) -> None:
    entradas = entradas_aleatorias(32)
    entradas["secuencia"][0] *= 1e4  # valores extremos
    salida = modelo_pequeno(entradas, training=False)
    assert bool(tf.reduce_all(tf.math.is_finite(salida)))
    assert np.isfinite(np.asarray(salida)).all()


def test_entradas_de_la_red(modelo_pequeno: keras.Model) -> None:
    formas = {t.name: tuple(t.shape) for t in modelo_pequeno.inputs}
    assert formas == {"secuencia": (None, 8, N_VARIABLES), "contexto": (None, N_CONTEXTO)}
    capas = {type(c).__name__ for c in modelo_pequeno.layers}
    assert {"Normalization", "Conv1D", "BatchNormalization", "Dropout", "Rescaling", "Concatenate"} <= capas


def _construir_con_semilla(semilla: int) -> keras.Model:
    fijar_semillas(semilla)
    estadisticas = EstadisticasNormalizacion(
        np.zeros(N_VARIABLES, np.float32), np.ones(N_VARIABLES, np.float32), 0.0, 1.0
    )
    return construir_modelo((8, N_VARIABLES), N_CONTEXTO, 3, estadisticas)


def test_determinismo_con_semilla() -> None:
    entradas = entradas_aleatorias(4)
    a = np.asarray(_construir_con_semilla(7)(entradas, training=False))
    b = np.asarray(_construir_con_semilla(7)(entradas, training=False))
    c = np.asarray(_construir_con_semilla(8)(entradas, training=False))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_rescaling_devuelve_microgramos() -> None:
    # Con todos los pesos de la última capa a 0, la salida debe ser la media del objetivo
    estadisticas = EstadisticasNormalizacion(
        np.zeros(N_VARIABLES, np.float32), np.ones(N_VARIABLES, np.float32), 42.0, 10.0
    )
    modelo = construir_modelo((8, N_VARIABLES), N_CONTEXTO, 3, estadisticas)
    capa = modelo.get_layer("salida_estandarizada")
    capa.set_weights([np.zeros_like(w) for w in capa.get_weights()])
    np.testing.assert_allclose(np.asarray(modelo(entradas_aleatorias(2), training=False)), 42.0)


def test_estadisticas_desde_datos() -> None:
    secuencia = np.ones((10, 8, N_VARIABLES), dtype=np.float32)  # varianza 0 en todo
    objetivo = np.full((10, 3), 5.0, dtype=np.float32)
    estadisticas = EstadisticasNormalizacion.desde_datos(secuencia, objetivo)
    assert estadisticas.media.shape == (N_VARIABLES,)
    assert (estadisticas.varianza > 0).all()  # nunca se divide por cero
    assert estadisticas.media_objetivo == pytest.approx(5.0)


# --------------------------------------------------------------------------- #
# Entrenamiento
# --------------------------------------------------------------------------- #
def test_callbacks_de_produccion(tmp_path: Path) -> None:
    tipos = {type(c).__name__ for c in crear_callbacks(tmp_path, paciencia=4)}
    assert {"EarlyStopping", "ModelCheckpoint", "ReduceLROnPlateau"} <= tipos


def test_el_entrenamiento_reduce_la_perdida(modelo_pequeno: keras.Model) -> None:
    # Arrange: objetivo aprendible (depende linealmente de la entrada)
    entradas = entradas_aleatorias(256, semilla=3)
    objetivo = 30 + 10 * entradas["secuencia"][:, -1, :3]
    compilar_modelo(modelo_pequeno, 1e-2)
    # Act
    historial = modelo_pequeno.fit(entradas, objetivo, epochs=8, batch_size=32, verbose=0)
    # Assert
    perdidas = historial.history["loss"]
    assert perdidas[-1] < perdidas[0]
    assert all(np.isfinite(perdidas))


def test_entrenamiento_completo(entrenamiento_rapido: dict[str, Any]) -> None:
    metadatos = entrenamiento_rapido["metadatos"]
    dir_modelos: Path = entrenamiento_rapido["dir_modelos"]
    assert (dir_modelos / "modelo_no2.keras").exists()
    assert (dir_modelos / "modelo_no2.weights.h5").exists()
    assert (dir_modelos / "mejor_modelo.keras").exists()
    assert (entrenamiento_rapido["dir_docs"] / "curvas.png").exists()
    assert metadatos["ventanas"]["train"] > 0 and metadatos["ventanas"]["test"] > 0
    assert len(metadatos["test"]["modelo"]["mae"]) == entrenamiento_rapido["config"].horizonte


def test_guardar_y_cargar_da_las_mismas_predicciones(modelo_pequeno: keras.Model, tmp_path: Path) -> None:
    rutas = guardar_modelo(modelo_pequeno, tmp_path)
    cargado = keras.models.load_model(rutas["modelo"])
    entradas = entradas_aleatorias(5)
    np.testing.assert_allclose(
        np.asarray(cargado(entradas, training=False)), np.asarray(modelo_pequeno(entradas, training=False)), rtol=1e-5
    )


@pytest.mark.parametrize(
    ("relativa", "esperada"),
    [("modelos/modelo_no2.keras", "modelos/modelo_no2.keras"), (None, "fuera.keras")],
    ids=["dentro_de_la_raiz", "fuera_de_la_raiz"],
)
def test_ruta_relativa_no_deja_rutas_absolutas(tmp_path: Path, relativa: str | None, esperada: str) -> None:
    # Arrange
    raiz = tmp_path / "proyecto"
    ruta = raiz / relativa if relativa else tmp_path / "otra" / "fuera.keras"
    # Act
    resultado = ruta_relativa(ruta, raiz)
    # Assert
    assert resultado == esperada
    assert not Path(resultado).is_absolute()


def test_guardar_curvas(tmp_path: Path) -> None:
    historial = {
        "loss": [3.0, 2.0, 2.5],
        "val_loss": [3.5, 2.2, 2.6],
        "mae": [1.0, 0.8, 0.9],
        "val_mae": [1.1, 0.9, 1.0],
    }
    assert guardar_curvas(historial, tmp_path / "c.png").stat().st_size > 0


def test_leer_config_y_errores(monkeypatch: pytest.MonkeyPatch) -> None:
    assert leer_config(["--epocas", "3", "--dropout", "0.1"]).epocas == 3
    with pytest.raises(ValidationError):
        leer_config(["--epocas", "0"])
    with pytest.raises(SystemExit) as salida:
        entrenamiento.main(["--ventana", "3"])
    assert salida.value.code == 2

    usadas: list[ConfigEntrenamiento] = []
    monkeypatch.setattr(
        entrenamiento, "ejecutar_entrenamiento", lambda c: usadas.append(c) or {"test": {"modelo": {"mae": [1.0]}}}
    )
    entrenamiento.main(["--epocas", "2"])
    assert usadas[0].epocas == 2


# --------------------------------------------------------------------------- #
# Evaluación e Índice de Calidad del Aire
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("no2", "categoria"),
    [
        (0, 0),
        (40, 0),
        (40.5, 1),
        (90, 1),
        (91, 2),
        (120, 2),
        (121, 3),
        (230, 3),
        (231, 4),
        (340, 4),
        (341, 5),
        (1000, 5),
    ],
)
def test_categoria_ica_en_los_limites(no2: float, categoria: int) -> None:
    assert int(categoria_ica(no2)) == categoria


def test_nombres_y_bandas() -> None:
    assert nombres_categoria([0, 5]) == ["Buena", "Extremadamente desfavorable"]
    assert bandas_para_web()[2] == {"hasta": 120.0, "nombre": "Regular"}


def test_metricas_y_comparacion() -> None:
    real = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    perfecta = real.copy()
    mala = real + 10
    informe = informe_comparado(real, perfecta, mala)
    assert informe["modelo"]["mae"] == [0.0, 0.0]
    assert informe["persistencia"]["mae"] == [10.0, 10.0]
    assert informe["mejora_mae_pct"] == [100.0, 100.0]
    with pytest.raises(ValueError):
        metricas_por_horizonte(real, real[:, :1])
    with pytest.raises(ValueError):
        metricas_por_horizonte(real[:0], real[:0])


# --------------------------------------------------------------------------- #
# Exportación a TensorFlow.js
# --------------------------------------------------------------------------- #
def test_topologia_y_pesos(modelo_pequeno: keras.Model) -> None:
    topologia, pesos = topologia_y_pesos(modelo_pequeno)
    clases = [c["class_name"] for c in topologia["config"]["layers"]]
    assert "Normalization" not in clases  # TF.js no la tiene: se traduce
    assert clases.count("BatchNormalization") == 3
    assert topologia["config"]["output_layers"] == [["no2_ugm3", 0, 0]]
    nombres = [n for n, _ in pesos]
    assert len(nombres) == len(set(nombres))
    concatenar = next(c for c in topologia["config"]["layers"] if c["class_name"] == "Concatenate")
    assert len(concatenar["inbound_nodes"][0]) == 2  # dos ramas de entrada


def test_normalizacion_traducida_es_equivalente(modelo_pequeno: keras.Model) -> None:
    # Arrange
    _, pesos = topologia_y_pesos(modelo_pequeno)
    p = dict(pesos)
    x = entradas_aleatorias(3)["secuencia"]
    # Act: lo que haría la BatchNormalization de TF.js
    bn = (x - p["normalizacion/moving_mean"]) / np.sqrt(p["normalizacion/moving_variance"] + 1e-7)
    bn = bn * p["normalizacion/gamma"] + p["normalizacion/beta"]
    # Assert: igual que la capa Normalization de Keras
    keras_norm = np.asarray(modelo_pequeno.get_layer("normalizacion")(x))
    np.testing.assert_allclose(bn, keras_norm, rtol=1e-5, atol=1e-5)


def test_exportar_modelo_escribe_json_y_binario(modelo_pequeno: keras.Model, tmp_path: Path) -> None:
    ruta = exportar_modelo(modelo_pequeno, tmp_path)
    documento = json.loads(ruta.read_text(encoding="utf-8"))
    pesos = documento["weightsManifest"][0]["weights"]
    floats = sum(int(np.prod(w["shape"])) for w in pesos)
    assert documento["format"] == "layers-model"
    assert (tmp_path / NOMBRE_SHARD).stat().st_size == 4 * floats


def test_capa_no_soportada() -> None:
    entrada = keras.Input(shape=(4,))
    modelo = keras.Model(entrada, keras.layers.LayerNormalization()(entrada))
    with pytest.raises(ValueError, match="no está soportada"):
        topologia_y_pesos(modelo)


def test_utilidades_de_nodos() -> None:
    tensor = {"class_name": "__keras_tensor__", "config": {"keras_history": ["a", 0, 0]}}
    assert _historias([[tensor, tensor]]) == [["a", 0, 0, {}], ["a", 0, 0, {}]]
    assert _historias({"x": 1}) == []
    assert _como_lista_de_salidas(["a", 0, 0]) == [["a", 0, 0]]
    assert _como_lista_de_salidas([["a", 0, 0]]) == [["a", 0, 0]]


def test_tramo_con_pico_sin_hueco_suficiente() -> None:
    tabla = crear_dataset_prueba("2024-07-01", "2024-07-03", (8,))
    assert len(tramo_con_pico(tabla, horas=24, margen=6)) == 24
    with pytest.raises(ValueError):
        tramo_con_pico(tabla, horas=500)


def test_exportar_todo(entrenamiento_rapido: dict[str, Any], ruta_parquet_sesion: Path, tmp_path: Path) -> None:
    # Act
    rutas = exportar_todo(
        ruta_modelo=entrenamiento_rapido["dir_modelos"] / "modelo_no2.keras",
        ruta_metadatos=entrenamiento_rapido["dir_modelos"] / "metadatos_entrenamiento.json",
        ruta_dataset=ruta_parquet_sesion,
        dir_web=tmp_path / "web",
        dir_docs=tmp_path / "docs",
        estaciones_muestra=ESTACIONES_PRUEBA,
    )
    # Assert
    metadata = json.loads(rutas["metadata"].read_text(encoding="utf-8"))
    muestra = json.loads(rutas["muestra"].read_text(encoding="utf-8"))
    referencia = json.loads(rutas["referencia"].read_text(encoding="utf-8"))
    assert metadata["ventana"] == 24 and len(metadata["estaciones"]) == 2
    assert [m["estacion"] for m in muestra] == list(ESTACIONES_PRUEBA)
    assert all(m["filas"][0]["fecha_hora"] >= "2024-07-01" for m in muestra)  # solo datos de test
    assert np.isfinite(np.array(referencia["prediccion_keras"])).all()


# --------------------------------------------------------------------------- #
# Inferencia en Python (monitor con deque)
# --------------------------------------------------------------------------- #
def lecturas_desde(tabla: pd.DataFrame) -> list[LecturaHoraria]:
    columnas = [
        "fecha_hora",
        "no2",
        "no",
        "o3",
        "temperatura",
        "humedad",
        "precipitacion",
        "presion",
        "viento_vel",
        "viento_dir",
        "radiacion",
    ]
    return [LecturaHoraria.model_validate(f) for f in tabla[columnas].to_dict(orient="records")]


@pytest.fixture(scope="module")
def predictor(entrenamiento_rapido: dict[str, Any]) -> PredictorNO2:
    return PredictorNO2.cargar(entrenamiento_rapido["dir_modelos"])


@pytest.fixture(scope="module")
def lecturas() -> list[LecturaHoraria]:
    return lecturas_desde(crear_dataset_prueba("2024-07-01", "2024-07-03", (8,)))


def test_predictor_y_monitor(predictor: PredictorNO2, lecturas: list[LecturaHoraria]) -> None:
    prediccion = predictor.predecir(lecturas[:24], 8)
    assert len(prediccion) == 3 and np.isfinite(prediccion).all()
    resultados = list(predictor.monitorizar(lecturas[:26], 8))
    assert len(resultados) == 3  # 26 lecturas -> 3 ventanas de 24
    assert resultados[0][1] == pytest.approx(prediccion, rel=1e-5)


def test_predictor_rechaza_entradas_malas(predictor: PredictorNO2, lecturas: list[LecturaHoraria]) -> None:
    with pytest.raises(ValueError, match="Hacen falta"):
        predictor.predecir(lecturas[:10], 8)
    with pytest.raises(ValueError, match="no es la hora siguiente"):
        comprobar_consecutivas([lecturas[0], lecturas[2]])
    with pytest.raises(ValueError, match="desconocida"):
        predictor.predecir(lecturas[:24], 99)


def test_cli_inferencia(
    predictor: PredictorNO2, lecturas: list[LecturaHoraria], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange: CSV válido y otro con una humedad imposible
    tabla = pd.DataFrame([lec.model_dump() for lec in lecturas[:24]])
    valido, invalido = tmp_path / "ok.csv", tmp_path / "mal.csv"
    tabla.to_csv(valido, index=False)
    tabla.assign(humedad=[140.0] + [50.0] * 23).to_csv(invalido, index=False)
    # Act + Assert
    assert len(leer_lecturas_csv(valido)) == 24
    inferencia.main(["--csv", str(valido), "--estacion", "8"], predictor=predictor)
    assert "+3 h" in capsys.readouterr().out
    with pytest.raises(SystemExit) as salida:
        inferencia.main(["--csv", str(invalido), "--estacion", "8"], predictor=predictor)
    assert salida.value.code == 2
    assert "humedad" in capsys.readouterr().err


def test_main_exportar(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.modelos import exportar_tfjs

    recibido: dict[str, Path] = {}

    def falso(ruta_modelo: Path, dir_web: Path) -> dict[str, Path]:
        recibido.update(modelo=ruta_modelo, web=dir_web)
        return {"modelo": dir_web / "model.json"}

    monkeypatch.setattr(exportar_tfjs, "exportar_todo", falso)
    exportar_tfjs.main(["--modelo", str(tmp_path / "m.keras"), "--salida", str(tmp_path)])
    assert recibido == {"modelo": tmp_path / "m.keras", "web": tmp_path}

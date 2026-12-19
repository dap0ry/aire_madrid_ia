"""Tests del ETL, del análisis con NumPy y de la creación de ventanas."""

from __future__ import annotations

import json
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import COLUMNAS_CALENDARIO, COLUMNAS_SECUENCIA, ESTACIONES
from src.ingesta.esquemas import MeteoEstacion
from src.procesamiento import etl_pipeline
from src.procesamiento.analisis import autovalores_correlacion, estandarizar, pca_svd, resumen_pca
from src.procesamiento.caracteristicas import codificar_viento, matriz_calendario, one_hot_estacion
from src.procesamiento.etl_pipeline import (
    a_formato_ancho,
    cargar_dataset,
    completar_rejilla,
    construir_dataset,
    ejecutar_etl,
    expandir_horas,
    imputar_huecos,
    iterar_filas_zip,
    leer_meteo,
    perfil_horario,
    resumen_estaciones,
    tabla_larga,
    tabla_meteo,
    unir_fuentes,
    validar_filas,
)
from src.procesamiento.ventanas import (
    construir_ventanas,
    particion_temporal,
    prediccion_persistencia,
    ventanas_de_estacion,
    ventanas_deslizantes,
)
from tests.conftest import ESTACIONES_PRUEBA, crear_dataset_prueba, respuesta_meteo, zip_madrid


# --------------------------------------------------------------------------- #
# Lectura, validación y formato largo
# --------------------------------------------------------------------------- #
def test_iterar_filas_zip_es_un_generador(tmp_path: Path, filas_madrid: list[dict[str, str]]) -> None:
    # Arrange
    ruta = tmp_path / "datos.zip"
    ruta.write_bytes(zip_madrid(filas_madrid))
    # Act
    filas = iterar_filas_zip(ruta)
    # Assert
    assert isinstance(filas, types.GeneratorType)
    assert len(list(filas)) == len(filas_madrid)  # el .txt del ZIP se ignora


def test_validar_filas_cuenta_incidencias(filas_madrid: list[dict[str, str]]) -> None:
    # Arrange
    rota = dict(filas_madrid[0], V01="X")
    contador: Counter[str] = Counter()
    # Act
    validos = list(validar_filas([*filas_madrid, rota], {8, 16}, {7, 8, 14}, contador))
    # Assert
    assert len(validos) == 18
    assert contador["filas_fuera_de_alcance"] == 1
    assert contador["filas_rechazadas_pydantic"] == 1
    assert contador["horas_flag_N"] == 1


def test_expandir_horas_y_tabla_larga(filas_madrid: list[dict[str, str]]) -> None:
    registros = list(validar_filas(filas_madrid, {8}, {8}, Counter()))
    larga = tabla_larga(expandir_horas(registros))
    assert len(larga) == 3 * 24
    assert larga["fecha_hora"].min() == pd.Timestamp("2024-01-01 00:00")  # H01 -> 00:00
    assert larga["fecha_hora"].max() == pd.Timestamp("2024-01-03 23:00")  # H24 -> 23:00
    hora_n = larga.loc[larga["fecha_hora"] == pd.Timestamp("2024-01-02 05:00"), "valor"]
    assert hora_n.isna().all()  # flag N -> NaN


def test_tabla_larga_vacia_lanza_error() -> None:
    with pytest.raises(ValueError, match="No hay lecturas"):
        tabla_larga(iter([]))


def test_formato_ancho_recorta_negativos_y_renombra(filas_madrid: list[dict[str, str]]) -> None:
    registros = validar_filas(filas_madrid, {8, 16}, {7, 8, 14}, Counter())
    ancha = a_formato_ancho(tabla_larga(expandir_horas(registros)))
    assert {"no", "no2", "o3"} <= set(ancha.columns)
    assert (ancha[["no", "no2", "o3"]].min() >= 0).all()


def test_completar_rejilla_hace_explicitos_los_huecos() -> None:
    datos = pd.DataFrame(
        {"estacion": [8, 8], "fecha_hora": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 03:00"]), "no2": [1.0, 4.0]}
    )
    rejilla = completar_rejilla(datos, [8, 16])
    assert len(rejilla) == 2 * 4
    assert rejilla["no2"].isna().sum() == 6


# --------------------------------------------------------------------------- #
# Imputación (casos frontera)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("hueco", "se_rellena"),
    [(1, True), (3, True), (4, False)],
    ids=["hueco_1h", "hueco_3h_limite", "hueco_4h"],
)
def test_imputar_huecos_respeta_el_limite(hueco: int, se_rellena: bool) -> None:
    # Arrange
    valores = [10.0] * 3 + [np.nan] * hueco + [20.0] * 3
    datos = pd.DataFrame(
        {"estacion": 8, "fecha_hora": pd.date_range("2024-01-01", periods=len(valores), freq="h"), "no2": valores}
    )
    original = datos.copy()
    # Act
    imputado = imputar_huecos(datos, ["no2"], limite=3)
    # Assert
    assert imputado["no2"].notna().all() == se_rellena
    pd.testing.assert_frame_equal(datos, original)  # no muta la entrada


def test_imputar_no_extrapola_en_los_bordes() -> None:
    datos = pd.DataFrame(
        {
            "estacion": 8,
            "fecha_hora": pd.date_range("2024-01-01", periods=4, freq="h"),
            "no2": [np.nan, 1.0, 2.0, np.nan],
        }
    )
    imputado = imputar_huecos(datos, ["no2"])
    assert imputado["no2"].isna().sum() == 2


def test_imputar_no_mezcla_estaciones() -> None:
    datos = pd.DataFrame(
        {
            "estacion": [8, 8, 16, 16],
            "fecha_hora": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"] * 2),
            "no2": [5.0, np.nan, 100.0, 100.0],
        }
    )
    assert imputar_huecos(datos, ["no2"])["no2"].isna().sum() == 1  # el hueco de la 8 está en el borde


# --------------------------------------------------------------------------- #
# Meteorología y fusiones
# --------------------------------------------------------------------------- #
def test_tabla_meteo_y_duplicados_por_cambio_de_hora(tmp_path: Path) -> None:
    registro = {"estacion": 8, "anio": 2024, "respuesta": respuesta_meteo("2024-10-27", 3, repetir_ultima=True)}
    ruta = tmp_path / "m.json"
    ruta.write_text(json.dumps(registro), encoding="utf-8")
    tabla = tabla_meteo(MeteoEstacion.model_validate(registro))
    assert len(tabla) == 4
    assert len(leer_meteo([ruta])) == 3
    assert "temperatura" in tabla.columns and "time" not in tabla.columns


def test_unir_fuentes_detecta_fichas_duplicadas() -> None:
    contaminacion = pd.DataFrame({"estacion": [8], "fecha_hora": [pd.Timestamp("2024-01-01")], "no2": [1.0]})
    meteo = pd.DataFrame({"estacion": [8], "fecha_hora": [pd.Timestamp("2024-01-01")], "temperatura": [5.0]})
    fichas = pd.DataFrame({"estacion": [8, 8], "nombre": ["A", "B"]})
    with pytest.raises(pd.errors.MergeError):
        unir_fuentes(contaminacion, meteo, fichas)


# --------------------------------------------------------------------------- #
# ETL completo sobre un data/raw de prueba
# --------------------------------------------------------------------------- #
def test_etl_de_punta_a_punta(dir_crudos: Path, tmp_path: Path) -> None:
    # Arrange
    salida = tmp_path / "processed" / "dataset.parquet"
    muestra = tmp_path / "muestra.parquet"
    docs = tmp_path / "docs"
    # Act
    dataset = ejecutar_etl(dir_crudos, salida, muestra, docs, ESTACIONES_PRUEBA)
    # Assert
    assert salida.exists() and muestra.exists()
    assert len(dataset) == 2 * 72
    assert dataset["estacion"].dtype == "category"
    assert dataset["no2"].dtype == np.float32
    assert dataset["no2"].notna().all()  # el hueco de 1 h se ha interpolado
    releido = cargar_dataset(salida, ESTACIONES_PRUEBA)
    assert releido["estacion"].dtype == "category"
    informe = json.loads((docs / "informe_etl.json").read_text(encoding="utf-8"))
    assert informe["calidad_datos"]["filas_aceptadas"] == 18
    assert len(informe["pca"]["proporcion_varianza"]) == 3
    assert (docs / "perfil_horario_no2.csv").exists()


def test_etl_sin_zip_avisa(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ingesta"):
        construir_dataset(tmp_path, ESTACIONES_PRUEBA, Counter())


def test_resumenes_groupby(dataset_prueba: pd.DataFrame) -> None:
    perfil = perfil_horario(dataset_prueba)
    resumen = resumen_estaciones(dataset_prueba)
    assert perfil.shape == (24, 2)  # 24 horas x 2 tipos de estación
    assert list(resumen["estacion"]) == list(ESTACIONES_PRUEBA)
    assert (resumen["pct_huecos"] == 0).all()


def test_main_etl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    llamadas: list[tuple[Path, Path]] = []
    monkeypatch.setattr(etl_pipeline, "ejecutar_etl", lambda crudos, salida: llamadas.append((crudos, salida)))
    etl_pipeline.main(["--crudos", str(tmp_path), "--salida", str(tmp_path / "x.parquet")])
    assert llamadas == [(tmp_path, tmp_path / "x.parquet")]


# --------------------------------------------------------------------------- #
# Álgebra lineal (NumPy)
# --------------------------------------------------------------------------- #
def test_estandarizar_media_cero_y_columna_constante() -> None:
    datos = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    resultado = estandarizar(datos)
    np.testing.assert_allclose(resultado[:, 0].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(resultado[:, 0].std(ddof=1), 1.0)
    assert (resultado[:, 1] == 0).all()


def test_pca_svd_coincide_con_autovalores_de_la_covarianza() -> None:
    # Arrange
    rng = np.random.default_rng(1)
    datos = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4))
    # Act
    pca = pca_svd(datos, k=4)
    # Assert
    autovalores = np.sort(np.linalg.eigvalsh(np.cov(datos, rowvar=False)))[::-1]
    np.testing.assert_allclose(pca.varianza, autovalores, rtol=1e-8)
    np.testing.assert_allclose(pca.componentes @ pca.componentes.T, np.eye(4), atol=1e-10)
    assert pca.proporcion.sum() == pytest.approx(1.0)


@pytest.mark.parametrize(("forma", "k"), [((1, 3), 1), ((10, 3), 0), ((10, 3), 4)])
def test_pca_parametros_invalidos(forma: tuple[int, int], k: int) -> None:
    with pytest.raises(ValueError):
        pca_svd(np.ones(forma), k)


def test_autovalores_correlacion_suman_numero_de_variables(dataset_prueba: pd.DataFrame) -> None:
    columnas = ["no2", "no", "o3", "temperatura"]
    autovalores = autovalores_correlacion(dataset_prueba[columnas].to_numpy())
    assert autovalores.sum() == pytest.approx(len(columnas))
    assert np.all(np.diff(autovalores) <= 1e-12)  # ordenados de mayor a menor
    assert resumen_pca(dataset_prueba, columnas, 2)["filas_usadas"] == len(dataset_prueba)


def test_autovalores_con_columna_constante() -> None:
    datos = np.column_stack([np.arange(10.0), np.full(10, 3.0)])
    assert autovalores_correlacion(datos).tolist() == pytest.approx([1.0, 0.0])


# --------------------------------------------------------------------------- #
# Variables derivadas (gemelas de web/preprocesado.js)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("grados", "seno", "coseno"), [(0.0, 0.0, 1.0), (90.0, 1.0, 0.0), (180.0, 0.0, -1.0), (360.0, 0.0, 1.0)]
)
def test_codificar_viento(grados: float, seno: float, coseno: float) -> None:
    s, c = codificar_viento([grados])
    assert s[0] == pytest.approx(seno, abs=1e-6)
    assert c[0] == pytest.approx(coseno, abs=1e-6)


def test_matriz_calendario_sabado_a_medianoche() -> None:
    calendario = matriz_calendario(pd.to_datetime(["2024-01-06 00:00"]))  # sábado
    assert calendario.shape == (1, len(COLUMNAS_CALENDARIO))
    np.testing.assert_allclose(calendario[0, :2], [0.0, 1.0], atol=1e-6)  # hora 0
    assert calendario[0, 4] == 1.0  # fin de semana


def test_one_hot_estacion_desconocida() -> None:
    assert one_hot_estacion(16, [8, 16], 2).tolist() == [[0.0, 1.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="desconocida"):
        one_hot_estacion(99, [8, 16], 1)


# --------------------------------------------------------------------------- #
# Ventanas y partición sin fugas
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("horas", "esperadas"), [(0, 0), (26, 0), (27, 1), (30, 4)], ids=["vacio", "26h", "27h", "30h"]
)
def test_numero_de_ventanas(horas: int, esperadas: int) -> None:
    tabla = crear_dataset_prueba("2024-01-01", "2024-03-01", (8,)).iloc[:horas]
    ventanas = ventanas_de_estacion(tabla, 8, ventana=24, horizonte=3, estaciones=[8])
    assert len(ventanas) == esperadas
    assert ventanas.secuencia.shape == (esperadas, 24, len(COLUMNAS_SECUENCIA))
    assert ventanas.contexto.shape == (esperadas, len(COLUMNAS_CALENDARIO) + 1)
    assert ventanas.objetivo.shape == (esperadas, 3)


def test_ventana_con_nan_se_descarta() -> None:
    tabla = crear_dataset_prueba("2024-01-01", "2024-01-03", (8,))
    tabla.loc[30, "no2"] = np.nan
    completas = ventanas_de_estacion(tabla, 8, 24, 3, [8])
    assert np.isfinite(completas.secuencia).all() and np.isfinite(completas.objetivo).all()
    # 48 horas -> 22 ventanas; las que empiezan entre la hora 4 y la 21 tocan la hora 30
    assert len(completas) == 22 - 18


def test_ventanas_exigen_horas_consecutivas() -> None:
    tabla = crear_dataset_prueba("2024-01-01", "2024-01-03", (8,)).drop(index=10)
    with pytest.raises(ValueError, match="consecutivas"):
        ventanas_de_estacion(tabla, 8, 24, 3, [8])


def test_objetivo_es_el_no2_de_las_horas_siguientes() -> None:
    tabla = crear_dataset_prueba("2024-01-01", "2024-01-03", (8,))
    ventanas = ventanas_de_estacion(tabla, 8, 24, 3, [8])
    np.testing.assert_allclose(ventanas.objetivo[0], tabla["no2"].iloc[24:27].to_numpy())
    np.testing.assert_allclose(ventanas.secuencia[0, :, 0], tabla["no2"].iloc[:24].to_numpy())


def test_particion_temporal_sin_fugas(dataset_prueba: pd.DataFrame) -> None:
    # Act
    partes = particion_temporal(construir_ventanas(dataset_prueba, estaciones=ESTACIONES_PRUEBA))
    # Assert
    assert all(len(p) > 0 for p in partes.values())
    assert partes["train"].fin_objetivo.max() < partes["val"].inicio.min()
    assert partes["val"].fin_objetivo.max() < partes["test"].inicio.min()


def test_construir_ventanas_dataset_vacio(dataset_prueba: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="vacío"):
        construir_ventanas(dataset_prueba.iloc[0:0], estaciones=ESTACIONES_PRUEBA)


def test_ventanas_deslizantes_con_deque() -> None:
    assert list(ventanas_deslizantes(range(5), 3)) == [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    assert list(ventanas_deslizantes([], 3)) == []
    with pytest.raises(ValueError):
        list(ventanas_deslizantes(range(3), 0))


def test_persistencia_repite_el_ultimo_no2() -> None:
    secuencia = np.zeros((2, 4, len(COLUMNAS_SECUENCIA)), dtype=np.float32)
    secuencia[:, -1, 0] = [7.0, 9.0]
    assert prediccion_persistencia(secuencia, 3).tolist() == [[7.0] * 3, [9.0] * 3]


def test_muestra_real_del_repositorio(muestra_real: pd.DataFrame) -> None:
    """La muestra real (Madrid, noviembre de 2024) produce ventanas válidas."""
    ventanas = construir_ventanas(muestra_real, estaciones=ESTACIONES)
    assert len(ventanas) > 0
    assert np.isfinite(ventanas.secuencia).all()
    assert set(np.unique(ventanas.estacion)) <= set(ESTACIONES)

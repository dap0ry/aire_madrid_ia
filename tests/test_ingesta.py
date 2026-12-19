"""Tests de la ingesta: contratos Pydantic y cliente HTTP asíncrono.

Ningún test sale a internet: la red se sustituye por ``MagicMock`` o por un
``httpx.MockTransport`` (un servidor falso dentro del propio proceso).
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError
from tenacity import wait_none

from src.config import MAX_INTENTOS
from src.ingesta import cliente_api
from src.ingesta.cliente_api import (
    ClienteDatosAbiertos,
    ErrorTransitorioAPI,
    comprobar_respuesta,
    ingesta_completa,
    leer_estaciones,
    primer_recurso_con_formato,
    seleccionar_zips_por_anio,
)
from src.ingesta.esquemas import (
    ConfigEntrenamiento,
    EstacionCalidadAire,
    LecturaHoraria,
    PaqueteCKAN,
    PeticionMeteo,
    RecursoCKAN,
    RegistroDiarioMadrid,
    RespuestaCKAN,
    SeriesMeteoHorarias,
)
from tests.conftest import FILAS_ESTACIONES_CSV, fila_madrid, respuesta_meteo, zip_madrid

URL_PORTAL = "https://datos.madrid.es/dataset/x/download/"


# --------------------------------------------------------------------------- #
# Utilidades de los tests
# --------------------------------------------------------------------------- #
def respuesta(codigo: int, cuerpo: Any = None) -> httpx.Response:
    """Respuesta httpx con petición asociada (necesaria para raise_for_status)."""
    return httpx.Response(codigo, json=cuerpo, request=httpx.Request("GET", "https://ejemplo.test"))


@pytest.fixture
def sin_esperas(monkeypatch: pytest.MonkeyPatch) -> None:
    """Quita el backoff real para que los tests de reintentos sean instantáneos."""
    for metodo in (ClienteDatosAbiertos.obtener_json, ClienteDatosAbiertos.descargar_fichero):
        monkeypatch.setattr(metodo.retry, "wait", wait_none())  # type: ignore[attr-defined]


def paquete(recursos: list[dict[str, str]]) -> dict[str, Any]:
    return {"success": True, "result": {"id": "p", "title": "Paquete", "resources": recursos}}


def registro_valido(**cambios: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "estacion": 8,
        "magnitud": 8,
        "punto_muestreo": "28079008_8_8",
        "ano": 2024,
        "mes": 2,
        "dia": 10,
        "valores": ["10"] * 24,
        "validaciones": ["V"] * 24,
    }
    base.update(cambios)
    return base


# --------------------------------------------------------------------------- #
# Pydantic: casos válidos y casos frontera
# --------------------------------------------------------------------------- #
def test_registro_valido_convierte_vacios_en_none() -> None:
    # Arrange
    valores = ["10"] * 23 + [" "]
    # Act
    registro = RegistroDiarioMadrid.model_validate(registro_valido(valores=valores))
    # Assert
    assert registro.valores[-1] is None
    assert registro.valores[0] == pytest.approx(10.0)


@pytest.mark.parametrize(
    "cambios",
    [
        {"valores": ["1"] * 23},  # faltan horas
        {"validaciones": ["V"] * 23 + ["X"]},  # código desconocido
        {"mes": 2, "dia": 30},  # 30 de febrero
        {"mes": 13},  # mes imposible
        {"valores": ["1500"] + ["1"] * 23},  # válida y absurda
        {"estacion": 0},  # gt=0
        {"punto_muestreo": "28"},  # min_length
    ],
    ids=["23_horas", "flag_X", "30_febrero", "mes_13", "1500_valido", "estacion_0", "punto_corto"],
)
def test_registro_invalido_lanza_validation_error(cambios: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RegistroDiarioMadrid.model_validate(registro_valido(**cambios))


def test_valor_absurdo_marcado_n_se_acepta() -> None:
    # El propio Ayuntamiento ya lo marca como no válido: el ETL lo descartará
    registro = RegistroDiarioMadrid.model_validate(
        registro_valido(valores=["2583"] + ["1"] * 23, validaciones=["n"] + ["V"] * 23)
    )
    assert registro.validaciones[0] == "N"


@pytest.mark.parametrize(
    ("campo", "valor"),
    [("tipo", "XX"), ("latitud", 41.5), ("longitud", 0.0), ("codigo", 28080001), ("nombre", "A")],
)
def test_estacion_invalida(campo: str, valor: Any) -> None:
    datos: dict[str, Any] = {
        "codigo": 28079008,
        "codigo_corto": 8,
        "nombre": "Escuelas Aguirre",
        "tipo": "UT",
        "latitud": 40.42,
        "longitud": -3.68,
    }
    datos[campo] = valor
    with pytest.raises(ValidationError):
        EstacionCalidadAire(**datos)


def test_estacion_normaliza_nombre_y_tipo() -> None:
    estacion = EstacionCalidadAire(
        codigo=28079016, codigo_corto=16, nombre="  Arturo   Soria ", tipo=" uf", latitud=40.44, longitud=-3.64
    )
    assert (estacion.nombre, estacion.tipo) == ("Arturo Soria", "UF")


@pytest.mark.parametrize(
    ("inicio", "fin"),
    [(date(2024, 1, 2), date(2024, 1, 1)), (date(1900, 1, 1), date(2024, 1, 1))],
    ids=["fin_antes_de_inicio", "antes_de_era5"],
)
def test_peticion_meteo_fechas_invalidas(inicio: date, fin: date) -> None:
    with pytest.raises(ValidationError):
        PeticionMeteo(latitud=40.4, longitud=-3.7, fecha_inicio=inicio, fecha_fin=fin)


@pytest.mark.parametrize(
    ("variable", "valores"),
    [
        ("relative_humidity_2m", [120.0, 50.0, 50.0]),
        ("wind_direction_10m", [400.0, 0.0, 0.0]),
        ("temperature_2m", [1.0, 2.0]),  # longitud distinta de time
    ],
)
def test_series_meteo_invalidas(variable: str, valores: list[float]) -> None:
    horario = respuesta_meteo("2024-01-01", 3)["hourly"]
    horario[variable] = valores
    with pytest.raises(ValidationError):
        SeriesMeteoHorarias.model_validate(horario)


def test_series_meteo_vacias() -> None:
    horario = respuesta_meteo("2024-01-01", 1)["hourly"]
    vacio = {clave: [] for clave in horario}
    with pytest.raises(ValidationError):
        SeriesMeteoHorarias.model_validate(vacio)


@pytest.mark.parametrize(
    ("descripcion", "anio"),
    [("Datos horarios desde 2001. 2024", 2024), ("Datos horarios. 2003 ", 2003), ("Intérprete", None), ("", None)],
)
def test_recurso_ckan_extrae_anio(descripcion: str, anio: int | None) -> None:
    recurso = RecursoCKAN(name="r", url=URL_PORTAL + "a.zip", format="zip", description=descripcion)
    assert recurso.anio == anio
    assert recurso.format == "ZIP"


def test_recurso_ckan_rechaza_dominio_ajeno() -> None:
    with pytest.raises(ValidationError, match="fuera del portal"):
        RecursoCKAN(name="r", url="https://malicioso.example.com/a.zip", format="ZIP")


def test_respuesta_ckan_sin_exito() -> None:
    datos = paquete([{"name": "r", "url": URL_PORTAL + "a", "format": "ZIP"}])
    datos["success"] = False
    with pytest.raises(ValidationError):
        RespuestaCKAN.model_validate(datos)


@pytest.mark.parametrize(
    ("campo", "valor"),
    [("no2", -1.0), ("no2", 1001.0), ("humedad", 101.0), ("viento_dir", 361.0), ("presion", 500.0)],
)
def test_lectura_horaria_fuera_de_rango(campo: str, valor: float) -> None:
    datos = {
        "fecha_hora": "2024-11-05 14:00",
        "no2": 40,
        "no": 10,
        "o3": 30,
        "temperatura": 12,
        "humedad": 70,
        "precipitacion": 0,
        "presion": 940,
        "viento_vel": 5,
        "viento_dir": 180,
        "radiacion": 100,
    }
    datos[campo] = valor
    with pytest.raises(ValidationError):
        LecturaHoraria.model_validate(datos)


def test_lectura_horaria_exige_hora_en_punto() -> None:
    with pytest.raises(ValidationError, match="hora en punto"):
        LecturaHoraria(
            fecha_hora=datetime(2024, 11, 5, 14, 30),
            no2=40, no=10, o3=30, temperatura=12, humedad=70, precipitacion=0,
            presion=940, viento_vel=5, viento_dir=180, radiacion=100,
        )  # fmt: skip


@pytest.mark.parametrize(
    "cambios",
    [{"epocas": 0}, {"tamano_lote": -8}, {"tasa_aprendizaje": 0}, {"dropout": 1.0}, {"ventana": 4}, {"horizonte": 0}],
)
def test_config_entrenamiento_invalida(cambios: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ConfigEntrenamiento(**cambios)


# --------------------------------------------------------------------------- #
# Clasificación de respuestas HTTP
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("codigo", [429, 500, 502, 503, 504])
def test_codigos_transitorios(codigo: int) -> None:
    with pytest.raises(ErrorTransitorioAPI):
        comprobar_respuesta(respuesta(codigo))


@pytest.mark.parametrize("codigo", [400, 401, 404])
def test_codigos_permanentes(codigo: int) -> None:
    with pytest.raises(httpx.HTTPStatusError):
        comprobar_respuesta(respuesta(codigo))


def test_codigo_200_devuelve_la_respuesta() -> None:
    original = respuesta(200, {"ok": True})
    assert comprobar_respuesta(original) is original


# --------------------------------------------------------------------------- #
# Reintentos con tenacity (cliente HTTP simulado con MagicMock)
# --------------------------------------------------------------------------- #
@pytest.mark.usefixtures("sin_esperas")
@pytest.mark.parametrize(
    "primer_fallo",
    [respuesta(429), respuesta(503), httpx.ReadTimeout("lento"), httpx.ConnectError("sin red")],
    ids=["429", "503", "timeout", "sin_red"],
)
def test_reintenta_ante_fallo_transitorio(primer_fallo: Any) -> None:
    # Arrange
    http = MagicMock(spec=httpx.AsyncClient)
    http.get.side_effect = [primer_fallo, respuesta(200, {"dato": 1})]
    cliente = ClienteDatosAbiertos(http)
    # Act
    resultado = asyncio.run(cliente.obtener_json("https://ejemplo.test"))
    # Assert
    assert resultado == {"dato": 1}
    assert http.get.call_count == 2


@pytest.mark.usefixtures("sin_esperas")
def test_no_reintenta_error_permanente() -> None:
    http = MagicMock(spec=httpx.AsyncClient)
    http.get.return_value = respuesta(404)
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(ClienteDatosAbiertos(http).obtener_json("https://ejemplo.test"))
    assert http.get.call_count == 1


@pytest.mark.usefixtures("sin_esperas")
def test_se_rinde_tras_max_intentos() -> None:
    http = MagicMock(spec=httpx.AsyncClient)
    http.get.return_value = respuesta(503)
    with pytest.raises(ErrorTransitorioAPI):
        asyncio.run(ClienteDatosAbiertos(http).obtener_json("https://ejemplo.test"))
    assert http.get.call_count == MAX_INTENTOS


# --------------------------------------------------------------------------- #
# Funciones puras del cliente
# --------------------------------------------------------------------------- #
def test_seleccionar_zips_por_anio() -> None:
    datos = PaqueteCKAN.model_validate(
        paquete(
            [
                {"name": "a", "url": URL_PORTAL + "2023.zip", "format": "ZIP", "description": "x. 2023"},
                {"name": "b", "url": URL_PORTAL + "2024.zip", "format": "ZIP", "description": "x. 2024"},
                {"name": "c", "url": URL_PORTAL + "2025.csv", "format": "CSV", "description": "Desde 2025"},
            ]
        )["result"]
    )
    assert seleccionar_zips_por_anio(datos, [2024])[2024].name == "b"
    with pytest.raises(ValueError, match="2025"):
        seleccionar_zips_por_anio(datos, [2024, 2025])
    with pytest.raises(ValueError, match="XLS"):
        primer_recurso_con_formato(datos, "XLS")


def test_leer_estaciones(tmp_path: Path) -> None:
    ruta = tmp_path / "estaciones.csv"
    ruta.write_text("\n".join([*FILAS_ESTACIONES_CSV, ";;;;;;;"]), encoding="utf-8-sig")
    estaciones = leer_estaciones(ruta)
    assert [e.codigo_corto for e in estaciones] == [8, 16]
    assert estaciones[1].nombre == "Arturo Soria"


# --------------------------------------------------------------------------- #
# Ingesta completa contra un servidor falso (httpx.MockTransport)
# --------------------------------------------------------------------------- #
class ServidorFalso:
    """Imita CKAN, las descargas del portal y Open-Meteo, y apunta las peticiones."""

    def __init__(self) -> None:
        self.peticiones: list[httpx.Request] = []
        self.zip = zip_madrid([fila_madrid(8, 8, 1, ["5"] * 24, ["V"] * 24)])

    def __call__(self, peticion: httpx.Request) -> httpx.Response:
        self.peticiones.append(peticion)
        url = str(peticion.url)
        if "package_show" in url:
            if peticion.url.params["id"].startswith("201200"):
                recursos = [
                    {"name": f"z{a}", "url": URL_PORTAL + f"{a}.zip", "format": "ZIP", "description": f"x. {a}"}
                    for a in (2023, 2024)
                ]
            else:
                recursos = [{"name": "e", "url": URL_PORTAL + "estaciones.csv", "format": "CSV"}]
            return httpx.Response(200, json=paquete(recursos))
        if url.endswith(".zip"):
            return httpx.Response(200, content=self.zip)
        if url.endswith("estaciones.csv"):
            return httpx.Response(200, content="\n".join(FILAS_ESTACIONES_CSV).encode("utf-8-sig"))
        if "open-meteo" in url:
            return httpx.Response(200, json=respuesta_meteo(peticion.url.params["start_date"], 24))
        return httpx.Response(404)


def test_ingesta_completa_con_servidor_falso(tmp_path: Path) -> None:
    # Arrange
    servidor = ServidorFalso()

    async def lanzar() -> dict[str, list[Path]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(servidor)) as http:
            return await ingesta_completa([2023, 2024], [8], tmp_path, cliente_http=http)

    # Act
    rutas = asyncio.run(lanzar())
    # Assert
    assert all(r.exists() for grupo in rutas.values() for r in grupo)
    assert len(rutas["meteo"]) == 2  # 1 estación x 2 años
    assert not list(tmp_path.rglob("*.part"))
    guardado = json.loads(rutas["meteo"][0].read_text(encoding="utf-8"))
    assert guardado["estacion"] == 8
    peticiones_meteo = [p for p in servidor.peticiones if "open-meteo" in str(p.url)]
    assert {p.url.params["timezone"] for p in peticiones_meteo} == {"Europe/Madrid"}

    # Segunda ejecución: todo está en caché y solo se consulta CKAN para estaciones -> nada
    servidor.peticiones.clear()
    asyncio.run(lanzar())
    assert all("package_show" in str(p.url) for p in servidor.peticiones)


def test_main_llama_a_la_ingesta(monkeypatch: pytest.MonkeyPatch) -> None:
    llamadas: list[tuple[Any, ...]] = []

    async def falsa(anios: list[int], estaciones: Any, destino: Path, forzar: bool = False) -> dict[str, list[Path]]:
        llamadas.append((anios, forzar))
        return {"contaminacion": [], "estaciones": [], "meteo": []}

    monkeypatch.setattr(cliente_api, "ingesta_completa", falsa)
    cliente_api.main(["--anios", "2024", "--forzar"])
    assert llamadas == [([2024], True)]

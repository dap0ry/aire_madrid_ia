"""Ingesta asíncrona y resiliente de los datos reales del proyecto.

Fuentes:

* Portal de datos abiertos del Ayuntamiento de Madrid (API CKAN): ficheros ZIP
  con los datos horarios de calidad del aire de cada año y el CSV de estaciones.
* Open-Meteo Historical Weather API: meteorología horaria (reanálisis ERA5) en
  las coordenadas de cada estación.

Todas las descargas se lanzan a la vez con ``asyncio.gather`` sobre un único
``httpx.AsyncClient`` y un semáforo que limita la concurrencia. Los errores
transitorios (429, 5xx, timeouts y caídas de red) se reintentan con backoff
exponencial gracias a ``tenacity``; los permanentes (400, 404...) fallan a la
primera porque reintentarlos no arreglaría nada.

Uso::

    python -m src.ingesta.cliente_api --anios 2023 2024
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import (
    ANIOS,
    CODIGOS_TRANSITORIOS,
    DIR_CRUDOS,
    ESPERA_MAX_SEGUNDOS,
    ESPERA_MIN_SEGUNDOS,
    ESTACIONES,
    ID_DATASET_ESTACIONES,
    ID_DATASET_HORARIO,
    MAX_INTENTOS,
    MAX_PETICIONES_SIMULTANEAS,
    TIMEOUT_SEGUNDOS,
    URL_CKAN_PAQUETE,
    URL_OPEN_METEO,
    VARIABLES_METEO,
    ZONA_HORARIA,
)
from src.ingesta.esquemas import (
    EstacionCalidadAire,
    MeteoEstacion,
    PaqueteCKAN,
    PeticionMeteo,
    RecursoCKAN,
    RespuestaCKAN,
    RespuestaOpenMeteo,
)

logger = logging.getLogger(__name__)

FORMATO_ZIP = "ZIP"
FORMATO_CSV = "CSV"


class ErrorTransitorioAPI(Exception):
    """Error temporal del servidor (429 o 5xx): merece la pena reintentar."""


def comprobar_respuesta(respuesta: httpx.Response) -> httpx.Response:
    """Clasifica la respuesta HTTP en éxito, error transitorio o error permanente.

    Args:
        respuesta: Respuesta recibida de ``httpx``.

    Returns:
        La misma respuesta si el código es 2xx.

    Raises:
        ErrorTransitorioAPI: Si el código es 429 o 5xx (se reintentará).
        httpx.HTTPStatusError: Si es otro error 4xx (no se reintenta).
    """
    if respuesta.status_code in CODIGOS_TRANSITORIOS:
        raise ErrorTransitorioAPI(f"HTTP {respuesta.status_code} en {respuesta.request.url}")
    respuesta.raise_for_status()
    return respuesta


def _avisar_reintento(estado: RetryCallState) -> None:
    """Escribe en el log cada reintento para que se vea en la demo."""
    error = estado.outcome.exception() if estado.outcome else None
    espera = estado.next_action.sleep if estado.next_action else 0.0
    logger.warning("Intento %d fallido (%s). Reintento en %.1f s", estado.attempt_number, error, espera)


politica_reintentos = retry(
    retry=retry_if_exception_type((ErrorTransitorioAPI, httpx.TimeoutException, httpx.NetworkError)),
    stop=stop_after_attempt(MAX_INTENTOS),
    wait=wait_exponential(multiplier=ESPERA_MIN_SEGUNDOS, min=ESPERA_MIN_SEGUNDOS, max=ESPERA_MAX_SEGUNDOS),
    before_sleep=_avisar_reintento,
    reraise=True,
)


class ClienteDatosAbiertos:
    """Cliente asíncrono para CKAN (Madrid) y Open-Meteo.

    Args:
        cliente: ``httpx.AsyncClient`` ya abierto (se inyecta para poder testear).
        max_concurrencia: Peticiones simultáneas como máximo.
    """

    def __init__(self, cliente: httpx.AsyncClient, max_concurrencia: int = MAX_PETICIONES_SIMULTANEAS) -> None:
        self._cliente = cliente
        self._semaforo = asyncio.Semaphore(max_concurrencia)

    @politica_reintentos
    async def obtener_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        """Hace un GET y devuelve el JSON, con reintentos ante fallos temporales."""
        async with self._semaforo:
            respuesta = await self._cliente.get(url, params=params)
        return comprobar_respuesta(respuesta).json()

    @politica_reintentos
    async def descargar_fichero(self, url: str, destino: Path) -> Path:
        """Descarga un fichero en streaming (sin cargarlo entero en memoria).

        Se escribe primero en ``.part`` y se renombra al final, así un corte a
        medias nunca deja un ZIP corrupto con el nombre bueno.
        """
        destino.parent.mkdir(parents=True, exist_ok=True)
        temporal = destino.with_name(destino.name + ".part")
        async with self._semaforo, self._cliente.stream("GET", url) as respuesta:
            comprobar_respuesta(respuesta)
            with temporal.open("wb") as fichero:
                async for trozo in respuesta.aiter_bytes():
                    fichero.write(trozo)
        temporal.replace(destino)
        logger.info("Descargado %s", destino.name)
        return destino

    async def obtener_paquete(self, id_paquete: str) -> PaqueteCKAN:
        """Pide a CKAN la ficha de un conjunto de datos y la valida."""
        datos = await self.obtener_json(URL_CKAN_PAQUETE, params={"id": id_paquete})
        return RespuestaCKAN.model_validate(datos).result

    async def obtener_meteo(self, peticion: PeticionMeteo) -> RespuestaOpenMeteo:
        """Pide la meteorología horaria de un punto y un rango de fechas."""
        params = {
            "latitude": peticion.latitud,
            "longitude": peticion.longitud,
            "start_date": peticion.fecha_inicio.isoformat(),
            "end_date": peticion.fecha_fin.isoformat(),
            "hourly": ",".join(VARIABLES_METEO),
            "timezone": ZONA_HORARIA,
        }
        datos = await self.obtener_json(URL_OPEN_METEO, params=params)
        return RespuestaOpenMeteo.model_validate(datos)


# --------------------------------------------------------------------------- #
# Funciones puras (sin red): fáciles de testear
# --------------------------------------------------------------------------- #
def seleccionar_zips_por_anio(paquete: PaqueteCKAN, anios: Iterable[int]) -> dict[int, RecursoCKAN]:
    """Elige el ZIP de cada año pedido dentro del paquete horario.

    Raises:
        ValueError: Si algún año no está publicado en el portal.
    """
    zips = {r.anio: r for r in paquete.resources if r.format == FORMATO_ZIP and r.anio is not None}
    faltan = sorted(set(anios) - set(zips))
    if faltan:
        raise ValueError(f"El portal no publica ZIP horario para los años {faltan}")
    return {anio: zips[anio] for anio in anios}


def primer_recurso_con_formato(paquete: PaqueteCKAN, formato: str) -> RecursoCKAN:
    """Devuelve el primer recurso del paquete con el formato indicado."""
    for recurso in paquete.resources:
        if recurso.format == formato:
            return recurso
    raise ValueError(f"El paquete {paquete.id} no tiene ningún recurso {formato}")


def leer_estaciones(ruta_csv: Path) -> list[EstacionCalidadAire]:
    """Lee el CSV oficial de estaciones y valida cada fila con Pydantic."""
    with ruta_csv.open(encoding="utf-8-sig", newline="") as fichero:
        filas = list(csv.DictReader(fichero, delimiter=";"))
    return [
        EstacionCalidadAire(
            codigo=int(fila["CODIGO"]),
            codigo_corto=int(fila["CODIGO_CORTO"]),
            nombre=fila["ESTACION"],
            tipo=fila["COD_TIPO"],
            latitud=float(fila["LATITUD"]),
            longitud=float(fila["LONGITUD"]),
        )
        for fila in filas
        if fila.get("CODIGO", "").strip()
    ]


def ruta_meteo(dir_meteo: Path, estacion: int, anio: int) -> Path:
    """Nombre normalizado del JSON de meteorología de una estación y un año."""
    return dir_meteo / f"meteo_{estacion:02d}_{anio}.json"


# --------------------------------------------------------------------------- #
# Orquestación asíncrona
# --------------------------------------------------------------------------- #
async def descargar_contaminacion(
    cliente: ClienteDatosAbiertos, anios: Sequence[int], dir_destino: Path, forzar: bool = False
) -> list[Path]:
    """Descarga en paralelo los ZIP horarios de los años pedidos."""
    paquete = await cliente.obtener_paquete(ID_DATASET_HORARIO)
    recursos = seleccionar_zips_por_anio(paquete, anios)
    destinos = {anio: dir_destino / f"calidad_aire_horario_{anio}.zip" for anio in anios}
    pendientes = [
        cliente.descargar_fichero(recursos[anio].url, destino)
        for anio, destino in destinos.items()
        if forzar or not destino.exists()
    ]
    await asyncio.gather(*pendientes)
    return list(destinos.values())


async def descargar_estaciones(cliente: ClienteDatosAbiertos, dir_destino: Path, forzar: bool = False) -> Path:
    """Descarga el CSV oficial con las coordenadas de las estaciones."""
    destino = dir_destino / "estaciones_calidad_aire.csv"
    if forzar or not destino.exists():
        paquete = await cliente.obtener_paquete(ID_DATASET_ESTACIONES)
        await cliente.descargar_fichero(primer_recurso_con_formato(paquete, FORMATO_CSV).url, destino)
    return destino


async def _meteo_de_estacion(
    cliente: ClienteDatosAbiertos, estacion: EstacionCalidadAire, anio: int, destino: Path
) -> Path:
    """Descarga y guarda (validada) la meteo de una estación en un año."""
    peticion = PeticionMeteo(
        latitud=estacion.latitud,
        longitud=estacion.longitud,
        fecha_inicio=date(anio, 1, 1),
        fecha_fin=date(anio, 12, 31),
    )
    respuesta = await cliente.obtener_meteo(peticion)
    registro = MeteoEstacion(estacion=estacion.codigo_corto, anio=anio, respuesta=respuesta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(registro.model_dump_json(), encoding="utf-8")
    logger.info("Meteo guardada: %s", destino.name)
    return destino


async def descargar_meteo(
    cliente: ClienteDatosAbiertos,
    estaciones: Sequence[EstacionCalidadAire],
    anios: Sequence[int],
    dir_destino: Path,
    forzar: bool = False,
) -> list[Path]:
    """Lanza a la vez una petición a Open-Meteo por cada estación y año."""
    tareas = []
    for estacion in estaciones:
        for anio in anios:
            destino = ruta_meteo(dir_destino, estacion.codigo_corto, anio)
            if forzar or not destino.exists():
                tareas.append(_meteo_de_estacion(cliente, estacion, anio, destino))
    await asyncio.gather(*tareas)
    return [ruta_meteo(dir_destino, e.codigo_corto, a) for e in estaciones for a in anios]


async def ingesta_completa(
    anios: Sequence[int],
    codigos_estaciones: Sequence[int],
    dir_crudos: Path,
    cliente_http: httpx.AsyncClient | None = None,
    forzar: bool = False,
) -> dict[str, list[Path]]:
    """Ejecuta toda la ingesta: contaminación, estaciones y meteorología.

    Args:
        anios: Años a descargar.
        codigos_estaciones: Códigos cortos de las estaciones del estudio.
        dir_crudos: Carpeta ``data/raw``.
        cliente_http: Cliente opcional (los tests inyectan uno simulado).
        forzar: Si es ``True`` vuelve a descargar aunque el fichero exista.

    Returns:
        Diccionario con las rutas descargadas por tipo de fuente.
    """
    propio = cliente_http is None
    http = cliente_http or httpx.AsyncClient(timeout=TIMEOUT_SEGUNDOS, follow_redirects=True)
    try:
        cliente = ClienteDatosAbiertos(http)
        zips, ruta_estaciones = await asyncio.gather(
            descargar_contaminacion(cliente, anios, dir_crudos / "madrid", forzar),
            descargar_estaciones(cliente, dir_crudos, forzar),
        )
        estaciones = [e for e in leer_estaciones(ruta_estaciones) if e.codigo_corto in codigos_estaciones]
        meteo = await descargar_meteo(cliente, estaciones, anios, dir_crudos / "meteo", forzar)
    finally:
        if propio:
            await http.aclose()
    return {"contaminacion": zips, "estaciones": [ruta_estaciones], "meteo": meteo}


def main(argv: Sequence[str] | None = None) -> None:
    """Punto de entrada de la línea de comandos."""
    parser = argparse.ArgumentParser(description="Descarga los datos reales del proyecto.")
    parser.add_argument("--anios", type=int, nargs="+", default=list(ANIOS))
    parser.add_argument("--forzar", action="store_true", help="vuelve a descargar todo")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    rutas = asyncio.run(ingesta_completa(args.anios, ESTACIONES, DIR_CRUDOS, forzar=args.forzar))
    for fuente, ficheros in rutas.items():
        logger.info("%s: %d ficheros", fuente, len(ficheros))


if __name__ == "__main__":  # pragma: no cover
    main()

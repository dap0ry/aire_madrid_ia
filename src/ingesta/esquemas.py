"""Contratos de datos del proyecto (Pydantic v2).

Cada clase describe un dato que entra desde fuera (API de CKAN, Open-Meteo,
ficheros CSV del Ayuntamiento, parámetros de entrenamiento o lecturas que
mete un usuario). Si algo no cumple el contrato, Pydantic lanza
``ValidationError`` antes de que el dato llegue al ETL o al modelo.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from src.config import DOMINIO_DATOS_MADRID, HORAS_POR_DIA, VALOR_MAXIMO_PLAUSIBLE

FLAGS_VALIDACION = frozenset({"V", "N"})
HUMEDAD_MAXIMA = 100.0
GRADOS_CIRCUNFERENCIA = 360.0
TIPOS_ESTACION = frozenset({"UT", "UF", "S"})
KERNEL_CONVOLUCIONES = 3
CAPAS_CONVOLUCIONALES = 2
# Cada Conv1D 'valid' de kernel 3 recorta 2 pasos: la ventana tiene que sobrevivir
VENTANA_MINIMA = CAPAS_CONVOLUCIONALES * (KERNEL_CONVOLUCIONES - 1) + 1
PATRON_ANIO_FINAL = re.compile(r"(\d{4})\s*$")


# --------------------------------------------------------------------------- #
# Portal de datos abiertos (CKAN)
# --------------------------------------------------------------------------- #
class RecursoCKAN(BaseModel):
    """Un recurso descargable de un conjunto de datos del portal CKAN.

    Attributes:
        name: Identificador del recurso.
        url: Enlace de descarga (solo se aceptan enlaces del portal oficial).
        format: Formato declarado (``ZIP``, ``CSV``...).
        description: Texto libre; en el dataset horario termina con el año.
    """

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1)
    url: str = Field(min_length=len(DOMINIO_DATOS_MADRID))
    format: str = Field(min_length=1)
    description: str = ""

    @field_validator("url")
    @classmethod
    def url_del_portal_oficial(cls, valor: str) -> str:
        """Evita descargar ficheros de dominios que no sean el portal oficial."""
        if not valor.startswith(DOMINIO_DATOS_MADRID):
            raise ValueError(f"URL fuera del portal oficial: {valor}")
        return valor

    @field_validator("format")
    @classmethod
    def formato_en_mayusculas(cls, valor: str) -> str:
        """Normaliza el formato para poder compararlo sin sorpresas."""
        return valor.strip().upper()

    @property
    def anio(self) -> int | None:
        """Año al que se refiere el recurso, si la descripción lo indica."""
        coincidencia = PATRON_ANIO_FINAL.search(self.description)
        return int(coincidencia.group(1)) if coincidencia else None


class PaqueteCKAN(BaseModel):
    """Conjunto de datos del portal con su lista de recursos."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    resources: list[RecursoCKAN] = Field(min_length=1)


class RespuestaCKAN(BaseModel):
    """Envoltorio estándar de la API ``package_show`` de CKAN."""

    model_config = ConfigDict(extra="ignore")

    success: bool
    result: PaqueteCKAN

    @field_validator("success")
    @classmethod
    def exito_obligatorio(cls, valor: bool) -> bool:
        """CKAN puede devolver 200 con ``success=false``: lo tratamos como error."""
        if not valor:
            raise ValueError("La API de CKAN respondió success=false")
        return valor


# --------------------------------------------------------------------------- #
# Estaciones de medida
# --------------------------------------------------------------------------- #
class EstacionCalidadAire(BaseModel):
    """Estación de la red de vigilancia de la calidad del aire de Madrid.

    Attributes:
        codigo: Código nacional completo (por ejemplo 28079008).
        codigo_corto: Código del Ayuntamiento (por ejemplo 8).
        nombre: Nombre de la estación.
        tipo: ``UT`` urbana tráfico, ``UF`` urbana fondo o ``S`` suburbana.
        latitud: Latitud WGS84 en grados.
        longitud: Longitud WGS84 en grados.
    """

    codigo: int = Field(gt=28079000, lt=28080000)
    codigo_corto: int = Field(gt=0)
    nombre: str = Field(min_length=2)
    tipo: str = Field(min_length=1)
    # Caja que contiene de sobra el municipio de Madrid
    latitud: float = Field(ge=40.2, le=40.7)
    longitud: float = Field(ge=-4.0, le=-3.4)

    @field_validator("nombre")
    @classmethod
    def limpiar_nombre(cls, valor: str) -> str:
        """Quita espacios sobrantes del CSV oficial."""
        return " ".join(valor.split())

    @field_validator("tipo")
    @classmethod
    def tipo_conocido(cls, valor: str) -> str:
        """Solo admite los tres tipos de estación de la red municipal."""
        tipo = valor.strip().upper()
        if tipo not in TIPOS_ESTACION:
            raise ValueError(f"Tipo de estación desconocido: {valor!r}")
        return tipo


# --------------------------------------------------------------------------- #
# Open-Meteo
# --------------------------------------------------------------------------- #
class PeticionMeteo(BaseModel):
    """Parámetros de una petición a la API histórica de Open-Meteo."""

    latitud: float = Field(ge=-90, le=90)
    longitud: float = Field(ge=-180, le=180)
    fecha_inicio: date
    fecha_fin: date

    @field_validator("fecha_inicio")
    @classmethod
    def inicio_con_reanalisis(cls, valor: date) -> date:
        """ERA5 empieza en 1940: antes no hay datos."""
        if valor < date(1940, 1, 1):
            raise ValueError("Open-Meteo no tiene reanálisis anterior a 1940")
        return valor

    @field_validator("fecha_fin")
    @classmethod
    def fin_posterior_al_inicio(cls, valor: date, info: ValidationInfo) -> date:
        """El rango de fechas no puede estar al revés."""
        inicio = info.data.get("fecha_inicio")
        if inicio is not None and valor < inicio:
            raise ValueError("fecha_fin es anterior a fecha_inicio")
        return valor


class SeriesMeteoHorarias(BaseModel):
    """Bloque ``hourly`` de la respuesta de Open-Meteo (listas alineadas)."""

    model_config = ConfigDict(extra="ignore")

    time: list[str] = Field(min_length=1)
    temperature_2m: list[float | None]
    relative_humidity_2m: list[float | None]
    precipitation: list[float | None]
    surface_pressure: list[float | None]
    wind_speed_10m: list[float | None]
    wind_direction_10m: list[float | None]
    shortwave_radiation: list[float | None]

    @field_validator("relative_humidity_2m")
    @classmethod
    def humedad_en_rango(cls, valores: list[float | None]) -> list[float | None]:
        """La humedad relativa es un porcentaje."""
        if any(v is not None and not 0 <= v <= HUMEDAD_MAXIMA for v in valores):
            raise ValueError("humedad relativa fuera de [0, 100]")
        return valores

    @field_validator("wind_direction_10m")
    @classmethod
    def direccion_en_rango(cls, valores: list[float | None]) -> list[float | None]:
        """La dirección del viento son grados de 0 a 360."""
        if any(v is not None and not 0 <= v <= GRADOS_CIRCUNFERENCIA for v in valores):
            raise ValueError("dirección del viento fuera de [0, 360]")
        return valores

    @model_validator(mode="after")
    def listas_alineadas(self) -> SeriesMeteoHorarias:
        """Todas las variables deben tener un valor por cada instante de ``time``."""
        esperado = len(self.time)
        for nombre, valores in self:
            if isinstance(valores, list) and len(valores) != esperado:
                raise ValueError(f"'{nombre}' tiene {len(valores)} valores y time {esperado}")
        return self


class RespuestaOpenMeteo(BaseModel):
    """Respuesta completa de ``/v1/archive`` que nos interesa guardar."""

    model_config = ConfigDict(extra="ignore")

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str = Field(min_length=1)
    utc_offset_seconds: int
    hourly: SeriesMeteoHorarias


class MeteoEstacion(BaseModel):
    """Meteorología de una estación para un año, tal y como se guarda en disco."""

    estacion: int = Field(gt=0)
    anio: int = Field(ge=1940)
    respuesta: RespuestaOpenMeteo


# --------------------------------------------------------------------------- #
# Ficheros horarios del Ayuntamiento
# --------------------------------------------------------------------------- #
class RegistroDiarioMadrid(BaseModel):
    """Una fila de los CSV horarios: una estación, una magnitud y un día.

    Attributes:
        estacion: Código corto de estación.
        magnitud: Código de magnitud (8 = NO2, 7 = NO, 14 = O3...).
        punto_muestreo: Código ``estación_magnitud_técnica``.
        ano: Año.
        mes: Mes (1-12).
        dia: Día del mes.
        valores: Las 24 concentraciones horarias (H01..H24); ``None`` si faltan.
        validaciones: Los 24 códigos de validación (``V`` válido, ``N`` no válido).
    """

    estacion: int = Field(gt=0)
    magnitud: int = Field(gt=0)
    punto_muestreo: str = Field(min_length=5)
    ano: int = Field(ge=2001, le=2100)
    mes: int = Field(ge=1, le=12)
    dia: int = Field(ge=1, le=31)
    valores: list[float | None] = Field(min_length=HORAS_POR_DIA, max_length=HORAS_POR_DIA)
    validaciones: list[str] = Field(min_length=HORAS_POR_DIA, max_length=HORAS_POR_DIA)

    @field_validator("valores", mode="before")
    @classmethod
    def vacios_a_none(cls, valores: Any) -> Any:
        """En el CSV un hueco llega como cadena vacía."""
        if isinstance(valores, list):
            return [None if (isinstance(v, str) and not v.strip()) else v for v in valores]
        return valores

    @field_validator("validaciones")
    @classmethod
    def flags_conocidos(cls, flags: list[str]) -> list[str]:
        """El intérprete oficial solo define los códigos V y N."""
        normalizados = [f.strip().upper() for f in flags]
        desconocidos = set(normalizados) - FLAGS_VALIDACION
        if desconocidos:
            raise ValueError(f"códigos de validación desconocidos: {sorted(desconocidos)}")
        return normalizados

    @model_validator(mode="after")
    def validos_plausibles(self) -> RegistroDiarioMadrid:
        """Una hora marcada como válida (V) no puede superar el máximo del ICA.

        Si la hora ya viene marcada como N la dejamos pasar: el ETL la descarta
        igualmente. En los datos de 2023 hay, por ejemplo, un NO de 2583 µg/m3
        marcado N por el propio Ayuntamiento.
        """
        for hora, (valor, flag) in enumerate(zip(self.valores, self.validaciones, strict=True), start=1):
            if flag == "V" and valor is not None and valor > VALOR_MAXIMO_PLAUSIBLE:
                raise ValueError(f"H{hora:02d} válida con {valor} µg/m3 (> {VALOR_MAXIMO_PLAUSIBLE})")
        return self

    @model_validator(mode="after")
    def fecha_existente(self) -> RegistroDiarioMadrid:
        """Comprueba que el día existe (por ejemplo, rechaza 30 de febrero)."""
        ultimo_dia = calendar.monthrange(self.ano, self.mes)[1]
        if self.dia > ultimo_dia:
            raise ValueError(f"el día {self.dia}/{self.mes}/{self.ano} no existe")
        return self


# --------------------------------------------------------------------------- #
# Lecturas que mete un usuario para pedir una predicción
# --------------------------------------------------------------------------- #
class LecturaHoraria(BaseModel):
    """Una hora de datos (contaminación + meteo) para alimentar al modelo."""

    fecha_hora: datetime
    no2: float = Field(ge=0, le=VALOR_MAXIMO_PLAUSIBLE)
    no: float = Field(ge=0, le=VALOR_MAXIMO_PLAUSIBLE)
    o3: float = Field(ge=0, le=VALOR_MAXIMO_PLAUSIBLE)
    temperatura: float = Field(ge=-30, le=50)
    humedad: float = Field(ge=0, le=100)
    precipitacion: float = Field(ge=0, le=200)
    presion: float = Field(gt=800, le=1100)
    viento_vel: float = Field(ge=0, le=200)
    viento_dir: float = Field(ge=0, le=360)
    radiacion: float = Field(ge=0, le=1500)

    @field_validator("fecha_hora")
    @classmethod
    def hora_en_punto(cls, valor: datetime) -> datetime:
        """Los datos oficiales son horarios: no se aceptan minutos sueltos."""
        if valor.minute or valor.second:
            raise ValueError("la fecha_hora debe ser una hora en punto")
        return valor


# --------------------------------------------------------------------------- #
# Hiperparámetros de entrenamiento
# --------------------------------------------------------------------------- #
class ConfigEntrenamiento(BaseModel):
    """Hiperparámetros validados antes de lanzar un entrenamiento."""

    epocas: int = Field(default=40, gt=0, le=500)
    tamano_lote: int = Field(default=256, gt=0, le=4096)
    tasa_aprendizaje: float = Field(default=1e-3, gt=0, lt=1)
    dropout: float = Field(default=0.3, ge=0, lt=1)
    paciencia: int = Field(default=6, ge=1)
    semilla: int = Field(default=42, ge=0)
    ventana: int = Field(default=24, ge=1, le=168)
    horizonte: int = Field(default=3, ge=1, le=24)

    @field_validator("ventana")
    @classmethod
    def ventana_suficiente(cls, valor: int) -> int:
        """Las dos Conv1D sin padding necesitan al menos ``VENTANA_MINIMA`` horas."""
        if valor < VENTANA_MINIMA:
            raise ValueError(f"la ventana debe tener al menos {VENTANA_MINIMA} horas")
        return valor

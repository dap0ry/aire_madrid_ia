"""Diagnóstico del entorno: aceleración por hardware y versiones de las librerías.

Comprueba si hay GPU NVIDIA (CUDA), Apple Silicon (MPS) o solo CPU, tanto para
TensorFlow como para PyTorch (si está instalado), y guarda todo en
``docs/entorno.json`` para poder adjuntarlo al repositorio.

Uso::

    python scripts/diagnostico_hardware.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "docs" / "entorno.json"
LIBRERIAS = (
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
    "httpx",
    "tenacity",
    "tensorflow",
    "keras",
    "torch",
    "matplotlib",
    "pytest",
    "mypy",
)


def version_de(nombre: str) -> str | None:
    """Versión instalada de una librería (según pip) o ``None`` si no está."""
    try:
        return metadata.version(nombre)
    except metadata.PackageNotFoundError:
        return None


def apple_silicon() -> dict[str, Any] | None:
    """Datos del chip si es un Mac con Apple Silicon (M1, M2, M3, M4...).

    En estos Mac la GPU se usa a través de Metal (MPS). TensorFlow solo la ve si
    está instalado el complemento ``tensorflow-metal``; PyTorch la ve como ``mps``.
    Devuelve ``None`` en cualquier otro equipo.
    """
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        chip = "Apple Silicon"
    return {
        "chip": chip,
        "mps_hardware": True,
        "tensorflow_metal": version_de("tensorflow-metal") is not None,
    }


def resumen_aceleracion(
    tf_info: dict[str, Any], torch_info: dict[str, Any] | None, apple: dict[str, Any] | None
) -> str:
    """Una línea legible con la aceleración disponible (CUDA, MPS o CPU).

    Args:
        tf_info: Resultado de :func:`aceleracion_tensorflow`.
        torch_info: Resultado de :func:`aceleracion_torch` (``None`` sin PyTorch).
        apple: Resultado de :func:`apple_silicon` (``None`` fuera de un Mac Apple Silicon).

    Returns:
        Texto como ``"CUDA (GPU NVIDIA)"``, ``"MPS (Apple M4)"`` o ``"CPU"``.
    """
    if tf_info["gpus"] or (torch_info and torch_info["cuda"]):
        return "CUDA (GPU NVIDIA)"
    if apple:
        usa_mps = apple["tensorflow_metal"] or bool(torch_info and torch_info["mps"])
        if usa_mps:
            return f"MPS ({apple['chip']})"
        return f"CPU de {apple['chip']} (GPU Metal/MPS presente; TensorFlow sin tensorflow-metal entrena en CPU)"
    return "CPU"


def aceleracion_tensorflow() -> dict[str, Any]:
    """Dispositivos que ve TensorFlow."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    return {
        "gpus": [g.name for g in gpus],
        "compilado_con_cuda": tf.test.is_built_with_cuda(),
        "dispositivo": "GPU" if gpus else "CPU",
    }


def aceleracion_torch() -> dict[str, Any] | None:
    """Dispositivos que ve PyTorch (si está instalado)."""
    try:
        import torch
    except ImportError:
        return None
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    return {
        "cuda": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "mps": mps,
        "dispositivo": "cuda" if cuda else ("mps" if mps else "cpu"),
    }


def main() -> dict[str, Any]:
    """Recoge el diagnóstico, lo imprime y lo guarda en ``docs/entorno.json``."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf_info = aceleracion_tensorflow()
    torch_info = aceleracion_torch()
    apple = apple_silicon()
    informe: dict[str, Any] = {
        "python": sys.version.split()[0],
        "entorno": os.environ.get("CONDA_DEFAULT_ENV") or Path(sys.prefix).name,
        "sistema": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "procesador": platform.processor(),
        "nucleos": os.cpu_count(),
        "versiones": {nombre: version_de(nombre) for nombre in LIBRERIAS},
        "aceleracion": resumen_aceleracion(tf_info, torch_info, apple),
        "apple_silicon": apple,
        "tensorflow": tf_info,
        "torch": torch_info,
    }
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe, indent=2, ensure_ascii=False))
    print(f"\nGuardado en {SALIDA}")
    return informe


if __name__ == "__main__":
    main()

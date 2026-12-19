# aire_madrid_ia · Vigía NO₂ Madrid

Sistema de monitorización y predicción de la contaminación por **dióxido de nitrógeno (NO₂)** en Madrid. A partir de las
últimas 24 horas de una estación (NO₂, NO, O₃ y meteorología) predice el NO₂ de las **3 horas siguientes** y lo traduce a
la categoría oficial del **Índice de Calidad del Aire** (BOE-A-2020-10426). El mismo modelo entrenado en Keras se ejecuta
en el navegador con TensorFlow.js.

Proyecto integrador de la primera evaluación de *Programación de Inteligencia Artificial* (JOYFE, curso 2026-2027).
Línea temática C: inteligencia ambiental y ciudades inteligentes.

![Monitor en tiempo real](docs/capturas/web_monitor.png)

## Datos (reales y verificables)

| Fuente | Qué aporta | Enlace |
|---|---|---|
| Ayuntamiento de Madrid, *Calidad del aire. Datos horarios desde 2001* (CC BY 4.0) | NO₂, NO y O₃ horarios de 13 estaciones, años 2023 y 2024, con su código de validación (V/N) | https://datos.madrid.es/dataset/201200-0-calidad-aire-horario |
| Ayuntamiento de Madrid, *Calidad del aire. Estaciones de control* (CC BY 4.0) | Nombre, tipo y coordenadas de cada estación | https://datos.madrid.es/dataset/212629-0-estaciones-control-aire |
| Open-Meteo, *Historical Weather API* (reanálisis ERA5, CC BY 4.0) | Temperatura, humedad, lluvia, presión, viento y radiación por hora en las coordenadas de cada estación | https://open-meteo.com/en/docs/historical-weather-api |

Los ficheros se descubren y descargan a través de la API CKAN del portal
(`https://datos.madrid.es/api/3/action/package_show?id=...`). Los datos crudos (~23 MB) y el Parquet procesado **no se
suben al repositorio**: se regeneran con dos comandos (ver abajo). En `data/sample_data.parquet` hay un recorte real
pequeño (13 estaciones, 1-10 de noviembre de 2024) que usan los tests.

Estaciones: Escuelas Aguirre, Arturo Soria, Villaverde, Farolillo, Casa de Campo, Barajas Pueblo, Plaza del Carmen,
Barrio del Pilar, Parque del Retiro, Ensanche de Vallecas, El Pardo, Juan Carlos I y Tres Olivos (las que miden NO,
NO₂ y O₃ a la vez).

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["1. Ingesta asíncrona (src/ingesta)"]
        CKAN[("API CKAN<br/>datos.madrid.es")] -->|"ZIP horarios + CSV estaciones"| CLI["cliente_api.py<br/>httpx + asyncio.gather<br/>tenacity (429/5xx/timeout)"]
        OM[("Open-Meteo<br/>ERA5")] -->|"JSON por estación y año"| CLI
        CLI --> PYD{"esquemas.py<br/>Pydantic v2"}
    end
    subgraph ETL["2. ETL (src/procesamiento)"]
        PYD --> GEN["generadores + Counter<br/>validar_filas()"]
        GEN --> LIMPIO["pivot, rejilla horaria,<br/>interpolate(limit=3), merge"]
        LIMPIO --> PQ[("dataset .parquet")]
        LIMPIO -.-> INF["informes: groupby,<br/>PCA con np.linalg.svd"]
        PQ --> VEN["ventanas.py<br/>sliding_window_view<br/>partición temporal sin fugas"]
    end
    subgraph Modelo["3. Deep Learning (src/modelos)"]
        VEN --> NET["arquitectura.py<br/>Keras Functional, 2 entradas"]
        NET --> FIT["entrenamiento.py<br/>fit + EarlyStopping +<br/>ModelCheckpoint + ReduceLROnPlateau"]
        FIT --> KERAS[("modelo_no2.keras<br/>+ .weights.h5")]
        KERAS --> EXP["exportar_tfjs.py<br/>model.json + .bin"]
    end
    subgraph Web["4. Web client-side (web/)"]
        EXP --> TFJS["app.js<br/>tf.loadLayersModel<br/>tf.tidy + dispose"]
        PRE["preprocesado.js<br/>(gemelo de caracteristicas.py)"] --> TFJS
        TFJS --> UI["Monitor en tiempo real<br/>+ diagnóstico de CSV"]
    end
```

Qué pasa en el navegador en cada hora del monitor:

```mermaid
sequenceDiagram
    actor Usuario
    participant UI as app.js
    participant PRE as preprocesado.js
    participant TF as TensorFlow.js
    Usuario->>UI: Reproducir (o pega un CSV)
    UI->>PRE: validarFilas() / construirEntradas(24 h)
    PRE-->>UI: secuencia (24, 11) + contexto (20,)
    UI->>TF: tf.tidy(() => modelo.predict([seq, ctx]))
    TF-->>UI: tensor (1, 3)
    UI->>UI: await salida.data() y salida.dispose()
    UI-->>Usuario: NO₂ a +1/+2/+3 h y categoría ICA
```

### El modelo

Red de Keras 3 con **Functional API** y dos entradas (49 139 parámetros):

* **secuencia** `(24, 11)`: últimas 24 horas de NO₂, NO, O₃, temperatura, humedad, precipitación, presión, velocidad del
  viento, dirección del viento (seno y coseno) y radiación → `Normalization` → `Conv1D` → `BatchNormalization` →
  `Conv1D` → `Flatten`.
* **contexto** `(20,)`: hora, día de la semana y mes en seno/coseno, fin de semana y la estación en one-hot → `Dense`.
* Las dos ramas se concatenan → `Dense(64, relu)` → `BatchNormalization` → `Dropout(0.3)` → `Dense(32, relu)` →
  `Dense(3)` → `Rescaling` (salida directamente en µg/m³).

La normalización de entrada y el reescalado de salida van **dentro** del modelo, así la web le pasa valores en bruto.

## Resultados (periodo de test: julio-diciembre de 2024, 55 305 ventanas)

| Horizonte | MAE modelo | MAE persistencia | Mejora | RMSE modelo | RMSE persistencia |
|---|---|---|---|---|---|
| +1 h | 5,00 µg/m³ | 5,67 µg/m³ | 11,8 % | 7,66 | 9,26 |
| +2 h | 6,57 µg/m³ | 9,30 µg/m³ | 29,3 % | 10,15 | 14,63 |
| +3 h | 7,49 µg/m³ | 12,00 µg/m³ | 37,6 % | 11,36 | 18,29 |

*Persistencia* = suponer que dentro de *h* horas habrá el mismo NO₂ que ahora (la referencia que hay que batir).
La categoría ICA predicha acierta en el 90,5 % de las horas (persistencia: 86,8 %).

![Curvas de entrenamiento](docs/curvas.png)

El `EarlyStopping` paró en la época 17 y recuperó los pesos de la 11 (mejor `val_loss`); el `ReduceLROnPlateau` bajó la
tasa de aprendizaje a la mitad en la época 15. Entrenado en la CPU de un Apple M4 en unos 35 s; con la misma semilla,
repetir el entrenamiento da exactamente las mismas cifras. Todo el detalle está en `docs/metricas.json`.

## Instalación

Requisitos: Python ≥ 3.10 (probado con 3.12 en macOS sobre Apple Silicon y en Windows 10) y, para la verificación
opcional de TF.js, Node.js ≥ 18.

```bash
# Opción recomendada: Conda (en macOS se puede instalar con: brew install --cask miniforge)
conda env create -f environment.yml
conda activate ia_proyecto_final

# Alternativa: venv
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Diagnóstico de hardware (CUDA / MPS / CPU) y versiones -> docs/entorno.json
python scripts/diagnostico_hardware.py
```

En un Mac con Apple Silicon el diagnóstico detecta el chip y la GPU Metal (MPS); TensorFlow entrena en la CPU porque no
se instala `tensorflow-metal` (para una red de 49 000 parámetros la CPU es igual de rápida y el resultado es
reproducible).

### Variables de entorno

Ninguna obligatoria: las dos APIs son públicas y **no necesitan clave**, así que no hay `.env`. Opcionales:

| Variable | Para qué |
|---|---|
| `TF_CPP_MIN_LOG_LEVEL=2` | Silenciar los mensajes informativos de TensorFlow |
| `HTTPS_PROXY` | Si la red obliga a usar proxy (httpx lo respeta) |

Si en el futuro se añadiera una API con clave, iría en un `.env` (excluido en `.gitignore`).

## Uso: pipeline completo

```bash
python -m src.ingesta.cliente_api --anios 2023 2024    # 1. descarga (≈15 s); --forzar para repetir
python -m src.procesamiento.etl_pipeline               # 2. ETL (≈3 s) -> data/processed/*.parquet + docs/
python -m src.modelos.entrenamiento                    # 3. entrena (≈35 s en CPU) -> modelos/ + docs/curvas.png
python -m src.modelos.exportar_tfjs                    # 4. exporta a web/modelo/
python -m http.server 8000 --directory web             # 5. abrir http://localhost:8000
```

Hiperparámetros por línea de comandos (validados con Pydantic):
`python -m src.modelos.entrenamiento --epocas 40 --tamano-lote 256 --tasa-aprendizaje 0.001 --dropout 0.3 --ventana 24 --horizonte 3`

Predicción desde la terminal con un CSV de 24 horas:

```bash
python -m src.modelos.inferencia --csv docs/ejemplos/lecturas_validas.csv --estacion 8
python -m src.modelos.inferencia --csv docs/ejemplos/lecturas_invalidas.csv --estacion 8   # Pydantic lo rechaza
```

### Verificar que TF.js predice lo mismo que Keras

```bash
mkdir ../tfjs-check && cd ../tfjs-check && npm init -y && npm install @tensorflow/tfjs@4.22.0 && cd -
node scripts/verificar_tfjs.mjs ../tfjs-check
```

Resultado guardado en `docs/verificacion/resultado_node.txt`: diferencia máxima entre TF.js y Keras de
2,3·10⁻⁵ µg/m³ en 25 ventanas reales y 0 tensores sin liberar.

La web usa TensorFlow.js 4.22.0 (la misma versión verificada) desde una copia local en `web/vendor/tf.min.js`, así que
funciona sin conexión; si esa copia faltara, la carga desde el CDN de jsDelivr.

## Calidad

```bash
pytest --cov=src --cov-report=term-missing    # 140 tests, cobertura 99,5 % (mínimo exigido 85 %)
mypy                                           # modo estricto sobre src/ y scripts/
ruff check src tests scripts                   # estilo, números mágicos, except genéricos...
```

Los tests no usan internet: la red se simula con `MagicMock` y `httpx.MockTransport`, y hay tests específicos de IA
(formas de los tensores, ausencia de NaN/Inf, determinismo con semillas, equivalencia de la capa traducida a TF.js).

## Estructura del repositorio

```
aire_madrid_ia/
├── .gitignore                 # excluye venv, data/raw, data/processed, pesos, .env...
├── README.md
├── requirements.txt           # versiones exactas
├── environment.yml            # entorno Conda ia_proyecto_final
├── pyproject.toml             # configuración de pytest, coverage, mypy y ruff
├── src/
│   ├── config.py              # rutas, URLs y constantes (sin números mágicos repartidos)
│   ├── ingesta/
│   │   ├── cliente_api.py     # httpx + asyncio.gather + tenacity
│   │   └── esquemas.py        # modelos Pydantic v2
│   ├── procesamiento/
│   │   ├── etl_pipeline.py    # ETL con generadores, Counter, defaultdict, pandas -> Parquet
│   │   ├── caracteristicas.py # variables derivadas (gemelo de web/preprocesado.js)
│   │   ├── ventanas.py        # ventanas deslizantes, partición temporal, deque
│   │   └── analisis.py        # PCA/SVD y autovalores con np.linalg
│   └── modelos/
│       ├── arquitectura.py    # red Keras Functional
│       ├── entrenamiento.py   # fit + callbacks + curvas + guardado
│       ├── evaluacion.py      # MAE/RMSE, persistencia, Índice de Calidad del Aire
│       ├── exportar_tfjs.py   # exportador Keras 3 -> TF.js Layers
│       └── inferencia.py      # predicción por CSV y monitor en streaming
├── web/
│   ├── index.html · app.js · styles.css
│   ├── preprocesado.js        # validación y variables derivadas en JS
│   ├── vendor/tf.min.js       # TensorFlow.js 4.22.0 (copia local, Apache 2.0)
│   └── modelo/                # model.json, group1-shard1of1.bin, metadata.json, muestra.json
├── tests/
│   ├── conftest.py · test_ingesta.py · test_etl.py · test_modelos.py
├── scripts/
│   ├── diagnostico_hardware.py
│   └── verificar_tfjs.mjs
├── data/
│   └── sample_data.parquet    # muestra real pequeña (el resto se descarga)
└── docs/                      # curvas, métricas, informes del ETL, capturas, verificación
```

## Licencia de los datos

Datos de calidad del aire © Ayuntamiento de Madrid, publicados con licencia CC BY 4.0. Datos meteorológicos de
Open-Meteo.com (CC BY 4.0), basados en el reanálisis ERA5 de Copernicus. Este proyecto es académico: sus predicciones no
sustituyen a los avisos oficiales.

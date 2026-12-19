/*
 * Vigía NO2 Madrid: interfaz y bucle de inferencia con TensorFlow.js.
 *
 * Gestión de memoria (sesión 9): cada inferencia crea sus tensores dentro de
 * tf.tidy(), que los libera al salir; el tensor de salida que se devuelve se
 * libera a mano con dispose() en cuanto se han leído sus datos. El contador
 * "tensores" de la cabecera debe quedarse quieto aunque el monitor lleve horas
 * funcionando: si subiera, habría una fuga.
 */
"use strict";

const RUTAS = {
  modelo: "modelo/model.json",
  metadata: "modelo/metadata.json",
  muestra: "modelo/muestra.json",
};
const HORAS_VISIBLES = 72;
const MAX_ERRORES_VISIBLES = 8;
const CONSEJOS = [
  "Calidad del aire satisfactoria: actividades al aire libre con normalidad.",
  "Calidad del aire aceptable: actividades al aire libre con normalidad.",
  "Las personas sensibles (asma, problemas cardiacos) deberían plantearse reducir el ejercicio intenso al aire libre.",
  "Personas sensibles: reducir la actividad al aire libre. Resto: vigilar tos, irritación o falta de aire.",
  "Reducir la actividad al aire libre; las personas sensibles deberían evitarla.",
  "Evitar la actividad al aire libre: condiciones de emergencia para la salud.",
];

const $ = (id) => document.getElementById(id);

const app = {
  modelo: null,
  metadata: null,
  muestra: [],
  monitor: {
    tramo: null,
    posicion: 0,
    futuro: [],
    predUnaHora: new Map(), // índice de hora -> predicción hecha una hora antes
    erroresModelo: [],
    erroresPersistencia: [],
    temporizador: null,
    ocupado: false,
  },
};

// --------------------------------------------------------------------------
// Inferencia
// --------------------------------------------------------------------------

/**
 * Ejecuta el modelo con una ventana.
 * @param {number[][]} secuencia (V, F) valores crudos
 * @param {number[]} contexto (C,)
 * @returns {Promise<number[]>} NO2 previsto para +1..+H horas (µg/m3)
 */
async function predecir(secuencia, contexto) {
  const salida = tf.tidy(() => {
    const tSecuencia = tf.tensor3d([secuencia]); // (1, V, F)
    const tContexto = tf.tensor2d([contexto]); // (1, C)
    return app.modelo.predict([tSecuencia, tContexto]); // (1, H): sobrevive al tidy porque se devuelve
  });
  try {
    return Array.from(await salida.data());
  } finally {
    salida.dispose(); // liberación manual del único tensor que sale del tidy
    actualizarMemoria();
  }
}

function calentarModelo() {
  // La primera inferencia compila los shaders de WebGL: mejor hacerla al cargar
  const { ventana, columnas_secuencia: cols, columnas_calendario: cal, estaciones } = app.metadata;
  tf.tidy(() => {
    app.modelo.predict([tf.zeros([1, ventana, cols.length]), tf.zeros([1, cal.length + estaciones.length])]);
  });
}

function actualizarMemoria() {
  $("num-tensores").textContent = tf.memory().numTensors;
}

// --------------------------------------------------------------------------
// Utilidades de interfaz
// --------------------------------------------------------------------------

function marcarEstado(clase, texto) {
  $("estado").className = `estado ${clase}`;
  $("estado-texto").textContent = texto;
}

function formatear(valor) {
  return `${valor.toFixed(0)} µg/m³`;
}

function tarjetaPrediccion(horas, valor) {
  const { indice, nombre } = Preprocesado.categoriaICA(valor, app.metadata.bandas_ica);
  const tarjeta = document.createElement("div");
  tarjeta.className = "tarjeta";
  tarjeta.innerHTML = `<span class="h">+${horas} h</span><span class="v"></span><span class="insignia c${indice}"></span>`;
  tarjeta.querySelector(".v").textContent = formatear(valor);
  tarjeta.querySelector(".insignia").textContent = nombre;
  return tarjeta;
}

function pintarTarjetas(contenedor, prediccion) {
  contenedor.replaceChildren(...prediccion.map((v, i) => tarjetaPrediccion(i + 1, v)));
}

function rellenarSelect(select, opciones) {
  select.replaceChildren(
    ...opciones.map((o) => {
      const opcion = document.createElement("option");
      opcion.value = String(o.codigo);
      opcion.textContent = `${o.nombre} (${o.tipo})`;
      return opcion;
    }),
  );
}

async function cargarJSON(ruta) {
  const respuesta = await fetch(ruta);
  if (!respuesta.ok) throw new Error(`${ruta}: HTTP ${respuesta.status}`);
  return respuesta.json();
}

// --------------------------------------------------------------------------
// Monitor en tiempo real
// --------------------------------------------------------------------------

function reiniciarMonitor() {
  pausar();
  const codigo = Number($("sel-estacion-monitor").value);
  const m = app.monitor;
  m.tramo = app.muestra.find((t) => t.estacion === codigo);
  m.posicion = app.metadata.ventana - 2; // el primer paso deja la ventana completa
  m.futuro = [];
  m.predUnaHora.clear();
  m.erroresModelo = [];
  m.erroresPersistencia = [];
  $("tarjetas-monitor").replaceChildren();
  ["txt-hora", "txt-actual", "mae-modelo", "mae-persistencia"].forEach((id) => { $(id).textContent = "–"; });
  return avanzarHora();
}

async function avanzarHora() {
  const m = app.monitor;
  if (m.ocupado || !m.tramo) return;
  if (m.posicion >= m.tramo.filas.length - 1) {
    pausar();
    return;
  }
  m.ocupado = true;
  try {
    m.posicion += 1;
    const filas = m.tramo.filas;
    const actual = filas[m.posicion];
    const ventana = filas.slice(m.posicion - app.metadata.ventana + 1, m.posicion + 1);
    const { secuencia, contexto } = Preprocesado.construirEntradas(ventana, m.tramo.estacion, app.metadata);
    m.futuro = await predecir(secuencia, contexto);

    // Error de la predicción a +1 h que se hizo en la hora anterior
    if (m.predUnaHora.has(m.posicion)) {
      m.erroresModelo.push(Math.abs(m.predUnaHora.get(m.posicion) - actual.no2));
      m.erroresPersistencia.push(Math.abs(filas[m.posicion - 1].no2 - actual.no2));
    }
    m.predUnaHora.set(m.posicion + 1, m.futuro[0]);
    pintarMonitor(actual);
  } finally {
    m.ocupado = false;
  }
}

function pintarMonitor(actual) {
  const m = app.monitor;
  $("txt-hora").textContent = actual.fecha_hora;
  $("txt-actual").textContent = formatear(actual.no2);
  pintarTarjetas($("tarjetas-monitor"), m.futuro);
  const media = (lista) => lista.reduce((a, b) => a + b, 0) / lista.length;
  if (m.erroresModelo.length) {
    $("mae-modelo").textContent = `${media(m.erroresModelo).toFixed(1)} µg/m³`;
    $("mae-persistencia").textContent = `${media(m.erroresPersistencia).toFixed(1)} µg/m³`;
  }
  dibujarGrafico();
}

function reproducir() {
  const m = app.monitor;
  if (m.temporizador) {
    pausar();
    return;
  }
  $("btn-reproducir").textContent = "Pausa";
  const ciclo = async () => {
    await avanzarHora();
    if (m.temporizador) m.temporizador = setTimeout(ciclo, Number($("rng-velocidad").value));
  };
  m.temporizador = setTimeout(ciclo, 0);
}

function pausar() {
  clearTimeout(app.monitor.temporizador);
  app.monitor.temporizador = null;
  $("btn-reproducir").textContent = "Reproducir";
}

// --------------------------------------------------------------------------
// Gráfico (canvas, sin librerías)
// --------------------------------------------------------------------------

function color(variable) {
  return getComputedStyle(document.documentElement).getPropertyValue(variable).trim();
}

function dibujarGrafico() {
  const lienzo = $("grafico");
  const ctx = lienzo.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const ancho = lienzo.clientWidth;
  const alto = lienzo.clientHeight;
  lienzo.width = ancho * ratio;
  lienzo.height = alto * ratio;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, ancho, alto);

  const m = app.monitor;
  const filas = m.tramo.filas;
  const horizonte = m.futuro.length;
  const desde = Math.max(0, m.posicion - HORAS_VISIBLES + 1);
  const hasta = m.posicion + horizonte;
  const margen = { izq: 40, der: 10, arr: 10, abj: 24 };
  const visibles = filas.slice(desde, m.posicion + 1).map((f) => f.no2);
  const maximo = Math.max(100, ...visibles, ...m.futuro) * 1.1;
  const x = (i) => margen.izq + ((i - desde) / (hasta - desde)) * (ancho - margen.izq - margen.der);
  const y = (v) => alto - margen.abj - (v / maximo) * (alto - margen.arr - margen.abj);

  // Fondo con las bandas del ICA (muy suaves)
  let inferior = 0;
  app.metadata.bandas_ica.forEach((banda, i) => {
    if (inferior < maximo) {
      ctx.fillStyle = color(`--ica-${i}`);
      ctx.globalAlpha = 0.12;
      ctx.fillRect(margen.izq, y(Math.min(banda.hasta, maximo)), ancho - margen.izq - margen.der, y(inferior) - y(Math.min(banda.hasta, maximo)));
    }
    inferior = banda.hasta;
  });
  ctx.globalAlpha = 1;

  // Ejes y etiquetas
  ctx.fillStyle = color("--tenue");
  ctx.strokeStyle = color("--borde");
  ctx.font = "11px system-ui, sans-serif";
  ctx.lineWidth = 1;
  for (let v = 0; v <= maximo; v += 40) {
    ctx.beginPath();
    ctx.moveTo(margen.izq, y(v));
    ctx.lineTo(ancho - margen.der, y(v));
    ctx.stroke();
    ctx.fillText(String(v), 6, y(v) + 4);
  }
  for (let i = desde; i <= m.posicion; i += 1) {
    if (filas[i].fecha_hora.endsWith("00:00")) ctx.fillText(filas[i].fecha_hora.slice(5, 10), x(i) - 14, alto - 6);
  }

  // Serie medida
  trazar(ctx, filas.slice(desde, m.posicion + 1).map((f, k) => [x(desde + k), y(f.no2)]), color("--real"), []);
  // Predicciones a +1 h hechas en la hora anterior
  const puntosPred = [];
  for (let i = desde; i <= m.posicion + 1; i += 1) {
    if (m.predUnaHora.has(i)) puntosPred.push([x(i), y(m.predUnaHora.get(i))]);
  }
  trazar(ctx, puntosPred, color("--pred"), [5, 4]);
  // Próximas horas
  const futuro = [[x(m.posicion), y(filas[m.posicion].no2)], ...m.futuro.map((v, k) => [x(m.posicion + k + 1), y(v)])];
  trazar(ctx, futuro, color("--futuro"), []);
  ctx.fillStyle = color("--futuro");
  futuro.slice(1).forEach(([px, py]) => {
    ctx.beginPath();
    ctx.arc(px, py, 3, 0, 2 * Math.PI);
    ctx.fill();
  });
}

function trazar(ctx, puntos, trazo, discontinua) {
  if (puntos.length < 2) return;
  ctx.strokeStyle = trazo;
  ctx.lineWidth = 2;
  ctx.setLineDash(discontinua);
  ctx.beginPath();
  puntos.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
  ctx.stroke();
  ctx.setLineDash([]);
}

// --------------------------------------------------------------------------
// Diagnóstico con datos del usuario
// --------------------------------------------------------------------------

function rellenarEjemplo() {
  const codigo = Number($("sel-estacion-csv").value);
  const tramo = app.muestra.find((t) => t.estacion === codigo) || app.muestra[0];
  const columnas = app.metadata.columnas_csv;
  const filas = tramo.filas.slice(0, app.metadata.ventana);
  const lineas = [columnas.join(","), ...filas.map((f) => columnas.map((c) => f[c]).join(","))];
  $("txt-csv").value = lineas.join("\n");
  $("sel-estacion-csv").value = String(tramo.estacion);
}

function leerArchivo(evento) {
  const archivo = evento.target.files[0];
  if (!archivo) return;
  const lector = new FileReader();
  lector.onload = () => { $("txt-csv").value = String(lector.result); };
  lector.onerror = () => mostrarErrores([`No se pudo leer el archivo: ${lector.error}`]);
  lector.readAsText(archivo);
}

function mostrarErrores(errores) {
  const caja = $("errores-csv");
  const lista = document.createElement("ul");
  errores.slice(0, MAX_ERRORES_VISIBLES).forEach((e) => {
    const li = document.createElement("li");
    li.textContent = e; // textContent: nunca se interpreta HTML que venga del usuario
    lista.appendChild(li);
  });
  const resto = errores.length - MAX_ERRORES_VISIBLES;
  caja.replaceChildren(`No se ha ejecutado el modelo: hay ${errores.length} problema(s) en los datos.`, lista);
  if (resto > 0) caja.append(`…y ${resto} más.`);
  caja.hidden = false;
  $("resultado-csv").hidden = true;
}

async function analizarCSV() {
  const { cabecera, filas } = Preprocesado.parsearCSV($("txt-csv").value);
  const errores = Preprocesado.validarFilas(cabecera, filas, app.metadata);
  if (errores.length) {
    mostrarErrores(errores);
    return;
  }
  const ultimas = filas.slice(-app.metadata.ventana);
  const codigo = Number($("sel-estacion-csv").value);
  const { secuencia, contexto } = Preprocesado.construirEntradas(ultimas, codigo, app.metadata);
  const prediccion = await predecir(secuencia, contexto);
  $("errores-csv").hidden = true;
  $("txt-ultima-hora").textContent = ultimas[ultimas.length - 1].fecha_hora;
  pintarTarjetas($("tarjetas-csv"), prediccion);
  const peor = Math.max(...prediccion.map((v) => Preprocesado.categoriaICA(v, app.metadata.bandas_ica).indice));
  $("txt-consejo").textContent = CONSEJOS[peor];
  $("resultado-csv").hidden = false;
}

// --------------------------------------------------------------------------
// Arranque
// --------------------------------------------------------------------------

function pintarInformacionModelo() {
  const { metricas_test: met, bandas_ica: bandas, columnas_csv: cols, ventana } = app.metadata;
  const cuerpo = document.querySelector("#tabla-metricas tbody");
  cuerpo.replaceChildren(
    ...met.modelo.mae.map((mae, i) => {
      const tr = document.createElement("tr");
      [`+${i + 1} h`, `${mae.toFixed(1)} µg/m³`, `${met.persistencia.mae[i].toFixed(1)} µg/m³`, `${met.mejora_mae_pct[i]} %`]
        .forEach((texto) => { const td = document.createElement("td"); td.textContent = texto; tr.appendChild(td); });
      return tr;
    }),
  );
  let desde = 0;
  $("lista-bandas").replaceChildren(
    ...bandas.map((b, i) => {
      const li = document.createElement("li");
      li.className = `insignia c${i}`;
      li.textContent = `${b.nombre}: ${desde}–${b.hasta}`;
      desde = b.hasta + 1;
      return li;
    }),
  );
  $("txt-columnas").textContent = cols.join(",");
  $("txt-ventana").textContent = ventana;
}

async function iniciar() {
  try {
    await tf.ready();
    const [metadata, muestra, modelo] = await Promise.all([
      cargarJSON(RUTAS.metadata),
      cargarJSON(RUTAS.muestra),
      tf.loadLayersModel(RUTAS.modelo),
    ]);
    Object.assign(app, { metadata, muestra, modelo });
    calentarModelo();
    actualizarMemoria();

    rellenarSelect($("sel-estacion-monitor"), muestra.map((t) => ({ codigo: t.estacion, nombre: t.nombre, tipo: t.tipo })));
    rellenarSelect($("sel-estacion-csv"), metadata.estaciones);
    pintarInformacionModelo();

    $("btn-reproducir").addEventListener("click", reproducir);
    $("btn-paso").addEventListener("click", () => { pausar(); avanzarHora(); });
    $("btn-reiniciar").addEventListener("click", reiniciarMonitor);
    $("sel-estacion-monitor").addEventListener("change", reiniciarMonitor);
    $("rng-velocidad").addEventListener("input", (e) => { $("txt-velocidad").textContent = `${e.target.value} ms/hora`; });
    $("btn-ejemplo").addEventListener("click", rellenarEjemplo);
    $("btn-analizar").addEventListener("click", analizarCSV);
    $("inp-archivo").addEventListener("change", leerArchivo);
    window.addEventListener("resize", () => { if (app.monitor.tramo) dibujarGrafico(); });
    document.querySelectorAll("button").forEach((b) => { b.disabled = false; });

    marcarEstado("listo", `Modelo listo · backend ${tf.getBackend()}`);
    await reiniciarMonitor();
  } catch (error) {
    console.error(error);
    marcarEstado("fallo", `No se pudo cargar el modelo (${error.message}). Sirve la carpeta web con: python -m http.server`);
  }
}

// Los pesos del modelo viven en memoria (GPU si hay WebGL): se liberan al salir
window.addEventListener("pagehide", () => {
  pausar();
  if (app.modelo) app.modelo.dispose();
});

iniciar();

/*
 * Preprocesado de la web: gemelo de src/procesamiento/caracteristicas.py.
 *
 * Son funciones puras (no tocan el DOM ni TensorFlow.js), así se pueden
 * reutilizar en Node para comprobar que dan EXACTAMENTE lo mismo que Python
 * (scripts/verificar_tfjs.mjs). Si una fórmula cambia en Python, hay que
 * cambiarla aquí: si no, el modelo recibiría datos distintos a los de
 * entrenamiento (train-serve skew).
 */
(function (raiz, fabrica) {
  const api = fabrica();
  if (typeof module === "object" && module.exports) {
    module.exports = api; // Node
  } else {
    raiz.Preprocesado = api; // navegador
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const HORAS_DIA = 24;
  const DIAS_SEMANA = 7;
  const MESES_ANIO = 12;
  const PRIMER_DIA_FIN_DE_SEMANA = 5; // lunes = 0 ... sábado = 5 (como pandas)
  const MS_POR_HORA = 3600 * 1000;
  const PATRON_FECHA = /^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})$/;

  // Rangos físicos admitidos (los mismos que LecturaHoraria en esquemas.py)
  const RANGOS = {
    no2: [0, 1000], no: [0, 1000], o3: [0, 1000],
    temperatura: [-30, 50], humedad: [0, 100], precipitacion: [0, 200],
    presion: [800, 1100], viento_vel: [0, 200], viento_dir: [0, 360],
    radiacion: [0, 1500],
  };

  /** Convierte "2024-11-05 14:00" en sus partes (sin zonas horarias de por medio). */
  function parsearFecha(texto) {
    const m = PATRON_FECHA.exec(String(texto).trim());
    if (!m) return null;
    const [anio, mes, dia, hora, minuto] = m.slice(1).map(Number);
    const ms = Date.UTC(anio, mes - 1, dia, hora, minuto);
    const comprobacion = new Date(ms);
    // Rechaza fechas imposibles tipo 2024-02-30 (Date las "arreglaría" sola)
    if (comprobacion.getUTCMonth() !== mes - 1 || comprobacion.getUTCDate() !== dia || hora > 23) return null;
    return { anio, mes, dia, hora, minuto, ms };
  }

  /** Dirección del viento en grados -> [seno, coseno]. */
  function codificarViento(grados) {
    const rad = (grados * Math.PI) / 180;
    return [Math.sin(rad), Math.cos(rad)];
  }

  function ciclo(valor, periodo) {
    const angulo = (2 * Math.PI * valor) / periodo;
    return [Math.sin(angulo), Math.cos(angulo)];
  }

  /** Las 7 variables de calendario, en el orden de COLUMNAS_CALENDARIO. */
  function calendario(fecha) {
    const diaSemana = (new Date(Date.UTC(fecha.anio, fecha.mes - 1, fecha.dia)).getUTCDay() + 6) % 7;
    const [hs, hc] = ciclo(fecha.hora, HORAS_DIA);
    const [ds, dc] = ciclo(diaSemana, DIAS_SEMANA);
    const [ms, mc] = ciclo(fecha.mes - 1, MESES_ANIO);
    return [hs, hc, ds, dc, diaSemana >= PRIMER_DIA_FIN_DE_SEMANA ? 1 : 0, ms, mc];
  }

  /** Una fila (objeto con columnas crudas) -> vector en el orden de columnas_secuencia. */
  function filaASecuencia(fila, columnasSecuencia) {
    const [vs, vc] = codificarViento(fila.viento_dir);
    const derivadas = { viento_sin: vs, viento_cos: vc };
    return columnasSecuencia.map((c) => (c in derivadas ? derivadas[c] : fila[c]));
  }

  /**
   * Construye las dos entradas del modelo a partir de las últimas `ventana` filas.
   * Devuelve { secuencia: (V, F), contexto: (C,) } como arrays normales.
   */
  function construirEntradas(filas, codigoEstacion, metadata) {
    const ultimas = filas.slice(-metadata.ventana);
    const secuencia = ultimas.map((f) => filaASecuencia(f, metadata.columnas_secuencia));
    const fechaFinal = parsearFecha(ultimas[ultimas.length - 1].fecha_hora);
    const oneHot = metadata.estaciones.map((e) => (e.codigo === codigoEstacion ? 1 : 0));
    return { secuencia, contexto: calendario(fechaFinal).concat(oneHot) };
  }

  /** CSV sencillo (coma o punto y coma) -> { cabecera, filas } con números ya convertidos. */
  function parsearCSV(texto) {
    const lineas = String(texto).split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
    if (lineas.length === 0) return { cabecera: [], filas: [] };
    const separador = lineas[0].includes(";") ? ";" : ",";
    const cabecera = lineas[0].split(separador).map((c) => c.trim().toLowerCase());
    const filas = lineas.slice(1).map((linea) => {
      const celdas = linea.split(separador).map((c) => c.trim());
      const fila = {};
      cabecera.forEach((col, i) => {
        const celda = celdas[i] === undefined ? "" : celdas[i];
        fila[col] = col === "fecha_hora" ? celda : (celda === "" ? NaN : Number(celda.replace(",", ".")));
      });
      return fila;
    });
    return { cabecera, filas };
  }

  /**
   * Valida lo que mete el usuario ANTES de tocar el modelo.
   * Devuelve una lista de errores legibles (vacía si todo está bien).
   */
  function validarFilas(cabecera, filas, metadata) {
    const errores = [];
    const faltan = metadata.columnas_csv.filter((c) => !cabecera.includes(c));
    if (faltan.length) {
      errores.push(`Faltan columnas: ${faltan.join(", ")}`);
      return errores;
    }
    if (filas.length < metadata.ventana) {
      errores.push(`Hacen falta al menos ${metadata.ventana} horas y hay ${filas.length}.`);
    }
    let anterior = null;
    filas.forEach((fila, i) => {
      const n = i + 2; // número de línea en el CSV (la 1 es la cabecera)
      const fecha = parsearFecha(fila.fecha_hora);
      if (!fecha) {
        errores.push(`Línea ${n}: fecha "${fila.fecha_hora}" no válida (formato AAAA-MM-DD HH:MM).`);
        anterior = null; // no encadenar un segundo error por la misma fecha
      } else {
        if (fecha.minuto !== 0) errores.push(`Línea ${n}: la hora debe ser en punto.`);
        if (anterior && fecha.ms - anterior.ms !== MS_POR_HORA) {
          errores.push(`Línea ${n}: las horas deben ser consecutivas (sin huecos ni repetidas).`);
        }
        anterior = fecha;
      }
      Object.entries(RANGOS).forEach(([col, [min, max]]) => {
        const v = fila[col];
        if (!Number.isFinite(v)) errores.push(`Línea ${n}: "${col}" vacío o no numérico.`);
        else if (v < min || v > max) errores.push(`Línea ${n}: "${col}" = ${v} fuera de [${min}, ${max}].`);
      });
    });
    return errores;
  }

  /** Categoría del Índice de Calidad del Aire para un valor de NO2. */
  function categoriaICA(valor, bandas) {
    const indice = bandas.findIndex((b) => valor <= b.hasta);
    const i = indice === -1 ? bandas.length - 1 : indice;
    return { indice: i, nombre: bandas[i].nombre };
  }

  return {
    RANGOS, parsearFecha, codificarViento, calendario, filaASecuencia,
    construirEntradas, parsearCSV, validarFilas, categoriaICA,
  };
});

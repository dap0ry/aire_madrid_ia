// Comprueba que el modelo exportado a TensorFlow.js predice lo mismo que Keras
// y que web/preprocesado.js construye las mismas entradas que Python.
//
// Uso (desde la raíz del repo, con @tensorflow/tfjs instalado en otra carpeta):
//   node scripts/verificar_tfjs.mjs <carpeta_con_node_modules>
//
// Lee:  web/modelo/model.json + group1-shard1of1.bin, web/modelo/metadata.json
//       docs/verificacion/referencia_keras.json (lo genera exportar_tfjs.py)
// Sale con código 1 si alguna diferencia supera la tolerancia.

import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const raiz = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const carpetaTfjs = process.argv[2];
if (!carpetaTfjs) {
  console.error("Indica la carpeta que contiene node_modules/@tensorflow/tfjs");
  process.exit(2);
}
const tf = require(path.join(path.resolve(carpetaTfjs), "node_modules", "@tensorflow", "tfjs"));
const pre = require(path.join(raiz, "web", "preprocesado.js"));

const TOL_ENTRADAS = 1e-6; // error RELATIVO: mismas fórmulas, solo redondeo float32
const TOL_SALIDA = 1e-2; // µg/m3: muy por debajo de la resolución del dato (1 µg/m3)

const leerJSON = (ruta) => JSON.parse(readFileSync(path.join(raiz, ruta), "utf-8"));
const modeloJSON = leerJSON("web/modelo/model.json");
const metadata = leerJSON("web/modelo/metadata.json");
const ref = leerJSON("docs/verificacion/referencia_keras.json");

// IOHandler propio: tf.loadLayersModel lee del disco en vez de por HTTP
const binario = readFileSync(path.join(raiz, "web", "modelo", "group1-shard1of1.bin"));
const manejador = {
  load: async () => ({
    modelTopology: modeloJSON.modelTopology,
    weightSpecs: modeloJSON.weightsManifest[0].weights,
    weightData: binario.buffer.slice(binario.byteOffset, binario.byteOffset + binario.byteLength),
    format: modeloJSON.format,
    generatedBy: modeloJSON.generatedBy,
    convertedBy: modeloJSON.convertedBy,
  }),
};

const maxDif = (a, b) => Math.max(...a.flat(2).map((v, i) => Math.abs(v - b.flat(2)[i])));
// Relativa: la presión (~940 hPa) en float32 ya tiene un redondeo de ~6e-5
const maxDifRel = (a, b) =>
  Math.max(...a.flat(2).map((v, i) => Math.abs(v - b.flat(2)[i]) / Math.max(1, Math.abs(b.flat(2)[i]))));

const modelo = await tf.loadLayersModel(manejador);
console.log(`TF.js ${tf.version.tfjs} | backend ${tf.getBackend()} | capas: ${modelo.layers.length}`);

const V = metadata.ventana;
let peorEntrada = 0;
let peorSalida = 0;
const tensoresAntes = tf.memory().numTensors;
for (let i = 0; i < ref.prediccion_keras.length; i += 1) {
  const filas = ref.filas.slice(i, i + V);
  const { secuencia, contexto } = pre.construirEntradas(filas, ref.estacion, metadata);
  peorEntrada = Math.max(peorEntrada, maxDifRel(secuencia, ref.secuencia[i]), maxDifRel(contexto, ref.contexto[i]));
  const salida = tf.tidy(() => modelo.predict([tf.tensor3d([secuencia]), tf.tensor2d([contexto])]));
  const valores = Array.from(await salida.data());
  salida.dispose();
  peorSalida = Math.max(peorSalida, maxDif(valores, ref.prediccion_keras[i]));
}
const fugas = tf.memory().numTensors - tensoresAntes;

console.log(`Ventanas comparadas: ${ref.prediccion_keras.length}`);
console.log(`Máx. diferencia relativa en entradas (JS vs Python): ${peorEntrada.toExponential(2)}`);
console.log(`Máx. diferencia en predicción (TF.js vs Keras): ${peorSalida.toExponential(2)} µg/m3`);
console.log(`Tensores sin liberar tras el bucle: ${fugas}`);
modelo.dispose();

const ok = peorEntrada < TOL_ENTRADAS && peorSalida < TOL_SALIDA && fugas === 0;
console.log(ok ? "RESULTADO: OK, TF.js reproduce el modelo de Keras" : "RESULTADO: DIFERENCIAS FUERA DE TOLERANCIA");
process.exit(ok ? 0 : 1);

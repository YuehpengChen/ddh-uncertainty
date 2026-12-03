import {supportsWasmSimd, loadScalarRuntime} from './runtime/scalar/fallback.mjs';
import {grayscaleFromRgba, predictGraf} from './graf-pipeline.mjs';

const here = path => new URL(path, import.meta.url).href;

async function publicFile(path, json = false) {
  const response = await fetch(here(path), {cache: 'no-store', credentials: 'omit', referrerPolicy: 'no-referrer'});
  if (!response.ok) throw new Error('Could not download a model file. Check your connection and try again.');
  return json ? response.json() : new Uint8Array(await response.arrayBuffer());
}

async function loadRuntime() {
  if (!supportsWasmSimd()) return loadScalarRuntime();
  const ort = await import('./runtime/ort.wasm.min.mjs');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = here('./runtime/');
  ort.env.wasm.wasmBinary = await publicFile('./runtime/ort-wasm-simd-threaded.wasm');
  return ort;
}

// Each job has its own worker. The page terminates it on result, cancellation, or navigation.
self.onmessage = async ({data}) => {
  if (data?.type !== 'predict') return;
  const {id, rgba, width, height} = data;
  const progress = message => self.postMessage({id,type:'progress',message});
  try {
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        !(rgba instanceof ArrayBuffer) || rgba.byteLength !== width * height * 4) throw new Error('Invalid image dimensions.');
    const pixels = new Uint8Array(rgba);
    const gray = grayscaleFromRgba(pixels, width, height);
    pixels.fill(0);
    progress('Loading model on this device…');
    const names = ['locators', 'patches', 'drawings', 'center'];
    const [ort, constants, models] = await Promise.all([
      loadRuntime(), publicFile('./model/constants.json', true),
      Promise.all(names.map(name => publicFile('./model/' + name + '.onnx')))
    ]);
    const sessions = {};
    for (let i = 0; i < names.length; i++) {
      sessions[names[i]] = await ort.InferenceSession.create(models[i], {executionProviders:['wasm']});
    }
    progress('Measuring five landmark drawings on this device…');
    const result = await predictGraf(ort, sessions, constants, {gray, width, height});
    gray.fill(0);
    self.postMessage({id, type:'result', result});
  } catch (error) {
    self.postMessage({id, type:'error', message: error?.message || 'This browser could not run the model.'});
  }
};

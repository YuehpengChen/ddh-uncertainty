// Test the SIMD instructions required by ONNX Runtime 1.22 (MIT, Microsoft).
export function supportsWasmSimd() {
  if (typeof WebAssembly !== 'object') throw new Error('This browser needs WebAssembly to run the model.');
  return WebAssembly.validate(new Uint8Array([
    0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,10,30,1,28,0,65,0,253,15,253,12,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,253,186,1,26,11
  ]));
}

export async function loadScalarRuntime() {
  const {default: ort} = await import('./ort.wasm.min.mjs');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.simd = false;
  ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
  return ort;
}

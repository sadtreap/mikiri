// Load the engine's own configuration before the WebAssembly module starts.
Module['preRun'] = [].concat(Module['preRun'] || [], () => {
  addRunDependency('mikiri.json');
  fetch(new URL('mikiri.json', import.meta.url))
    .then(response => {
      if (!response.ok) throw new Error('mikiri: cannot load mikiri.json');
      return response.text();
    })
    .then(text => {
      FS.writeFile('/mikiri.json', text);
      removeRunDependency('mikiri.json');
    })
    .catch(abort);
});

Module['mikiriLoadModel'] = (bytes) => {
  Module['mikiriModelBytes'] = bytes instanceof ArrayBuffer ? new Uint8Array(bytes) : bytes;
  try {
    return Module['_mikiri_wasm_load_model'](bytes.byteLength);
  } finally {
    Module['mikiriModelBytes'] = undefined;
  }
};

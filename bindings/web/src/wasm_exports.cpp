// Emscripten WASM SIMD128 entry points for Mikiri.
// Re-exports the exact C ABI from core/c_api.h and riichi/session_c_api.h so browsers
// can run either full WASM SIMD128 inference or WASM-encoder + WebGPU-transformer hybrid mode.

#include "mikiri/core/c_api.h"
#include "mikiri/riichi/session_c_api.h"

#ifdef __EMSCRIPTEN__
#include "mikiri/core/c_api_internal.hpp"
#include <emscripten/emscripten.h>
#include <exception>
#include <utility>
#include <vector>
#define MIKIRI_WASM_KEEP EMSCRIPTEN_KEEPALIVE

EM_JS(int, copy_model_bytes, (uint8_t* dst, size_t size), {
    const bytes = Module['mikiriModelBytes'];
    if (!bytes || bytes.byteLength !== size || bytes.length !== size) return 0;
    try {
        HEAPU8.set(bytes, dst >>> 0);
        return 1;
    } catch (error) {
        return 0;
    }
});
#else
#define MIKIRI_WASM_KEEP
#endif

extern "C" {

// Anchor symbol ensuring the linker preserves all required C ABI symbols.
MIKIRI_WASM_KEEP int32_t mikiri_wasm_abi_version(void) {
    return 1;
}

#ifdef __EMSCRIPTEN__
MIKIRI_WASM_KEEP mikiri_model_t* mikiri_wasm_load_model(size_t size) {
    mikiri::clear_last_error();
    try {
        std::vector<uint8_t> buffer(size);
        if (!copy_model_bytes(buffer.data(), size)) {
            mikiri::set_last_error("mikiri: invalid WASM model buffer");
            return nullptr;
        }
        return new mikiri_model_t(mikiri::MikiriModel::load_bytes(std::move(buffer)));
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    }
}
#endif

}  // extern "C"

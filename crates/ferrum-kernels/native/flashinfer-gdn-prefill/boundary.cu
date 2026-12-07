#include <stddef.h>
// The generated header is architecture-specific device code built from the
// pinned Apache-2.0 FlashInfer source. CUDA module lifetime belongs to Rust.
alignas(16) static const unsigned char module[] = {
#include "gdn_cubin.inc"
};
extern "C" __attribute__((visibility("default"))) const unsigned char*
ferrum_flashinfer_gdn_sm121a_cubin_v1(size_t* size) {
    if (!size) return nullptr;
    *size = sizeof(module);
    return module;
}

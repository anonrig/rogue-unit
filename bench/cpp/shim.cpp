// C ABI over the simdutf C++ API, for the benchmarks.
#include "simdutf/simdutf.cpp"

#include <cstddef>
#include <cstdint>

extern "C" {

bool bench_simdutf_validate_utf8(const char* buf, size_t len) {
  return simdutf::validate_utf8(buf, len);
}

// Returns the error position, or SIZE_MAX if the input is valid.
size_t bench_simdutf_validate_utf8_with_errors(const char* buf, size_t len) {
  simdutf::result r = simdutf::validate_utf8_with_errors(buf, len);
  return r.error == simdutf::error_code::SUCCESS ? SIZE_MAX : r.count;
}

bool bench_simdutf_validate_utf16le(const char16_t* buf, size_t len) {
  return simdutf::validate_utf16le(buf, len);
}

size_t bench_simdutf_validate_utf16le_with_errors(const char16_t* buf, size_t len) {
  simdutf::result r = simdutf::validate_utf16le_with_errors(buf, len);
  return r.error == simdutf::error_code::SUCCESS ? SIZE_MAX : r.count;
}

void bench_simdutf_to_well_formed_utf16le(const char16_t* input, size_t len, char16_t* output) {
  simdutf::to_well_formed_utf16le(input, len, output);
}

}  // extern "C"

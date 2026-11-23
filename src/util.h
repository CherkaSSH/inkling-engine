#pragma once
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

[[noreturn]] __attribute__((format(printf, 1, 2))) inline void die(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("fatal: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline float fp16_to_f32(uint16_t h) {
    _Float16 f;
    memcpy(&f, &h, 2);
    return (float) f;
}
inline uint16_t f32_to_fp16(float x) {
    _Float16 f = (_Float16) x;
    uint16_t h;
    memcpy(&h, &f, 2);
    return h;
}

// What the g++ programs here need to build with Visual C++ as well.
#pragma once
#ifdef _MSC_VER
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#define __builtin_popcount(x) ((int)__popcnt((unsigned)(x)))
#define __builtin_popcountll(x) ((int)__popcnt64(x))
static inline int ctz_(unsigned x) { unsigned long i; _BitScanForward(&i, x); return i; }
static inline int clz_(unsigned x) { unsigned long i; _BitScanReverse(&i, x); return 31 - i; }
#define __builtin_ctz ctz_
#define __builtin_clz clz_
#define THREADS 10
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define THREADS 20
#endif
#include <cstddef>
// A file as memory, read only. Null if it is not there.
static const char *mapped(const char *path, size_t &size) {
#ifdef _MSC_VER
  HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr); LARGE_INTEGER n; if (f == INVALID_HANDLE_VALUE || !GetFileSizeEx(f, &n)) return nullptr; size = n.QuadPart;
  HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr); CloseHandle(f); return m ? (const char *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
#else
  int f = open(path, O_RDONLY); struct stat sb; if (f < 0 || fstat(f, &sb)) return nullptr; size = sb.st_size; void *p = mmap(0, size, PROT_READ, MAP_SHARED, f, 0); close(f); return p == MAP_FAILED ? nullptr : (const char *)p;
#endif
}

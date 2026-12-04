#pragma once
using HMODULE = void*;
using FARPROC = int (*)();
constexpr unsigned LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x800;
HMODULE LoadLibraryExA(const char*, void*, unsigned);
FARPROC GetProcAddress(HMODULE, const char*);
int FreeLibrary(HMODULE);
#include <cstdlib>
#include <cstring>
inline unsigned GetEnvironmentVariableA(const char* name, char* buffer, unsigned size) {
  const char* const value = std::getenv(name);
  if (!value) return 0;
  const unsigned length = static_cast<unsigned>(std::strlen(value));
  if (length >= size) return length + 1;
  std::memcpy(buffer, value, length + 1);
  return length;
}

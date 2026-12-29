#pragma once

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#include "services.h"
#endif

#ifndef MOM_TLS_NO_OPENSSL
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/x509v3.h>
#endif

namespace mom::runtime {

class TlsError final : public std::runtime_error {
public:
  std::string code;
  TlsError(std::string code, std::string message) : std::runtime_error(std::move(message)), code(std::move(code)) {}
};

// Node's IPv6 zone syntax after hostname[zone] == '%': one nonempty run of ASCII alnum, '-', '.'
// or ':'. Both net.isIP and TLS identity use it, so a malformed scope can never turn a DNS/IPv4
// name into an IP literal or certificate IP identity.
inline bool validIpv6Scope(const std::string& hostname, size_t zone) {
  if (!zone || zone + 1 >= hostname.size() || hostname.find('%', zone + 1) != std::string::npos) { return false; }
  for (size_t index = zone + 1; index < hostname.size(); ++index) {
    const auto c = static_cast<unsigned char>(hostname[index]);
    const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    const bool digit = c >= '0' && c <= '9';
    if (!alpha && !digit && c != '-' && c != '.' && c != ':') { return false; }
  }
  return true;
}

#ifndef MOM_TLS_NO_OPENSSL
inline const char* verificationCode(long error) {
  // Preserve actionable OpenSSL/Node authorization codes without relaxing verification.
#define MOM_TLS_VERIFY_ERROR(name) \
  case X509_V_ERR_##name: return #name
  switch (error) {
    MOM_TLS_VERIFY_ERROR(DEPTH_ZERO_SELF_SIGNED_CERT);
    MOM_TLS_VERIFY_ERROR(SELF_SIGNED_CERT_IN_CHAIN);
    MOM_TLS_VERIFY_ERROR(UNABLE_TO_GET_ISSUER_CERT_LOCALLY);
    MOM_TLS_VERIFY_ERROR(UNABLE_TO_VERIFY_LEAF_SIGNATURE);
    MOM_TLS_VERIFY_ERROR(CERT_HAS_EXPIRED);
    MOM_TLS_VERIFY_ERROR(CERT_NOT_YET_VALID);
    MOM_TLS_VERIFY_ERROR(UNABLE_TO_GET_ISSUER_CERT);
    MOM_TLS_VERIFY_ERROR(UNABLE_TO_DECRYPT_CERT_SIGNATURE);
    MOM_TLS_VERIFY_ERROR(UNABLE_TO_DECODE_ISSUER_PUBLIC_KEY);
    MOM_TLS_VERIFY_ERROR(CERT_SIGNATURE_FAILURE);
    MOM_TLS_VERIFY_ERROR(ERROR_IN_CERT_NOT_BEFORE_FIELD);
    MOM_TLS_VERIFY_ERROR(ERROR_IN_CERT_NOT_AFTER_FIELD);
    MOM_TLS_VERIFY_ERROR(CERT_REVOKED);
    MOM_TLS_VERIFY_ERROR(INVALID_PURPOSE);
    MOM_TLS_VERIFY_ERROR(INVALID_CA);
    MOM_TLS_VERIFY_ERROR(CERT_UNTRUSTED);
    MOM_TLS_VERIFY_ERROR(CERT_REJECTED);
    MOM_TLS_VERIFY_ERROR(PATH_LENGTH_EXCEEDED);
    MOM_TLS_VERIFY_ERROR(CERT_CHAIN_TOO_LONG);
#undef MOM_TLS_VERIFY_ERROR
  case X509_V_OK: return "";
  case X509_V_ERR_HOSTNAME_MISMATCH:
  case X509_V_ERR_IP_ADDRESS_MISMATCH: return "ERR_TLS_CERT_ALTNAME_INVALID";
  default: return "CERTIFICATE_VERIFY_FAILED";
  }
}

// Match Node's PeerCertificate.fingerprint256 representation (uppercase, colon-separated SHA-256).
inline std::string certificateFingerprint256(X509* certificate) {
  if (!certificate) { return {}; }
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int length = 0;
  if (X509_digest(certificate, EVP_sha256(), digest, &length) != 1 || length != 32) {
    ERR_clear_error();
    return {};
  }
  static constexpr char hex[] = "0123456789ABCDEF";
  std::string result;
  result.reserve(95);
  for (unsigned int index = 0; index < length; ++index) {
    if (index) { result.push_back(':'); }
    result.push_back(hex[digest[index] >> 4]);
    result.push_back(hex[digest[index] & 0x0f]);
  }
  return result;
}

// Certificate IP SANs contain address bytes, not the routing scope retained by the socket layer.
inline std::unique_ptr<ASN1_OCTET_STRING, decltype(&ASN1_OCTET_STRING_free)> verificationIp(
    const std::string& hostname) {
  std::unique_ptr<ASN1_OCTET_STRING, decltype(&ASN1_OCTET_STRING_free)> ip(a2i_IPADDRESS(hostname.c_str()),
                                                                           ASN1_OCTET_STRING_free);
  if (ip) { return ip; }
  const auto zone = hostname.find('%');
  if (zone == std::string::npos || !validIpv6Scope(hostname, zone)) { return ip; }
  const auto literal = hostname.substr(0, zone);
  ip.reset(a2i_IPADDRESS(literal.c_str()));
  // A scope ID belongs only to IPv6 routing; it is not part of the certificate IP SAN.
  if (ip && ASN1_STRING_length(ip.get()) != 16) { ip.reset(); }
  return ip;
}
#endif

// Read NODE_EXTRA_CA_CERTS with OS Unicode paths (WTF-8 via libuv on Windows, UTF-8 on POSIX).
inline bool readExtraCaBundle(std::string& pem) {
  constexpr size_t limit = 8 * 1024 * 1024;
  auto appendChunk = [&](const char* block, size_t size) {
    if (size > limit - pem.size()) { throw TlsError("ERR_TLS_INVALID_CA", "Extra CA bundle exceeds 8 MiB"); }
    pem.append(block, size);
  };
#ifdef _WIN32
  std::string path;
  const int status = readEnvironment("NODE_EXTRA_CA_CERTS", path);
  if (status == UV_ENOENT || status == UV_EINVAL) { return false; }
  if (status || path.empty() || !path[0]) {
    if (status) { std::fputs("Warning: cannot read NODE_EXTRA_CA_CERTS\n", stderr); }
    return false;
  }
  FileDescriptor file(path.c_str(), UV_FS_O_RDONLY);
  if (file.fd < 0) {
    std::fputs("Warning: cannot read NODE_EXTRA_CA_CERTS\n", stderr);
    return false;
  }
  if (file.readChunks<8192>(appendChunk) < 0) { throw TlsError("ERR_TLS_INVALID_CA", "Cannot read extra CA bundle"); }
  return true;
#else
  const char* const extra = std::getenv("NODE_EXTRA_CA_CERTS");
  if (!extra || !*extra) { return false; }
  std::FILE* const file = std::fopen(extra, "rb");
  if (!file) {
    std::fputs("Warning: cannot read NODE_EXTRA_CA_CERTS\n", stderr);
    return false;
  }
  struct FileCloser {
    void operator()(std::FILE* stream) const { std::fclose(stream); }
  };
  const std::unique_ptr<std::FILE, FileCloser> owned(file);
  char block[8192];
  while (const size_t chunk = std::fread(block, 1, sizeof(block), owned.get())) { appendChunk(block, chunk); }
  if (std::ferror(owned.get())) { throw TlsError("ERR_TLS_INVALID_CA", "Cannot read extra CA bundle"); }
  return true;
#endif
}

#ifdef MOM_RUNTIME_INCLUDE_UV_IP
inline int nativeIsIP(const std::string& host) {
  // This is a literal classifier, not DNS. Keep the bridge input bounded while retaining Node's
  // scope syntax (ASCII alnum, '-', '.', ':') without probing whether an interface exists.
  constexpr size_t kMaxIpLiteralLength = 4096;
  if (host.empty() || host.size() > kMaxIpLiteralLength || host.find('\0') != std::string::npos) { return 0; }
  char address[16]{};
  if (uv_inet_pton(AF_INET, host.c_str(), address) == 0) { return 4; }
  const auto zone = host.find('%');
  if (zone != std::string::npos && !validIpv6Scope(host, zone)) { return 0; }
  return uv_inet_pton(AF_INET6, host.substr(0, zone).c_str(), address) == 0 ? 6 : 0;
}
#endif

} // namespace mom::runtime

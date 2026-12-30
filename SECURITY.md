# Security Policy

## Reporting a Vulnerability

If you discover a memory-safety, FFI panic/UB, or security issue in Dark Forest
(especially in `darkforest-core/src/quantum/qec_ffi.rs`, `darkforest-cuda`, or
`darkforest-py`), please open a private GitHub Security Advisory on
https://github.com/swasthikshetty-codez/Dark-Forest/security/advisories rather than a public issue.

## Supported Versions

Only the latest tagged release (`v1.3.x`) receives security fixes.

## FFI Safety Guarantees

- All C99 ABI entrypoints in `darkforest-core/include/darkforest_qec.h` validate null
  pointers and buffer lengths and return typed error codes instead of unwinding across FFI.
- All Python bindings return typed `PyErr` exceptions on invalid input.

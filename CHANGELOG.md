# Changelog

## Unreleased - 2026-03-04
- RSA CLI now accepts `--hint` to derive `d` from phi(n) when only a public key is available; auto/decrypt handle hint-driven single-block cases and clean up the temp key file.
- Added `--verbose` for full meta dumps; default output shows a compact `meta_summary`, stricter mode validation, and clearer key/mode error messages.
- RSA engine gains hardened block processing: guards on out-of-range tokens, single-block view/strip/run heuristics, ASCII85 + SaferRSA envelope unwrap, last-mile base64/hex/rot47/zlib decodes, and wrapper brute-force (RC4/Salsa20/ChaCha20/AES with PBKDF2/hash-derived keys).
- Decrypt/write pipeline is friendlier for text outputs (drops NULs for .txt/.md targets), tags hint-derived keys in meta, and improves Wiener's attack fallback handling.
- Added RSA A2 fixtures (cipher, hint, pubkey) and sample outputs in `outputs/rsa/a2_plain.txt` and `a2_final.bin`.

## 2026-02-09
- Added RSA CLI command with auto/public/decrypt/attack/encrypt/keygen modes for file-based workflows.
- Added RSA engine with textbook per-byte crypto, codebook decode, Wiener's attack, and PKCS#1 v1.5 unpad.
- Added RSA sample inputs/keys plus a probe script for quick gcd checks.
- Improved CLI plugin registration guard and cipher filter validation.
- Updated README with RSA usage, structure, and latest update date.

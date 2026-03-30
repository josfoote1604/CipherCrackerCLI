# Changelog

## 2026-03-30
- Added HybridChat (`hybridchat.py`) supporting socket-based chat with RSA-wrapped AES-GCM encryption.
- Added ElGamal CLI and engine with support for `auto`, `inspect`, `attack`, and `decrypt` modes.
- Added EC-ElGamal CLI and engine supporting elliptic curve ElGamal with `auto`, `inspect`, `attack`, and `decrypt` modes.
- Added targeted ElGamal solver (`targeted_a4_solver.py`) for specific challenge scenarios.
- Expanded EC-ElGamal with specialized decoding (ASCII scalars, decimal digits, small DLog recovery).
- Added new English word list `src/ciphercracker/data/english_words_stage6.txt` for enhanced scoring.
- Improved RSA CLI with better hint handling and meta summaries.

## 2026-03-04
- RSA CLI now accepts `--hint` to derive `d` from phi(n) when only a public key is available; decrypt now forces public-key parsing when hint is given, tags hint usage/digit counts in meta, and the compact `meta_summary` tolerates more missing fields.
- Added `--verbose` for full meta dumps; default output shows a compact `meta_summary`, stricter mode validation, and clearer key/mode error messages.
- RSA engine hardened for single-block cases: CS241 little-endian fast path with decimal-53 check, ASCII85 skip when data is already printable, refined SaferRSA unwrap scoring/flag regex, and helper byte-extraction utilities.
- RSA wrapper/print pipeline tweaks: wrapper score less flag-heavy, last-mile decodes remain, and text outputs now write decoded text as-is (no NUL stripping) while still cleaning temp key files.
- Classical substitution solver now supports <=26-symbol alphabets (Gold-Bug style) by mapping symbols to A..Z, widens near-band tie-breaks, boosts word-break weighting for short texts, and retunes short-text refinement.
- Periodic substitution solver mirrors the symbol-mapping path (period=1 solve) and keeps IoC/Kasiski gating for normal periodic work.
- CLI `crack` adds `--in/-i` to read ciphertext from a file; positional text is now optional but validated.
- Added RSA A2 fixtures (cipher, hint, pubkey) and sample outputs in `outputs/rsa/a2_plain.txt`, `a2_plain.bin`, and `a2_final.bin`.

## 2026-03-03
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

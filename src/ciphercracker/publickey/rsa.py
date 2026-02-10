from __future__ import annotations

import secrets
import time
from math import gcd, isqrt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ===========================
#          Parsing
# ===========================

def _read_int_tokens(path: Path) -> List[int]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    tokens = [t for t in text.split() if t.isdigit()]
    if not tokens:
        raise ValueError(f"No decimal-integer tokens found in {path}")
    return [int(t) for t in tokens]


def _parse_key_ints(path: Path) -> List[int]:
    ints = _read_int_tokens(path)
    if len(ints) < 2:
        raise ValueError(f"Expected at least 2 integers in key file. Found {len(ints)} in {path}")
    return ints


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


# ===========================
#       Diagnostics
# ===========================

def _printable_ratio(b: bytes) -> float:
    if not b:
        return 0.0
    ok = 0
    for x in b:
        if x in (9, 10, 13) or 32 <= x <= 126:
            ok += 1
    return ok / len(b)


def _preview_text(b: bytes, max_chars: int, encoding: str = "utf-8") -> str:
    if max_chars <= 0:
        return ""
    try:
        s = b.decode(encoding, errors="replace")
    except Exception:
        s = "".join(chr(x) if 32 <= x <= 126 else "." for x in b)
    return (s[:max_chars] + "...") if len(s) > max_chars else s


def _head_ascii(b: bytes, n: int = 32) -> str:
    head = b[:n]
    return "".join(chr(x) if 32 <= x <= 126 else "." for x in head)


def _magic_hint(b: bytes) -> Optional[str]:
    h = b[:16]
    if h.startswith(b"%PDF"):
        return "PDF"
    if h.startswith(b"PK\x03\x04"):
        return "ZIP"
    if h.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if h.startswith(b"GIF87a") or h.startswith(b"GIF89a"):
        return "GIF"
    if h.startswith(b"\xff\xd8\xff"):
        return "JPG"
    if h.startswith(b"{") or h.startswith(b"["):
        return "JSON-ish"
    if h.startswith(b"<?xml"):
        return "XML"
    return None


# ===========================
#   “Textbook RSA” codebook
# ===========================

def _build_codebook(n: int, e: int, candidate_bytes: List[int]) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """
    Build inverse map: ciphertext_int -> plaintext_byte for a small candidate set.
    This breaks textbook RSA when messages are single ASCII chars/bytes.
    """
    t0 = time.time()
    inv: Dict[int, int] = {}
    collisions = 0
    for b in candidate_bytes:
        c = pow(b, e, n)
        if c in inv and inv[c] != b:
            collisions += 1
        inv[c] = b
    meta = {
        "codebook_candidates": len(candidate_bytes),
        "codebook_build_s": round(time.time() - t0, 4),
        "codebook_collisions": collisions,
    }
    return inv, meta


def _try_codebook_decode(blocks: List[int], n: int, e: int) -> Tuple[Optional[bytes], Dict[str, Any]]:
    """
    Attempt codebook decode using:
      1) printable ASCII (+ whitespace)
      2) if needed, full 0..255
    Returns (decoded_bytes or None, meta)
    """
    printable = [9, 10, 13] + list(range(32, 127))

    inv1, m1 = _build_codebook(n, e, printable)
    hits1 = sum(1 for c in blocks if c in inv1)
    ratio1 = hits1 / max(1, len(blocks))

    meta: Dict[str, Any] = {}
    meta.update(m1)
    meta.update({"codebook_hit_ratio": round(ratio1, 4), "codebook_charset": "printable"})

    if ratio1 >= 0.98:
        out = bytes(inv1.get(c, ord("?")) for c in blocks)
        meta["codebook_used"] = True
        return out, meta

    allbytes = list(range(256))
    inv2, m2 = _build_codebook(n, e, allbytes)
    hits2 = sum(1 for c in blocks if c in inv2)
    ratio2 = hits2 / max(1, len(blocks))

    meta.update({f"full_{k}": v for k, v in m2.items()})
    meta.update({"full_codebook_hit_ratio": round(ratio2, 4), "codebook_charset": "full_0_255"})

    if ratio2 >= 0.98:
        out = bytes(inv2.get(c, ord("?")) for c in blocks)
        meta["codebook_used"] = True
        return out, meta

    meta["codebook_used"] = False
    return None, meta


# ===========================
#        Keygen (RSA)
# ===========================

_SMALL_PRIMES = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
]


def _is_probable_prime(n: int, rounds: int = 40) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False

    # Miller–Rabin
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1

    for _ in range(rounds):
        a = secrets.randbelow(n - 3) + 2  # [2, n-2]
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _r in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def _random_odd_int(bits: int) -> int:
    # Ensure top bit set and odd.
    x = secrets.randbits(bits)
    x |= (1 << (bits - 1))
    x |= 1
    return x


def _generate_prime(bits: int, rounds: int = 40) -> int:
    while True:
        cand = _random_odd_int(bits)
        if _is_probable_prime(cand, rounds=rounds):
            return cand


def _modinv(a: int, m: int) -> int:
    # Python 3.8+ supports pow(a, -1, m)
    try:
        return pow(a, -1, m)
    except TypeError:
        # Fallback extended gcd (rarely needed nowadays)
        def egcd(x: int, y: int) -> Tuple[int, int, int]:
            if y == 0:
                return x, 1, 0
            g, s, t = egcd(y, x % y)
            return g, t, s - (x // y) * t

        g, x, _y = egcd(a, m)
        if g != 1:
            raise ValueError("No modular inverse exists")
        return x % m


def _rsa_keygen(bits: int, e: int) -> Tuple[int, int, int, Dict[str, Any]]:
    """
    Generate RSA keypair: (n, e, d, meta).
    bits = modulus target size (e.g., 4096).
    """
    if bits < 512:
        raise ValueError("Refusing to generate RSA keys < 512 bits.")
    if e <= 2 or e % 2 == 0:
        raise ValueError("Public exponent e must be an odd integer > 2 (e.g., 65537).")

    t0 = time.time()

    p_bits = bits // 2
    q_bits = bits - p_bits

    # Try until gcd(e, phi)=1
    tries = 0
    while True:
        tries += 1
        p = _generate_prime(p_bits)
        q = _generate_prime(q_bits)
        if p == q:
            continue
        phi = (p - 1) * (q - 1)
        if gcd(e, phi) == 1:
            n = p * q
            d = _modinv(e, phi)
            break

    meta = {
        "keygen_bits_requested": bits,
        "keygen_e": e,
        "keygen_tries": tries,
        "p_bits": p_bits,
        "q_bits": q_bits,
        "n_bits_exact": n.bit_length(),
        "keygen_s": round(time.time() - t0, 4),
    }
    return n, e, d, meta


# ===========================
#  Textbook RSA (per-byte)
# ===========================

def _encrypt_bytes_textbook(data: bytes, n: int, e: int) -> List[int]:
    # Precompute 0..255 -> c for speed.
    table = [pow(b, e, n) for b in range(256)]
    return [table[b] for b in data]


def _decrypt_tokens_textbook(tokens: List[int], n: int, d: int) -> Tuple[bytes, Dict[str, Any]]:
    t0 = time.time()
    out = bytearray()
    bad_range = 0
    for c in tokens:
        m = pow(c, d, n)
        if m < 0 or m > 255:
            bad_range += 1
            out.append(ord("?"))
        else:
            out.append(m)
    meta = {
        "textbook_decrypt_tokens": len(tokens),
        "textbook_decrypt_s": round(time.time() - t0, 4),
        "textbook_out_of_byte_range": bad_range,
    }
    return bytes(out), meta


def _tokens_preview(tokens: List[int], max_items: int = 12) -> str:
    if max_items <= 0:
        return ""
    head = tokens[:max_items]
    if len(tokens) > max_items:
        return " ".join(str(x) for x in head) + " ..."
    return " ".join(str(x) for x in head)


# ===========================
#      Wiener helpers
# ===========================

def _is_perfect_square(n: int) -> Tuple[bool, int]:
    if n < 0:
        return False, 0
    r = isqrt(n)
    return (r * r == n), r


def _continued_fraction(numer: int, denom: int) -> List[int]:
    a: List[int] = []
    while denom:
        q = numer // denom
        a.append(q)
        numer, denom = denom, numer - q * denom
    return a


def _convergents_from_cf(cf: List[int]):
    # p[-2]=0, p[-1]=1 ; q[-2]=1, q[-1]=0
    p_nm2, p_nm1 = 0, 1
    q_nm2, q_nm1 = 1, 0
    for a in cf:
        p = a * p_nm1 + p_nm2
        q = a * q_nm1 + q_nm2
        yield p, q
        p_nm2, p_nm1 = p_nm1, p
        q_nm2, q_nm1 = q_nm1, q


def _wiener_attack(n: int, e: int, max_seconds: int = 30) -> Optional[Tuple[int, int, int]]:
    """
    Attempt Wiener's attack (small private exponent d).
    Returns (d, p, q) on success, else None.
    """
    start = time.time()
    cf = _continued_fraction(e, n)

    for k, d in _convergents_from_cf(cf):
        if k == 0:
            continue
        if time.time() - start > max_seconds:
            return None

        ed_minus_1 = e * d - 1
        if ed_minus_1 % k != 0:
            continue

        phi = ed_minus_1 // k
        s = n - phi + 1  # p+q

        disc = s * s - 4 * n
        ok, r = _is_perfect_square(disc)
        if not ok:
            continue

        p = (s + r) // 2
        q = (s - r) // 2
        if p <= 1 or q <= 1:
            continue
        if p * q != n:
            continue

        return d, p, q

    return None


# ===========================
#      PKCS v1.5 unpad
# ===========================

def _pkcs1_v15_unpad(block: bytes) -> Optional[bytes]:
    """
    Best-effort PKCS#1 v1.5 unpad:
      - 00 02 ... 00 <msg>   (encryption)
      - 00 01 FF.. 00 <msg>  (signature)
    Returns payload bytes or None if not matched.
    """
    if len(block) < 11:
        return None
    if block[0] != 0x00:
        return None
    if block[1] not in (0x01, 0x02):
        return None

    try:
        sep = block.index(0x00, 2)
    except ValueError:
        return None
    if sep < 10:
        return None

    pad = block[2:sep]
    if block[1] == 0x01:
        if any(x != 0xFF for x in pad):
            return None
    else:
        if any(x == 0x00 for x in pad):
            return None

    return block[sep + 1:]


def _decode_blocks_to_bytes(ms: List[int], k: int) -> bytes:
    out = bytearray()
    for m in ms:
        out.extend(m.to_bytes(k, "big"))
    return bytes(out)


def _maybe_unpad_pkcs(all_blocks: List[bytes]) -> Tuple[bytes, Dict[str, Any]]:
    matched = 0
    for b in all_blocks:
        if _pkcs1_v15_unpad(b) is not None:
            matched += 1

    ratio = matched / max(1, len(all_blocks))
    meta: Dict[str, Any] = {
        "pkcs_v15_matched_blocks": matched,
        "pkcs_v15_match_ratio": round(ratio, 4),
    }

    if ratio >= 0.70:
        rebuilt = b"".join(_pkcs1_v15_unpad(b) or b"" for b in all_blocks)
        meta["pkcs_v15_used"] = True
        meta["pkcs_v15_output_bytes"] = len(rebuilt)
        return rebuilt, meta

    raw = b"".join(all_blocks)
    meta["pkcs_v15_used"] = False
    meta["pkcs_v15_output_bytes"] = len(raw)
    return raw, meta


# ===========================
#        Main entry
# ===========================

def rsa_solve_files(
    cipher_path: Path,
    key_path: Path,
    mode: str = "auto",
    out_path: Optional[Path] = None,
    max_attack_seconds: int = 30,
    preview_chars: int = 400,
    limit_blocks: int = 0,
    # keygen extras (passed by CLI)
    bits: int = 4096,
    public_exponent: int = 65537,
    pub_out_path: Optional[Path] = None,
    sec_out_path: Optional[Path] = None,
    encoding: str = "utf-8",
) -> Dict[str, Any]:
    requested_mode = mode.lower().strip()
    if requested_mode not in {"auto", "public", "decrypt", "attack", "encrypt", "keygen"}:
        raise ValueError(f"Invalid mode '{mode}'. Use: auto | public | decrypt | attack | encrypt | keygen")

    if limit_blocks < 0:
        raise ValueError("limit_blocks must be >= 0")

    # ---------- KEYGEN ----------
    if requested_mode == "keygen":
        if pub_out_path is None or sec_out_path is None:
            raise ValueError("keygen requires pub_out_path and sec_out_path (use --pub-out and --sec-out).")
        n, e, d, km = _rsa_keygen(bits=bits, e=public_exponent)

        # Write keys (minimal format)
        pub_out_path.parent.mkdir(parents=True, exist_ok=True)
        sec_out_path.parent.mkdir(parents=True, exist_ok=True)
        pub_out_path.write_text(f"{n}\n{e}\n", encoding="utf-8")
        sec_out_path.write_text(f"{n}\n{d}\n", encoding="utf-8")

        k_mod = (n.bit_length() + 7) // 8
        meta: Dict[str, Any] = {
            "requested_mode": requested_mode,
            "n_digits": len(str(n)),
            "n_bits_exact": n.bit_length(),
            "n_bits_nominal": k_mod * 8,
            "e_digits": len(str(e)),
            "d_digits": len(str(d)),
            "modulus_bytes": k_mod,
            "prime_bits_est": (k_mod * 8) // 2,
            **km,
            "effective_mode": "keygen",
        }
        return {
            "mode": requested_mode,
            "notes": "Generated RSA keypair.",
            "meta": meta,
            "plaintext": "",
            "out_path": None,
            "pub_out": str(pub_out_path),
            "sec_out": str(sec_out_path),
        }

    # For all other modes, we need key ints
    key_ints = _parse_key_ints(key_path)

    # Parse keys depending on mode
    n: int
    e: Optional[int] = None
    d: Optional[int] = None

    if requested_mode in {"public", "attack", "auto"}:
        # Need (n,e)
        n = key_ints[0]
        e = key_ints[1]
    elif requested_mode == "encrypt":
        # Need (n,e); reject (n,d)-only files
        n = key_ints[0]
        e = key_ints[1]
    elif requested_mode == "decrypt":
        # Accept:
        #   - (n,d)
        #   - (n,e,d)
        n = key_ints[0]
        if len(key_ints) >= 3:
            e = key_ints[1]
            d = key_ints[2]
        else:
            d = key_ints[1]
    else:
        raise ValueError("Unexpected mode parsing branch.")

    # ---------- ENCRYPT ----------
    if requested_mode == "encrypt":
        if e is None:
            raise ValueError("encrypt requires public key file containing (n e).")

        data = _read_bytes(cipher_path)
        if limit_blocks > 0:
            data = data[:limit_blocks]

        tokens = _encrypt_bytes_textbook(data, n, e)

        wrote = None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text("\n".join(str(x) for x in tokens) + "\n", encoding="utf-8")
            wrote = str(out_path)

        # Meta
        k_mod = (n.bit_length() + 7) // 8
        meta: Dict[str, Any] = {
            "requested_mode": requested_mode,
            "bytes_total": len(_read_bytes(cipher_path)),
            "bytes_used": len(data),
            "limit_blocks": limit_blocks,
            "n_digits": len(str(n)),
            "n_bits_exact": n.bit_length(),
            "n_bits_nominal": k_mod * 8,
            "e_digits": len(str(e)),
            "modulus_bytes": k_mod,
            "prime_bits_est": (k_mod * 8) // 2,
            "effective_mode": "textbook_encrypt_byte",
            "operation": "encrypt_byte_tokens",
            "ciphertext_tokens": len(tokens),
            "out_requested": str(out_path) if out_path else None,
        }

        preview = _tokens_preview(tokens, max_items=max(0, min(12, preview_chars // 2)))
        return {
            "mode": requested_mode,
            "notes": "Encrypted plaintext via textbook RSA per-byte (decimal tokens).",
            "meta": meta,
            "plaintext": preview,
            "out_path": wrote,
        }

    # For token-based modes, load tokens from cipher_path
    all_blocks = _read_int_tokens(cipher_path)
    blocks_total = len(all_blocks)
    blocks = all_blocks[:limit_blocks] if limit_blocks > 0 else all_blocks

    k_mod = (n.bit_length() + 7) // 8
    modulus_bits_nominal = k_mod * 8

    bad = sum(1 for c in blocks if c <= 0 or c >= n)

    meta_base: Dict[str, Any] = {
        "requested_mode": requested_mode,
        "blocks_total": blocks_total,
        "blocks_used": len(blocks),
        "limit_blocks": limit_blocks,
        "n_digits": len(str(n)),
        "n_bits_exact": n.bit_length(),
        "n_bits_nominal": modulus_bits_nominal,
        "invalid_blocks": bad,
        "modulus_bytes": k_mod,
        "max_attack_seconds": max_attack_seconds,
        "out_requested": str(out_path) if out_path else None,
        "key_int_count": len(key_ints),
        "prime_bits_est": modulus_bits_nominal // 2,
    }
    if e is not None:
        meta_base["e_digits"] = len(str(e))
    if d is not None:
        meta_base["d_digits"] = len(str(d))

    if bad:
        raise ValueError(f"{bad} ciphertext token(s) were <=0 or >= n. Parsing/format may be wrong.")

    def _finish_bytes(
        out_bytes: bytes,
        notes: str,
        effective_mode: str,
        extra_meta: Optional[Dict[str, Any]] = None,
        plaintext_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        m = dict(meta_base)
        m["effective_mode"] = effective_mode
        if extra_meta:
            m.update(extra_meta)

        sample = out_bytes[: min(len(out_bytes), 20000)]
        m["output_bytes"] = len(out_bytes)
        m["printable_ratio"] = round(_printable_ratio(sample), 4)

        head = out_bytes[:32]
        m["head_hex"] = head.hex()
        m["head_ascii"] = _head_ascii(out_bytes, 32)
        m["prefix_2"] = out_bytes[:2].hex() if len(out_bytes) >= 2 else ""
        m["magic"] = _magic_hint(out_bytes) or None

        wrote = None
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(out_bytes)
            wrote = str(out_path)

        if plaintext_override is not None:
            preview = plaintext_override
        else:
            preview = _preview_text(out_bytes[: min(len(out_bytes), 2000)], preview_chars, encoding=encoding)

        return {
            "mode": requested_mode,
            "notes": notes,
            "meta": m,
            "plaintext": preview,
            "out_path": wrote,
        }

    # ---------------------------
    # PUBLIC-ish operations
    # ---------------------------

    def run_public_transform() -> Tuple[bytes, Dict[str, Any]]:
        ms: List[int] = [pow(c, e, n) for c in blocks]  # type: ignore[arg-type]
        raw = _decode_blocks_to_bytes(ms, k_mod)
        return raw, {"operation": "public_transform", "public_blocks": len(blocks)}

    # ---------------------------
    # DECRYPT MODE (textbook-per-byte or block)
    # ---------------------------

    def run_decrypt_tokens_textbook(d_val: int) -> Tuple[bytes, Dict[str, Any]]:
        out_bytes, tb_meta = _decrypt_tokens_textbook(blocks, n, d_val)
        tb_meta.update({"operation": "decrypt_byte_tokens"})
        return out_bytes, tb_meta

    def run_decrypt_blocks(d_val: int, p: Optional[int] = None, q: Optional[int] = None) -> Tuple[bytes, Dict[str, Any]]:
        ms: List[int] = [pow(c, d_val, n) for c in blocks]
        raw_blocks: List[bytes] = [m.to_bytes(k_mod, "big") for m in ms]
        out_bytes, pkcs_meta = _maybe_unpad_pkcs(raw_blocks)

        extra: Dict[str, Any] = {
            "operation": "decrypt_blocks",
            "used_d_from": "attack" if p and q else "file",
        }
        if p and q:
            extra["p_digits"] = len(str(p))
            extra["q_digits"] = len(str(q))
        extra.update(pkcs_meta)
        return out_bytes, extra

    # ---------------------------
    # ATTACK MODE (codebook first)
    # ---------------------------

    def run_attack_suite() -> Tuple[Optional[bytes], Dict[str, Any]]:
        t0 = time.time()
        attempts: List[str] = []

        attempts.append("codebook_decode")
        decoded, cb_meta = _try_codebook_decode(blocks, n, e)  # type: ignore[arg-type]
        if decoded is not None:
            cb_meta.update({
                "attack": "suite",
                "attack_success": True,
                "attack_winner": "codebook_decode",
                "attack_attempts": attempts,
                "attack_elapsed_s": round(time.time() - t0, 4),
            })
            return decoded, cb_meta

        attempts.append("wiener")
        w = _wiener_attack(n, e, max_seconds=max_attack_seconds)  # type: ignore[arg-type]
        if w is not None:
            _, p, q = w
            phi = (p - 1) * (q - 1)
            try:
                d_true = _modinv(e, phi)  # type: ignore[arg-type]
            except Exception:
                d_true = None

            if d_true is not None:
                dec_bytes, dec_meta = run_decrypt_blocks(d_true, p=p, q=q)
                dec_meta.update({
                    "attack": "suite",
                    "attack_success": True,
                    "attack_winner": "wiener",
                    "attack_attempts": attempts,
                    "attack_elapsed_s": round(time.time() - t0, 4),
                })
                return dec_bytes, dec_meta

        cb_meta.update({
            "attack": "suite",
            "attack_success": False,
            "attack_attempts": attempts,
            "attack_elapsed_s": round(time.time() - t0, 4),
        })
        return None, cb_meta

    # ---------------------------
    # Mode dispatch
    # ---------------------------

    if requested_mode == "public":
        decoded, cb_meta = _try_codebook_decode(blocks, n, e)  # type: ignore[arg-type]
        if decoded is not None:
            return _finish_bytes(
                decoded,
                "Recovered plaintext via codebook decode (textbook RSA per-character/byte).",
                effective_mode="codebook",
                extra_meta={"operation": "codebook_decode", **cb_meta},
            )

        out_bytes, extra = run_public_transform()
        extra.update(cb_meta)
        return _finish_bytes(
            out_bytes,
            "Public transform (m = c^e mod n) returned bytes; looks non-text unless input was signatures.",
            effective_mode="public_transform",
            extra_meta=extra,
        )

    if requested_mode == "decrypt":
        if d is None:
            raise ValueError("decrypt requires secret key file containing (n d) or (n e d).")

        # Primary: for THIS assignment, ciphertext tokens are per-byte textbook RSA
        out_bytes, extra = run_decrypt_tokens_textbook(d)
        # If it looks like nonsense (many out-of-range), fall back to block decrypt inspection
        if extra.get("textbook_out_of_byte_range", 0) > 0:
            blk_bytes, blk_meta = run_decrypt_blocks(d)
            blk_meta.update({"textbook_fallback_used": True, **extra})
            return _finish_bytes(
                blk_bytes,
                "Decrypted tokens; byte-style had out-of-range values, so returned block-style bytes for inspection.",
                effective_mode="decrypt_blocks",
                extra_meta=blk_meta,
            )

        return _finish_bytes(
            out_bytes,
            "Decrypted ciphertext tokens via textbook RSA per-byte (m = c^d mod n).",
            effective_mode="decrypt_byte_tokens",
            extra_meta=extra,
        )

    if requested_mode == "attack":
        pt, extra = run_attack_suite()
        if pt is not None:
            return _finish_bytes(
                pt,
                "Attack suite succeeded; plaintext recovered.",
                effective_mode=extra.get("attack_winner", "attack"),
                extra_meta=extra,
            )

        out_bytes, extra_pub = run_public_transform()
        extra_pub.update(extra)
        return _finish_bytes(
            out_bytes,
            "Attack suite found no weakness under time cap; returned public-transform output for inspection.",
            effective_mode="public_fallback",
            extra_meta=extra_pub,
        )

    # AUTO:
    decoded, cb_meta = _try_codebook_decode(blocks, n, e)  # type: ignore[arg-type]
    if decoded is not None:
        return _finish_bytes(
            decoded,
            "Auto: recovered plaintext via codebook decode (textbook RSA per-character/byte).",
            effective_mode="codebook",
            extra_meta={"operation": "codebook_decode", **cb_meta},
        )

    # If decrypt key present in a 3-int file (n e d), we can use it.
    if len(key_ints) >= 3:
        d_auto = key_ints[2]
        out_bytes, extra = run_decrypt_tokens_textbook(d_auto)
        extra.update(cb_meta)
        return _finish_bytes(
            out_bytes,
            "Auto: codebook failed; used d from key file to decrypt per-byte tokens.",
            effective_mode="decrypt_byte_tokens",
            extra_meta=extra,
        )

    pt, extra = run_attack_suite()
    if pt is not None:
        return _finish_bytes(
            pt,
            "Auto: codebook failed; attack suite succeeded; plaintext recovered.",
            effective_mode=extra.get("attack_winner", "attack"),
            extra_meta=extra,
        )

    out_bytes, extra_pub = run_public_transform()
    extra_pub.update(cb_meta)
    extra_pub.update(extra)
    return _finish_bytes(
        out_bytes,
        "Auto: no plaintext recovered; returned public-transform output for inspection.",
        effective_mode="public_transform",
        extra_meta=extra_pub,
    )

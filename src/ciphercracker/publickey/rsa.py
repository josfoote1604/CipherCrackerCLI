from __future__ import annotations

import base64
import hashlib
import random
import secrets
import time
import zlib
import json

from math import gcd, isqrt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def meta_summary(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mode": meta.get("requested_mode") or meta.get("mode"),
        "operation": meta.get("operation"),
        "effective_mode": meta.get("effective_mode"),
        "key_bits": meta.get("n_bits_nominal") or meta.get("n_bits_exact") or meta.get("key_bits"),
        "blocks": meta.get("blocks") or f"{meta.get('blocks_used')}/{meta.get('blocks_total')}",
        "d_source": meta.get("d_source"),
        "d_hint_interpretation": meta.get("d_hint_interpretation"),
        "ascii85_decoded": meta.get("ascii85_decoded"),
        "safer_unwrapped": meta.get("safer_unwrapped"),
        "wrapper_success": meta.get("wrapper_success"),
        "wrapper_method": meta.get("wrapper_method"),
        "flag": meta.get("wrapper_best_flag_value") or meta.get("flag"),
        "output_bytes": meta.get("output_bytes"),
        "printable_ratio": meta.get("printable_ratio"),
        "out_requested": meta.get("out_requested"),
    }


# ============================================================
#                         Parsing
# ============================================================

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


# ============================================================
#                         Diagnostics
# ============================================================

def _printable_ratio(b: bytes) -> float:
    if not b:
        return 0.0
    ok = 0
    for x in b:
        if x in (9, 10, 13) or 32 <= x <= 126:
            ok += 1
    return ok / len(b)


def _space_ratio(b: bytes) -> float:
    return b.count(0x20) / max(1, len(b))


def _nul_ratio(b: bytes) -> float:
    return b.count(0) / max(1, len(b))


def _word_hits(b: bytes) -> int:
    """
    Count "meaningful" word/keyword hits.
    IMPORTANT: do NOT count single characters like '{' or '}' here —
    those caused false positives on random printable garbage.
    """
    s = b.decode("utf-8", errors="ignore").lower()

    # Common English-ish (space-bounded) helps avoid substring noise
    common = [
        " the ", " and ", " this ", " that ", " you ", " for ", " with ", " are ", " was ",
        " have ", " from ", " not ", " your ", " will ", " can ", " message ", " text ",
    ]

    # Course/crypto-ish keywords (not space bounded; still useful)
    keywords = [
        "assignment", "homework", "hw", "crypt", "crypto", "cipher", "ciphertext", "plaintext",
        "rsa", "modulus", "exponent", "public", "private", "secret", "key", "decrypt", "encrypt",
    ]

    hits = 0
    for w in common:
        hits += s.count(w)

    for k in keywords:
        hits += s.count(k)

    # Strong flag markers (kept explicit, not via '{' / '}' counting)
    if "flag{" in s:
        hits += 10
    if "ctf{" in s:
        hits += 10

    return hits


def _head_ascii(b: bytes, n: int = 32) -> str:
    head = b[:n]
    return "".join(chr(x) if 32 <= x <= 126 else "." for x in head)


def _preview_text(b: bytes, max_chars: int, encoding: str = "utf-8") -> str:
    """
    Preview bytes without losing information.
    - Prefer latin-1 for raw symbol ciphers (1:1 mapping for 0..255).
    - Fall back to user-selected encoding as provided.
    """
    if max_chars <= 0:
        return ""
    try:
        # latin-1 is "no-loss" for bytes->str (0..255).
        s = b.decode("latin-1", errors="strict")
    except Exception:
        try:
            s = b.decode(encoding, errors="replace")
        except Exception:
            s = "".join(chr(x) if 32 <= x <= 126 else "." for x in b)
    return (s[:max_chars] + "...") if len(s) > max_chars else s


def _magic_hint(b: bytes) -> Optional[str]:
    """
    Light magic sniffing. IMPORTANT: Only label JSON-ish if the early bytes are
    *actually text-like* (otherwise a random block starting with '{' mislabels).
    """
    h16 = b[:16]
    if h16.startswith(b"%PDF"):
        return "PDF"
    if h16.startswith(b"PK\x03\x04"):
        return "ZIP"
    if h16.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if h16.startswith(b"GIF87a") or h16.startswith(b"GIF89a"):
        return "GIF"
    if h16.startswith(b"\xff\xd8\xff"):
        return "JPG"
    if h16.startswith(b"\x1f\x8b\x08"):
        return "GZIP"
    if h16.startswith(b"<?xml"):
        return "XML"

    # JSON-ish: require that the *prefix region* is mostly printable ASCII.
    s = b.lstrip()
    if s[:1] in (b"{", b"["):
        sample = s[:64]
        if _printable_ratio(sample) >= 0.85 and _nul_ratio(sample) <= 0.01:
            return "JSON-ish"

    return None


def _is_text_ext(p: Optional[Path]) -> bool:
    if p is None:
        return False
    return p.suffix.lower() in {".txt", ".md", ".csv", ".log"}


# ============================================================
#      CS241 symbol alphabet normalization (VERY conservative)
# ============================================================

def _looks_like_cs241_symbol_cipher(b: bytes) -> bool:
    """
    Heuristic guard:
      - starts with ASCII '5''3' (the professor hint: "should start with 53")
      - mostly printable
      - contains lots of digits/punct typical of symbol mono-sub
    """
    if len(b) < 4:
        return False
    if not (b[0:1] == b"5" and b[1:2] == b"3"):
        return False
    pr = _printable_ratio(b[: min(len(b), 4000)])
    if pr < 0.90:
        return False

    sample = b[: min(len(b), 2000)]
    digit = sum(1 for x in sample if 48 <= x <= 57)
    punct = sum(1 for x in sample if x in b"#()+*;:?-%[]")
    alpha = sum(1 for x in sample if 65 <= x <= 90 or 97 <= x <= 122)

    # Symbol ciphertext: many digits/punct, relatively low alpha.
    return (digit + punct) >= 0.25 * len(sample) and alpha <= 0.20 * len(sample)


def _cs241_symbol_normalize(b: bytes) -> Tuple[bytes, Dict[str, Any]]:
    """
    Some instructors distribute the CS241 'safer RSA' plaintext in a symbol alphabet like:
        digits + # ) ( * ; : ? - + % [ ]
    but certain provided plaintexts sometimes arrive with a/b/c instead of #/+/%.

    If the blob looks like that CS241 symbol ciphertext, normalize:
        a -> #
        b -> +
        c -> %

    This is done ONLY under a strict guard to avoid corrupting normal English.
    """
    meta: Dict[str, Any] = {"cs241_symbol_normalized": False}

    if not _looks_like_cs241_symbol_cipher(b):
        return b, meta

    # Only apply if it actually contains these placeholders AND lacks the expected symbols.
    has_placeholders = any(x in b for x in (ord("a"), ord("b"), ord("c")))
    has_expected = any(x in b for x in (ord("#"), ord("+"), ord("%")))
    if not has_placeholders or has_expected:
        return b, meta

    trans = bytes.maketrans(b"abc", b"#+%")
    out = b.translate(trans)
    meta["cs241_symbol_normalized"] = True
    meta["cs241_symbol_map"] = "a->#, b->+, c->%"
    return out, meta


# ============================================================
#                 "Textbook RSA" codebook
# ============================================================

def _build_codebook(n: int, e: int, candidate_bytes: List[int]) -> Tuple[Dict[int, int], Dict[str, Any]]:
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


# ============================================================
#                       Keygen (RSA)
# ============================================================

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

    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1

    for _ in range(rounds):
        a = secrets.randbelow(n - 3) + 2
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
    return pow(a, -1, m)


def _rsa_keygen(bits: int, e: int) -> Tuple[int, int, int, Dict[str, Any]]:
    if bits < 512:
        raise ValueError("Refusing to generate RSA keys < 512 bits.")
    if e <= 2 or e % 2 == 0:
        raise ValueError("Public exponent e must be an odd integer > 2 (e.g., 65537).")

    t0 = time.time()

    p_bits = bits // 2
    q_bits = bits - p_bits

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


# ============================================================
#                Textbook RSA (per-byte)
# ============================================================

def _encrypt_bytes_textbook(data: bytes, n: int, e: int) -> List[int]:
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


# ============================================================
#                     Wiener helpers
# ============================================================

def _int_to_bytes_shift(m: int) -> bytes:
    out = bytearray()
    while m > 0:
        out.append(m & 0xFF)
        m >>= 8
    return bytes(out)  # little-endian order (LSB first)


def _int_to_bytes_shift_fixed(m: int, k_mod: int) -> bytes:
    """
    CS241-style extraction: repeatedly mask low 8 bits and shift right by 8.
    IMPORTANT: extract a FIXED number of bytes (k_mod) so we don't drop leading 0x00 bytes.
    Returns little-endian order (LSB first).
    """
    out = bytearray()
    tmp = m
    for _ in range(k_mod):
        out.append(tmp & 0xFF)
        tmp >>= 8
    return bytes(out)  # little-endian (LSB first)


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
    p_nm2, p_nm1 = 0, 1
    q_nm2, q_nm1 = 1, 0
    for a in cf:
        p = a * p_nm1 + p_nm2
        q = a * q_nm1 + q_nm2
        yield p, q
        p_nm2, p_nm1 = p_nm1, p
        q_nm2, q_nm1 = q_nm1, q


def _wiener_attack(n: int, e: int, max_seconds: int = 30) -> Optional[Tuple[int, int, int]]:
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


# ============================================================
#                    PKCS v1.5 unpad
# ============================================================

def _pkcs1_v15_unpad(block: bytes) -> Optional[bytes]:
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


# ============================================================
#      ASCII strip + ASCII run (matches instructor sketch)
# ============================================================

def _ascii_strip(b: bytes) -> bytes:
    keep = []
    for x in b:
        if x in (9, 10, 13) or 32 <= x <= 126:
            keep.append(x)
    return bytes(keep).strip()


def _best_ascii_run(b: bytes, min_run: int = 40) -> Optional[bytes]:
    def is_ok(x: int) -> bool:
        return x in (9, 10, 13) or 32 <= x <= 126

    best: Optional[bytes] = None
    best_score = -1e18
    cur = bytearray()

    def score_chunk(chunk: bytes) -> float:
        return _printable_ratio(chunk) + 3.0 * _space_ratio(chunk) + 0.8 * _word_hits(chunk)

    for x in b:
        if is_ok(x):
            cur.append(x)
        else:
            if len(cur) >= min_run:
                chunk = bytes(cur).strip()
                sc = score_chunk(chunk)
                if sc > best_score:
                    best_score = sc
                    best = chunk
            cur.clear()

    if len(cur) >= min_run:
        chunk = bytes(cur).strip()
        sc = score_chunk(chunk)
        if sc > best_score:
            best = chunk

    return best


# ============================================================
#    ASCII85 + SaferRSA envelope detection (for scoring/views)
# ============================================================

def _looks_like_envelope(b: bytes) -> bool:
    if len(b) < 4:
        return False
    if b[0:1] != b"R":
        return False
    klen = b[1]
    if not (1 <= klen <= 32):
        return False
    return len(b) >= 2 + klen + 1


def _try_decode_ascii85(b: bytes) -> Optional[bytes]:
    # Only attempt if it looks like armored printable data
    if len(b) < 20:
        return None
    sample = b[: min(len(b), 4096)]
    pr = _printable_ratio(sample)
    sp = _space_ratio(sample)
    # ASCII85 blobs are usually extremely printable and low-space
    if pr < 0.95 or sp > 0.15:
        return None
    try:
        out = base64.a85decode(sample.strip(), adobe=False)
        return out if out else None
    except Exception:
        return None


def _score_englishish(b: bytes) -> float:
    if not b:
        return -1e18
    sample = b[: min(len(b), 20000)]
    pr = _printable_ratio(sample)
    sp = _space_ratio(sample)
    wh = _word_hits(sample)
    nr = _nul_ratio(sample)
    score = pr + 3.0 * min(1.0, sp * 10.0) + 0.9 * wh - 4.0 * nr

    mh = _magic_hint(sample)
    if mh in {"PDF", "ZIP", "PNG", "GIF", "JPG", "GZIP", "XML"}:
        score += 4.0

    # Strong signal: SaferRSA envelope itself
    if _looks_like_envelope(sample):
        score += 6.0

    # Very strong signal: ASCII85 decodes cleanly to SaferRSA envelope
    dec = _try_decode_ascii85(sample)
    if dec is not None:
        score += 5.0
        if _looks_like_envelope(dec):
            score += 6.0

    # Penalize "too printable but no spaces" unless it decodes into something structured
    if pr > 0.98 and sp < 0.01 and dec is None:
        score -= 2.0

    return score


def _best_single_block_result(block: bytes) -> Tuple[bytes, Dict[str, Any]]:
    """
    We score *families*:
      view -> {view, ascii_strip(view), best_ascii_run(view)}
    and choose the best-scoring candidate among all families.

    This prevents the "raw 1024 bytes with tons of NULs" case from winning.
    """
    views: Dict[str, bytes] = {
        "raw": block,
        "lstrip0": block.lstrip(b"\x00"),
        "rstrip0": block.rstrip(b"\x00"),
        "rev": block[::-1],
        "rev_lstrip0": block[::-1].lstrip(b"\x00"),
        "rev_rstrip0": block[::-1].rstrip(b"\x00"),
    }

    best_bytes = block
    best_view = "raw"
    best_choice = "view"
    best_score = -1e18

    for vname, vb in views.items():
        if not vb:
            continue

        candidates: List[Tuple[str, bytes]] = [("view", vb)]
        stripped = _ascii_strip(vb)
        if stripped:
            candidates.append(("ascii_strip", stripped))
        run = _best_ascii_run(vb, min_run=40)
        if run:
            candidates.append(("ascii_run", run))

        for cname, cb in candidates:
            sc = _score_englishish(cb)
            if sc > best_score:
                best_score = sc
                best_bytes = cb
                best_view = vname
                best_choice = cname

    meta = {
        "block_view": best_view,
        "block_view_choice": best_choice,
        "block_view_score": round(best_score, 4),
        "block_view_output_bytes": len(best_bytes),
    }
    return best_bytes, meta


def _try_lastmile_decodes(b: bytes) -> Optional[bytes]:
    """
    Try common "armoring" decodes on already-mostly-printable blobs.
    Returns decoded bytes if any decode succeeds, else None.
    """
    s = b.strip()
    if not s:
        return None

    # ASCII85
    try:
        out = base64.a85decode(s, adobe=False)
        if out:
            return out
    except Exception:
        pass

    # Base64
    try:
        out = base64.b64decode(s, validate=True)
        if out:
            return out
    except Exception:
        pass

    # Hex (allow spaces/newlines)
    try:
        hs = b"".join(s.split())
        if len(hs) % 2 == 0 and all(c in b"0123456789abcdefABCDEF" for c in hs):
            out = bytes.fromhex(hs.decode("ascii"))
            if out:
                return out
    except Exception:
        pass

    return None


# ============================================================
#    SaferRSA "wrapper" unwrapping (optional; uses pycryptodome)
# ============================================================

def _post_decode_cleanup(b: bytes) -> bytes:
    # gzip wrapper
    if len(b) >= 3 and b.startswith(b"\x1f\x8b\x08"):
        try:
            out = zlib.decompress(b, wbits=31)
            if out:
                return out
        except Exception:
            pass

    # zlib header check
    if len(b) >= 2:
        cmf, flg = b[0], b[1]
        is_zlib = ((cmf & 0x0F) == 8) and (((cmf << 8) + flg) % 31 == 0)
        if is_zlib:
            try:
                out = zlib.decompress(b, wbits=15)
                if out:
                    return out
            except Exception:
                pass

    # raw deflate (no wrapper) – safe try/catch
    try:
        out = zlib.decompress(b, wbits=-15)
        if out:
            return out
    except Exception:
        pass

    return b


def _derive_keys_from_secret(secret: bytes, ct: bytes) -> List[Tuple[str, bytes]]:
    """
    Produce a (name, key_bytes) list for wrapper probing.
    Includes:
      - password variants (raw / hex-ascii / int-ascii / reversed)
      - salted PBKDF2 with labeled salts (head8/tail8/head16/tail16/empty)
      - basic hash-derived keys
      - pad/repeat expansions
    """
    keys: List[Tuple[str, bytes]] = []
    if not secret:
        return keys

    pw_variants: List[Tuple[str, bytes]] = [
        ("pw=raw", secret),
        ("pw=hex_ascii", secret.hex().encode("ascii")),
        ("pw=int_ascii", str(int.from_bytes(secret, "big")).encode("ascii")),
        ("pw=raw_rev", secret[::-1]),
    ]

    salt_variants: List[Tuple[str, bytes]] = [
        ("salt=empty", b""),
        ("salt=head8", ct[:8]),
        ("salt=tail8", ct[-8:]),
        ("salt=head16", ct[:16]),
        ("salt=tail16", ct[-16:]),
        ("salt=secret", secret),
    ]

    # Simple expansions (useful for AES key sizes)
    for pw_name, pw in pw_variants:
        for L in (16, 24, 32):
            keys.append((f"{pw_name} pad0_{L}", (pw + b"\x00" * L)[:L]))
            rep = (pw * ((L + len(pw) - 1) // len(pw)))[:L]
            keys.append((f"{pw_name} repeat_{L}", rep))

        # Hash-derived
        keys.append((f"{pw_name} md5_16", hashlib.md5(pw).digest()))
        keys.append((f"{pw_name} sha1_16", hashlib.sha1(pw).digest()[:16]))
        keys.append((f"{pw_name} sha1_20", hashlib.sha1(pw).digest()))
        keys.append((f"{pw_name} sha256_16", hashlib.sha256(pw).digest()[:16]))
        keys.append((f"{pw_name} sha256_24", hashlib.sha256(pw).digest()[:24]))
        keys.append((f"{pw_name} sha256_32", hashlib.sha256(pw).digest()))
        keys.append((f"{pw_name} sha512_32", hashlib.sha512(pw).digest()[:32]))

    # PBKDF2 keys
    iters = (1, 1000, 10000, 50000)
    for pw_name, pw in pw_variants:
        for salt_name, salt in salt_variants:
            for hname in ("sha1", "sha256"):
                for it in iters:
                    for L in (16, 24, 32):
                        try:
                            k = hashlib.pbkdf2_hmac(hname, pw, salt, it, dklen=L)
                            keys.append((f"pbkdf2-{hname}-it{it}-{salt_name}-k{L}-{pw_name}", k))
                        except Exception:
                            pass

    # De-dupe by key bytes
    seen = set()
    uniq: List[Tuple[str, bytes]] = []
    for name, k in keys:
        if k not in seen:
            seen.add(k)
            uniq.append((name, k))
    return uniq


def _try_wrapper_unwrap(secret: bytes, ct: bytes) -> Tuple[Optional[bytes], Dict[str, Any]]:
    meta: Dict[str, Any] = {"wrapper_tried": True, "wrapper_success": False}

    try:
        from Crypto.Cipher import AES, ARC4, ChaCha20, Salsa20  # type: ignore
        from Crypto.Util import Counter  # type: ignore
    except Exception as e:
        meta["wrapper_error"] = f"pycryptodome import failed: {e}"
        return None, meta

    def pkcs7_unpad(b: bytes) -> Optional[bytes]:
        if not b:
            return None
        pad = b[-1]
        if pad < 1 or pad > 16:
            return None
        if b[-pad:] != bytes([pad]) * pad:
            return None
        return b[:-pad]

    def alnum_ratio(b: bytes) -> float:
        if not b:
            return 0.0
        al = 0
        for x in b:
            if 48 <= x <= 57 or 65 <= x <= 90 or 97 <= x <= 122:
                al += 1
        return al / len(b)

    def json_ok(b: bytes) -> bool:
        try:
            s = b.decode("utf-8", errors="strict").lstrip()
            dec = json.JSONDecoder()
            _obj, _idx = dec.raw_decode(s)
            return True
        except Exception:
            return False

    def find_flag(b: bytes) -> Optional[str]:
        # bytes-regex so we don't lose data via decode(ignore)
        import re
        m = re.search(br"(?:CTF|FLAG)\{[^}\r\n]{8,200}\}", b, flags=re.IGNORECASE)
        if not m:
            return None
        try:
            return m.group(0).decode("ascii", errors="ignore")
        except Exception:
            return None

    def score_bytes(b: bytes, kept_ratio: float) -> Tuple[float, Dict[str, Any]]:
        """
        Score candidate bytes. kept_ratio penalizes transforms that drop too much data.
        Also gives a BIG bonus if a real flag pattern is present.
        """
        if not b:
            return -1e18, {"score": -1e18, "printable_ratio": 0.0, "kept_ratio": kept_ratio}

        sample = b[: min(len(b), 20000)]
        pr = _printable_ratio(sample)
        sr = _space_ratio(sample)
        ar = alnum_ratio(sample)
        wh = _word_hits(sample)
        mh = _magic_hint(sample)
        nr = _nul_ratio(sample)

        flag_val = find_flag(sample)
        flag_ok = flag_val is not None
        j_ok = (mh == "JSON-ish") and json_ok(sample)

        score = 0.0
        score += pr
        score += min(0.9, sr * 9.0)
        score += min(2.5, wh * 0.35)
        score += 0.6 * ar
        score -= 2.5 * nr

        if mh in {"PDF", "ZIP", "PNG", "GIF", "JPG", "GZIP", "XML"}:
            score += 4.0
        if j_ok:
            score += 3.0
        if flag_ok:
            score += 8.0

        # Penalty if transform dropped a lot of bytes
        score -= 1.3 * max(0.0, 1.0 - kept_ratio)

        # punctuation soup penalty
        if pr > 0.95 and sr < 0.01 and wh == 0 and ar < 0.35 and mh is None and not flag_ok and not j_ok:
            score -= 2.0

        info = {
            "score": round(score, 4),
            "printable_ratio": round(pr, 4),
            "space_ratio": round(sr, 4),
            "alnum_ratio": round(ar, 4),
            "word_hits": int(wh),
            "magic": mh,
            "flag_marker": bool(flag_ok),
            "flag_value": flag_val,
            "json_ok": bool(j_ok),
            "kept_ratio": round(kept_ratio, 4),
        }
        return score, info

    def variants_from(raw: bytes) -> List[Tuple[str, bytes, float]]:
        out: List[Tuple[str, bytes, float]] = []
        base = _post_decode_cleanup(raw)
        base_len = max(1, len(base))
        out.append(("raw", base, 1.0))

        for tag, vb, kr in list(out):
            if _printable_ratio(vb) >= 0.80:
                lm = _try_lastmile_decodes(vb)
                if lm is not None and lm:
                    out.append((tag + "+lastmile", _post_decode_cleanup(lm), min(1.0, len(lm) / base_len)))
                try:
                    out.append((tag + "+rot47", _rot47(vb), kr))
                except Exception:
                    pass

        return out

    debug: List[Dict[str, Any]] = []
    best_pt: Optional[bytes] = None
    best_tag = ""
    best_info: Dict[str, Any] = {}
    best_score = -1e18

    def consider(method: str, pt_raw: bytes) -> None:
        nonlocal best_pt, best_tag, best_info, best_score
        for vtag, vbytes, kept_ratio in variants_from(pt_raw):
            sc, info = score_bytes(vbytes, kept_ratio)
            debug.append({"name": f"{method} -> {vtag}", **info})
            if sc > best_score:
                best_score = sc
                best_pt = vbytes
                best_tag = f"{method} -> {vtag}"
                best_info = info

    # --- Candidate generation ---

    # RC4 (secret + variants)
    key_variants = [
        ("raw", secret),
        ("hex_ascii", secret.hex().encode("ascii")),
        ("int_ascii", str(int.from_bytes(secret, "big")).encode("ascii")),
        ("raw_rev", secret[::-1]),
    ]
    for kname, kbytes in key_variants:
        for drop in (0, 256, 768, 1024, 2048, 4096, 8192):
            try:
                c = ARC4.new(kbytes)
                if drop:
                    c.decrypt(b"\x00" * drop)
                consider(f"RC4({kname},drop={drop})", c.decrypt(ct))
            except Exception:
                pass

    # Derived keys (PBKDF2/hash/etc)
    keys = _derive_keys_from_secret(secret, ct)

    # Salsa20 (nonce=head8)
    if len(ct) > 8:
        nonce8 = ct[:8]
        body8 = ct[8:]
        for kname, kbytes in keys:
            key32 = kbytes if len(kbytes) == 32 else (kbytes * ((32 + len(kbytes) - 1) // len(kbytes)))[:32]
            try:
                consider(f"Salsa20({kname}) nonce=head8", Salsa20.new(key=key32, nonce=nonce8).decrypt(body8))
            except Exception:
                pass

    # ChaCha20 (nonce=head12)
    if len(ct) > 12:
        nonce12 = ct[:12]
        body12 = ct[12:]
        for kname, kbytes in keys:
            key32 = kbytes if len(kbytes) == 32 else (kbytes * ((32 + len(kbytes) - 1) // len(kbytes)))[:32]
            try:
                consider(f"ChaCha20({kname}) nonce=head12", ChaCha20.new(key=key32, nonce=nonce12).decrypt(body12))
            except Exception:
                pass

    # AES modes with IV at head16 or tail16
    splits16: List[Tuple[str, bytes, bytes]] = []
    if len(ct) > 16:
        splits16.append(("iv=head16", ct[:16], ct[16:]))
        splits16.append(("iv=tail16", ct[-16:], ct[:-16]))

    for kname, kbytes in keys:
        if len(kbytes) not in (16, 24, 32):
            continue
        for tag, iv, body in splits16:
            try:
                ctr = Counter.new(128, initial_value=int.from_bytes(iv, "big"))
                consider(f"AES-CTR({kname}) {tag}", AES.new(kbytes, AES.MODE_CTR, counter=ctr).decrypt(body))
            except Exception:
                pass
            try:
                consider(f"AES-OFB({kname}) {tag}", AES.new(kbytes, AES.MODE_OFB, iv=iv).decrypt(body))
            except Exception:
                pass
            try:
                consider(f"AES-CFB({kname}) {tag}", AES.new(kbytes, AES.MODE_CFB, iv=iv, segment_size=128).decrypt(body))
            except Exception:
                pass
            try:
                if len(body) % 16 == 0 and len(body) > 0:
                    pt = AES.new(kbytes, AES.MODE_CBC, iv=iv).decrypt(body)
                    unp = pkcs7_unpad(pt)
                    consider(f"AES-CBC({kname}) {tag}", unp if unp is not None else pt)
            except Exception:
                pass

    # --- Finalize ---
    debug.sort(key=lambda d: float(d.get("score", -1e18)), reverse=True)
    meta["wrapper_debug_top"] = debug[:10]

    if best_pt is None:
        return None, meta

    meta["wrapper_best_score"] = round(best_score, 4)
    meta["wrapper_method"] = best_tag
    meta.update({f"wrapper_best_{k}": v for k, v in best_info.items() if k != "score"})

    # If we found a real flag marker, always accept
    if best_info.get("flag_marker"):
        meta["wrapper_success"] = True
        return best_pt, meta

    # Otherwise keep your conservative acceptance rules
    mh = best_info.get("magic")
    pr = float(best_info.get("printable_ratio", 0.0))
    sr = float(best_info.get("space_ratio", 0.0))
    wh = int(best_info.get("word_hits", 0))
    j_ok = bool(best_info.get("json_ok", False))
    kept = float(best_info.get("kept_ratio", 1.0))

    accept = False
    if mh in {"PDF", "ZIP", "PNG", "GIF", "JPG", "GZIP", "XML"}:
        accept = True
    elif mh == "JSON-ish" and j_ok:
        accept = True
    else:
        accept = (kept >= 0.30 and pr >= 0.85 and (sr >= 0.03 or wh >= 2))

    if not accept:
        meta["wrapper_success"] = False
        meta["wrapper_best_preview"] = _head_ascii(best_pt, 80)
        return None, meta

    meta["wrapper_success"] = True
    return best_pt, meta


# ============================================================
#                     Hint handling (phi or d)
# ============================================================

def _parse_hint_value(hint_path: Path, n: int) -> int:
    ints = _read_int_tokens(hint_path)
    if not ints:
        raise ValueError(f"No integers found in hint file: {hint_path}")

    # if hint file contains n too, pick the other
    if len(ints) >= 2:
        if ints[0] == n:
            return ints[1]
        if ints[1] == n:
            return ints[0]
    return ints[0]


def _choose_d_from_hint(n: int, e: int, hint_x: int, c0: int) -> Tuple[int, Dict[str, Any]]:
    """
    hint_x may be:
      - phi(n): then d = e^-1 mod phi
      - d directly
    Choose using RSA consistency + plaintext-likeness.
    """
    meta: Dict[str, Any] = {"d_derived_from_hint": True}

    k_mod = (n.bit_length() + 7) // 8

    def ok_d(dv: int) -> bool:
        try:
            m = pow(c0, dv, n)
            return pow(m, e, n) == c0
        except Exception:
            return False

    def score_d(dv: int) -> float:
        m = pow(c0, dv, n)
        b = m.to_bytes(k_mod, "big")
        best, _ = _best_single_block_result(b)
        return _score_englishish(best)

    candidates: List[Tuple[str, int]] = [("hint_as_d", hint_x)]
    try:
        candidates.append(("hint_as_phi", _modinv(e, hint_x)))
    except Exception:
        pass

    best_d = None
    best_score = -1e18
    best_name = "unknown"
    for name, dv in candidates:
        if dv <= 0:
            continue
        sc = score_d(dv)
        if ok_d(dv):
            sc += 10.0
        if sc > best_score:
            best_score = sc
            best_d = dv
            best_name = name

    if best_d is None:
        raise ValueError("Could not derive a usable d from hint.")

    meta["d_hint_interpretation"] = best_name
    return best_d, meta


# ============================================================
#                          Main entry
# ============================================================

def _rot47(b: bytes) -> bytes:
    out = bytearray()
    for x in b:
        if 33 <= x <= 126:
            out.append(33 + ((x - 33 + 47) % 94))
        else:
            out.append(x)
    return bytes(out)


def _postprocess_safer_rsa(out_bytes: bytes) -> Tuple[bytes, Dict[str, Any]]:
    """
    If out_bytes:
      - decodes as ASCII85 (optional), and/or
      - matches SaferRSA envelope format: b'R' + klen + secret + ct
    then attempt wrapper unwrap via _try_wrapper_unwrap(secret, ct).

    Returns (possibly transformed bytes, meta).

    PATCH: Skip ASCII85 decoding when the data is already the CS241-style
    plaintext (high printable ratio, starts with byte 53 decimal = 0x35 = '5').
    """
    meta: Dict[str, Any] = {}

    # Guard: if the bytes are already high-printable AND start with 0x35 (decimal
    # 53, ASCII '5'), this is the CS241 LE-extracted plaintext — do NOT attempt
    # ASCII85 decode, which would corrupt it.
    if (
        len(out_bytes) >= 1
        and out_bytes[0] == 0x35          # decimal 53 = '5'
        and _printable_ratio(out_bytes) >= 0.90
    ):
        meta["ascii85_decoded"] = False
        meta["safer_unwrapped"] = False
        meta["skipped_ascii85_cs241_plaintext"] = True
        return out_bytes, meta

    # Step 1: optional ASCII85 decode (armoring)
    decoded = _try_decode_ascii85(out_bytes)
    if decoded is not None:
        meta["ascii85_decoded"] = True
        meta["ascii85_decoded_bytes"] = len(decoded)
        out_bytes = decoded
    else:
        meta["ascii85_decoded"] = False

    # Step 2: detect SaferRSA envelope
    if not _looks_like_envelope(out_bytes):
        meta["safer_unwrapped"] = False
        return out_bytes, meta

    klen = out_bytes[1]
    secret = out_bytes[2: 2 + klen]
    ct = out_bytes[2 + klen:]

    meta["safer_tag"] = "R"
    meta["safer_klen"] = int(klen)
    meta["safer_key_hex"] = secret.hex()
    meta["safer_ct_len"] = len(ct)

    # Step 3: unwrap via wrapper probing
    pt, wmeta = _try_wrapper_unwrap(secret, ct)
    meta.update(wmeta)

    if pt is not None:
        meta["safer_unwrapped"] = True
        return pt, meta

    meta["safer_unwrapped"] = False
    return out_bytes, meta


def _extract_bytes_cs241_le(m: int, k_mod: int) -> bytes:
    """
    CS241-style byte extraction: mask the low 8 bits, shift right by 8, repeat.
    Produces k_mod bytes in little-endian order (LSB first).
    This is how the 'safer' RSA single-block assignment encodes the message.
    """
    out = bytearray()
    tmp = m
    for _ in range(k_mod):
        out.append(tmp & 0xFF)
        tmp >>= 8
    return bytes(out)


def rsa_solve_files(
    cipher_path: Path,
    key_path: Path,
    mode: str = "auto",
    out_path: Optional[Path] = None,
    hint_path: Optional[Path] = None,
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

    n: int
    e: Optional[int] = None
    d: Optional[int] = None

    if requested_mode in {"public", "attack", "auto", "encrypt"}:
        n = key_ints[0]
        e = key_ints[1]
    elif requested_mode == "decrypt":
        n = key_ints[0]

        # If hint is provided, FORCE treating key as public (n,e), ignore any extra integers.
        if hint_path is not None:
            if len(key_ints) < 2:
                raise ValueError("decrypt with hint requires key file containing (n e).")
            e = key_ints[1]
            d = None
        else:
            # No hint: allow (n,d) OR (n,e,d)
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

        k_mod = (n.bit_length() + 7) // 8
        meta = {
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

    # Token-based modes
    all_blocks = _read_int_tokens(cipher_path)
    blocks_total = len(all_blocks)
    blocks = all_blocks[:limit_blocks] if limit_blocks > 0 else all_blocks

    k_mod = (n.bit_length() + 7) // 8
    modulus_bits_nominal = k_mod * 8

    bad = sum(1 for c in blocks if c <= 0 or c >= n)
    if bad:
        raise ValueError(f"{bad} ciphertext token(s) were <=0 or >= n. Parsing/format may be wrong.")

    # Derive d from hint if needed
    d_source = "file"
    hint_meta: Dict[str, Any] = {}
    if requested_mode == "decrypt" and d is None:
        if e is None:
            raise ValueError("decrypt with hint requires key file containing (n e).")
        if hint_path is None:
            raise ValueError("decrypt requires secret key (n d) or provide --hint (phi or d).")
        hx = _parse_hint_value(hint_path, n)
        d, hint_meta = _choose_d_from_hint(n, e, hx, blocks[0])
        d_source = "hint"
        hint_meta["__USED_HINT__"] = True
        hint_meta["__HX_DIGITS__"] = len(str(hx))

    meta_base: Dict[str, Any] = {
        "requested_mode": requested_mode,
        "blocks_total": blocks_total,
        "blocks_used": len(blocks),
        "limit_blocks": limit_blocks,
        "n_digits": len(str(n)),
        "n_bits_exact": n.bit_length(),
        "n_bits_nominal": modulus_bits_nominal,
        "invalid_blocks": 0,
        "modulus_bytes": k_mod,
        "max_attack_seconds": max_attack_seconds,
        "out_requested": str(out_path) if out_path else None,
        "key_int_count": len(key_ints),
        "prime_bits_est": modulus_bits_nominal // 2,
    }
    if e is not None:
        meta_base["e_digits"] = len(str(e))

    if requested_mode == "decrypt":
        meta_base["d_source"] = d_source
        meta_base.update(hint_meta)

    if requested_mode == "decrypt" and d is not None:
        meta_base["d_digits"] = len(str(d))

    def _finish_bytes(
        out_bytes: bytes,
        notes: str,
        effective_mode: str,
        extra_meta: Optional[Dict[str, Any]] = None,
        plaintext_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        # --- normalize CS241 symbol alphabet if applicable ---
        out_bytes, sym_meta = _cs241_symbol_normalize(out_bytes)

        m = dict(meta_base)
        m["effective_mode"] = effective_mode
        if extra_meta:
            m.update(extra_meta)
        if sym_meta:
            m.update(sym_meta)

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
            if _is_text_ext(out_path):
                # IMPORTANT: write bytes exactly (no lossy decode/encode)
                out_path.write_bytes(out_bytes)
            else:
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
    # Operations
    # ---------------------------

    def run_public_transform() -> Tuple[bytes, Dict[str, Any]]:
        assert e is not None
        ms: List[int] = [pow(c, e, n) for c in blocks]
        raw_blocks = [m.to_bytes(k_mod, "big") for m in ms]
        return b"".join(raw_blocks), {"operation": "public_transform", "public_blocks": len(blocks)}

    def run_decrypt_tokens_textbook(d_val: int) -> Tuple[bytes, Dict[str, Any]]:
        out_bytes, tb_meta = _decrypt_tokens_textbook(blocks, n, d_val)
        tb_meta.update({"operation": "decrypt_byte_tokens"})
        return out_bytes, tb_meta

    def _single_block_best_pipeline(block_bytes: bytes) -> Tuple[bytes, Dict[str, Any]]:
        """
        For a single RSA block, attempt:
          - PKCS#1 v1.5 unpad (if present)
          - best view scoring (raw/lstrip/rev + ascii_strip/ascii_run)
          - SaferRSA/ASCII85 unwrap
        Return best candidate bytes + meta.
        """
        meta: Dict[str, Any] = {}

        # 1) PKCS unpad (if applicable)
        unp = _pkcs1_v15_unpad(block_bytes)
        if unp is not None:
            meta["pkcs_v15_used_single"] = True
            working = unp
        else:
            meta["pkcs_v15_used_single"] = False
            working = block_bytes

        # 2) choose best "view" for readability
        best_view_bytes, view_meta = _best_single_block_result(working)
        meta.update(view_meta)

        # 3) wrapper / armor decode (ASCII85 + SaferRSA)
        post_bytes, post_meta = _postprocess_safer_rsa(best_view_bytes)
        meta.update(post_meta)

        final_bytes = post_bytes
        meta["single_score"] = round(_score_englishish(final_bytes), 4)
        return final_bytes, meta

    def run_decrypt_blocks(d_val: int, d_from: str = "file") -> Tuple[bytes, Dict[str, Any]]:
        ms: List[int] = [pow(c, d_val, n) for c in blocks]

        # -----------------------------------------------------------------------
        # Single RSA block path
        # -----------------------------------------------------------------------
        if len(ms) == 1:
            be = ms[0].to_bytes(k_mod, "big")
            rev = be[::-1]

            # Professor hint: "should start with 53 (decimal); if not, flip it"
            # Decimal 53 = 0x35 = ASCII '5'.
            hinted_first = be if be[:1] == b"\x35" else rev

            # CS241 little-endian extraction
            le_raw = _extract_bytes_cs241_le(ms[0], k_mod)
            le_stripped = le_raw.rstrip(b"\x00")

            # Fast path: if LE extraction starts with decimal 53 (= 0x35 = '5')
            # AND is already high-printable, this IS the plaintext.
            if (
                le_stripped
                and le_stripped[0] == 53
                and _printable_ratio(le_stripped) >= 0.90
            ):
                extra: Dict[str, Any] = {
                    "operation": "decrypt_blocks",
                    "used_d_from": d_from,
                    "single_block_strategy": "le_cs241_fast_path",
                    "chosen_variant": "le_cs241",
                    "starts_with_0x35_le": True,
                    "ascii85_decoded": False,
                    "safer_unwrapped": False,
                    "skipped_ascii85_cs241_plaintext": True,
                    "single_score": round(_score_englishish(le_stripped), 4),
                }
                return le_stripped, extra

            candidates: List[Tuple[str, bytes]] = [
                ("big", be),
                ("rev", rev),
                ("hinted", hinted_first),
                ("le_cs241", le_stripped),
            ]

            best_bytes: Optional[bytes] = None
            best_meta: Dict[str, Any] = {}
            best_score = -1e18
            best_tag = "unknown"

            for tag, cand in candidates:
                if not cand:
                    continue
                out_c, meta_c = _single_block_best_pipeline(cand)
                sc = float(meta_c.get("single_score", -1e18))
                if sc > best_score:
                    best_score = sc
                    best_bytes = out_c
                    best_meta = meta_c
                    best_tag = tag

            assert best_bytes is not None

            extra = {
                "operation": "decrypt_blocks",
                "used_d_from": d_from,
                "single_block_strategy": "be_vs_reversed_vs_le_cs241_then_pipeline",
                "chosen_variant": best_tag,
                "starts_with_0x35_be": bool(be[:1] == b"\x35"),
                "starts_with_0x35_rev": bool(rev[:1] == b"\x35"),
                "starts_with_0x35_le": bool(le_stripped[:1] == b"\x35") if le_stripped else False,
            }
            extra.update(best_meta)
            return best_bytes, extra

        # -----------------------------------------------------------------------
        # Multi-block path (unchanged)
        # -----------------------------------------------------------------------
        raw_blocks: List[bytes] = [m.to_bytes(k_mod, "big") for m in ms]
        out_bytes, pkcs_meta = _maybe_unpad_pkcs(raw_blocks)

        safer_bytes, safer_meta = _postprocess_safer_rsa(out_bytes)
        if safer_meta.get("safer_unwrapped") or safer_meta.get("ascii85_decoded"):
            out_bytes = safer_bytes

        extra2: Dict[str, Any] = {
            "operation": "decrypt_blocks",
            "used_d_from": d_from,
        }
        extra2.update(pkcs_meta)
        extra2.update(safer_meta)
        return out_bytes, extra2

    def run_attack_suite() -> Tuple[Optional[bytes], Dict[str, Any]]:
        assert e is not None
        t0 = time.time()
        attempts: List[str] = []

        attempts.append("codebook_decode")
        decoded, cb_meta = _try_codebook_decode(blocks, n, e)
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
        w = _wiener_attack(n, e, max_seconds=max_attack_seconds)
        if w is not None:
            d_w, p, q = w
            phi = (p - 1) * (q - 1)
            try:
                d_true = _modinv(e, phi)
            except Exception:
                d_true = d_w

            dec_bytes, dec_meta = run_decrypt_blocks(d_true, d_from="attack")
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
        assert e is not None
        decoded, cb_meta = _try_codebook_decode(blocks, n, e)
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
            raise ValueError("decrypt requires secret key (n d) OR (n e) with --hint (phi or d).")

        if len(blocks) == 1:
            blk_bytes, blk_meta = run_decrypt_blocks(d, d_from=d_source)
            notes = "Decrypted RSA block (m = c^d mod n)."
            if d_source == "hint":
                notes += " (derived d from --hint)"
            return _finish_bytes(
                blk_bytes,
                notes,
                effective_mode="decrypt_blocks",
                extra_meta=blk_meta,
            )

        out_bytes, extra = run_decrypt_tokens_textbook(d)
        if extra.get("textbook_out_of_byte_range", 0) > 0:
            blk_bytes, blk_meta = run_decrypt_blocks(d, d_from=d_source)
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

    # AUTO
    assert e is not None
    decoded, cb_meta = _try_codebook_decode(blocks, n, e)
    if decoded is not None:
        return _finish_bytes(
            decoded,
            "Auto: recovered plaintext via codebook decode (textbook RSA per-character/byte).",
            effective_mode="codebook",
            extra_meta={"operation": "codebook_decode", **cb_meta},
        )

    if hint_path is not None and len(blocks) == 1:
        hx = _parse_hint_value(hint_path, n)
        d_auto, hmeta = _choose_d_from_hint(n, e, hx, blocks[0])
        meta_base.update({"d_digits": len(str(d_auto)), "d_source": "hint", **hmeta})
        blk_bytes, blk_meta = run_decrypt_blocks(d_auto, d_from="hint")
        blk_meta.update(cb_meta)
        return _finish_bytes(
            blk_bytes,
            "Auto: derived d from hint; decrypted block RSA.",
            effective_mode="decrypt_blocks",
            extra_meta=blk_meta,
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
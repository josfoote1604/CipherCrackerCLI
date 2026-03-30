from __future__ import annotations

import itertools
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------

def _format_float(x: float) -> float:
    return round(float(x), 4)


def _preview_text(text: str, preview_chars: int) -> str:
    if preview_chars == 0:
        return ""
    if preview_chars < 0 or len(text) <= preview_chars:
        return text
    return text[:preview_chars] + "\n...[preview truncated]..."


def _single_line(text: str, limit: int = 160) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    if limit < 0 or len(s) <= limit:
        return s
    return s[:limit] + " ..."


def _write_output(path: Optional[Path], text: str) -> Optional[str]:
    if path is None:
        return None
    path.write_text(text, encoding="utf-8")
    return str(path)


def _strip_comments(text: str) -> str:
    cleaned: List[str] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            cleaned.append(line)
    return "\n".join(cleaned)


def _extract_ints(text: str) -> List[int]:
    return [int(x) for x in re.findall(r"\d+", text)]


def _printable_ratio_text(s: str) -> float:
    if not s:
        return 0.0
    printable = 0
    for ch in s:
        if ch.isprintable() or ch in "\r\n\t":
            printable += 1
    return printable / len(s)


def _englishish_score(s: str) -> float:
    if not s:
        return 0.0

    printable = _printable_ratio_text(s)
    letters = sum(ch.isalpha() for ch in s)
    spaces = s.count(" ")
    common = sum(ch.lower() in " etaoinshrdlu" for ch in s)

    n = max(1, len(s))
    letter_ratio = letters / n
    space_ratio = spaces / n
    common_ratio = common / n

    score = (
        0.55 * printable
        + 0.20 * common_ratio
        + 0.15 * min(letter_ratio / 0.70, 1.0)
        + 0.10 * min(space_ratio / 0.18, 1.0)
    )
    return round(score, 6)


# ---------------------------------------------------------------------------
# Bigram model
# ---------------------------------------------------------------------------

_ENGLISH_BIGRAMS: Dict[str, float] = {
    "th": -1.45, "he": -1.51, "in": -1.61, "er": -1.69, "an": -1.70,
    "on": -1.75, "en": -1.76, "at": -1.83, "es": -1.84, "ed": -1.85,
    "it": -1.85, "ou": -1.85, "re": -1.85, "al": -1.99, "to": -2.00,
    "ar": -1.97, "st": -1.98, "is": -2.01, "or": -2.02, "nt": -2.02,
    "nd": -2.04, "ha": -2.06, "ti": -2.06, "ng": -2.07, "te": -2.07,
    "le": -2.08, "as": -2.09, "ic": -2.10, "co": -2.15, "de": -2.16,
    "me": -2.15, "se": -2.13, "li": -2.13, "ch": -2.17, "ro": -2.21,
    "nc": -2.21, " t": -1.90, " a": -2.16, " s": -2.20, " i": -2.24,
    " o": -2.37, " h": -2.43, " b": -2.43, " w": -2.43, " c": -2.45,
    " f": -2.41, " n": -2.44, "t ": -2.14, "d ": -2.33, "s ": -2.12,
    "n ": -2.20, "e ": -2.23, "r ": -2.37, "f ": -2.43, "y ": -2.42,
    "ly": -2.21, "ri": -2.22, "ra": -2.23, "wi": -2.26, "no": -2.28,
    "be": -2.29, "ca": -2.30, "we": -2.31, "ve": -2.27, "ma": -2.32,
    "wh": -2.33, "fo": -2.34, "di": -2.35, "si": -2.36, "la": -2.37,
    "io": -2.38, "ta": -2.39, "hi": -2.40, "so": -2.41, "ac": -2.42,
    "il": -2.43, "ec": -2.44, "el": -2.44, "ut": -2.45, "un": -2.46,
    "fi": -2.47, "pr": -2.48, "tr": -2.49, "gr": -2.50, "ow": -2.51,
    "pe": -2.52, "ge": -2.53, "ab": -2.54, "ig": -2.55, "am": -2.56,
    "pa": -2.57, "im": -2.58, "po": -2.59, "pl": -2.60, "lo": -2.61,
    "ad": -2.62, "mi": -2.63, "mo": -2.64, "su": -2.65, "bu": -2.66,
    "om": -2.67, "ee": -2.68, "ea": -2.69, "ur": -2.70, "bl": -2.71,
    "cl": -2.72, "cr": -2.73, "dr": -2.74, "fr": -2.75, "sp": -2.76,
}
_BIGRAM_FLOOR = -5.0
_BIGRAM_BEST = -1.45


def _bigram_score(text: str) -> float:
    s = text.lower()
    if len(s) < 2:
        return _BIGRAM_FLOOR
    total = 0.0
    count = 0
    for i in range(len(s) - 1):
        total += _ENGLISH_BIGRAMS.get(s[i:i + 2], _BIGRAM_FLOOR)
        count += 1
    return total / count if count else _BIGRAM_FLOOR


def _bigram_normalized(text: str) -> float:
    raw = _bigram_score(text)
    span = _BIGRAM_BEST - _BIGRAM_FLOOR
    return max(0.0, min(1.0, (raw - _BIGRAM_FLOOR) / span))


def _alpha_ratio(text: str) -> float:
    return sum(ch.isalpha() for ch in text) / max(1, len(text))


def _result_effective_score(r) -> float:
    try:
        if getattr(r, "meta", None) and isinstance(r.meta, dict) and "best_full" in r.meta:
            return float(r.meta["best_full"])
    except Exception:
        pass
    try:
        return float(getattr(r, "score", 0.0))
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Number theory / ElGamal helpers
# ---------------------------------------------------------------------------

def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False

    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2

    for a in small_primes:
        if a >= n - 1:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def _egcd(a: int, b: int) -> Tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x1, y1 = _egcd(b, a % b)
    return g, y1, x1 - (a // b) * y1


def _modinv(a: int, m: int) -> int:
    a %= m
    g, x, _ = _egcd(a, m)
    if g != 1:
        raise ValueError(f"No modular inverse for {a} mod {m}")
    return x % m


def _legendre_symbol(a: int, p: int) -> int:
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    if r == 1:
        return 1
    if r == p - 1:
        return -1
    return 0


def _ls_label(v: int) -> str:
    if v == 1:
        return "QR"
    if v == -1:
        return "NQR"
    return "0"


def _safe_prime_info(p: int) -> Tuple[bool, Optional[int]]:
    if p < 5 or p % 2 == 0:
        return False, None
    q = (p - 1) // 2
    if 2 * q + 1 != p:
        return False, q
    if not _is_probable_prime(p):
        return False, q
    if not _is_probable_prime(q):
        return False, q
    return True, q


def _classify_group(pub: Dict[str, int], safe_prime: bool, q: Optional[int]) -> str:
    p = pub["p"]
    g = pub["g"] % p

    if g in (0, 1):
        return "invalid_or_trivial"
    if g == p - 1:
        return "order_2_element"

    if safe_prime and q is not None:
        gq = pow(g, q, p)
        if gq == 1:
            return "prime_order_subgroup"
        if gq == p - 1 and pow(g, 2, p) != 1:
            return "full_group_generator"
        return "safe_prime_unknown"

    lg = _legendre_symbol(g, p)
    if lg == 1:
        return "likely_qr_subgroup_member"
    if lg == -1:
        return "likely_full_group_or_non_qr"
    return "unknown"


def _derive_plaintext_legendre(pub: Dict[str, int], pair: Tuple[int, int]) -> int:
    p = pub["p"]
    g = pub["g"]
    b = pub["b"]
    c1, c2 = pair

    lg = _legendre_symbol(g, p)
    lb = _legendre_symbol(b, p)
    lc1 = _legendre_symbol(c1, p)
    lc2 = _legendre_symbol(c2, p)

    if lc2 == 0:
        return 0

    if lg == 1:
        return lc2

    if lg == -1:
        y_parity = 0 if lc1 == 1 else 1
        return lc2 if y_parity == 0 else lc2 * lb

    raise ValueError("Could not derive plaintext Legendre bit from this public key.")


def _run_secondary_pipeline(
    bit_candidates: Sequence[Dict[str, object]],
    max_attack_seconds: int,
) -> Dict[str, List[Dict[str, object]]]:
    xor_candidates: List[Dict[str, object]] = []
    if bit_candidates:
        best_full_text = str(bit_candidates[0].get("text", "") or "")
        if best_full_text:
            xor_candidates = _xor_byte_sweep(best_full_text, top_n=4)

    stage2_candidates = _stage2_classical_candidates(
        bit_candidates=bit_candidates,
        xor_candidates=xor_candidates,
        top_n=6,
    )

    stage3_candidates = _stage3_recursive_candidates(
        stage2_candidates=stage2_candidates,
        top_n=6,
    )

    stage5_candidates = _stage5_route_candidates(
        stage3_candidates=stage3_candidates,
        top_n=8,
        max_seconds=max_attack_seconds,
    )

    stage9_candidates = _stage9_column_permutation_candidates(
        stage5_candidates=stage5_candidates,
        top_n=8,
        max_seconds=max_attack_seconds,
        max_cols=8,
    )

    return {
        "xor_candidates": xor_candidates,
        "stage2_candidates": stage2_candidates,
        "stage3_candidates": stage3_candidates,
        "stage5_candidates": stage5_candidates,
        "stage9_candidates": stage9_candidates,
    }


def _record_secondary_pipeline_meta(
    meta: Dict[str, object],
    bit_candidates: Sequence[Dict[str, object]],
    xor_candidates: Sequence[Dict[str, object]],
    stage2_candidates: Sequence[Dict[str, object]],
    stage3_candidates: Sequence[Dict[str, object]],
    stage5_candidates: Sequence[Dict[str, object]],
    stage9_candidates: Sequence[Dict[str, object]],
) -> None:
    if bit_candidates:
        meta["best_bit_decode_label"] = bit_candidates[0]["label"]
        meta["best_bit_decode_score"] = bit_candidates[0]["combo_score"]
        meta["best_bit_decode_bigram"] = bit_candidates[0].get("bigram_norm")
        meta["best_bit_decode_preview"] = bit_candidates[0]["preview"]

    if xor_candidates:
        meta["xor_best_key"] = xor_candidates[0]["key_hex"]
        meta["xor_best_combo"] = xor_candidates[0]["combo"]
        meta["xor_best_bigram"] = xor_candidates[0]["bigram_norm"]
        meta["xor_best_preview"] = _preview_text(str(xor_candidates[0]["text"]), 200)

    if stage2_candidates:
        meta["stage2_best_source"] = stage2_candidates[0]["source_label"]
        meta["stage2_best_cipher"] = stage2_candidates[0]["cipher_name"]
        meta["stage2_best_key"] = stage2_candidates[0]["key"]
        meta["stage2_best_combo"] = stage2_candidates[0]["combo"]
        meta["stage2_best_confidence"] = stage2_candidates[0]["confidence"]
        meta["stage2_best_bigram"] = stage2_candidates[0]["bigram_norm"]
        meta["stage2_best_plaintext_preview"] = _preview_text(str(stage2_candidates[0]["plaintext"]), 220)

    if stage3_candidates:
        meta["stage3_best_parent_cipher"] = stage3_candidates[0]["parent_cipher"]
        meta["stage3_best_cipher"] = stage3_candidates[0]["cipher_name"]
        meta["stage3_best_key"] = stage3_candidates[0]["key"]
        meta["stage3_best_combo"] = stage3_candidates[0]["combo"]
        meta["stage3_best_confidence"] = stage3_candidates[0]["confidence"]
        meta["stage3_best_bigram"] = stage3_candidates[0]["bigram_norm"]
        meta["stage3_best_plaintext_preview"] = _preview_text(str(stage3_candidates[0]["plaintext"]), 220)

    if stage5_candidates:
        meta["stage5_best_parent_stage"] = stage5_candidates[0]["parent_stage"]
        meta["stage5_best_parent_cipher"] = stage5_candidates[0]["parent_cipher"]
        meta["stage5_best_route"] = stage5_candidates[0]["route"]
        meta["stage5_best_cipher"] = stage5_candidates[0]["cipher_name"]
        meta["stage5_best_key"] = stage5_candidates[0]["key"]
        meta["stage5_best_combo"] = stage5_candidates[0]["combo"]
        meta["stage5_best_confidence"] = stage5_candidates[0]["confidence"]
        meta["stage5_best_bigram"] = stage5_candidates[0]["bigram_norm"]
        meta["stage5_best_plaintext_preview"] = _preview_text(str(stage5_candidates[0]["plaintext"]), 220)

    if stage9_candidates:
        meta["stage9_best_parent_stage"] = stage9_candidates[0]["parent_stage"]
        meta["stage9_best_parent_cipher"] = stage9_candidates[0]["parent_cipher"]
        meta["stage9_best_dims"] = stage9_candidates[0]["dims"]
        meta["stage9_best_perm"] = stage9_candidates[0]["perm"]
        meta["stage9_best_mode"] = stage9_candidates[0]["mode"]
        meta["stage9_best_combo"] = stage9_candidates[0]["combo"]
        meta["stage9_best_trigram"] = stage9_candidates[0]["trigram_score"]
        meta["stage9_best_plaintext_preview"] = _preview_text(str(stage9_candidates[0]["plaintext"]), 220)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_public_key(path: Path) -> Dict[str, int]:
    text = _strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
    mapping: Dict[str, int] = {}
    for m in re.finditer(r"\b([pgbx])\b\s*=\s*(\d+)", text, flags=re.IGNORECASE):
        mapping[m.group(1).lower()] = int(m.group(2))
    if {"p", "g", "b"} <= mapping.keys():
        return {"p": mapping["p"], "g": mapping["g"], "b": mapping["b"]}

    ints = _extract_ints(text)
    if len(ints) < 3:
        raise ValueError(f"Public key file must contain p, g, b. Found only {len(ints)} integer(s).")
    return {"p": ints[0], "g": ints[1], "b": ints[2]}


def parse_secret_key(path: Path) -> int:
    text = _strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
    m = re.search(r"\bx\b\s*=\s*(\d+)", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    ints = _extract_ints(text)
    if not ints:
        raise ValueError("Secret key file must contain x.")
    return ints[0]


def parse_ciphertext(path: Path) -> List[Tuple[int, int]]:
    text = _strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
    pairs: List[Tuple[int, int]] = []

    for line in text.splitlines():
        nums = [int(x) for x in re.findall(r"\d+", line)]
        if not nums:
            continue
        if len(nums) == 2:
            pairs.append((nums[0], nums[1]))
        elif len(nums) % 2 == 0:
            for i in range(0, len(nums), 2):
                pairs.append((nums[i], nums[i + 1]))
        else:
            raise ValueError(f"Could not parse ciphertext line as ElGamal pair(s): {line!r}")

    if pairs:
        return pairs

    ints = _extract_ints(text)
    if len(ints) % 2 != 0:
        raise ValueError("Ciphertext file must contain an even number of integers.")
    return [(ints[i], ints[i + 1]) for i in range(0, len(ints), 2)]


def _validate_cipher_pairs(pairs: Sequence[Tuple[int, int]], p: int) -> None:
    for i, (a, c) in enumerate(pairs, start=1):
        if not (1 <= a < p):
            raise ValueError(f"Ciphertext block {i}: halfmask must satisfy 1 <= a < p.")
        if not (0 <= c < p):
            raise ValueError(f"Ciphertext block {i}: cipher must satisfy 0 <= c < p.")


# ---------------------------------------------------------------------------
# Decrypt-side helpers
# ---------------------------------------------------------------------------

def _score_decoded_text_candidate(label: str, text: str) -> Dict[str, object]:
    pr = _printable_ratio_text(text)
    es = _englishish_score(text)
    bg = _bigram_normalized(text)
    ar = _alpha_ratio(text)

    combo = round(
        0.40 * pr +
        0.25 * es +
        0.25 * bg +
        0.10 * ar,
        6,
    )

    return {
        "label": label,
        "text": text,
        "preview": _preview_text(text, 260),
        "printable_ratio": _format_float(pr),
        "english_score": _format_float(es),
        "bigram_norm": _format_float(bg),
        "alpha_ratio": _format_float(ar),
        "combo": combo,
    }


def _decode_plaintext_blocks(
    blocks: Sequence[int],
    encoding: str = "utf-8",
) -> Tuple[str, float, str, List[Dict[str, object]]]:
    """
    Try several block-to-text interpretations and rank them by a mixed score
    instead of printable ratio alone.

    Returns:
        (best_text, best_printable_ratio, best_label, ranked_candidates)
    """
    if not blocks:
        return "", 1.0, "empty", []

    candidates: List[Dict[str, object]] = []
    seen_texts: set[str] = set()

    def add_candidate(label: str, text: str) -> None:
        if text in seen_texts:
            return
        seen_texts.add(text)
        candidates.append(_score_decoded_text_candidate(label, text))

    # 1) One block = one byte
    if all(0 <= x <= 255 for x in blocks):
        raw = bytes(int(x) for x in blocks)
        try:
            s = raw.decode(encoding, errors="strict")
        except Exception:
            s = raw.decode(encoding, errors="replace")
        add_candidate("bytewise", s)

    # 2) One block = one Unicode codepoint
    if all(0 <= x <= 0x10FFFF for x in blocks):
        chars: List[str] = []
        for x in blocks:
            try:
                chars.append(chr(int(x)))
            except Exception:
                chars.append("\uFFFD")
        add_candidate("codepointwise", "".join(chars))

    # 3) Minimal big-endian concatenation
    pieces_min_be: List[bytes] = []
    for x in blocks:
        if x == 0:
            pieces_min_be.append(b"\x00")
        else:
            blen = max(1, (int(x).bit_length() + 7) // 8)
            pieces_min_be.append(int(x).to_bytes(blen, "big"))
    raw_min_be = b"".join(pieces_min_be)
    try:
        s_min_be = raw_min_be.decode(encoding, errors="strict")
    except Exception:
        s_min_be = raw_min_be.decode(encoding, errors="replace")
    add_candidate("minimal_be_concat", s_min_be)

    # 4) Low-byte direct chars
    low_bytes = [int(x) & 0xFF for x in blocks]
    add_candidate("low_byte_chars", "".join(chr(b) for b in low_bytes))

    # 5) Low-byte bytes decoded as text
    raw_low = bytes(low_bytes)
    try:
        s_low = raw_low.decode(encoding, errors="strict")
    except Exception:
        s_low = raw_low.decode(encoding, errors="replace")
    add_candidate("low_byte_bytes", s_low)

    # 6) Low 7-bit chars
    low_7 = [int(x) & 0x7F for x in blocks]
    add_candidate("low_7bit_chars", "".join(chr(b) for b in low_7))

    # 7) Low 7-bit chars with zeros stripped
    add_candidate("low_7bit_nonzero", "".join(chr(b) for b in low_7 if b != 0))

    # 8) Fixed-width low-16 big-endian bytes
    raw_low16_be = b"".join((int(x) & 0xFFFF).to_bytes(2, "big") for x in blocks)
    try:
        s_low16_be = raw_low16_be.decode(encoding, errors="strict")
    except Exception:
        s_low16_be = raw_low16_be.decode(encoding, errors="replace")
    add_candidate("low16_be_concat", s_low16_be)

    # 9) Fixed-width low-16 little-endian bytes
    raw_low16_le = b"".join((int(x) & 0xFFFF).to_bytes(2, "little") for x in blocks)
    try:
        s_low16_le = raw_low16_le.decode(encoding, errors="strict")
    except Exception:
        s_low16_le = raw_low16_le.decode(encoding, errors="replace")
    add_candidate("low16_le_concat", s_low16_le)

    candidates.sort(
        key=lambda d: (
            float(d["combo"]),
            float(d["printable_ratio"]),
            float(d["english_score"]),
            float(d["bigram_norm"]),
            len(str(d["text"])),
        ),
        reverse=True,
    )

    best = candidates[0]
    return str(best["text"]), float(best["printable_ratio"]), str(best["label"]), candidates


def _decode_plaintext_blocks_via_legendre(
    blocks: Sequence[int],
    p: int,
    top_n: int = 8,
) -> Dict[str, object]:
    """
    Decode decrypted ElGamal plaintext blocks by mapping each block m to its
    Legendre symbol mod p, then running the existing bitstream decoders.
    """
    ls_values = [_legendre_symbol(int(m), p) for m in blocks]

    qr_count = sum(1 for v in ls_values if v == 1)
    nqr_count = sum(1 for v in ls_values if v == -1)
    zero_count = sum(1 for v in ls_values if v == 0)

    candidates: List[Dict[str, object]] = []
    seen: set[Tuple[str, str]] = set()

    for source_label, seq in (
        ("forward", ls_values),
        ("reverse", list(reversed(ls_values))),
    ):
        raw = _bitstream_decode_candidates(seq, top_n=max(top_n * 3, 12))
        for cand in raw:
            text = str(cand.get("text", "") or "")
            dedupe_key = (
                source_label,
                re.sub(r"\s+", " ", text[:180]).strip(),
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            c = dict(cand)
            c["source"] = source_label
            c["label"] = f"{source_label} | {cand['label']}"
            candidates.append(c)

    candidates.sort(
        key=lambda d: (
            float(d["combo_score"]),
            float(d["printable_ratio"]),
            float(d["english_score"]),
            int(d["char_count"]),
        ),
        reverse=True,
    )

    return {
        "ls_values": ls_values,
        "qr_count": qr_count,
        "nqr_count": nqr_count,
        "zero_count": zero_count,
        "candidates": candidates[:top_n],
    }


# ---------------------------------------------------------------------------
# Public-data attack helpers
# ---------------------------------------------------------------------------

def _find_reused_halfmasks(pairs: Sequence[Tuple[int, int]]) -> Dict[int, List[int]]:
    groups: Dict[int, List[int]] = defaultdict(list)
    for idx, (a, _) in enumerate(pairs):
        groups[a].append(idx)
    return {a: idxs for a, idxs in groups.items() if len(idxs) > 1}


def _pack_bits_to_values(bits: Sequence[int], width: int, msb_first: bool) -> List[int]:
    out: List[int] = []
    usable = (len(bits) // width) * width
    for i in range(0, usable, width):
        chunk = list(bits[i:i + width])
        if not msb_first:
            chunk.reverse()
        v = 0
        for b in chunk:
            v = (v << 1) | int(b)
        out.append(v)
    return out


def _values_to_text(values: Sequence[int]) -> str:
    chars: List[str] = []
    for v in values:
        if 0 <= v <= 0x10FFFF:
            try:
                chars.append(chr(v))
            except ValueError:
                chars.append("\uFFFD")
        else:
            chars.append("\uFFFD")
    return "".join(chars)


def _bitstream_decode_candidates(ls_values: Sequence[int], top_n: int = 5) -> List[Dict[str, object]]:
    base_bits = [1 if v == 1 else 0 for v in ls_values if v in (1, -1)]
    if len(base_bits) < 8:
        return []

    candidates: List[Dict[str, object]] = []
    for invert in (False, True):
        bits = [1 - b if invert else b for b in base_bits]
        for width in (7, 8):
            max_skip = min(len(bits) // 3, 40)
            for skip in range(max_skip + 1):
                rem = bits[skip:]
                if len(rem) < width * 4:
                    continue
                for msb_first in (True, False):
                    vals = _pack_bits_to_values(rem, width=width, msb_first=msb_first)
                    if not vals:
                        continue
                    text = _values_to_text(vals)
                    pr = _printable_ratio_text(text)
                    es = _englishish_score(text)
                    bg = _bigram_normalized(text)
                    combo = round(0.10 * pr + 0.25 * es + 0.65 * bg, 6)
                    label = (
                        f"{width}-bit | "
                        f"{'QR->0,NQR->1' if invert else 'QR->1,NQR->0'} | "
                        f"{'MSB-first' if msb_first else 'LSB-first'} | "
                        f"skip={skip}"
                    )
                    candidates.append(
                        {
                            "label": label,
                            "text": text,
                            "preview": _preview_text(text, 220),
                            "printable_ratio": _format_float(pr),
                            "english_score": es,
                            "bigram_norm": _format_float(bg),
                            "combo_score": combo,
                            "char_count": len(text),
                        }
                    )

    candidates.sort(
        key=lambda d: (
            float(d["combo_score"]),
            float(d["printable_ratio"]),
            float(d["english_score"]),
            int(d["char_count"]),
        ),
        reverse=True,
    )
    return candidates[:top_n]


def _xor_byte_sweep(text: str, top_n: int = 4) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for key in range(128):
        try:
            xored = "".join(chr(ord(c) ^ key) for c in text)
        except Exception:
            continue

        pr = _printable_ratio_text(xored)
        if pr < 0.60:
            continue

        bg = _bigram_normalized(xored)
        es = _englishish_score(xored)
        combo = round(0.10 * pr + 0.25 * es + 0.65 * bg, 6)

        if combo < 0.15:
            continue

        results.append(
            {
                "key": key,
                "key_hex": f"0x{key:02x}",
                "key_char": chr(key) if 32 <= key < 127 else f"<{key}>",
                "text": xored,
                "preview": _preview_text(xored, 300),
                "printable": _format_float(pr),
                "bigram_norm": _format_float(bg),
                "english_score": _format_float(es),
                "combo": combo,
            }
        )

    results.sort(key=lambda d: float(d["combo"]), reverse=True)
    return results[:top_n]


# ---------------------------------------------------------------------------
# Classical crack stages
# ---------------------------------------------------------------------------

def _stage2_input_variants(text: str) -> List[Tuple[str, str]]:
    variants: List[Tuple[str, str]] = []
    seen: set[str] = set()

    def add(label: str, s: str) -> None:
        norm = re.sub(r"[^A-Z]", "", s.upper())
        if len(norm) < 20:
            return
        if norm in seen:
            return
        seen.add(norm)
        variants.append((label, norm))

    alpha_only = "".join(ch.upper() for ch in text if ch.isalpha())
    add("alpha_only", alpha_only)

    if len(alpha_only) >= 40:
        for trim in (2, 4, 6, 8, 10, 12):
            if len(alpha_only) - trim >= 20:
                add(f"alpha_only_drop_front={trim}", alpha_only[trim:])
                add(f"alpha_only_drop_back={trim}", alpha_only[:-trim])

    runs = re.findall(r"[A-Za-z]{3,}", text)
    if runs:
        add("joined_alpha_runs", "".join(runs))

    return variants


def _stage2_classical_candidates(
    bit_candidates: Sequence[Dict[str, object]],
    xor_candidates: Sequence[Dict[str, object]],
    top_n: int = 6,
) -> List[Dict[str, object]]:
    try:
        from ciphercracker.classical import register_all
        from ciphercracker.core.registry import crack_unknown
    except Exception:
        return []

    try:
        register_all()
    except Exception:
        pass

    sources: List[Tuple[str, str]] = []
    for i, cand in enumerate(bit_candidates[:3], start=1):
        txt = str(cand.get("text", "") or "")
        if txt:
            sources.append((f"bit[{i}] {cand['label']}", txt))

    for i, cand in enumerate(xor_candidates[:2], start=1):
        txt = str(cand.get("text", "") or "")
        if txt:
            sources.append((f"xor[{i}] key={cand['key_hex']}", txt))

    results: List[Dict[str, object]] = []
    seen_plaintexts: set[Tuple[str, str]] = set()

    for source_label, raw_text in sources:
        for variant_label, normalized in _stage2_input_variants(raw_text):
            try:
                cracked = crack_unknown(normalized, top_n=4)
            except Exception:
                continue

            for r in cracked:
                plaintext = str(getattr(r, "plaintext", "") or "")
                if len(plaintext) < 20:
                    continue

                cipher_name = str(getattr(r, "cipher_name", "?"))
                key = str(getattr(r, "key", ""))
                confidence = float(getattr(r, "confidence", 0.0) or 0.0)
                eff_score = _result_effective_score(r)

                bg = _bigram_normalized(plaintext)
                es = _englishish_score(plaintext)
                combo = round(
                    0.50 * bg + 0.25 * es + 0.15 * min(max(confidence, 0.0), 1.0) + 0.10 * _alpha_ratio(plaintext),
                    6,
                )

                dedupe_key = (cipher_name, re.sub(r"\s+", " ", plaintext[:180]).strip())
                if dedupe_key in seen_plaintexts:
                    continue
                seen_plaintexts.add(dedupe_key)

                results.append(
                    {
                        "source_label": source_label,
                        "input_variant": variant_label,
                        "cipher_name": cipher_name,
                        "key": key,
                        "confidence": _format_float(confidence),
                        "effective_score": _format_float(eff_score),
                        "combo": combo,
                        "bigram_norm": _format_float(bg),
                        "english_score": _format_float(es),
                        "notes": str(getattr(r, "notes", "") or ""),
                        "plaintext": plaintext,
                        "preview": _preview_text(plaintext, 260),
                    }
                )

    results.sort(
        key=lambda d: (
            float(d["combo"]),
            float(d["bigram_norm"]),
            float(d["english_score"]),
            float(d["confidence"]),
            float(d["effective_score"]),
            len(str(d["plaintext"])),
        ),
        reverse=True,
    )
    return results[:top_n]


def _recursive_input_variants(text: str) -> List[Tuple[str, str]]:
    variants: List[Tuple[str, str]] = []
    seen: set[str] = set()

    def add(label: str, s: str) -> None:
        norm = re.sub(r"[^A-Z]", "", s.upper())
        if len(norm) < 20:
            return
        if norm in seen:
            return
        seen.add(norm)
        variants.append((label, norm))

    alpha = re.sub(r"[^A-Z]", "", text.upper())
    add("alpha_only", alpha)

    if len(alpha) >= 24:
        for trim in (1, 2, 3, 4, 6, 8):
            if len(alpha) - trim >= 20:
                add(f"drop_front={trim}", alpha[trim:])
                add(f"drop_back={trim}", alpha[:-trim])

    if len(alpha) >= 30:
        for left in (1, 2, 3):
            for right in (1, 2, 3):
                if len(alpha) - left - right >= 20:
                    add(f"drop_both={left},{right}", alpha[left:-right])

    return variants


def _stage3_recursive_candidates(
    stage2_candidates: Sequence[Dict[str, object]],
    top_n: int = 6,
) -> List[Dict[str, object]]:
    try:
        from ciphercracker.classical import register_all
        from ciphercracker.core.registry import crack_unknown
    except Exception:
        return []

    try:
        register_all()
    except Exception:
        pass

    results: List[Dict[str, object]] = []
    seen_plaintexts: set[Tuple[str, str]] = set()

    for parent_idx, sc in enumerate(stage2_candidates[:3], start=1):
        parent_text = str(sc.get("plaintext", "") or "")
        if len(parent_text) < 20:
            continue

        for variant_label, normalized in _recursive_input_variants(parent_text):
            try:
                cracked = crack_unknown(normalized, top_n=4)
            except Exception:
                continue

            for r in cracked:
                plaintext = str(getattr(r, "plaintext", "") or "")
                if len(plaintext) < 20:
                    continue

                cipher_name = str(getattr(r, "cipher_name", "?"))
                key = str(getattr(r, "key", ""))
                confidence = float(getattr(r, "confidence", 0.0) or 0.0)
                eff_score = _result_effective_score(r)

                bg = _bigram_normalized(plaintext)
                es = _englishish_score(plaintext)
                printable = _printable_ratio_text(plaintext)

                combo = round(
                    0.40 * bg + 0.25 * es + 0.15 * printable
                    + 0.10 * min(max(confidence, 0.0), 1.0) + 0.10 * _alpha_ratio(plaintext),
                    6,
                )

                dedupe_key = (cipher_name, re.sub(r"\s+", " ", plaintext[:180]).strip())
                if dedupe_key in seen_plaintexts:
                    continue
                seen_plaintexts.add(dedupe_key)

                results.append(
                    {
                        "parent_index": parent_idx,
                        "parent_cipher": sc.get("cipher_name", "?"),
                        "parent_key": sc.get("key", ""),
                        "parent_source": sc.get("source_label", ""),
                        "parent_variant": sc.get("input_variant", ""),
                        "recursive_input_variant": variant_label,
                        "cipher_name": cipher_name,
                        "key": key,
                        "confidence": _format_float(confidence),
                        "effective_score": _format_float(eff_score),
                        "combo": combo,
                        "bigram_norm": _format_float(bg),
                        "english_score": _format_float(es),
                        "printable_ratio": _format_float(printable),
                        "notes": str(getattr(r, "notes", "") or ""),
                        "plaintext": plaintext,
                        "preview": _preview_text(plaintext, 260),
                    }
                )

    results.sort(
        key=lambda d: (
            float(d["combo"]),
            float(d["bigram_norm"]),
            float(d["english_score"]),
            float(d["printable_ratio"]),
            float(d["confidence"]),
            float(d["effective_score"]),
            len(str(d["plaintext"])),
        ),
        reverse=True,
    )
    return results[:top_n]


# ---------------------------------------------------------------------------
# Route / permutation stages
# ---------------------------------------------------------------------------

def _matrix_fill_rowwise(text: str, rows: int, cols: int) -> List[List[str]]:
    mat = [[""] * cols for _ in range(rows)]
    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx < len(text):
                mat[r][c] = text[idx]
                idx += 1
    return mat


def _matrix_fill_colwise(text: str, rows: int, cols: int) -> List[List[str]]:
    mat = [[""] * cols for _ in range(rows)]
    idx = 0
    for c in range(cols):
        for r in range(rows):
            if idx < len(text):
                mat[r][c] = text[idx]
                idx += 1
    return mat


def _matrix_read_rows(mat: List[List[str]], reverse_row_order: bool = False, reverse_each_row: bool = False, boustrophedon: bool = False) -> str:
    rows = range(len(mat) - 1, -1, -1) if reverse_row_order else range(len(mat))
    out: List[str] = []
    for i, r in enumerate(rows):
        row = list(mat[r])
        if reverse_each_row:
            row.reverse()
        if boustrophedon and (i % 2 == 1):
            row.reverse()
        out.extend(ch for ch in row if ch)
    return "".join(out)


def _matrix_read_cols(mat: List[List[str]], reverse_col_order: bool = False, reverse_each_col: bool = False, boustrophedon: bool = False) -> str:
    if not mat or not mat[0]:
        return ""

    cols = range(len(mat[0]) - 1, -1, -1) if reverse_col_order else range(len(mat[0]))
    out: List[str] = []
    for i, c in enumerate(cols):
        col = [mat[r][c] for r in range(len(mat)) if mat[r][c]]
        if reverse_each_col:
            col.reverse()
        if boustrophedon and (i % 2 == 1):
            col.reverse()
        out.extend(col)
    return "".join(out)


def _route_factor_pairs(n: int) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for rows in range(2, min(10, n)):
        if n % rows == 0:
            cols = n // rows
            if 2 <= cols <= 20:
                pairs.append((rows, cols))
    return pairs


def _rectangle_route_variants(text: str) -> List[Tuple[str, str]]:
    base = re.sub(r"[^A-Z]", "", text.upper())
    n = len(base)
    if n < 20:
        return []

    variants: List[Tuple[str, str]] = []
    seen: set[str] = set()

    def add(label: str, s: str) -> None:
        norm = re.sub(r"[^A-Z]", "", s.upper())
        if len(norm) < 20 or norm in seen:
            return
        seen.add(norm)
        variants.append((label, norm))

    for seed_label, seed in (("seed", base), ("seed_rev", base[::-1])):
        for rows, cols in _route_factor_pairs(n):
            for fill_label, filler in (("fill_row", _matrix_fill_rowwise), ("fill_col", _matrix_fill_colwise)):
                mat = filler(seed, rows, cols)

                add(f"{seed_label}|{fill_label}|read_rows|{rows}x{cols}|snake=0", _matrix_read_rows(mat))
                add(f"{seed_label}|{fill_label}|read_rows|{rows}x{cols}|snake=1", _matrix_read_rows(mat, boustrophedon=True))
                add(f"{seed_label}|{fill_label}|read_rows|{rows}x{cols}|rro=1|snake=1", _matrix_read_rows(mat, reverse_row_order=True, boustrophedon=True))
                add(f"{seed_label}|{fill_label}|read_cols|{rows}x{cols}|snake=0", _matrix_read_cols(mat))
                add(f"{seed_label}|{fill_label}|read_cols|{rows}x{cols}|snake=1", _matrix_read_cols(mat, boustrophedon=True))
                add(f"{seed_label}|{fill_label}|read_cols|{rows}x{cols}|rco=1|snake=1", _matrix_read_cols(mat, reverse_col_order=True, boustrophedon=True))

    return variants


def _stage5_route_candidates(
    stage3_candidates: Sequence[Dict[str, object]],
    top_n: int = 8,
    max_seconds: int = 30,
) -> List[Dict[str, object]]:
    deadline = time.monotonic() + max(5, int(max_seconds))
    results: List[Dict[str, object]] = []
    seen_plaintexts: set[str] = set()

    for parent_stage_index, parent in enumerate(stage3_candidates[:3], start=1):
        if time.monotonic() > deadline:
            break
        parent_text = str(parent.get("plaintext", "") or "")
        if len(parent_text) < 20:
            continue

        for route_label, routed in _rectangle_route_variants(parent_text):
            if time.monotonic() > deadline:
                break
            if routed in seen_plaintexts:
                continue
            seen_plaintexts.add(routed)

            bg = _bigram_normalized(routed)
            es = _englishish_score(routed)
            printable = _printable_ratio_text(routed)
            combo = round(0.45 * bg + 0.25 * es + 0.15 * printable + 0.15 * _alpha_ratio(routed), 6)

            results.append(
                {
                    "parent_stage": "stage3",
                    "parent_index": parent_stage_index,
                    "parent_cipher": str(parent.get("cipher_name", "?")),
                    "parent_key": str(parent.get("key", "")),
                    "route": route_label,
                    "cipher_name": "<raw-route>",
                    "key": "",
                    "confidence": 0.0,
                    "combo": combo,
                    "bigram_norm": _format_float(bg),
                    "english_score": _format_float(es),
                    "printable_ratio": _format_float(printable),
                    "plaintext": routed,
                    "preview": _preview_text(routed, 260),
                }
            )

    results.sort(
        key=lambda d: (
            float(d["combo"]),
            float(d["bigram_norm"]),
            float(d["english_score"]),
            float(d["printable_ratio"]),
            len(str(d["plaintext"])),
        ),
        reverse=True,
    )
    return results[:top_n]


_STAGE9_COMMON_TRIGRAMS = (
    "THE", "AND", "ING", "ION", "ENT", "ERE", "TIO", "TER", "EST", "YOU", "DED", "NDE", "GAM", "BLE",
)


def _stage9_trigram_score(text: str) -> float:
    s = re.sub(r"[^A-Z]", "", text.upper())
    if len(s) < 3:
        return 0.0
    hits = sum(s.count(tri) for tri in _STAGE9_COMMON_TRIGRAMS)
    return round(hits / max(1, len(s) - 2), 6)


def _stage9_factor_pairs(n: int, max_cols: int = 8) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for cols in range(2, min(max_cols, n - 1) + 1):
        if n % cols == 0:
            rows = n // cols
            if rows >= 2:
                out.append((rows, cols))
    return out


def _stage9_colchunk_decrypt(ciphertext: str, rows: int, cols: int, perm: Tuple[int, ...]) -> str:
    chunks = [ciphertext[i * rows:(i + 1) * rows] for i in range(cols)]
    columns = [""] * cols
    for order_idx, physical_col in enumerate(perm):
        columns[physical_col] = chunks[order_idx]

    out: List[str] = []
    for r in range(rows):
        for c in range(cols):
            out.append(columns[c][r])
    return "".join(out)


def _stage9_rowchunk_decrypt(ciphertext: str, rows: int, cols: int, perm: Tuple[int, ...]) -> str:
    row_chunks = [ciphertext[i * cols:(i + 1) * cols] for i in range(rows)]
    out: List[str] = []
    for row in row_chunks:
        plain_row = [""] * cols
        for order_idx, physical_col in enumerate(perm):
            plain_row[physical_col] = row[order_idx]
        out.append("".join(plain_row))
    return "".join(out)


def _stage9_snake_rows(text: str, cols: int) -> str:
    rows = [text[i:i + cols] for i in range(0, len(text), cols)]
    out: List[str] = []
    for idx, row in enumerate(rows):
        out.append(row if idx % 2 == 0 else row[::-1])
    return "".join(out)


def _stage9_score_candidate(text: str, parent_combo: float) -> Dict[str, float]:
    bg = _bigram_normalized(text)
    es = _englishish_score(text)
    tri = _stage9_trigram_score(text)
    printable = _printable_ratio_text(text)
    alpha_ratio = _alpha_ratio(text)

    combo = round(
        0.26 * parent_combo
        + 0.32 * bg
        + 0.18 * es
        + 0.14 * tri
        + 0.05 * printable
        + 0.05 * alpha_ratio,
        6,
    )

    return {
        "combo": combo,
        "bigram_norm": _format_float(bg),
        "english_score": _format_float(es),
        "trigram_score": _format_float(tri),
        "printable_ratio": _format_float(printable),
        "alpha_ratio": _format_float(alpha_ratio),
    }


def _stage9_column_permutation_candidates(
    stage5_candidates: Sequence[Dict[str, object]],
    top_n: int = 8,
    max_seconds: int = 30,
    max_cols: int = 8,
) -> List[Dict[str, object]]:
    deadline = time.monotonic() + max(5, int(max_seconds))
    results: List[Dict[str, object]] = []
    seen_texts: set[str] = set()

    for parent_index, parent in enumerate(stage5_candidates[:3], start=1):
        if time.monotonic() > deadline:
            break

        parent_text = re.sub(r"[^A-Z]", "", str(parent.get("plaintext", "")).upper())
        if len(parent_text) < 20:
            continue

        parent_route = str(parent.get("route", "") or "")
        parent_combo = float(parent.get("combo", 0.0) or 0.0)

        for seed_label, seed in (("seed", parent_text), ("seed_rev", parent_text[::-1])):
            for rows, cols in _stage9_factor_pairs(len(seed), max_cols=max_cols):
                for perm in itertools.permutations(range(cols)):
                    if time.monotonic() > deadline:
                        break

                    for mode_label, candidate in (
                        ("colchunk_rows", _stage9_colchunk_decrypt(seed, rows, cols, perm)),
                        ("colchunk_snake", _stage9_snake_rows(_stage9_colchunk_decrypt(seed, rows, cols, perm), cols)),
                        ("rowchunk_rows", _stage9_rowchunk_decrypt(seed, rows, cols, perm)),
                        ("rowchunk_snake", _stage9_snake_rows(_stage9_rowchunk_decrypt(seed, rows, cols, perm), cols)),
                    ):
                        candidate = re.sub(r"[^A-Z]", "", candidate.upper())
                        if len(candidate) < 20 or candidate in seen_texts:
                            continue
                        seen_texts.add(candidate)

                        scores = _stage9_score_candidate(candidate, parent_combo)
                        results.append(
                            {
                                "parent_stage": "stage5",
                                "parent_index": parent_index,
                                "parent_cipher": str(parent.get("cipher_name", "?")),
                                "parent_route": parent_route,
                                "parent_combo": _format_float(parent_combo),
                                "seed": seed_label,
                                "dims": f"{rows}x{cols}",
                                "perm": ",".join(str(x) for x in perm),
                                "mode": mode_label,
                                "cipher_name": "<column-permutation>",
                                "key": "",
                                "confidence": 0.0,
                                "combo": scores["combo"],
                                "bigram_norm": scores["bigram_norm"],
                                "english_score": scores["english_score"],
                                "trigram_score": scores["trigram_score"],
                                "printable_ratio": scores["printable_ratio"],
                                "alpha_ratio": scores["alpha_ratio"],
                                "plaintext": candidate,
                                "preview": _preview_text(candidate, 260),
                            }
                        )

    results.sort(
        key=lambda d: (
            float(d["combo"]),
            float(d["trigram_score"]),
            float(d["bigram_norm"]),
            float(d["english_score"]),
            float(d["parent_combo"]),
            len(str(d["plaintext"])),
        ),
        reverse=True,
    )
    return results[:top_n]


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def _append_stage_best_summary(
    lines: List[str],
    title: str,
    candidate: Optional[Dict[str, object]],
    *,
    text_key: str = "plaintext",
    combo_key: str = "combo",
    include_preview: bool = True,
) -> None:
    if not candidate:
        return

    lines.append(title)

    detail_parts: List[str] = []
    if "label" in candidate:
        detail_parts.append(f"label={candidate['label']}")
    if "source_label" in candidate:
        detail_parts.append(f"source={candidate['source_label']}")
    if "cipher_name" in candidate:
        detail_parts.append(f"cipher={candidate['cipher_name']}")
    if "key" in candidate and str(candidate.get("key", "")) != "":
        detail_parts.append(f"key={candidate['key']}")
    if "route" in candidate:
        detail_parts.append(f"route={candidate['route']}")
    if "dims" in candidate:
        detail_parts.append(f"dims={candidate['dims']}")
    if "perm" in candidate:
        detail_parts.append(f"perm={candidate['perm']}")
    if "mode" in candidate:
        detail_parts.append(f"mode={candidate['mode']}")
    if detail_parts:
        lines.append("  " + "  ".join(detail_parts))

    score_parts: List[str] = []
    if combo_key in candidate:
        score_parts.append(f"combo={candidate[combo_key]}")
    if "bigram_norm" in candidate:
        score_parts.append(f"bigram={candidate['bigram_norm']}")
    if "english_score" in candidate:
        score_parts.append(f"english={candidate['english_score']}")
    if "printable_ratio" in candidate:
        score_parts.append(f"printable={candidate['printable_ratio']}")
    elif "printable" in candidate:
        score_parts.append(f"printable={candidate['printable']}")
    if "trigram_score" in candidate:
        score_parts.append(f"trigram={candidate['trigram_score']}")
    if "confidence" in candidate:
        score_parts.append(f"confidence={candidate['confidence']}")
    if score_parts:
        lines.append("  " + "  ".join(score_parts))

    if candidate.get("notes"):
        lines.append(f"  notes: {candidate['notes']}")

    if include_preview:
        text_val = str(candidate.get(text_key, "") or candidate.get("text", "") or "")
        if text_val:
            lines.append("  preview: " + _single_line(text_val, 180))

    lines.append("")


def _best_generic_fulltext(generic_candidates: Optional[Sequence[Dict[str, object]]]) -> Optional[Dict[str, object]]:
    if not generic_candidates:
        return None
    return generic_candidates[0]


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _decrypt_report(
    meta: Dict[str, object],
    blocks: Sequence[int],
    recovered_ls: Sequence[int],
    bit_candidates: Optional[Sequence[Dict[str, object]]] = None,
    xor_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage2_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage3_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage5_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage9_candidates: Optional[Sequence[Dict[str, object]]] = None,
    generic_candidates: Optional[Sequence[Dict[str, object]]] = None,
    preview_limit: int = 40,
) -> str:
    show = list(recovered_ls[:preview_limit])
    labels = " ".join(_ls_label(v) for v in show)
    bits = " ".join("1" if v == 1 else "0" if v == -1 else "?" for v in show)
    qr_count = sum(1 for v in recovered_ls if v == 1)
    nqr_count = sum(1 for v in recovered_ls if v == -1)
    zero_count = sum(1 for v in recovered_ls if v == 0)

    best_generic = _best_generic_fulltext(generic_candidates)
    best_bit = bit_candidates[0] if bit_candidates else None
    best_xor = xor_candidates[0] if xor_candidates else None
    best_stage2 = stage2_candidates[0] if stage2_candidates else None
    best_stage3 = stage3_candidates[0] if stage3_candidates else None
    best_stage5 = stage5_candidates[0] if stage5_candidates else None
    best_stage9 = stage9_candidates[0] if stage9_candidates else None

    lines = [
        "ElGamal decrypt report",
        "",
        "Private-key decryption succeeded.",
        "",
        "Summary",
        "-" * 72,
        f"pairs analyzed: {meta.get('blocks_used')}/{meta.get('blocks_total')}",
        f"group mode: {meta.get('group_mode')}",
        f"Legendre leak available: {meta.get('legendre_leak')}",
        f"QR blocks: {qr_count}",
        f"NQR blocks: {nqr_count}",
        f"zero blocks: {zero_count}",
    ]

    if best_generic:
        lines.extend(
            [
                "",
                "Recovered plaintext (full)",
                "-" * 72,
                f"source: generic decoder [{best_generic['label']}]",
                f"combo={best_generic['combo']}  printable={best_generic['printable_ratio']}  english={best_generic['english_score']}  bigram={best_generic['bigram_norm']}",
                "",
                str(best_generic["text"]),
            ]
        )

    lines.extend(
        [
            "",
            "Legendre / residue overview",
            "-" * 72,
            f"first {len(show)} decrypted LS labels:",
            labels if labels else "(none)",
            "",
            f"first {len(show)} decrypted LS bits:",
            bits if bits else "(none)",
            "",
            "Best post-processing candidates (summary only)",
            "-" * 72,
        ]
    )

    _append_stage_best_summary(lines, "[bitstream]", best_bit, text_key="text", combo_key="combo_score")
    _append_stage_best_summary(lines, "[xor]", best_xor, text_key="text", combo_key="combo")
    _append_stage_best_summary(lines, "[stage2 classical]", best_stage2, text_key="plaintext", combo_key="combo")
    _append_stage_best_summary(lines, "[stage3 recursive]", best_stage3, text_key="plaintext", combo_key="combo")
    _append_stage_best_summary(lines, "[stage5 route]", best_stage5, text_key="plaintext", combo_key="combo")
    _append_stage_best_summary(lines, "[stage9 permutation]", best_stage9, text_key="plaintext", combo_key="combo")

    if generic_candidates:
        lines.extend(
            [
                "Generic decoder scoreboard",
                "-" * 72,
            ]
        )
        for i, cand in enumerate(generic_candidates[:5], start=1):
            lines.append(
                f"[generic {i}] {cand['label']}  combo={cand['combo']}  printable={cand['printable_ratio']}  english={cand['english_score']}  bigram={cand['bigram_norm']}"
            )
        lines.append("")

    lines.extend(
        [
            "First raw plaintext integer blocks:",
            " ".join(str(v) for v in blocks[:64]) if blocks else "(none)",
        ]
    )

    return "\n".join(lines)


def _inspect_report(meta: Dict[str, object]) -> str:
    lines = [
        "ElGamal inspect report",
        f"- p bits: {meta.get('p_bits')}",
        f"- safe prime: {meta.get('safe_prime')}",
        f"- group mode: {meta.get('group_mode')}",
        f"- Legendre(g): {meta.get('legendre_g')} ({meta.get('legendre_g_label')})",
        f"- Legendre(b): {meta.get('legendre_b')} ({meta.get('legendre_b_label')})",
        f"- ciphertext pairs: {meta.get('blocks_used')}/{meta.get('blocks_total')}",
        f"- private key present: {meta.get('private_key_present')}",
        f"- public-data Legendre leak: {meta.get('legendre_leak')}",
        f"- reused halfmasks: {meta.get('reused_halfmask_groups', 0)} group(s), {meta.get('reused_halfmask_blocks', 0)} block(s)",
    ]
    if meta.get("warnings"):
        lines.append("- warnings:")
        for w in meta["warnings"]:
            lines.append(f"  * {w}")
    return "\n".join(lines)


def _attack_report(
    meta: Dict[str, object],
    recovered_ls: Sequence[int],
    preview_limit: int = 40,
    bit_candidates: Optional[Sequence[Dict[str, object]]] = None,
    xor_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage2_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage3_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage5_candidates: Optional[Sequence[Dict[str, object]]] = None,
    stage9_candidates: Optional[Sequence[Dict[str, object]]] = None,
) -> str:
    show = list(recovered_ls[:preview_limit])
    labels = " ".join(_ls_label(v) for v in show)
    bits = " ".join("1" if v == 1 else "0" if v == -1 else "?" for v in show)
    qr_count = sum(1 for v in recovered_ls if v == 1)
    nqr_count = sum(1 for v in recovered_ls if v == -1)

    best_bit = bit_candidates[0] if bit_candidates else None
    best_xor = xor_candidates[0] if xor_candidates else None
    best_stage2 = stage2_candidates[0] if stage2_candidates else None
    best_stage3 = stage3_candidates[0] if stage3_candidates else None
    best_stage5 = stage5_candidates[0] if stage5_candidates else None
    best_stage9 = stage9_candidates[0] if stage9_candidates else None

    lines = [
        "ElGamal public-data attack report",
        "",
        "This attack currently exploits public-data leakage only.",
        "Recovered per block:",
        "  QR  = quadratic residue  (shown as bit 1)",
        "  NQR = non-residue        (shown as bit 0)",
        "",
        "Summary",
        "-" * 72,
        f"pairs analyzed: {meta.get('blocks_used')}/{meta.get('blocks_total')}",
        f"group mode: {meta.get('group_mode')}",
        f"Legendre leak available: {meta.get('legendre_leak')}",
        f"QR blocks: {qr_count}",
        f"NQR blocks: {nqr_count}",
        f"reused halfmasks: {meta.get('reused_halfmask_groups', 0)} group(s), {meta.get('reused_halfmask_blocks', 0)} block(s)",
        "",
        "Legendre / residue overview",
        "-" * 72,
        f"first {len(show)} LS labels:",
        labels if labels else "(none)",
        "",
        f"first {len(show)} LS bits:",
        bits if bits else "(none)",
        "",
    ]

    if best_bit:
        lines.extend(
            [
                "Best bitstream decode (full)",
                "-" * 72,
                f"label={best_bit['label']}",
                f"combo={best_bit['combo_score']}  printable={best_bit['printable_ratio']}  english={best_bit['english_score']}  bigram={best_bit.get('bigram_norm', '?')}",
                "",
                str(best_bit["text"]),
                "",
            ]
        )

    lines.extend(
        [
            "Best follow-up candidates (summary only)",
            "-" * 72,
        ]
    )

    _append_stage_best_summary(lines, "[xor]", best_xor, text_key="text", combo_key="combo")
    _append_stage_best_summary(lines, "[stage2 classical]", best_stage2, text_key="plaintext", combo_key="combo")
    _append_stage_best_summary(lines, "[stage3 recursive]", best_stage3, text_key="plaintext", combo_key="combo")
    _append_stage_best_summary(lines, "[stage5 route]", best_stage5, text_key="plaintext", combo_key="combo")
    _append_stage_best_summary(lines, "[stage9 permutation]", best_stage9, text_key="plaintext", combo_key="combo")

    return "\n".join(lines)


def meta_summary(meta: Dict[str, object]) -> Dict[str, object]:
    keep = [
        "p_bits",
        "safe_prime",
        "group_mode",
        "legendre_leak",
        "blocks_used",
        "blocks_total",
        "limit_blocks",
        "private_key_present",
        "printable_ratio",
        "decode_mode",
        "decode_combo",
        "generic_best_label",
        "generic_best_combo",
        "generic_best_printable",
        "generic_best_english",
        "reused_halfmask_groups",
        "reused_halfmask_blocks",
        "best_bit_decode_label",
        "best_bit_decode_score",
        "xor_best_key",
        "xor_best_combo",
        "stage2_best_source",
        "stage2_best_cipher",
        "stage2_best_key",
        "stage2_best_combo",
        "stage2_best_confidence",
        "stage3_best_parent_cipher",
        "stage3_best_cipher",
        "stage3_best_key",
        "stage3_best_combo",
        "stage3_best_confidence",
        "stage5_best_parent_stage",
        "stage5_best_parent_cipher",
        "stage5_best_route",
        "stage5_best_cipher",
        "stage5_best_key",
        "stage5_best_combo",
        "stage5_best_confidence",
        "stage9_best_parent_stage",
        "stage9_best_parent_cipher",
        "stage9_best_dims",
        "stage9_best_perm",
        "stage9_best_mode",
        "stage9_best_combo",
        "stage9_best_trigram",
    ]
    return {k: meta[k] for k in keep if k in meta}


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def elgamal_solve_files(
    inp_path: Path,
    pub_path: Path,
    sec_path: Optional[Path] = None,
    mode: str = "auto",
    out_path: Optional[Path] = None,
    limit_blocks: int = 0,
    preview_chars: int = 400,
    max_attack_seconds: int = 30,
    encoding: str = "utf-8",
) -> Dict[str, object]:
    mode_l = (mode or "auto").lower().strip()
    valid_modes = {"auto", "inspect", "attack", "decrypt"}
    if mode_l not in valid_modes:
        raise ValueError(f"Invalid ElGamal mode: {mode}")

    pub = parse_public_key(pub_path)
    all_pairs = parse_ciphertext(inp_path)
    pairs = all_pairs[:limit_blocks] if limit_blocks > 0 else list(all_pairs)

    p = pub["p"]
    g = pub["g"]
    b = pub["b"]

    if p <= 2:
        raise ValueError("Public key p must be > 2.")
    if not (1 <= g < p):
        raise ValueError("Public key g must satisfy 1 <= g < p.")
    if not (1 <= b < p):
        raise ValueError("Public key b must satisfy 1 <= b < p.")
    _validate_cipher_pairs(pairs, p)

    safe_prime, q = _safe_prime_info(p)
    group_mode = _classify_group(pub, safe_prime, q)
    legendre_g = _legendre_symbol(g, p)
    legendre_b = _legendre_symbol(b, p)

    warnings: List[str] = []
    if not _is_probable_prime(p):
        warnings.append("p does not appear prime; ElGamal assumptions may not hold.")
    if safe_prime and group_mode == "full_group_generator":
        warnings.append("g appears to generate the full multiplicative group, not only the prime-order subgroup.")
    if legendre_g == 1:
        warnings.append("g is a quadratic residue; if messages are encoded over the full group, Legendre leakage is immediate.")
    if legendre_g == -1:
        warnings.append("g is a non-residue; y parity can be inferred from c1 via the Legendre symbol.")

    meta: Dict[str, object] = {
        "p_bits": p.bit_length(),
        "q_bits": q.bit_length() if q is not None else None,
        "safe_prime": safe_prime,
        "group_mode": group_mode,
        "legendre_g": legendre_g,
        "legendre_g_label": _ls_label(legendre_g),
        "legendre_b": legendre_b,
        "legendre_b_label": _ls_label(legendre_b),
        "blocks_total": len(all_pairs),
        "blocks_used": len(pairs),
        "limit_blocks": limit_blocks,
        "private_key_present": sec_path is not None,
        "legendre_leak": True,
        "max_attack_seconds": max_attack_seconds,
        "warnings": warnings,
    }

    if mode_l == "auto":
        mode_l = "decrypt" if sec_path is not None else "attack"

    if mode_l == "inspect":
        reused = _find_reused_halfmasks(pairs)
        meta["reused_halfmask_groups"] = len(reused)
        meta["reused_halfmask_blocks"] = sum(len(v) for v in reused.values())
        report = _inspect_report(meta)
        out_written = _write_output(out_path, report)
        return {
            "mode": "inspect",
            "notes": "Inspection only; no secret-key decryption attempted.",
            "meta": meta,
            "plaintext": _preview_text(report, preview_chars),
            "out_path": out_written,
        }

    if mode_l == "attack":
        recovered_ls: List[int] = []
        failed = 0
        for pair in pairs:
            try:
                recovered_ls.append(_derive_plaintext_legendre(pub, pair))
            except Exception:
                recovered_ls.append(0)
                failed += 1

        reused = _find_reused_halfmasks(pairs)
        reused_block_count = sum(len(v) for v in reused.values())

        bit_candidates = _bitstream_decode_candidates(recovered_ls, top_n=8)
        pipeline = _run_secondary_pipeline(
            bit_candidates=bit_candidates,
            max_attack_seconds=max_attack_seconds,
        )
        xor_candidates = pipeline["xor_candidates"]
        stage2_candidates = pipeline["stage2_candidates"]
        stage3_candidates = pipeline["stage3_candidates"]
        stage5_candidates = pipeline["stage5_candidates"]
        stage9_candidates = pipeline["stage9_candidates"]

        meta["legendre_attack_failures"] = failed
        meta["legendre_bits_preview"] = recovered_ls[: min(64, len(recovered_ls))]
        meta["reused_halfmask_groups"] = len(reused)
        meta["reused_halfmask_blocks"] = reused_block_count

        _record_secondary_pipeline_meta(
            meta=meta,
            bit_candidates=bit_candidates,
            xor_candidates=xor_candidates,
            stage2_candidates=stage2_candidates,
            stage3_candidates=stage3_candidates,
            stage5_candidates=stage5_candidates,
            stage9_candidates=stage9_candidates,
        )

        report = _attack_report(
            meta,
            recovered_ls,
            bit_candidates=bit_candidates,
            xor_candidates=xor_candidates,
            stage2_candidates=stage2_candidates,
            stage3_candidates=stage3_candidates,
            stage5_candidates=stage5_candidates,
            stage9_candidates=stage9_candidates,
        )
        out_written = _write_output(out_path, report)
        return {
            "mode": "attack",
            "notes": (
                "Public-data attack recovered Legendre-symbol leakage. "
                "Ran bitstream decode, single-byte XOR sweep, "
                "stage-2 classical cracking, stage-3 recursive classical cracking, "
                "stage-5 rectangle/route sweep, and stage-9 column permutation sweep."
            ),
            "meta": meta,
            "plaintext": _preview_text(report, preview_chars),
            "out_path": out_written,
        }

    if sec_path is None:
        raise ValueError("decrypt mode requires a secret key file containing x.")

    x = parse_secret_key(sec_path)
    if not (0 < x < p - 1):
        warnings.append("Secret exponent x is outside the usual range 0 < x < p-1.")

    blocks: List[int] = []
    for a, c in pairs:
        shared = pow(a, x, p)
        m = (c * _modinv(shared, p)) % p
        blocks.append(m)

    ls_decode = _decode_plaintext_blocks_via_legendre(blocks, p, top_n=8)
    bit_candidates = list(ls_decode.get("candidates", []))
    recovered_ls = list(ls_decode.get("ls_values", []))

    meta["decrypt_ls_qr"] = ls_decode.get("qr_count", 0)
    meta["decrypt_ls_nqr"] = ls_decode.get("nqr_count", 0)
    meta["decrypt_ls_zero"] = ls_decode.get("zero_count", 0)
    meta["legendre_bits_preview"] = recovered_ls[: min(64, len(recovered_ls))]
    meta["plaintext_blocks_preview"] = blocks[: min(16, len(blocks))]

    generic_text, generic_printable_ratio, generic_mode, generic_candidates = _decode_plaintext_blocks(
        blocks,
        encoding=encoding,
    )

    if bit_candidates:
        meta["decode_mode"] = str(bit_candidates[0]["label"])
        meta["printable_ratio"] = _format_float(float(bit_candidates[0]["printable_ratio"]))
        meta["decode_combo"] = _format_float(float(bit_candidates[0]["combo_score"]))
        meta["decode_candidate_count"] = len(bit_candidates)
    else:
        meta["decode_mode"] = generic_mode
        meta["printable_ratio"] = _format_float(generic_printable_ratio)
        if generic_candidates:
            meta["decode_combo"] = generic_candidates[0]["combo"]
            meta["decode_candidate_count"] = len(generic_candidates)

    if generic_candidates:
        meta["generic_best_label"] = generic_candidates[0]["label"]
        meta["generic_best_combo"] = generic_candidates[0]["combo"]
        meta["generic_best_printable"] = generic_candidates[0]["printable_ratio"]
        meta["generic_best_english"] = generic_candidates[0]["english_score"]

    pipeline = _run_secondary_pipeline(
        bit_candidates=bit_candidates,
        max_attack_seconds=max_attack_seconds,
    )
    xor_candidates = pipeline["xor_candidates"]
    stage2_candidates = pipeline["stage2_candidates"]
    stage3_candidates = pipeline["stage3_candidates"]
    stage5_candidates = pipeline["stage5_candidates"]
    stage9_candidates = pipeline["stage9_candidates"]

    _record_secondary_pipeline_meta(
        meta=meta,
        bit_candidates=bit_candidates,
        xor_candidates=xor_candidates,
        stage2_candidates=stage2_candidates,
        stage3_candidates=stage3_candidates,
        stage5_candidates=stage5_candidates,
        stage9_candidates=stage9_candidates,
    )

    report = _decrypt_report(
        meta=meta,
        blocks=blocks,
        recovered_ls=recovered_ls,
        bit_candidates=bit_candidates,
        xor_candidates=xor_candidates,
        stage2_candidates=stage2_candidates,
        stage3_candidates=stage3_candidates,
        stage5_candidates=stage5_candidates,
        stage9_candidates=stage9_candidates,
        generic_candidates=generic_candidates,
    )

    out_written = _write_output(out_path, report)
    return {
        "mode": "decrypt",
        "notes": (
            "Decryption used the supplied ElGamal secret exponent x, then reused the "
            "bitstream/XOR/stage-2/stage-3/stage-5/stage-9 post-processing pipeline "
            "on the decrypted Legendre-bit stream."
        ),
        "meta": meta,
        "plaintext": _preview_text(report, preview_chars),
        "out_path": out_written,
    }
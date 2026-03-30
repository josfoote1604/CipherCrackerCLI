from __future__ import annotations

import itertools
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Point = Optional[Tuple[int, int]]  # None = point at infinity


# ============================================================
# Small helpers
# ============================================================

_INT_RE = re.compile(r"-?\d+")
_POINT_RE = re.compile(r"[\[\(]\s*(-?\d+)\s*,\s*(-?\d+)\s*[\]\)]")


def _write_output(out_path: Optional[Path], text: str) -> Optional[Path]:
    if out_path is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def _preview_text(text: str, n: int) -> str:
    if n <= 0:
        return ""
    if len(text) <= n:
        return text
    return text[:n] + "\n...[preview truncated]..."


def _single_line(text: str, limit: int = 160) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    if limit < 0 or len(s) <= limit:
        return s
    return s[:limit] + " ..."


def _format_float(x: float, digits: int = 6) -> float:
    return round(float(x), digits)


def _short_point(Q: Point, width: int = 18) -> str:
    if Q is None:
        return "None"

    def short_int(n: int) -> str:
        s = str(n)
        if len(s) <= width:
            return s
        return s[:width] + "..." + s[-6:]

    x, y = Q
    return f"({short_int(x)}, {short_int(y)})"


def _parse_point_from_two_tokens(a: str, b: str) -> Tuple[int, int]:
    return int(a), int(b)




# ============================================================
# Parsing
# ============================================================

def parse_public_key(pub_path: Path) -> Dict[str, object]:
    text = pub_path.read_text(encoding="utf-8", errors="ignore")

    def parse_scalar(name: str) -> Optional[int]:
        m = re.search(rf"\b{name}\s*=\s*(-?\d+)", text)
        return int(m.group(1)) if m else None

    def parse_point(name: str) -> Optional[Tuple[int, int]]:
        m = re.search(rf"\b{name}\s*=\s*[\[\(]\s*(-?\d+)\s*,\s*(-?\d+)\s*[\]\)]", text)
        if not m:
            return None
        return int(m.group(1)), int(m.group(2))

    p = parse_scalar("p")
    a = parse_scalar("A")
    b = parse_scalar("B")
    G = parse_point("G")
    P = parse_point("P")
    N = parse_scalar("N")

    if p is None:
        raise ValueError("Public key missing p.")
    if a is None:
        raise ValueError("Public key missing A.")
    if b is None:
        raise ValueError("Public key missing B.")
    if G is None:
        raise ValueError("Public key missing G.")
    if P is None:
        raise ValueError("Public key missing P.")

    return {"p": p, "A": a, "B": b, "G": G, "P": P, "N": N}


def parse_secret_key(sec_path: Path) -> int:
    text = sec_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"\bx\b\s*=\s*(-?\d+)", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    ints = [int(x) for x in _INT_RE.findall(text)]
    if not ints:
        raise ValueError("Secret key file must contain at least one integer x.")
    return ints[0]


def _pairs_from_int_stream(ints: Sequence[int], offset: int = 0) -> List[Tuple[Point, Point]]:
    usable = list(ints[offset:])
    usable = usable[: (len(usable) // 4) * 4]

    pairs: List[Tuple[Point, Point]] = []
    for i in range(0, len(usable), 4):
        pairs.append(((usable[i], usable[i + 1]), (usable[i + 2], usable[i + 3])))
    return pairs


def parse_ciphertext(inp_path: Path) -> List[Tuple[Point, Point]]:
    """
    Parse an EC-ElGamal ciphertext file containing point pairs in assignment order:
        [cipher, halfmask]

    Supported formats:
      1) one pair per line with bracketed/parenthesized points:
            [x1,y1] [x2,y2]
            (x1,y1) (x2,y2)

      2) one point per line with bracketed/parenthesized points:
            [x1,y1]
            [x2,y2]

      3) one pair per line as 4 bare integers:
            c_x c_y h_x h_y

      4) one point per line as 2 bare integers:
            c_x c_y
            h_x h_y

      5) fallback: whole file contains only a multiple of 4 integers:
            c_x c_y h_x h_y ...
    """
    text = inp_path.read_text(encoding="utf-8", errors="ignore")

    raw_lines = text.splitlines()
    lines: List[str] = []
    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        lines.append(s)

    line_points: List[Point] = []
    saw_any_bracket_points = False
    for line in lines:
        pts = [(int(x), int(y)) for x, y in _POINT_RE.findall(line)]
        if pts:
            saw_any_bracket_points = True
            line_points.extend(pts)

    if saw_any_bracket_points:
        if len(line_points) % 2 != 0:
            raise ValueError("Odd number of EC bracketed points found; expected [cipher,halfmask] pairs.")
        pairs: List[Tuple[Point, Point]] = []
        for i in range(0, len(line_points), 2):
            pairs.append((line_points[i], line_points[i + 1]))
        return pairs

    per_line_pairs: List[Tuple[Point, Point]] = []
    all_lines_have_4 = True
    for line in lines:
        toks = line.replace(",", " ").split()
        if len(toks) != 4:
            all_lines_have_4 = False
            break
        try:
            cx, cy, hx, hy = map(int, toks)
        except Exception:
            all_lines_have_4 = False
            break
        per_line_pairs.append(((cx, cy), (hx, hy)))

    if all_lines_have_4 and per_line_pairs:
        return per_line_pairs

    point_lines: List[Point] = []
    all_lines_have_2 = True
    for line in lines:
        toks = line.replace(",", " ").split()
        if len(toks) != 2:
            all_lines_have_2 = False
            break
        try:
            point_lines.append(_parse_point_from_two_tokens(toks[0], toks[1]))
        except Exception:
            all_lines_have_2 = False
            break

    if all_lines_have_2 and point_lines:
        if len(point_lines) % 2 != 0:
            raise ValueError("Odd number of EC points found in 2-int-per-line format.")
        pairs: List[Tuple[Point, Point]] = []
        for i in range(0, len(point_lines), 2):
            pairs.append((point_lines[i], point_lines[i + 1]))
        return pairs

    ints = [int(x) for x in _INT_RE.findall(text)]
    if ints:
        if len(ints) % 4 != 0:
            raise ValueError(
                "Found integers in ciphertext file, but count is not divisible by 4; "
                "cannot interpret as [cipher(x,y), halfmask(x,y)] pairs."
            )
        return _pairs_from_int_stream(ints, offset=0)

    raise ValueError(
        "No EC points were found in ciphertext file. Expected either [x,y] points, "
        "(x,y) points, 4 integers per line, or 2 integers per line."
    )


# ============================================================
# ECC arithmetic (short Weierstrass: y^2 = x^3 + A*x + B mod p)
# ============================================================

def _modinv(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError("No inverse for 0 mod p.")
    return pow(a, -1, p)


def _is_on_curve(pub: Dict[str, object], Q: Point) -> bool:
    if Q is None:
        return True
    p = int(pub["p"])
    A = int(pub["A"])
    B = int(pub["B"])
    x, y = Q
    return (y * y - (x * x * x + A * x + B)) % p == 0


def _point_neg(pub: Dict[str, object], Q: Point) -> Point:
    if Q is None:
        return None
    p = int(pub["p"])
    x, y = Q
    return (x, (-y) % p)


def _point_add(pub: Dict[str, object], P1: Point, P2: Point) -> Point:
    if P1 is None:
        return P2
    if P2 is None:
        return P1

    p = int(pub["p"])
    A = int(pub["A"])

    x1, y1 = P1
    x2, y2 = P2

    if x1 == x2 and (y1 + y2) % p == 0:
        return None

    if P1 == P2:
        lam = ((3 * x1 * x1 + A) * _modinv(2 * y1, p)) % p
    else:
        lam = ((y2 - y1) * _modinv((x2 - x1) % p, p)) % p

    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def _scalar_mul(pub: Dict[str, object], k: int, Q: Point) -> Point:
    if Q is None or k == 0:
        return None
    if k < 0:
        return _scalar_mul(pub, -k, _point_neg(pub, Q))

    R: Point = None
    N = Q
    while k > 0:
        if k & 1:
            R = _point_add(pub, R, N)
        N = _point_add(pub, N, N)
        k >>= 1
    return R


def _point_sub(pub: Dict[str, object], P1: Point, P2: Point) -> Point:
    return _point_add(pub, P1, _point_neg(pub, P2))


# ============================================================
# Inspection / reparse helpers
# ============================================================

def _curve_pair_stats(pub: Dict[str, object], pairs: Sequence[Tuple[Point, Point]]) -> Dict[str, object]:
    valid_pairs = 0
    invalid_pairs = 0

    first_bad_index: Optional[int] = None
    first_bad_cipher_on_curve: Optional[bool] = None
    first_bad_halfmask_on_curve: Optional[bool] = None
    first_bad_pair_preview: Optional[str] = None

    for idx, (cipher_pt, halfmask_pt) in enumerate(pairs, start=1):
        c_ok = _is_on_curve(pub, cipher_pt)
        h_ok = _is_on_curve(pub, halfmask_pt)

        if c_ok and h_ok:
            valid_pairs += 1
        else:
            invalid_pairs += 1
            if first_bad_index is None:
                first_bad_index = idx
                first_bad_cipher_on_curve = c_ok
                first_bad_halfmask_on_curve = h_ok
                first_bad_pair_preview = f"cipher={_short_point(cipher_pt)}  halfmask={_short_point(halfmask_pt)}"

    return {
        "points_on_curve": (invalid_pairs == 0),
        "valid_pairs": valid_pairs,
        "invalid_pairs": invalid_pairs,
        "first_bad_index": first_bad_index,
        "first_bad_cipher_on_curve": first_bad_cipher_on_curve,
        "first_bad_halfmask_on_curve": first_bad_halfmask_on_curve,
        "first_bad_pair_preview": first_bad_pair_preview,
    }


def _best_oncurve_reparse(pub: Dict[str, object], inp_path: Path) -> Tuple[List[Tuple[Point, Point]], Dict[str, object], str]:
    text = inp_path.read_text(encoding="utf-8", errors="ignore")
    ints = [int(x) for x in _INT_RE.findall(text)]

    if len(ints) < 4:
        empty_stats = {
            "points_on_curve": False,
            "valid_pairs": 0,
            "invalid_pairs": 0,
            "first_bad_index": None,
            "first_bad_cipher_on_curve": None,
            "first_bad_halfmask_on_curve": None,
            "first_bad_pair_preview": None,
        }
        return [], empty_stats, "flat_stream[offset=?]"

    best_pairs: List[Tuple[Point, Point]] = []
    best_stats: Optional[Dict[str, object]] = None
    best_label = "flat_stream[offset=0]"
    best_offset = 0

    for offset in range(min(4, len(ints))):
        pairs = _pairs_from_int_stream(ints, offset=offset)
        stats = _curve_pair_stats(pub, pairs)

        if best_stats is None:
            best_pairs = pairs
            best_stats = stats
            best_label = f"flat_stream[offset={offset}]"
            best_offset = offset
            continue

        current_key = (
            int(stats["valid_pairs"]),
            -int(stats["invalid_pairs"]),
            len(pairs),
            -offset,
        )
        best_key = (
            int(best_stats["valid_pairs"]),
            -int(best_stats["invalid_pairs"]),
            len(best_pairs),
            -best_offset,
        )

        if current_key > best_key:
            best_pairs = pairs
            best_stats = stats
            best_label = f"flat_stream[offset={offset}]"
            best_offset = offset

    assert best_stats is not None
    return best_pairs, best_stats, best_label


# ============================================================
# Small-DLP helpers
# ============================================================

def _small_dlog(pub: Dict[str, object], base: Point, target: Point, limit: int) -> Optional[int]:
    if base is None or target is None or limit <= 0:
        return None

    R: Point = None
    for k in range(1, limit + 1):
        R = _point_add(pub, R, base)
        if R == target:
            return k
    return None


def _recover_secret_from_public(pub: Dict[str, object], max_attack_seconds: int = 20) -> Optional[int]:
    G = pub["G"]
    P = pub["P"]
    N = pub.get("N")

    deadline = time.monotonic() + max(1, int(max_attack_seconds))

    if isinstance(N, int) and 1 <= N <= 100000:
        x = _small_dlog(pub, G, P, N)
        if x is not None:
            return x
        if time.monotonic() > deadline:
            return None

    return _small_dlog(pub, G, P, 4096)


# ============================================================
# Targeted A4-style reconstruction logic
# ============================================================

def _targeted_decrypt_rows(
    pub: Dict[str, object],
    pairs: Sequence[Tuple[Point, Point]],
    secret_x: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    for idx, (cipher_pt, halfmask_pt) in enumerate(pairs, start=1):
        c_ok = _is_on_curve(pub, cipher_pt)
        h_ok = _is_on_curve(pub, halfmask_pt)

        pt: Point = None
        px: Optional[int] = None
        py: Optional[int] = None
        char = "?"

        try:
            shared = _scalar_mul(pub, secret_x, halfmask_pt)
            pt = _point_sub(pub, cipher_pt, shared)
        except Exception:
            pt = None

        if pt is not None:
            px, py = pt
            if 0 <= px <= 255:
                char = chr(px)

        rows.append(
            {
                "index": idx,
                "cipher_pt": cipher_pt,
                "halfmask_pt": halfmask_pt,
                "cipher_on_curve": c_ok,
                "halfmask_on_curve": h_ok,
                "point": pt,
                "px": px,
                "py": py,
                "char": char,
            }
        )

    return rows


def _targeted_current_text(rows: Sequence[Dict[str, object]]) -> str:
    return "".join(str(r.get("char", "?")) for r in rows)


def _targeted_unknown_indices(rows: Sequence[Dict[str, object]]) -> List[int]:
    return [int(r["index"]) for r in rows if str(r.get("char", "?")) == "?"]


def _targeted_digit_candidates(px: Optional[int], py: Optional[int]) -> List[str]:
    if px is None:
        return []

    ordered: List[str] = []
    seen: set[str] = set()

    def add_digit(d: str) -> None:
        if len(d) == 1 and d.isdigit() and d not in seen:
            seen.add(d)
            ordered.append(d)

    # Method 1: px % 10
    add_digit(str(px % 10))

    # Method 2: py % 10
    if py is not None:
        add_digit(str(py % 10))

    # Method 3: digit before low byte
    add_digit(str((px // 256) % 10))

    # Method 4: first digit of last 4 digits of px
    px_last4 = px % 10000
    if px_last4 >= 1000:
        add_digit(str(px_last4 // 1000))

    # Method 5: simple XOR probes that land in ASCII '0'..'9'
    for xor_val in (0x30, 0xFF, 0x00):
        test = (px ^ xor_val) % 256
        if 48 <= test <= 57:
            add_digit(chr(test))

    # Method 6: px-48 looks like ASCII offset
    off = (px - 48) % 256
    if off < 10:
        add_digit(str(off))

    return ordered


def _parse_classic_elgamal_public_key_text(text: str) -> Optional[Dict[str, int]]:
    mapping: Dict[str, int] = {}
    for m in re.finditer(r"\b([pgb])\b\s*=\s*(\d+)", text):
        mapping[m.group(1)] = int(m.group(2))
    if {"p", "g", "b"} <= mapping.keys():
        return {"p": mapping["p"], "g": mapping["g"], "b": mapping["b"]}
    return None


def _nearby_classic_elgamal_pubkeys(inp_path: Path, pub_path: Path) -> List[Tuple[Path, Dict[str, int]]]:
    dirs: List[Path] = []
    for seed in (
        inp_path.parent,
        pub_path.parent,
        inp_path.parent.parent if inp_path.parent.exists() else inp_path.parent,
        pub_path.parent.parent if pub_path.parent.exists() else pub_path.parent,
    ):
        if seed not in dirs and seed.exists() and seed.is_dir():
            dirs.append(seed)

    seen: Dict[str, Tuple[Path, Dict[str, int]]] = {}
    for d in dirs:
        probe_files: List[Path] = []
        probe_files.extend(d.glob("A3_pubkey.txt"))
        probe_files.extend(d.glob("*_pubkey.txt"))

        try:
            children = list(d.iterdir())
        except Exception:
            children = []

        for sub in children:
            if sub.is_dir():
                probe_files.extend(sub.glob("A3_pubkey.txt"))
                probe_files.extend(sub.glob("*_pubkey.txt"))

        for candidate_path in probe_files:
            if candidate_path == pub_path:
                continue
            try:
                key = str(candidate_path.resolve())
            except Exception:
                key = str(candidate_path)

            if key in seen:
                continue

            try:
                parsed = _parse_classic_elgamal_public_key_text(candidate_path.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                parsed = None

            if parsed is not None:
                seen[key] = (candidate_path, parsed)

    return list(seen.values())


def _extract_secret_from_text(text: str) -> Optional[int]:
    match = re.match(r"a\s*=\s*(\d+)", text.strip(), flags=re.IGNORECASE)
    if not match:
        match = re.match(r"x\s*=\s*(\d+)", text.strip(), flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _validate_against_linked_pubkeys(
    text: str,
    inp_path: Path,
    pub_path: Path,
) -> Optional[Dict[str, object]]:
    secret_value = _extract_secret_from_text(text)
    if secret_value is None:
        return None

    for key_path, key in _nearby_classic_elgamal_pubkeys(inp_path, pub_path):
        try:
            ok = pow(key["g"], secret_value, key["p"]) == key["b"]
        except Exception:
            ok = False

        if ok:
            sval = str(secret_value)
            return {
                "validated": True,
                "pubkey": key_path.name,
                "secret_bits": secret_value.bit_length(),
                "secret_preview": sval if len(sval) <= 64 else (sval[:48] + "..." + sval[-10:]),
                "secret_value": secret_value,
            }

    return None


def _targeted_completion_search(
    rows: Sequence[Dict[str, object]],
    inp_path: Path,
    pub_path: Path,
    max_combinations: int = 10000,
) -> Dict[str, object]:
    current = _targeted_current_text(rows)
    unknown_rows = [r for r in rows if str(r.get("char", "?")) == "?"]
    unknown_indices = [int(r["index"]) for r in unknown_rows]

    strategies: List[List[str]] = []
    strategy_map: Dict[int, List[str]] = {}

    for r in unknown_rows:
        cands = _targeted_digit_candidates(r.get("px"), r.get("py"))
        strategies.append(cands)
        strategy_map[int(r["index"])] = cands

    direct_validation = _validate_against_linked_pubkeys(current, inp_path, pub_path)
    if direct_validation is not None:
        return {
            "current_text": current,
            "unknown_indices": unknown_indices,
            "strategies": strategy_map,
            "total_possible_combinations": 1,
            "attempts": 1,
            "found": True,
            "completed_text": current,
            "validation": direct_validation,
        }

    total_combos = 1
    for s in strategies:
        if s:
            total_combos *= len(s)

    attempts = 0
    for combo in itertools.product(*[s if s else ["?"] for s in strategies]):
        if attempts >= max_combinations:
            break
        attempts += 1

        test_chars = list(current)
        for row, val in zip(unknown_rows, combo):
            test_chars[int(row["index"]) - 1] = val

        test_str = "".join(test_chars)
        if "?" in test_str:
            continue

        validation = _validate_against_linked_pubkeys(test_str, inp_path, pub_path)
        if validation is not None:
            return {
                "current_text": current,
                "unknown_indices": unknown_indices,
                "strategies": strategy_map,
                "total_possible_combinations": total_combos,
                "attempts": attempts,
                "found": True,
                "completed_text": test_str,
                "validation": validation,
            }

    return {
        "current_text": current,
        "unknown_indices": unknown_indices,
        "strategies": strategy_map,
        "total_possible_combinations": total_combos,
        "attempts": attempts,
        "found": False,
        "completed_text": None,
        "validation": None,
    }


# ============================================================
# Generic decode candidate helpers
# ============================================================

def _printable_ratio_text(text: str) -> float:
    if not text:
        return 0.0
    good = sum(1 for ch in text if ch in "\n\r\t" or 32 <= ord(ch) <= 126)
    return good / len(text)


def _digit_ratio_text(text: str) -> float:
    if not text:
        return 0.0
    digits = sum(1 for ch in text if ch.isdigit())
    return digits / len(text)


def _key_like_score_text(text: str) -> float:
    s = text.strip()
    if not s:
        return 0.0

    score = 0.0
    if re.fullmatch(r"[A-Za-z]\s*=\s*\d+", s):
        score += 0.60
    elif re.fullmatch(r"x\s*=\s*\d+", s, flags=re.IGNORECASE):
        score += 0.70
    elif re.fullmatch(r"\d+", s):
        score += 0.45

    if re.search(r"\b[xab]\s*=\s*\d+", s, flags=re.IGNORECASE):
        score += 0.15

    digit_ratio = _digit_ratio_text(s)
    if digit_ratio >= 0.50:
        score += 0.15
    if digit_ratio >= 0.80:
        score += 0.10
    if len(re.findall(r"\d", s)) >= 16:
        score += 0.10

    return min(1.0, score)


def _build_decode_candidate(
    label: str,
    text: str,
    items: int,
    extra: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    printable_ratio = _printable_ratio_text(text)
    digit_ratio = _digit_ratio_text(text)
    key_like_score = _key_like_score_text(text)
    length_score = min(1.0, len(text) / 16.0)

    combo = _format_float(
        0.45 * printable_ratio + 0.30 * key_like_score + 0.15 * digit_ratio + 0.10 * length_score
    )

    out: Dict[str, object] = {
        "label": label,
        "text": text,
        "items": items,
        "printable_ratio": _format_float(printable_ratio),
        "digit_ratio": _format_float(digit_ratio),
        "key_like_score": _format_float(key_like_score),
        "combo": combo,
        "preview": _preview_text(text, 220),
    }
    if extra:
        out.update(extra)
    return out


def _decode_points_as_x_ascii(points: Sequence[Point]) -> Optional[Dict[str, object]]:
    if not points:
        return None
    vals: List[int] = []
    for Q in points:
        if Q is None:
            return None
        x, _y = Q
        if not (0 <= x <= 255):
            return None
        vals.append(x)
    text = "".join(chr(v) for v in vals)
    return _build_decode_candidate("x-coordinate ascii (compressed recovered points)", text, len(vals))


def _decode_points_as_ascii_scalars(pub: Dict[str, object], points: Sequence[Point]) -> Optional[Dict[str, object]]:
    G = pub["G"]
    table: Dict[Point, int] = {None: 0}
    R: Point = None
    for k in range(1, 256):
        R = _point_add(pub, R, G)
        table[R] = k

    vals: List[int] = []
    for Q in points:
        if Q not in table:
            return None
        vals.append(table[Q])

    try:
        text = bytes(vals).decode("utf-8")
        label = "ascii-scalar utf-8"
    except Exception:
        text = "".join(chr(v) if 32 <= v <= 126 or v in (9, 10, 13) else "." for v in vals)
        label = "ascii-scalar byteview"

    return _build_decode_candidate(label, text, len(vals))


def _decode_points_as_printable_scalars(pub: Dict[str, object], points: Sequence[Point]) -> Optional[Dict[str, object]]:
    G = pub["G"]
    table: Dict[Point, int] = {}
    R: Point = None
    for k in range(1, 127):
        R = _point_add(pub, R, G)
        if 32 <= k <= 126:
            table[R] = k

    vals: List[int] = []
    for Q in points:
        if Q not in table:
            return None
        vals.append(table[Q])

    text = "".join(chr(v) for v in vals)
    return _build_decode_candidate("printable-ascii-scalar", text, len(vals))


def _decode_points_as_decimal_digits(pub: Dict[str, object], points: Sequence[Point]) -> Optional[Dict[str, object]]:
    G = pub["G"]
    table: Dict[Point, int] = {None: 0}
    R: Point = None
    for k in range(1, 10):
        R = _point_add(pub, R, G)
        table[R] = k

    digits: List[str] = []
    for Q in points:
        if Q not in table:
            return None
        digits.append(str(table[Q]))

    return _build_decode_candidate("decimal-digit scalars", "".join(digits), len(digits))


def _decode_single_point_as_small_scalar(pub: Dict[str, object], points: Sequence[Point]) -> Optional[Dict[str, object]]:
    if len(points) != 1:
        return None
    G = pub["G"]
    Q = points[0]
    m = _small_dlog(pub, G, Q, 100000)
    if m is None:
        return None
    return _build_decode_candidate("single-point small scalar", str(m), 1)


def _build_targeted_candidates(
    pub: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    targeted_info: Dict[str, object],
) -> List[Dict[str, object]]:
    candidates: List[Dict[str, object]] = []

    current_text = str(targeted_info.get("current_text", ""))
    if current_text:
        candidates.append(
            _build_decode_candidate(
                "targeted x-coordinate reconstruction",
                current_text,
                len(current_text),
                extra={
                    "hole_count": current_text.count("?"),
                    "unknown_indices": list(targeted_info.get("unknown_indices", [])),
                },
            )
        )

    completed_text = targeted_info.get("completed_text")
    validation = targeted_info.get("validation")
    if completed_text:
        extra: Dict[str, object] = {
            "hole_count": completed_text.count("?"),
        }
        if validation:
            extra.update(
                {
                    "linked_elgamal_valid": True,
                    "linked_elgamal_pubkey": validation.get("pubkey"),
                    "linked_elgamal_secret_bits": validation.get("secret_bits"),
                    "linked_elgamal_secret_preview": validation.get("secret_preview"),
                }
            )
        candidates.append(
            _build_decode_candidate(
                "targeted completed plaintext",
                str(completed_text),
                len(str(completed_text)),
                extra=extra,
            )
        )

    recovered_points = [r.get("point") for r in rows if r.get("point") is not None]

    for fn in (
        _decode_points_as_x_ascii,
        _decode_single_point_as_small_scalar,
        _decode_points_as_ascii_scalars,
        _decode_points_as_printable_scalars,
        _decode_points_as_decimal_digits,
    ):
        try:
            if fn is _decode_points_as_x_ascii:
                r = fn(recovered_points)
            else:
                r = fn(pub, recovered_points)
            if r is not None:
                candidates.append(r)
        except Exception:
            pass

    # Deduplicate by full text
    dedup: Dict[str, Dict[str, object]] = {}
    for cand in candidates:
        text = str(cand.get("text", ""))
        prev = dedup.get(text)
        if prev is None or float(cand.get("combo", 0.0)) > float(prev.get("combo", 0.0)):
            dedup[text] = cand

    out = list(dedup.values())
    out.sort(
        key=lambda d: (
            bool(d.get("linked_elgamal_valid", False)),
            d.get("label") == "targeted completed plaintext",
            d.get("label") == "targeted x-coordinate reconstruction",
            float(d.get("combo", 0.0)),
            float(d.get("printable_ratio", 0.0)),
            float(d.get("key_like_score", 0.0)),
            len(str(d.get("text", ""))),
        ),
        reverse=True,
    )
    return out


# ============================================================
# Reports
# ============================================================

def _inspect_report(meta: Dict[str, object]) -> str:
    lines = [
        "EC-ElGamal inspect report",
        "",
        "Summary",
        "-" * 72,
        f"p bits: {meta.get('p_bits')}",
        f"pairs: {meta.get('pairs_used')}/{meta.get('pairs_total')}",
        f"parse mode: {meta.get('pair_parse_mode')}",
        f"G on curve: {meta.get('G_on_curve')}",
        f"P on curve: {meta.get('P_on_curve')}",
        f"ciphertext points all on curve: {meta.get('points_on_curve')}",
        f"valid pairs: {meta.get('valid_pairs')}",
        f"invalid pairs: {meta.get('invalid_pairs')}",
        f"N present: {meta.get('N_present')}",
    ]

    if meta.get("first_bad_index") is not None:
        lines.extend(
            [
                "",
                "First bad pair",
                "-" * 72,
                f"index: {meta.get('first_bad_index')}",
                f"cipher on curve: {meta.get('first_bad_cipher_on_curve')}",
                f"halfmask on curve: {meta.get('first_bad_halfmask_on_curve')}",
                f"preview: {meta.get('first_bad_pair_preview')}",
            ]
        )

    if "public_point_matches_xG" in meta:
        lines.append(f"public point matches xG: {meta.get('public_point_matches_xG')}")
    if "secret_x" in meta:
        lines.append(f"recovered small discrete log x: {meta.get('secret_x')}")

    return "\n".join(lines)


def _attack_or_decrypt_report(
    meta: Dict[str, object],
    rows: Sequence[Dict[str, object]],
    targeted_info: Dict[str, object],
    decode_candidates: Sequence[Dict[str, object]],
    preview_limit: int = 12,
) -> str:
    best = decode_candidates[0] if decode_candidates else None
    current_text = str(targeted_info.get("current_text", ""))
    unknown_indices = list(targeted_info.get("unknown_indices", []))
    strategies = dict(targeted_info.get("strategies", {}))
    completed_text = targeted_info.get("completed_text")
    validation = targeted_info.get("validation")

    lines = [
        "EC-ElGamal decrypt report",
        "",
        "Summary",
        "-" * 72,
        f"pairs analyzed: {meta.get('pairs_used')}/{meta.get('pairs_total')}",
        f"parse mode: {meta.get('pair_parse_mode')}",
        f"valid pairs (input on-curve check): {meta.get('valid_pairs')}",
        f"invalid pairs (input on-curve check): {meta.get('invalid_pairs')}",
        f"decrypted positions: {len(rows)}",
        f"unknown positions: {len(unknown_indices)}",
        f"secret_x: {meta.get('secret_x')}",
        f"public_point_matches_xG: {meta.get('public_point_matches_xG')}",
    ]

    lines.extend(
        [
            "",
            "Current result",
            "-" * 72,
            current_text if current_text else "(none)",
        ]
    )

    lines.extend(
        [
            "",
            "Unknown positions",
            "-" * 72,
            f"count: {len(unknown_indices)}",
            f"indices: {unknown_indices}",
        ]
    )

    if strategies:
        lines.extend(
            [
                "",
                "Digit candidates for problematic positions",
                "-" * 72,
            ]
        )
        for idx in list(unknown_indices)[:20]:
            cands = strategies.get(idx, [])
            row = rows[idx - 1]
            px = row.get("px")
            py = row.get("py")
            lines.append(
                f"pos {idx}: px={str(px)[-20:] if px is not None else 'None'}  py={str(py)[-20:] if py is not None else 'None'}  candidates={cands}"
            )

    lines.extend(
        [
            "",
            "Targeted completion search",
            "-" * 72,
            f"total possible combinations: {targeted_info.get('total_possible_combinations')}",
            f"attempts tried: {targeted_info.get('attempts')}",
            f"found validated solution: {targeted_info.get('found')}",
        ]
    )

    if completed_text:
        lines.extend(
            [
                "",
                "Completed plaintext",
                "-" * 72,
                str(completed_text),
            ]
        )
        if validation:
            lines.extend(
                [
                    "",
                    "Linked validation",
                    "-" * 72,
                    f"validated against: {validation.get('pubkey')}",
                    f"secret bits: {validation.get('secret_bits')}",
                    f"secret preview: {validation.get('secret_preview')}",
                ]
            )

    if best is not None:
        lines.extend(
            [
                "",
                "Best decode candidate",
                "-" * 72,
                f"label: {best.get('label')}",
                f"combo={best.get('combo')}  printable_ratio={best.get('printable_ratio')}  digit_ratio={best.get('digit_ratio')}  key_like_score={best.get('key_like_score')}",
            ]
        )
        if best.get("linked_elgamal_valid"):
            lines.append(
                f"validated against {best.get('linked_elgamal_pubkey')} (bits={best.get('linked_elgamal_secret_bits')})"
            )
        lines.extend(
            [
                "--- full decoded text ---",
                str(best.get("text", "")),
                "--- end ---",
            ]
        )

    if decode_candidates:
        lines.extend(
            [
                "",
                "Top decode candidates",
                "-" * 72,
            ]
        )
        for i, cand in enumerate(list(decode_candidates[:5]), start=1):
            lines.append(
                f"[candidate {i}] {cand.get('label')}  combo={cand.get('combo')}  printable={cand.get('printable_ratio')}  digit={cand.get('digit_ratio')}  key_like={cand.get('key_like_score')}"
            )
            if cand.get("linked_elgamal_valid"):
                lines.append(
                    f"  validated against {cand.get('linked_elgamal_pubkey')}"
                )
            lines.append("  preview: " + _single_line(str(cand.get("text", "")), 180))

    lines.extend(
        [
            "",
            f"first {min(preview_limit, len(rows))} decrypted row(s):",
        ]
    )
    for row in list(rows[:preview_limit]):
        lines.append(
            f"row {row['index']}: char={row['char']!r}  point={row['point']}  cipher_on_curve={row['cipher_on_curve']}  halfmask_on_curve={row['halfmask_on_curve']}"
        )

    return "\n".join(lines)

def _extract_secret_int_from_best_text(text: str) -> Optional[int]:
    if not text:
        return None

    for pattern in (
        r"\bx\s*=\s*(\d+)",
        r"\ba\s*=\s*(\d+)",
        r"\bb\s*=\s*(\d+)",
        r"^\s*(\d+)\s*$",
    ):
        m = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass

    # fallback: longest integer in the text
    ints = re.findall(r"\d{8,}", text)
    if ints:
        try:
            return int(max(ints, key=len))
        except Exception:
            pass

    return None


def _best_output_text_from_candidate(best_decode: Optional[Dict[str, object]]) -> Optional[str]:
    if not best_decode:
        return None

    text = str(best_decode.get("text", "") or "")
    if not text.strip():
        return None

    secret_int = _extract_secret_int_from_best_text(text)
    if secret_int is not None:
        # write as a classic ElGamal-compatible secret key file
        return f"x = {secret_int}\n"

    # otherwise just write the raw best text
    return text if text.endswith("\n") else (text + "\n")


def meta_summary(meta: Dict[str, object]) -> Dict[str, object]:
    keep = [
        "p_bits",
        "pairs_used",
        "pairs_total",
        "limit_pairs",
        "pair_parse_mode",
        "G_on_curve",
        "P_on_curve",
        "points_on_curve",
        "valid_pairs",
        "invalid_pairs",
        "first_bad_index",
        "N_present",
        "secret_x",
        "public_point_matches_xG",
        "decrypted_positions",
        "unknown_positions",
        "targeted_total_combinations",
        "targeted_attempts",
        "targeted_found_solution",
        "decode_candidate_count",
        "best_decode_label",
        "best_decode_items",
        "best_decode_printable_ratio",
        "best_decode_digit_ratio",
        "best_decode_key_like_score",
        "best_decode_combo",
        "best_decode_validated_pubkey",
        "current_result_preview",
        "completed_result_preview",
        "unknown_indices_preview",
    ]
    return {k: meta[k] for k in keep if k in meta}


# ============================================================
# Main entry
# ============================================================

def ecelgamal_solve_files(
    inp_path: Path,
    pub_path: Path,
    sec_path: Optional[Path] = None,
    mode: str = "auto",
    out_path: Optional[Path] = None,
    best_out_path: Optional[Path] = None,
    limit_pairs: int = 0,
    preview_chars: int = 400,
    max_attack_seconds: int = 20,
    encoding: str = "utf-8",
) -> Dict[str, object]:
    del encoding  # kept for CLI/API signature symmetry with other ciphers

    mode_l = (mode or "auto").lower().strip()
    valid_modes = {"auto", "inspect", "attack", "decrypt"}
    if mode_l not in valid_modes:
        raise ValueError(f"Invalid EC-ElGamal mode: {mode}")

    pub = parse_public_key(pub_path)
    all_pairs = parse_ciphertext(inp_path)

    G = pub["G"]
    P = pub["P"]

    g_ok = _is_on_curve(pub, G)
    p_ok = _is_on_curve(pub, P)
    if not g_ok:
        raise ValueError("Base point G is not on the curve.")
    if not p_ok:
        raise ValueError("Public point P is not on the curve.")

    parse_mode = "parsed"
    all_stats = _curve_pair_stats(pub, all_pairs)
    if not all_stats["points_on_curve"]:
        repaired_pairs, repaired_stats, repaired_mode = _best_oncurve_reparse(pub, inp_path)
        if int(repaired_stats["valid_pairs"]) > int(all_stats["valid_pairs"]):
            all_pairs = repaired_pairs
            all_stats = repaired_stats
            parse_mode = repaired_mode

    pairs = all_pairs[:limit_pairs] if limit_pairs > 0 else list(all_pairs)
    used_stats = _curve_pair_stats(pub, pairs)

    meta: Dict[str, object] = {
        "p_bits": int(pub["p"]).bit_length(),
        "pairs_total": len(all_pairs),
        "pairs_used": len(pairs),
        "limit_pairs": limit_pairs,
        "pair_parse_mode": parse_mode,
        "G_on_curve": g_ok,
        "P_on_curve": p_ok,
        "points_on_curve": used_stats["points_on_curve"],
        "valid_pairs": used_stats["valid_pairs"],
        "invalid_pairs": used_stats["invalid_pairs"],
        "first_bad_index": used_stats["first_bad_index"],
        "first_bad_cipher_on_curve": used_stats["first_bad_cipher_on_curve"],
        "first_bad_halfmask_on_curve": used_stats["first_bad_halfmask_on_curve"],
        "first_bad_pair_preview": used_stats["first_bad_pair_preview"],
        "N_present": pub.get("N") is not None,
    }

    if mode_l == "auto":
        mode_l = "decrypt" if sec_path is not None else "attack"

    if mode_l == "inspect":
        x_guess = _recover_secret_from_public(pub, max_attack_seconds=max_attack_seconds)
        if x_guess is not None:
            meta["secret_x"] = x_guess
            meta["public_point_matches_xG"] = (_scalar_mul(pub, x_guess, G) == P)

        report = _inspect_report(meta)
        out_written = _write_output(out_path, report)
        return {
            "mode": "inspect",
            "notes": "Inspection only; no EC-ElGamal plaintext decryption attempted.",
            "meta": meta_summary(meta),
            "plaintext": _preview_text(report, preview_chars),
            "out_path": out_written,
        }

    if mode_l == "decrypt":
        if sec_path is None:
            raise ValueError("decrypt mode requires a secret key file containing x.")
        x = parse_secret_key(sec_path)
        meta["secret_x"] = x
        meta["public_point_matches_xG"] = (_scalar_mul(pub, x, G) == P)
    else:
        x = _recover_secret_from_public(pub, max_attack_seconds=max_attack_seconds)
        if x is None:
            raise ValueError("attack mode could not recover a small discrete-log secret x from the public key.")
        meta["secret_x"] = x
        meta["public_point_matches_xG"] = (_scalar_mul(pub, x, G) == P)

    rows = _targeted_decrypt_rows(pub, pairs, x)
    targeted_info = _targeted_completion_search(rows, inp_path, pub_path, max_combinations=10000)
    decode_candidates = _build_targeted_candidates(pub, rows, targeted_info)

    best_decode = decode_candidates[0] if decode_candidates else None

    meta["decrypted_positions"] = len(rows)
    meta["unknown_positions"] = len(targeted_info.get("unknown_indices", []))
    meta["targeted_total_combinations"] = targeted_info.get("total_possible_combinations")
    meta["targeted_attempts"] = targeted_info.get("attempts")
    meta["targeted_found_solution"] = targeted_info.get("found")
    meta["current_result_preview"] = _preview_text(str(targeted_info.get("current_text", "")), 220)
    if targeted_info.get("completed_text"):
        meta["completed_result_preview"] = _preview_text(str(targeted_info.get("completed_text", "")), 220)
    meta["unknown_indices_preview"] = list(targeted_info.get("unknown_indices", []))[:32]

    meta["decode_candidate_count"] = len(decode_candidates)
    if best_decode is not None:
        meta["best_decode_label"] = best_decode.get("label")
        meta["best_decode_items"] = best_decode.get("items")
        meta["best_decode_printable_ratio"] = best_decode.get("printable_ratio")
        meta["best_decode_digit_ratio"] = best_decode.get("digit_ratio")
        meta["best_decode_key_like_score"] = best_decode.get("key_like_score")
        meta["best_decode_combo"] = best_decode.get("combo")
        if best_decode.get("linked_elgamal_valid"):
            meta["best_decode_validated_pubkey"] = best_decode.get("linked_elgamal_pubkey")

    report = _attack_or_decrypt_report(meta, rows, targeted_info, decode_candidates)
    out_written = _write_output(out_path, report)

    best_out_written: Optional[Path] = None
    best_output_text = _best_output_text_from_candidate(best_decode)
    if best_out_path is not None and best_output_text is not None:
        best_out_written = _write_output(best_out_path, best_output_text)

    if best_decode is not None and best_decode.get("linked_elgamal_valid"):
        notes = (
            "Recovered x and ran targeted EC-ElGamal x-coordinate reconstruction. "
            "Best decode candidate was validated against a nearby classic ElGamal public key."
        )
    else:
        notes = (
            "Recovered x and ran targeted EC-ElGamal x-coordinate reconstruction. "
            "Primary output is the current reconstruction string plus any targeted completion search results."
        )

    result_meta = meta_summary(meta)
    if best_out_written is not None:
        result_meta["best_out_path"] = str(best_out_written)

    return {
        "mode": mode_l,
        "notes": notes,
        "meta": result_meta,
        "plaintext": _preview_text(report, preview_chars),
        "out_path": out_written,
        "best_out_path": str(best_out_written) if best_out_written is not None else None,
    }
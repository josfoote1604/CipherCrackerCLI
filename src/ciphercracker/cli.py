from __future__ import annotations

from pathlib import Path
from typing import List, Optional


import tempfile
import uuid

import typer

from ciphercracker.classical import register_all
from ciphercracker.core.features import analyze_text
from ciphercracker.core.registry import crack_unknown, decrypt_known, list_plugins
from ciphercracker.publickey.rsa import meta_summary

app = typer.Typer(help="CipherCracker CLI: classical cipher tools + cryptanalysis helpers.")

_CLASSICAL_READY = False


def _ensure_classical_registered() -> None:
    global _CLASSICAL_READY
    if not _CLASSICAL_READY:
        register_all()
        _CLASSICAL_READY = True


@app.command()
def plugins():
    """List all registered cipher plugins."""
    _ensure_classical_registered()
    for name in list_plugins():
        typer.echo(name)


@app.command()
def analyze(
    text: str,
    iocmax: int = typer.Option(0, help="If >0, show IoC scan up to this key length."),
):
    info = analyze_text(text)
    for k, v in info.items():
        typer.echo(f"{k}: {v}")

    if iocmax > 0:
        from ciphercracker.core.features import ioc_scan

        typer.echo("\nTop IoC candidates:")
        for klen, val in ioc_scan(text, max_len=iocmax)[:10]:
            typer.echo(f"  k={klen:2d}  avg_ioc={val:.5f}")


@app.command()
def decrypt(
    cipher: str = typer.Option(..., "--cipher", "-c", help="Cipher plugin name (e.g., caesar, vigenere)."),
    key: Optional[str] = typer.Option(None, "--key", "-k", help="Key material for the cipher."),
    text: str = typer.Argument(..., help="Ciphertext to decrypt."),
):
    """Decrypt when you already know the cipher type and have the key."""
    _ensure_classical_registered()
    try:
        pt = decrypt_known(cipher, text, key)
    except Exception as e:
        raise typer.BadParameter(str(e))
    typer.echo(pt)


def _effective_score(r) -> float:
    # Prefer "best_full" if present (periodic_sub uses it)
    if r.meta and isinstance(r.meta, dict) and "best_full" in r.meta:
        try:
            return float(r.meta["best_full"])
        except Exception:
            pass
    return float(r.score)


@app.command()
def crack(
    text: Optional[str] = typer.Argument(None),
    inp: Optional[Path] = typer.Option(None, "--in", "-i", help="Path to ciphertext file."),
    top: int = typer.Option(5, "--top", "-t"),
    cipher: Optional[List[str]] = typer.Option(
        None,
        "--cipher",
        "-c",
        help="Limit to specific plugin(s). Can repeat: -c periodic_substitution -c vigenere",
    ),
    iocmax: int = typer.Option(0, "--iocmax", help="If >0, show IoC scan up to this key length."),
):
    _ensure_classical_registered()

    if inp is not None:
        if not inp.is_file():
            raise typer.BadParameter(f"Input file not found: {inp}")
        text = inp.read_text(encoding="utf-8", errors="ignore")

    if text is None:
        raise typer.BadParameter("Provide TEXT argument or --in file.")

    # Normalize include set safely even if Typer gives a string for some reason
    if cipher is None:
        include = None
    elif isinstance(cipher, str):
        include = {cipher.lower().strip()}
    else:
        include = {c.lower().strip() for c in cipher}

    # Validate filter names so it can't silently run the wrong thing
    if include is not None:
        available = set(list_plugins())
        unknown = sorted(include - available)
        if unknown:
            raise typer.BadParameter(
                f"Unknown cipher(s): {', '.join(unknown)}. Available: {', '.join(sorted(available))}"
            )

    if iocmax > 0:
        from ciphercracker.core.features import ioc_scan

        typer.echo("\nTop IoC candidates:")
        for klen, val in ioc_scan(text, max_len=iocmax)[:10]:
            typer.echo(f"  k={klen:2d}  avg_ioc={val:.5f}")
        typer.echo("")

    # Request extra candidates so registry-side de-dupe doesn't shrink results too much
    fetch_n = max(top * 5, top)
    results = crack_unknown(text, top_n=fetch_n, include=include)

    if not results:
        typer.echo("No candidates produced. Input may be too short or not supported yet.")
        raise typer.Exit(code=0)

    results = results[:top]

    for i, r in enumerate(results, start=1):
        shown_score = _effective_score(r)
        typer.echo(
            f"#{i}  cipher={r.cipher_name}  score={shown_score:.2f}  conf={r.confidence:.2f}  key={r.key}"
        )
        if r.notes:
            typer.echo(f"    notes: {r.notes}")
        if r.meta:
            typer.echo(f"    meta: {r.meta}")
        if r.plaintext:
            typer.echo(r.plaintext)
        typer.echo("-" * 60)


# ===========================================
#               ElGamal
# ===========================================
@app.command()
def elgamal(
    inp: Optional[Path] = typer.Option(
        None,
        "--in",
        "-i",
        help="Path to ElGamal ciphertext file. Expected format: one 'halfmask,cipher' pair per line.",
    ),
    pub: Optional[Path] = typer.Option(
        None,
        "--pub",
        "-p",
        help="Path to ElGamal public key file containing p, g, and b.",
    ),
    sec: Optional[Path] = typer.Option(
        None,
        "--sec",
        "-s",
        help="Optional path to ElGamal secret key file containing x. Required for normal decrypt mode.",
    ),
    mode: str = typer.Option(
        "auto",
        "--mode",
        help="ElGamal mode: auto | inspect | attack | decrypt",
        show_default=True,
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Optional output file path (report or recovered plaintext, depending on mode).",
    ),
    limit_blocks: int = typer.Option(
        0,
        "--limit-blocks",
        help="Use only the first N ciphertext pairs (0 = all).",
        show_default=True,
    ),
    preview: int = typer.Option(
        400,
        "--preview",
        help="Max preview chars to print (0 = none).",
        show_default=True,
    ),
    max_attack_seconds: int = typer.Option(
        30,
        "--max-attack-seconds",
        help="Time cap for attack mode (seconds).",
        show_default=True,
    ),
    encoding: str = typer.Option(
        "utf-8",
        "--encoding",
        help="Text encoding for any recovered plaintext output.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Show full meta/debug output",
    ),
):
    from ciphercracker.publickey.elgamal import (
        elgamal_solve_files,
        meta_summary as elgamal_meta_summary,
    )

    mode_l = mode.lower().strip()
    valid_modes = {"auto", "inspect", "attack", "decrypt"}
    if mode_l not in valid_modes:
        raise typer.BadParameter(
            f"Invalid mode '{mode}'. Use: auto | inspect | attack | decrypt"
        )

    if inp is None:
        raise typer.BadParameter(f"{mode_l} requires --in")
    if pub is None:
        raise typer.BadParameter(f"{mode_l} requires --pub")
    if mode_l == "decrypt" and sec is None:
        raise typer.BadParameter("decrypt requires --sec")

    if not inp.is_file():
        raise typer.BadParameter(f"Input file not found: {inp}")
    if not pub.is_file():
        raise typer.BadParameter(f"Public key file not found: {pub}")
    if sec is not None and not sec.is_file():
        raise typer.BadParameter(f"Secret key file not found: {sec}")

    try:
        r = elgamal_solve_files(
            inp_path=inp,
            pub_path=pub,
            sec_path=sec,
            mode=mode_l,
            out_path=out,
            limit_blocks=limit_blocks,
            preview_chars=preview,
            max_attack_seconds=max_attack_seconds,
            encoding=encoding,
        )
    except Exception as e:
        raise typer.BadParameter(str(e))

    typer.echo(f"cipher=elgamal  mode={r.get('mode', mode_l)}")

    if r.get("notes"):
        typer.echo(f"notes: {r['notes']}")

    if isinstance(r.get("meta"), dict):
        m_full = r["meta"]

        if "blocks_used" in m_full and "blocks_total" in m_full:
            typer.echo(
                f"blocks: {m_full['blocks_used']}/{m_full['blocks_total']}  "
                f"(limit_blocks={m_full.get('limit_blocks', 0)})"
            )

        if "p_bits" in m_full:
            typer.echo(
                f"keysize: ElGamal-{m_full['p_bits']}  "
                f"safe_prime={m_full.get('safe_prime')}  "
                f"group_mode={m_full.get('group_mode', m_full.get('subgroup', 'unknown'))}"
            )

        if "legendre_leak" in m_full:
            typer.echo(f"legendre_leak: {m_full['legendre_leak']}")

        if "private_key_present" in m_full:
            typer.echo(f"private_key_present: {m_full['private_key_present']}")

        if "printable_ratio" in m_full:
            typer.echo(f"printable_ratio: {m_full['printable_ratio']}")

        if "best_bit_decode_label" in m_full:
            typer.echo(
                f"best_bit_decode: {m_full['best_bit_decode_label']}  "
                f"combo={m_full.get('best_bit_decode_score')}  "
                f"bigram={m_full.get('best_bit_decode_bigram')}"
            )

        if "xor_best_key" in m_full:
            typer.echo(
                f"xor_sweep_best_key: {m_full['xor_best_key']}  "
                f"combo={m_full.get('xor_best_combo')}  "
                f"bigram={m_full.get('xor_best_bigram')}"
            )

        if "stage2_best_cipher" in m_full:
            typer.echo(
                f"stage2_best: source={m_full.get('stage2_best_source')}  "
                f"cipher={m_full.get('stage2_best_cipher')}  "
                f"key={m_full.get('stage2_best_key')}  "
                f"combo={m_full.get('stage2_best_combo')}  "
                f"conf={m_full.get('stage2_best_confidence')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-2 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage2_best_plaintext_preview", ""))
            typer.echo("")

        if "stage3_best_cipher" in m_full:
            typer.echo(
                f"stage3_best: parent={m_full.get('stage3_best_parent_cipher')}  "
                f"cipher={m_full.get('stage3_best_cipher')}  "
                f"key={m_full.get('stage3_best_key')}  "
                f"combo={m_full.get('stage3_best_combo')}  "
                f"conf={m_full.get('stage3_best_confidence')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-3 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage3_best_plaintext_preview", ""))
            typer.echo("")

        if "stage4_best_cipher" in m_full:
            typer.echo(
                f"stage4_best: parent={m_full.get('stage4_best_parent_stage')}  "
                f"parent_cipher={m_full.get('stage4_best_parent_cipher')}  "
                f"transposition={m_full.get('stage4_best_transposition')}  "
                f"cipher={m_full.get('stage4_best_cipher')}  "
                f"key={m_full.get('stage4_best_key')}  "
                f"combo={m_full.get('stage4_best_combo')}  "
                f"conf={m_full.get('stage4_best_confidence')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-4 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage4_best_plaintext_preview", ""))
            typer.echo("")

        if "stage5_best_cipher" in m_full:
            typer.echo(
                f"stage5_best: parent={m_full.get('stage5_best_parent_stage')}  "
                f"parent_cipher={m_full.get('stage5_best_parent_cipher')}  "
                f"route={m_full.get('stage5_best_route')}  "
                f"cipher={m_full.get('stage5_best_cipher')}  "
                f"key={m_full.get('stage5_best_key')}  "
                f"combo={m_full.get('stage5_best_combo')}  "
                f"conf={m_full.get('stage5_best_confidence')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-5 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage5_best_plaintext_preview", ""))
            typer.echo("")

        if "stage6_best_combo" in m_full:
            typer.echo(
                f"stage6_best: parent={m_full.get('stage6_best_parent_stage')}  "
                f"parent_cipher={m_full.get('stage6_best_parent_cipher')}  "
                f"variant={m_full.get('stage6_best_variant')}  "
                f"combo={m_full.get('stage6_best_combo')}  "
                f"dict_coverage={m_full.get('stage6_best_dict_coverage')}  "
                f"known_words={m_full.get('stage6_best_known_words')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-6 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage6_best_plaintext_preview", ""))
            typer.echo("")

        if "stage65_best_combo" in m_full:
            typer.echo(
                f"stage6_5_best: parent={m_full.get('stage65_best_parent_stage')}  "
                f"upstream={m_full.get('stage65_best_parent_parent_stage')}  "
                f"upstream_cipher={m_full.get('stage65_best_parent_parent_cipher')}  "
                f"variant={m_full.get('stage65_best_variant')}  "
                f"combo={m_full.get('stage65_best_combo')}  "
                f"dict_coverage={m_full.get('stage65_best_dict_coverage')}  "
                f"known_words={m_full.get('stage65_best_known_words')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-6.5 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage65_best_plaintext_preview", ""))
            typer.echo("")

        if "stage7_best_combo" in m_full:
            typer.echo(
                f"stage7_best: parent={m_full.get('stage7_best_parent_stage')}  "
                f"parent_cipher={m_full.get('stage7_best_parent_cipher')}  "
                f"variant={m_full.get('stage7_best_variant')}  "
                f"combo={m_full.get('stage7_best_combo')}  "
                f"dict_coverage={m_full.get('stage7_best_dict_coverage')}  "
                f"known_words={m_full.get('stage7_best_known_words')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-7 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage7_best_plaintext_preview", ""))
            typer.echo("")

        if "stage8_best_combo" in m_full:
            typer.echo(
                f"stage8_best: parent={m_full.get('stage8_best_parent_stage')}  "
                f"parent_cipher={m_full.get('stage8_best_parent_cipher')}  "
                f"chunk_variant={m_full.get('stage8_best_chunk_variant')}  "
                f"input_variant={m_full.get('stage8_best_input_variant')}  "
                f"cipher={m_full.get('stage8_best_cipher')}  "
                f"key={m_full.get('stage8_best_key')}  "
                f"combo={m_full.get('stage8_best_combo')}  "
                f"conf={m_full.get('stage8_best_confidence')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-8 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage8_best_plaintext_preview", ""))
            typer.echo("")

        if "stage9_best_combo" in m_full:
            typer.echo(
                f"stage9_best: parent={m_full.get('stage9_best_parent_stage')}  "
                f"parent_cipher={m_full.get('stage9_best_parent_cipher')}  "
                f"dims={m_full.get('stage9_best_dims')}  "
                f"perm={m_full.get('stage9_best_perm')}  "
                f"mode={m_full.get('stage9_best_mode')}  "
                f"combo={m_full.get('stage9_best_combo')}  "
                f"trigram={m_full.get('stage9_best_trigram')}"
            )
            typer.echo("")
            typer.echo(">>> BEST STAGE-9 PLAINTEXT CANDIDATE <<<")
            typer.echo(m_full.get("stage9_best_plaintext_preview", ""))
            typer.echo("")

        if verbose:
            typer.echo(f"meta: {m_full}")
        else:
            typer.echo(f"meta: {elgamal_meta_summary(m_full)}")

    if r.get("plaintext"):
        typer.echo(r["plaintext"])

    if r.get("out_path"):
        typer.echo(f"wrote: {r['out_path']}")



# ===========================================
#            Elliptic-Curve ElGamal
# ===========================================
@app.command()
def ecelgamal(
    inp: Optional[Path] = typer.Option(
        None,
        "--in",
        "-i",
        help="Path to EC-ElGamal ciphertext file. Expected point-pair order: [cipher,halfmask].",
    ),
    pub: Optional[Path] = typer.Option(
        None,
        "--pub",
        "-p",
        help="Path to EC-ElGamal public key file containing p, A, B, G, P, and optional N.",
    ),
    sec: Optional[Path] = typer.Option(
        None,
        "--sec",
        "-s",
        help="Optional path to EC-ElGamal secret key file containing x.",
    ),
    mode: str = typer.Option(
        "auto",
        "--mode",
        help="EC-ElGamal mode: auto | inspect | attack | decrypt",
        show_default=True,
    ),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Optional output path for the full report.",
    ),
    best_out: Optional[Path] = typer.Option(
        None,
        "--best-out",
        help="Optional output path for only the best recovered plaintext/secret in reusable form.",
    ),
    limit_pairs: int = typer.Option(
        0,
        "--limit-pairs",
        help="Use only the first N ciphertext pairs (0 = all).",
        show_default=True,
    ),
    preview: int = typer.Option(
        400,
        "--preview",
        help="Max preview chars to print (0 = none).",
        show_default=True,
    ),
    max_attack_seconds: int = typer.Option(
        20,
        "--max-attack-seconds",
        help="Time cap for attack mode (seconds).",
        show_default=True,
    ),
    encoding: str = typer.Option(
        "utf-8",
        "--encoding",
        help="Text encoding for recovered plaintext output.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Show full meta/debug output",
    ),
):
    from ciphercracker.publickey.ecelgamal import (
        ecelgamal_solve_files,
        meta_summary as ecelgamal_meta_summary,
    )

    mode_l = mode.lower().strip()
    valid_modes = {"auto", "inspect", "attack", "decrypt"}
    if mode_l not in valid_modes:
        raise typer.BadParameter(
            f"Invalid mode '{mode}'. Use: auto | inspect | attack | decrypt"
        )

    if inp is None:
        raise typer.BadParameter(f"{mode_l} requires --in")
    if pub is None:
        raise typer.BadParameter(f"{mode_l} requires --pub")
    if mode_l == "decrypt" and sec is None:
        raise typer.BadParameter("decrypt requires --sec")

    if not inp.is_file():
        raise typer.BadParameter(f"Input file not found: {inp}")
    if not pub.is_file():
        raise typer.BadParameter(f"Public key file not found: {pub}")
    if sec is not None and not sec.is_file():
        raise typer.BadParameter(f"Secret key file not found: {sec}")

    try:
        r = ecelgamal_solve_files(
            inp_path=inp,
            pub_path=pub,
            sec_path=sec,
            mode=mode_l,
            out_path=out,
            best_out_path=best_out,
            limit_pairs=limit_pairs,
            preview_chars=preview,
            max_attack_seconds=max_attack_seconds,
            encoding=encoding,
        )
    except Exception as e:
        raise typer.BadParameter(str(e))

    typer.echo(f"cipher=ecelgamal  mode={r.get('mode', mode_l)}")

    if r.get("notes"):
        typer.echo(f"notes: {r['notes']}")

    if isinstance(r.get("meta"), dict):
        m_full = r["meta"]

        if "pairs_used" in m_full and "pairs_total" in m_full:
            typer.echo(
                f"pairs: {m_full['pairs_used']}/{m_full['pairs_total']}  "
                f"(limit_pairs={m_full.get('limit_pairs', 0)})"
            )

        if "p_bits" in m_full:
            typer.echo(f"curve_bits: {m_full['p_bits']}")

        if "points_on_curve" in m_full:
            typer.echo(f"points_on_curve: {m_full['points_on_curve']}")

        if "secret_x" in m_full:
            typer.echo(f"secret_x: {m_full['secret_x']}")

        if "public_point_matches_xG" in m_full:
            typer.echo(f"public_point_matches_xG: {m_full['public_point_matches_xG']}")

        if "decrypted_positions" in m_full:
            typer.echo(f"decrypted_positions: {m_full['decrypted_positions']}")

        if "unknown_positions" in m_full:
            typer.echo(f"unknown_positions: {m_full['unknown_positions']}")

        if "targeted_found_solution" in m_full:
            typer.echo(f"targeted_found_solution: {m_full['targeted_found_solution']}")

        if "best_decode_label" in m_full:
            typer.echo(
                f"best_decode: {m_full['best_decode_label']}  "
                f"printable_ratio={m_full.get('best_decode_printable_ratio')}  "
                f"decoded_items={m_full.get('best_decode_items')}"
            )

        if verbose:
            typer.echo(f"meta: {m_full}")
        else:
            typer.echo(f"meta: {ecelgamal_meta_summary(m_full)}")

    if r.get("plaintext"):
        typer.echo(r["plaintext"])

    if r.get("out_path"):
        typer.echo(f"wrote report: {r['out_path']}")

    if r.get("best_out_path"):
        typer.echo(f"wrote best result: {r['best_out_path']}")


# ===========================================
#                 RSA
# ===========================================
@app.command()
def rsa(
    inp: Optional[Path] = typer.Option(
        None, "--in", "-i", help="Path to input file. (Ciphertext for public/attack/decrypt; plaintext for encrypt)"
    ),
    key: Optional[Path] = typer.Option(
        None, "--key", "-k", help="Path to key file. (n e for public/encrypt; n d or n e d for decrypt)"
    ),
    mode: str = typer.Option(
        "auto", "--mode", help="RSA mode: auto | public | decrypt | attack | encrypt | keygen", show_default=True
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output file path (plaintext for public/decrypt; ciphertext tokens for encrypt)."
    ),
    hint: Optional[Path] = typer.Option(
        None,
        "--hint",
        help="Optional hint file containing phi(n). Use with --mode decrypt and a public key (n,e) to derive d.",
    ),
    limit_blocks: int = typer.Option(
        0, "--limit-blocks", help="Use only the first N tokens (0 = all).", show_default=True
    ),
    preview: int = typer.Option(
        400, "--preview", help="Max preview chars to print (0 = none).", show_default=True
    ),
    max_attack_seconds: int = typer.Option(
        30, "--max-attack-seconds", help="Time cap for attack mode (seconds).", show_default=True
    ),
    # keygen options
    bits: int = typer.Option(4096, "--bits", help="Key size in bits for keygen.", show_default=True),
    exp: int = typer.Option(65537, "--exp", help="Public exponent e for keygen.", show_default=True),
    pub_out: Optional[Path] = typer.Option(None, "--pub-out", help="Where to write public key (n,e) for keygen."),
    sec_out: Optional[Path] = typer.Option(None, "--sec-out", help="Where to write secret key (n,d) for keygen."),
    encoding: str = typer.Option("utf-8", "--encoding", help="Text encoding for plaintext files."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show full meta/debug output"),
):
    """
    RSA helper for file-based inputs (ciphertext/plaintext + key file).
    """
    from ciphercracker.publickey.rsa import rsa_solve_files

    mode_l = mode.lower().strip()
    valid_modes = {"auto", "public", "decrypt", "attack", "encrypt", "keygen"}
    if mode_l not in valid_modes:
        raise typer.BadParameter(f"Invalid mode '{mode}'. Use: auto | public | decrypt | attack | encrypt | keygen")

    # Validate required args per mode
    if mode_l == "keygen":
        if pub_out is None or sec_out is None:
            raise typer.BadParameter("keygen requires --pub-out and --sec-out")
    else:
        if inp is None:
            raise typer.BadParameter(f"{mode_l} requires --in")
        if key is None:
            raise typer.BadParameter(f"{mode_l} requires --key")

    if hint is not None and mode_l != "decrypt":
        raise typer.BadParameter("--hint is intended for --mode decrypt (derive d from phi(n)).")

    # Existence checks
    if inp is not None and not inp.is_file():
        raise typer.BadParameter(f"Input file not found: {inp}")
    if key is not None and not key.is_file():
        raise typer.BadParameter(f"Key file not found: {key}")
    if hint is not None and not hint.is_file():
        raise typer.BadParameter(f"Hint file not found: {hint}")

    def _read_ints(p: Path) -> List[int]:
        text = p.read_text(encoding="utf-8", errors="ignore")
        toks = [t for t in text.split() if t.isdigit()]
        if not toks:
            raise typer.BadParameter(f"No decimal integers found in {p}")
        return [int(t) for t in toks]

    effective_key = key
    tmp_key: Optional[Path] = None

    # If hint is provided and key appears to be public (n,e), derive d and use a temp (n,d) key file.
    if hint is not None and key is not None:
        kints = _read_ints(key)
        if len(kints) < 2:
            raise typer.BadParameter("Key file must contain at least 2 integers.")

        n = kints[0]
        second = kints[1]

        # Heuristic: if the 2nd integer is very large (comparable to n), it's probably d already.
        # In that case, ignore the hint.
        if len(kints) == 2 and second.bit_length() <= max(64, n.bit_length() // 2):
            # Treat as (n,e)
            e = second
            phi = _read_ints(hint)[0]

            if not (0 < phi < n):
                raise typer.BadParameter("Hint value must look like phi(n): 0 < phi < n")

            try:
                d = pow(e, -1, phi)
            except ValueError:
                raise typer.BadParameter("Could not invert e mod hint (gcd(e, hint) != 1)")

            tmp_key = Path(tempfile.gettempdir()) / f"ciphercracker_rsa_derived_{uuid.uuid4().hex}.txt"
            tmp_key.write_text(f"{n}\n{d}\n", encoding="utf-8")
            effective_key = tmp_key

    try:
        r = rsa_solve_files(
            inp if inp is not None else Path("."),
            effective_key if effective_key is not None else Path("."),
            mode=mode_l,
            out_path=out,
            max_attack_seconds=max_attack_seconds,
            preview_chars=preview,
            limit_blocks=limit_blocks,
            bits=bits,
            public_exponent=exp,
            pub_out_path=pub_out,
            sec_out_path=sec_out,
            encoding=encoding,
        )

        if tmp_key is not None:
            # Add a small meta hint that d was derived from phi(n)
            if isinstance(r.get("meta"), dict):
                r["meta"]["d_derived_from_hint"] = True
            r["notes"] = (r.get("notes", "") + " (derived d from --hint)").strip()

    except Exception as e:
        raise typer.BadParameter(str(e))
    finally:
        if tmp_key is not None:
            try:
                tmp_key.unlink()
            except Exception:
                pass

    typer.echo(f"cipher=rsa  mode={r.get('mode', mode_l)}")
    if r.get("notes"):
        typer.echo(f"notes: {r['notes']}")
    if r.get("meta"):
        m_full = r["meta"]

        # Keep the human-friendly "top lines"
        if "blocks_used" in m_full and "blocks_total" in m_full:
            typer.echo(
                f"blocks: {m_full['blocks_used']}/{m_full['blocks_total']}  (limit_blocks={m_full.get('limit_blocks', 0)})"
            )
        if "n_bits_nominal" in m_full:
            typer.echo(
                f"keysize: RSA-{m_full['n_bits_nominal']} (modulus bits)  (prime_bits_est≈{m_full.get('prime_bits_est')})"
            )
        if "printable_ratio" in m_full:
            typer.echo(f"printable_ratio: {m_full['printable_ratio']}")

        # Print a compact meta dict by default; full meta only with --verbose
        if verbose:
            typer.echo(f"meta: {m_full}")
        else:
            typer.echo(f"meta: {meta_summary(m_full)}")
    if r.get("plaintext"):
        typer.echo(r["plaintext"])
    if r.get("out_path"):
        typer.echo(f"wrote: {r['out_path']}")
    if r.get("pub_out"):
        typer.echo(f"pubkey: {r['pub_out']}")
    if r.get("sec_out"):
        typer.echo(f"seckey: {r['sec_out']}")


# ===========================================
#                 HybridChat
# ===========================================
@app.command()
def chat(
    mode: str = typer.Option(..., "--mode", help="Chat mode: server | client"),
    host: str = typer.Option("127.0.0.1", "--host", help="Host/IP to bind or connect to."),
    port: int = typer.Option(9000, "--port", help="TCP port."),
    pub: Optional[Path] = typer.Option(
        None,
        "--pub",
        help="RSA public key file (required for client mode).",
    ),
    sec: Optional[Path] = typer.Option(
        None,
        "--sec",
        help="RSA secret key file (required for server mode).",
    ),
    passphrase: Optional[str] = typer.Option(
        None,
        "--passphrase",
        help="AES passphrase (required for client mode).",
    ),
    name: str = typer.Option("user", "--name", help="Display name in chat."),
    save: Optional[Path] = typer.Option(
        None,
        "--save",
        help="Optional transcript output file.",
    ),
):
    """
    Simple socket-based hybrid chat:
    RSA wraps the AES setup, AES-GCM protects chat messages.
    """
    from ciphercracker.network.hybridchat import run_chat_client, run_chat_server

    mode_l = mode.lower().strip()
    valid_modes = {"server", "client"}
    if mode_l not in valid_modes:
        raise typer.BadParameter("Invalid mode. Use: server | client")

    if mode_l == "server":
        if sec is None:
            raise typer.BadParameter("server mode requires --sec")
        if not sec.is_file():
            raise typer.BadParameter(f"Secret key file not found: {sec}")

        run_chat_server(
            host=host,
            port=port,
            sec_path=sec,
            name=name,
            save_path=save,
        )
        return

    if pub is None:
        raise typer.BadParameter("client mode requires --pub")
    if passphrase is None or not passphrase.strip():
        raise typer.BadParameter("client mode requires --passphrase")
    if not pub.is_file():
        raise typer.BadParameter(f"Public key file not found: {pub}")

    run_chat_client(
        host=host,
        port=port,
        pub_path=pub,
        passphrase=passphrase,
        name=name,
        save_path=save,
    )

# ===========================================

def main():
    app()


if __name__ == "__main__":
    main()
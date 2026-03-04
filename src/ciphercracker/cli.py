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

        # Keep the human-friendly “top lines”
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


def main():
    app()


if __name__ == "__main__":
    main()
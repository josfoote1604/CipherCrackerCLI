from __future__ import annotations

import base64
import json
import os
import socket
import threading
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


# ============================================================
# Helpers
# ============================================================

def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _read_ints(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    ints = [int(tok) for tok in text.split() if tok.isdigit()]
    if not ints:
        raise ValueError(f"No decimal integers found in {path}")
    return ints


def _load_rsa_public(path: Path) -> tuple[int, int]:
    vals = _read_ints(path)
    if len(vals) < 2:
        raise ValueError("RSA public key file must contain at least: n e")
    n, e = vals[0], vals[1]
    return n, e


def _load_rsa_private(path: Path) -> tuple[int, int]:
    vals = _read_ints(path)
    if len(vals) < 2:
        raise ValueError("RSA private key file must contain at least: n d")
    n, d = vals[0], vals[1]
    return n, d


def _rsa_encrypt_blob(pub_path: Path, data: bytes) -> list[int]:
    n, e = _load_rsa_public(pub_path)
    k = (n.bit_length() + 7) // 8

    fixed_len = k - 1
    max_chunk = fixed_len - 2
    if max_chunk <= 0:
        raise ValueError("RSA modulus is too small.")

    blocks: list[int] = []
    for i in range(0, len(data), max_chunk):
        chunk = data[i:i + max_chunk]

        # Put the length at the FRONT of a fixed-size block
        plain = len(chunk).to_bytes(2, "big") + chunk
        plain = plain.ljust(fixed_len, b"\x00")

        m = int.from_bytes(plain, "big")
        if m >= n:
            raise ValueError("RSA plaintext chunk is too large for modulus.")

        c = pow(m, e, n)
        blocks.append(c)

    return blocks


def _rsa_decrypt_blob(sec_path: Path, blocks: list[int]) -> bytes:
    n, d = _load_rsa_private(sec_path)
    k = (n.bit_length() + 7) // 8

    fixed_len = k - 1
    if fixed_len <= 2:
        raise ValueError("RSA modulus is too small.")

    out = bytearray()
    for c in blocks:
        m = pow(int(c), d, n)
        plain = m.to_bytes(fixed_len, "big")

        size = int.from_bytes(plain[:2], "big")
        if not (0 <= size <= fixed_len - 2):
            raise ValueError(f"Invalid RSA block length during decrypt: {size}")

        out.extend(plain[2:2 + size])

    return bytes(out)


def _derive_aes_key(passphrase: str, salt: bytes, iterations: int = 200_000) -> bytes:
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def _aes_encrypt(key: bytes, plaintext: bytes) -> tuple[bytes, bytes]:
    aes = AESGCM(key)
    nonce = os.urandom(12)
    ciphertext = aes.encrypt(nonce, plaintext, None)
    return nonce, ciphertext


def _aes_decrypt(key: bytes, nonce: bytes, ciphertext: bytes) -> bytes:
    aes = AESGCM(key)
    return aes.decrypt(nonce, ciphertext, None)


def _send_frame(sock: socket.socket, obj: dict) -> None:
    data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    sock.sendall(data)


def _recv_frame(reader: BinaryIO) -> dict:
    line = reader.readline()
    if not line:
        raise EOFError("Connection closed.")

    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Received empty frame.")

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        preview = text[:120]
        raise ValueError(f"Received non-JSON frame: {preview!r}") from e

    if not isinstance(obj, dict):
        raise ValueError("Frame must decode to a JSON object.")

    return obj


def _append_transcript(save_path: Optional[Path], who: str, text: str) -> None:
    if save_path is None:
        return
    save_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with save_path.open("a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {who}: {text}\n")


def _receiver_loop(
    reader: BinaryIO,
    key: bytes,
    save_path: Optional[Path],
) -> None:
    try:
        while True:
            frame = _recv_frame(reader)
            ftype = frame.get("type")

            if ftype == "msg":
                nonce = _b64d(frame["nonce"])
                ciphertext = _b64d(frame["ciphertext"])
                payload = json.loads(_aes_decrypt(key, nonce, ciphertext).decode("utf-8"))

                who = payload.get("from", "peer")
                text = payload.get("text", "")
                print(f"\n[{who}] {text}")
                _append_transcript(save_path, who, text)

            elif ftype == "bye":
                print("\n[system] Peer ended the chat.")
                break

            else:
                print(f"\n[system] Ignoring unknown frame type: {ftype}")

    except EOFError:
        print("\n[system] Connection closed.")
    except Exception as e:
        print(f"\n[system] Receiver stopped: {e}")


# ============================================================
# Server / Client
# ============================================================

def run_chat_server(
    host: str,
    port: int,
    sec_path: Path,
    name: str = "server",
    save_path: Optional[Path] = None,
) -> None:
    if not sec_path.is_file():
        raise FileNotFoundError(f"Secret key file not found: {sec_path}")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen(5)

    print(f"[system] Listening on {host}:{port} ...")

    while True:
        conn, addr = listener.accept()
        print(f"[system] Client connected from {addr[0]}:{addr[1]}")

        try:
            with conn:
                reader = conn.makefile("rb")

                _send_frame(
                    conn,
                    {
                        "type": "hello",
                        "outer": "rsa",
                        "inner": "aes-gcm",
                        "kdf": "pbkdf2-sha256",
                    },
                )

                frame = _recv_frame(reader)
                if frame.get("type") != "keyx":
                    raise ValueError(f"Expected key exchange frame, got: {frame.get('type')!r}")

                wrapped_blocks = frame.get("blocks")
                if not isinstance(wrapped_blocks, list) or not wrapped_blocks:
                    raise ValueError("Missing RSA-wrapped blocks.")

                #print(f"[debug] keyx frame received")

                secret_blob = _rsa_decrypt_blob(sec_path, [int(x) for x in wrapped_blocks])

                #print(f"[debug] decrypted secret blob length: {len(secret_blob)}")
                #print(f"[debug] decrypted secret blob preview: {secret_blob[:80]!r}")

                secret_info = json.loads(secret_blob.decode("utf-8"))

                passphrase = secret_info["passphrase"]
                salt = _b64d(secret_info["salt"])
                iterations = int(secret_info.get("iterations", 200_000))

                key = _derive_aes_key(passphrase, salt, iterations)

                _send_frame(conn, {"type": "ready"})

                recv_thread = threading.Thread(
                    target=_receiver_loop,
                    args=(reader, key, save_path),
                    daemon=True,
                )
                recv_thread.start()

                print("[system] Secure channel ready. Type messages, /quit to exit.")
                while True:
                    try:
                        text = input()
                    except EOFError:
                        text = "/quit"

                    if text.strip().lower() in {"/quit", "/exit"}:
                        _send_frame(conn, {"type": "bye"})
                        break

                    payload = json.dumps({"from": name, "text": text}).encode("utf-8")
                    nonce, ciphertext = _aes_encrypt(key, payload)

                    _send_frame(
                        conn,
                        {
                            "type": "msg",
                            "nonce": _b64e(nonce),
                            "ciphertext": _b64e(ciphertext),
                        },
                    )
                    _append_transcript(save_path, name, text)

                print("[system] Chat session ended.")
                break

        except Exception as e:
            print(f"[system] Rejected connection from {addr[0]}:{addr[1]}: {e}")
            continue


def run_chat_client(
    host: str,
    port: int,
    pub_path: Path,
    passphrase: str,
    name: str = "client",
    save_path: Optional[Path] = None,
    iterations: int = 200_000,
) -> None:
    if not pub_path.is_file():
        raise FileNotFoundError(f"Public key file not found: {pub_path}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((host, port))
    print(f"[system] Connected to {host}:{port}")

    with sock:
        reader = sock.makefile("rb")

        hello = _recv_frame(reader)
        if hello.get("type") != "hello":
            raise ValueError("Server did not send hello frame.")

        salt = os.urandom(16)
        key = _derive_aes_key(passphrase, salt, iterations)

        secret_info = {
            "passphrase": passphrase,
            "salt": _b64e(salt),
            "iterations": iterations,
        }
        wrapped_blocks = _rsa_encrypt_blob(
            pub_path,
            json.dumps(secret_info).encode("utf-8"),
        )

        _send_frame(sock, {"type": "keyx", "blocks": wrapped_blocks})

        ready = _recv_frame(reader)
        if ready.get("type") != "ready":
            raise ValueError("Server did not accept the key exchange.")

        recv_thread = threading.Thread(
            target=_receiver_loop,
            args=(reader, key, save_path),
            daemon=True,
        )
        recv_thread.start()

        print("[system] Secure channel ready. Type messages, /quit to exit.")
        while True:
            try:
                text = input()
            except EOFError:
                text = "/quit"

            if text.strip().lower() in {"/quit", "/exit"}:
                _send_frame(sock, {"type": "bye"})
                break

            payload = json.dumps({"from": name, "text": text}).encode("utf-8")
            nonce, ciphertext = _aes_encrypt(key, payload)

            _send_frame(
                sock,
                {
                    "type": "msg",
                    "nonce": _b64e(nonce),
                    "ciphertext": _b64e(ciphertext),
                },
            )
            _append_transcript(save_path, name, text)
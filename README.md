# NOTICE

- WORK IN PROGRESS: Last updated 03/30/2026.
- This project is a homelab project and is not intended for production use. 
- This project has used AI/Coding Agents to help with the development process.

# Version Number
- 0.01.2

# CipherCracker CLI

- CipherCracker CLI is a set of classical cipher tools and cryptanalysis helpers. It allows you to analyze ciphertext, decrypt using known keys, and crack unknown ciphers using various techniques like frequency analysis and simulated annealing.
- CipherCracker CLI can be very 'resource intensive' and may take up to several minutes to crack a cipher. Higher end hardware may be required for optimal performance.
- The RSA helper is intended for educational and CTF-style workflows, not production use.

## Overview

The tool provides a command-line interface to work with common classical ciphers and helper utilities, including:
- **Monoalphabetic Ciphers**: Caesar, Affine, Atbash, and general Substitution.
- **Polyalphabetic Ciphers**: Vigenere and Periodic Substitution.
- **Public Key Helpers**:
  - RSA (textbook per-byte encrypt/decrypt, codebook decode, Wiener's attack, and keygen).
  - ElGamal (modular arithmetic, Legendre symbol analysis, bitstream decoding, and automated attack pipelines).
  - EC-ElGamal (Elliptic Curve ElGamal, small DLog recovery, and targeted plaintext searches).
- **Hybrid Chat**:
  - Socket-based chat using RSA for key exchange and AES-GCM for message confidentiality and integrity.

## Requirements

- Python >= 3.10
- Dependencies: `typer`

## Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd CipherCrackerCLI
   ```

2. **Install the package**:
   It is recommended to use a virtual environment.
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   pip install .
   ```

## Usage

After installation, you can use the `ciphercracker` command.

### General Commands

- **List available plugins**:
  ```bash
  ciphercracker plugins
  ```

- **Analyze text (IoC, frequency analysis)**:
  ```bash
  ciphercracker analyze "YOUR_CIPHERTEXT_HERE"
  ```
  Use `--iocmax N` to perform an Index of Coincidence scan up to key length N.

- **Decrypt with a known key**:
  ```bash
  ciphercracker decrypt -c caesar -k 3 "L FDPH, L VDZ, L FRQTX HUHG"
  ```

- **Crack an unknown cipher**:
  ```bash
  ciphercracker crack "YOUR_CIPHERTEXT_HERE"
  ```
  Optional flags:
  - `-t, --top N`: Show top N candidates (default: 5).
  - `-c, --cipher NAME`: Limit to specific cipher plugin(s).
  - `--iocmax N`: Show IoC scan before cracking.

### RSA Commands

RSA works with files. Key files are decimal integers separated by whitespace: public keys are `n e`, private keys are `n d` or `n e d`. Ciphertext files are decimal integer tokens; plaintext is read/written as raw bytes.

- **Generate keys**:
  ```bash
  ciphercracker rsa --mode keygen --bits 2048 --pub-out inputs/rsa/my_pubkey.txt --sec-out inputs/rsa/my_seckey.txt
  ```

- **Encrypt plaintext bytes to decimal tokens**:
  ```bash
  ciphercracker rsa --mode encrypt --in inputs/plain.txt --key inputs/rsa/my_pubkey.txt --out outputs/rsa/cipher.txt
  ```

- **Decrypt tokens with a private key**:
  ```bash
  ciphercracker rsa --mode decrypt --in inputs/rsa/A1.txt --key inputs/rsa/my_seckey.txt --out outputs/rsa/plain.bin
  ```

- **Attack or auto-detect**:
  ```bash
  ciphercracker rsa --mode attack --in inputs/rsa/A1.txt --key inputs/rsa/A1_pubkey.txt --out outputs/rsa/plain.bin
  ciphercracker rsa --mode auto --in inputs/rsa/A1.txt --key inputs/rsa/A1_pubkey.txt
  ```

Optional flags:
- `--limit-blocks N`: Use only the first N tokens.
- `--preview N`: Max preview chars to print (0 = none).
- `--max-attack-seconds N`: Time cap for attack mode.

### ElGamal / EC-ElGamal Commands

ElGamal and EC-ElGamal work with files. 

- **ElGamal**: Key files are decimal integers: public keys are `p g b`, private keys are `x`. Ciphertext files are comma-separated pairs `halfmask,cipher`.
- **EC-ElGamal**: Public keys contain `p A B G P` (and optional `N`). Secret keys contain `x`. Ciphertext files are comma-separated point pairs.

- **Analyze/Attack ElGamal**:
  ```bash
  ciphercracker elgamal --mode auto --in inputs/elgamal/A3.txt --pub inputs/elgamal/A3_pubkey.txt
  ```

- **Analyze/Attack EC-ElGamal**:
  ```bash
  ciphercracker ecelgamal --mode auto --in inputs/elgamal/A4.txt --pub inputs/elgamal/A4_pubkey.txt
  ```

Optional flags:
- `--limit-blocks N` (ElGamal) / `--limit-pairs N` (EC-ElGamal): Use only the first N tokens.
- `--preview N`: Max preview chars to print.
- `--max-attack-seconds N`: Time cap for attack mode.
- `--best-out PATH` (EC-ElGamal only): Write only the best recovered secret/plaintext to PATH.

### Hybrid Chat Commands

The `chat` command facilitates a secure socket connection between a server and a client.

- **Start a Chat Server**:
  ```bash
  ciphercracker chat --mode server --sec inputs/rsa/chat_server_sec.txt --port 9000
  ```

- **Start a Chat Client**:
  ```bash
  ciphercracker chat --mode client --pub inputs/rsa/chat_server_pub.txt --passphrase "mysecret" --port 9000
  ```

Optional flags:
- `--host IP`: Specify the host (default: 127.0.0.1).
- `--name NAME`: Set your display name.
- `--save PATH`: Save a transcript of the conversation to PATH.

## Scripts

The project defines the following entry points:
- `ciphercracker`: Main CLI application.
- `probe_key.py`: Quick RSA gcd probe.
- `targeted_a4_solver.py`: Specialized solver for EC-ElGamal scenarios.

## Project Structure

```text
src/ciphercracker/
|-- classical/          # Cipher implementations (mono/polyalphabetic)
|-- core/               # Scoring, registry, and analysis logic
|-- data/               # Language models and word lists
|-- network/            # Hybrid chat (RSA + AES-GCM)
|-- publickey/          # RSA, ElGamal, and EC-ElGamal helpers
`-- cli.py              # CLI entry point and commands
```

## Tests

- TODO: Automated tests are not yet fully implemented/configured. 
- You can run any manual test scripts if present in the `tests` directory (none currently identified in the root).

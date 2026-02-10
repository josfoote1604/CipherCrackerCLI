from pathlib import Path
from math import gcd

n = int(Path('inputs/rsa/A1_pubkey.txt').read_text().split()[0])
blocks = [int(t) for t in Path('inputs/rsa/A1.txt').read_text().split() if t.isdigit()]

hits = []
for i,c in enumerate(blocks):
    g = gcd(n, c)
    if g != 1 and g != n:
        hits.append((i, g))
        break

print("found_factor_from_cipher:", bool(hits))
if hits:
    i,g = hits[0]
    print("block_index:", i, "factor_digits:", len(str(g)))
#!/usr/bin/env python3
"""
Targeted A4 Solver - Based on observed pattern
Your current result shows: a = 1008973872?32086?14406...
This solver specifically targets the missing digits
"""
import re
from pathlib import Path

# Parameters
p = 114887024345832220923568047165870130730061290584082167431311020837521833715063821412162087005904694904579175134111309155779379714718410958052709376219891958327287307095354880850307481780024483916493641715943386075991390896005956229556539087939176306104698139775471688989774895211327386903934279688164576503459
A = 157014639696349837286180740466396293223813100542458009640928740546644378594761693841123642287943835296559525994889945128873807709230075612235646749782691686033616027078853711491089535445932173727609219768017005416685287928165939954018977457386618292570400669520842016324170542631689929926584059271618674442603
B = 148468625285357960121770863273604352634259958013269793574005436564651844055167144186802406072446981340454734272168539472373676785449210339885362814874545176005904570319245183637526694683317994155814693641777007015238280249650419835732040440615216266813972391741111064589395149862707114806697491417362592007621
Gx, Gy = 30867232123055839013693568094508800032817571356489627353312203953394925370436323762555951446290593054531183732285833641595104132599417765882355576964406337440403931450399329785601371340633583425417899777665505695389517006367894567872168171641126286467283890399287192138123792095147009092270344585052835180368, 107678331075076905486520778993616649222766650880546030586049604524883275426864003350317365410776045942737609230758048493766716478164526885748880151154277659750754100862002843258299456483134081495618068203126094363931435844211944563635724400382505924178722467356258577999818828972602311735871756989684029314566
Px, Py = 58043699451722478119592037663471785571712904835085740186205938627675257393383838160065239209533696414318973080747134259354345315621893079594456087258276722489883521561083268557110775479331501035700423348976510443654580408767530570929528896878935624635273474556450426063008267465308862816073701186629364119491, 59650452179975024092389025562898339692037636560759561022752042053899047431167755184739397963834393648245896230384968233368783689708659468594784818047720492596577721313902162788718829908092014474010632312686859983034029516109786092493675487890925258978518164107893678250994680887574867720320723523908379933659
secret_N = 3

a3_p = 279578590755305469095072957646557427305590144863858069881921673793015855415478556090593768302169617985781968176219123650343798245133334895943205778616137152628633143660224006445068013463834597093027090639240872514458061350073139808609764153320837160348840467087936101450383456157705261614792116676122661486447
a3_g = 50284858699263360686640050878274728318423646818292593672185989821613187117167409132924880112316495804641146091783340053825912962303014823148599243818506289358942486442301487871810943652078195222483987634076262186278933948622232241194954331830414154328569933236424759824952401735691421344303103530034273024923
a3_b = 78274832216973496110728028608383284976668937062760253747552010134561243484717660736280927041926093904052486578439169663149233773990509633288520327717382527261781367262838394221705040291021520781392385793467946005952528514639848241616521053699458296832249784350880716625435319281609433311753517387949487427544


# EC operations (compact)
def mod_inv(a, m):
    def egcd(a, b):
        return (b, 0, 1) if a == 0 else (lambda g, x, y: (g, y - (b // a) * x, x))(*egcd(b % a, a))

    return (egcd(a % m, m)[1] % m + m) % m


def pt_add(P1, P2):
    if P1 is None: return P2
    if P2 is None: return P1
    x1, y1, x2, y2 = *P1, *P2
    if x1 == x2: return None if (y1 + y2) % p == 0 else (
        lambda m: ((m * m - 2 * x1) % p, (m * (x1 - (m * m - 2 * x1)) - y1) % p))(
        ((3 * x1 * x1 + A) * mod_inv(2 * y1, p)) % p)
    m = ((y2 - y1) * mod_inv((x2 - x1) % p, p)) % p
    x3 = (m * m - x1 - x2) % p
    return (x3, (m * (x1 - x3) - y1) % p)


def pt_sub(P1, P2): return pt_add(P1, (P2[0], (-P2[1]) % p)) if P2 else P1


def scalar(n, P):
    R, Q = None, P
    while n: R, Q, n = pt_add(R, Q) if n & 1 else R, pt_add(Q, Q), n >> 1
    return R


def decrypt_with_coords():
    """Decrypt and return (char, px, py) for each position"""
    for path in ['inputs/elgamal/A4.txt', 'A4.txt', '/mnt/project/A4.txt']:
        if Path(path).exists():
            pairs = [[int(x) for x in line.split()] for line in Path(path).read_text().strip().split('\n')]
            break
    else:
        print("Cannot find A4.txt");
        return None

    result = []
    for nums in pairs:
        if len(nums) != 4: continue
        pt = pt_sub((nums[0], nums[1]), scalar(secret_N, (nums[2], nums[3])))
        if pt:
            px, py = pt
            char = chr(px) if 0 <= px <= 255 else '?'
            result.append((char, px, py))
        else:
            result.append(('?', None, None))
    return result


print("=" * 80)
print("TARGETED A4 SOLVER - INTELLIGENT DIGIT EXTRACTION")
print("=" * 80 + "\n")

data = decrypt_with_coords()
if not data:
    exit(1)

print(f"Decrypted {len(data)} positions\n")

# Current best guess
current = ''.join([c for c, _, _ in data])
print(f"Current result:\n{current[:150]}...\n")

# Find unknown positions
unknown_idx = [i for i, (c, _, _) in enumerate(data) if c == '?']
print(f"Unknown positions: {len(unknown_idx)}")
print(f"Indices: {unknown_idx}\n")

# For each unknown position, show extraction strategies
print("=" * 80)
print("EXTRACTING DIGITS FROM PROBLEMATIC COORDINATES")
print("=" * 80 + "\n")

strategies = []
for i in unknown_idx:
    char, px, py = data[i]
    if px is None:
        strategies.append([])
        continue

    # Extract digit candidates using multiple methods
    candidates = set()

    # Method 1: px % 10 (last digit)
    candidates.add(str(px % 10))

    # Method 2: py % 10 (last digit)
    candidates.add(str(py % 10))

    # Method 3: (px // 256) % 10 (digit before last byte)
    candidates.add(str((px // 256) % 10))

    # Method 4: First digit of last 4 digits of px
    px_last4 = px % 10000
    if px_last4 >= 1000:
        candidates.add(str(px_last4 // 1000))

    # Method 5: XOR patterns
    for xor_val in [0x30, 0xFF, 0x00]:  # Common XOR masks
        test = (px ^ xor_val) % 256
        if 48 <= test <= 57:
            candidates.add(chr(test))

    # Method 6: Check if px-48 gives something useful (ASCII '0' offset)
    if (px - 48) % 256 < 10:
        candidates.add(str((px - 48) % 256))

    strategies.append(list(candidates))

    print(f"Position {i + 1}:")
    print(f"  px = {...}{str(px)[-20:]}")
    print(f"  py = {...}{str(py)[-20:]}")
    print(f"  Candidates: {list(candidates)}")

# Now try all combinations intelligently
print("\n" + "=" * 80)
print("TESTING COMBINATIONS")
print("=" * 80 + "\n")

from itertools import product

# Limit search if too many unknowns
max_combinations = 10000
total_combos = 1
for s in strategies:
    if s:
        total_combos *= len(s)

print(f"Total possible combinations: {total_combos}")

if total_combos > max_combinations:
    print(f"Limiting search to {max_combinations} combinations...\n")

attempts = 0
for combo in product(*[s if s else ['?'] for s in strategies]):
    if attempts >= max_combinations:
        break
    attempts += 1

    # Build candidate string
    test_chars = list(current)
    for i, val in zip(unknown_idx, combo):
        test_chars[i] = val

    test_str = ''.join(test_chars)

    # Extract secret
    match = re.match(r'a\s*=\s*(\d+)', test_str.strip())
    if not match:
        continue

    secret_str = match.group(1)
    if '?' in secret_str:
        continue

    # Validate
    try:
        secret_int = int(secret_str)
        if pow(a3_g, secret_int, a3_p) == a3_b:
            print(f"✓✓✓ FOUND VALID SOLUTION! ✓✓✓\n")
            print(f"Full plaintext:\n{test_str}\n")
            print(f"Secret a = {secret_int}\n")
            print(f"Verified: g^a mod p = b\n")
            exit(0)
    except:
        pass

    if attempts % 1000 == 0:
        print(f"  Tested {attempts} combinations...")

print(f"\nSearched {attempts} combinations without finding valid solution")
print("\nShowing best candidates for manual inspection:\n")

# Show most likely candidates
for i in unknown_idx[:10]:
    char, px, py = data[i]
    if strategies[unknown_idx.index(i)]:
        print(f"Position {i + 1}: candidates = {strategies[unknown_idx.index(i)]}")
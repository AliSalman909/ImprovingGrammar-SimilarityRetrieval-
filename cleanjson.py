import re
import sys
import os
import json

def find_control_positions(text):
    bad = []
    for i, ch in enumerate(text):
        code = ord(ch)
        if (0 <= code <= 31) and code not in (9, 10, 13):  # exclude \t (9), \n (10), \r (13)
            bad.append((i, code, repr(ch)))
    return bad

fn = "legal_cases.json"
if not os.path.exists(fn):
    print("File not found:", fn)
    sys.exit(1)

with open(fn, 'rb') as f:
    raw = f.read()

text = raw.decode('utf-8', errors='replace')
positions = find_control_positions(text)
print(f"Found {len(positions)} illegal control characters (excluding tab/newline/carriage return).")
for pos, code, ch in positions[:20]:
    # Show a surrounding snippet for context
    start = max(pos-40, 0)
    end = min(pos+40, len(text))
    snippet = text[start:end].replace('\n','\\n')
    print(f"Pos {pos} (code {code}): ...{snippet}...")

if positions:
    # Create sanitized copy
    sanitized = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', ' ', text)
    out = os.path.splitext(fn)[0] + "_clean.json"
    with open(out, 'w', encoding='utf-8') as fout:
        fout.write(sanitized)
    print("Sanitized file written to:", out)
    # Try parsing sanitized version
    try:
        data = json.loads(sanitized)
        print("Sanitized file parsed as JSON; root type:", type(data))
    except Exception as e:
        print("Parsing sanitized file failed:", e)

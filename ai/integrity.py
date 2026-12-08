from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def verify_weights():
    for line in (ROOT / "ai/t64/models/SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum không khớp: {name}")



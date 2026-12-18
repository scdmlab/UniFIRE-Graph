"""Read the first ZIP member (anchors.npy) from each unused Drive event."""
import concurrent.futures
import io
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path
import numpy as np

base = Path(__file__).parent
files = json.loads((base / "audit-drive-events.json").read_text(encoding="utf-8-sig"))
extra = [row["Name"] for row in files if not (base / "input/events" / row["Name"]).exists()]
def anchor_count(name):
    url = "gdrive:FireST-GraphNet/unified_wildfire_a100_v1/events/" + name
    data = subprocess.run([sys.argv[1], "cat", url, "--head", "2048", "--log-level", "ERROR"],
                          capture_output=True, check=True, timeout=100).stdout
    sig, _, flags, method, _, _, _, size, _, n, ex = struct.unpack_from("<IHHHHHIIIHH", data)
    assert sig == 0x04034b50 and not flags & 8 and data[30:30+n] == b"anchors.npy"
    i = 30+n+ex
    assert i+size <= len(data)
    raw = data[i:i+size]
    raw = zlib.decompress(raw, -15) if method == 8 else raw
    return name, int(np.load(io.BytesIO(raw)).size)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    print(json.dumps(dict(pool.map(anchor_count, extra))))

"""Set B integrity checks only. Optional recovery never overwrites files."""
import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
import numpy as np

BASE = "https://physionet.org/files/challenge-2019/1.0.0/"
URL = BASE + "training/training_setB/"
ROOT = Path("data/raw/physionet2019")
B = ROOT / "training_setB"
DECISION = Path("artifacts/models/clinical_lstm/decision/thresholds.json")
LOCK = "10d4f15e6c66bd11053f0198eed2972e2b6c9b53bebf708bef2c4baa4daf03cc"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def reference():
    try:
        text = fetch(BASE + "SHA256SUMS.txt").decode()
        pairs = re.findall(r"(?mi)^([0-9a-f]{64})[ \t]+[*]?(?:\./)?training/training_setB/(p\d{6}\.psv)\s*$", text)
        hashes = {name: digest.lower() for digest, name in pairs}
        if len(hashes) == len(pairs) == 20000:
            return hashes
    except (OSError, UnicodeError):
        pass
    names = set(re.findall(r"p\d{6}\.psv", fetch(URL).decode()))
    if len(names) != 20000:
        raise RuntimeError("Could not verify 20,000 official Set B filenames")
    return dict.fromkeys(names)


def validate(data, header, expected):
    digest = sha(data)
    if expected and digest != expected:
        raise ValueError("official checksum mismatch")
    lines = data.decode("utf-8-sig").splitlines()
    if len(lines) < 2 or lines[0] != header:
        raise ValueError("empty or incorrect header")
    x = np.array([line.split("|") for line in lines[1:]], dtype=float)
    if x.shape[1] != 41 or np.isinf(x).any():
        raise ValueError("invalid columns or infinity")
    if not np.isin(x[:, -1], [0, 1]).all():
        raise ValueError("invalid label")
    # ICULOS represents elapsed ICU hours.
    # The first recorded observation may occur after hour 1.
    # Preserve original elapsed-hour values.
    iculos = x[:, -2]

    if not np.isfinite(iculos).all():
        raise ValueError("missing or infinite ICULOS")

    if not np.equal(iculos, np.floor(iculos)).all():
        raise ValueError("non-integer ICULOS")

    if np.any(iculos < 1):
        raise ValueError("non-positive ICULOS")

    differences = np.diff(iculos)

    if np.any(differences < 0):
        raise ValueError("decreasing ICULOS")

    if np.any(differences == 0):
        raise ValueError("duplicate ICULOS")

    if np.any(differences > 1):
        raise ValueError("ICULOS timeline gap")

    if not np.all(differences == 1):
        raise ValueError("invalid ICULOS interval")
    return digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-missing", action="store_true")
    args = parser.parse_args()
    if not B.is_dir() or sha(DECISION.read_bytes()) != LOCK:
        raise RuntimeError("Set B folder missing or frozen decision file changed")
    header = (ROOT / "training_setA/p000001.psv").read_text(encoding="utf-8-sig").splitlines()[0]
    if len(header.split("|")) != 41 or not header.endswith("|ICULOS|SepsisLabel"):
        raise RuntimeError("Check Set A reference header")
    ref = reference()
    official = all(ref.values())
    print("Official files:", len(ref), "| Official SHA256 available:", official)
    missing = sorted(n for n in ref if not (B / n).is_file())
    print("Missing at start:", len(missing), missing[:20], flush=True)
    if args.recover_missing and missing:
        if len(missing) > 50:
            raise RuntimeError("More than 50 missing. Check folder and downloader first.")
        for name in missing:
            try:
                data = fetch(URL + name)
                validate(data, header, ref[name])
                with tempfile.NamedTemporaryFile(dir=B, delete=False) as f:
                    temp = Path(f.name)
                    f.write(data)
                try:
                    os.link(temp, B / name)
                finally:
                    temp.unlink(missing_ok=True)
                print("Recovered", name, flush=True)
            except (OSError, ValueError) as exc:
                print(name, str(exc)[:120])
    unexpected = sorted(p.relative_to(B).as_posix() for p in B.rglob("*.psv")
                        if p.parent != B or p.name not in ref)
    missing, invalid, verified = [], {}, {}
    for i, name in enumerate(sorted(ref), 1):
        path = B / name
        if not path.is_file():
            missing.append(name)
        else:
            try:
                verified[name] = validate(path.read_bytes(), header, ref[name])
            except (ValueError, OSError) as exc:
                invalid[name] = type(exc).__name__ if "convert" in str(exc) else str(exc)[:100]
        if i % 2000 == 0:
            print(f"Checked {i}/20000 | valid {len(verified)}", flush=True)
    passed = len(verified) == 20000 and not unexpected and not missing and not invalid
    out = Path("artifacts/audits/set_b") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    report = dict(passed=passed, official_sha256=official, missing=missing, invalid=invalid,
                  unexpected=unexpected, verified_count=len(verified), decision_sha256=LOCK)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")
    for key, items in [("Missing", missing), ("Invalid", list(invalid.items())), ("Unexpected", unexpected)]:
        print(key, len(items), items[:20])
    print("Saved", out)
    if not passed:
        raise SystemExit("SET B AUDIT INCOMPLETE")
    print("SET B STRUCTURAL AUDIT PASSED")
    print("Official checksums verified" if official else "Official filenames only. Local hashes recorded.")


if __name__ == "__main__":
    main()

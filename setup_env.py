"""Fetch the pinned HHMARL 2D submodule and apply only the baseline patch."""
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
PIN = "d5a23f24bbb3797bb62780f6ac905f78aadbd3b5"
PATCHED = {
    "envs/env_base.py": "175c981003bae37ac28908e9a8994034f1f2454aad04e219f12125c796f3cc23",
    "envs/env_hetero.py": "458947338af151ed56f43a7c594a38cc09fdb4c2af84547b76d15dc08dbd380b",
    "warsim/simulator/rocket_unit.py": "d0075ffad1a2b2d65eca55120a4d4aeb6454ce207f858789d56700c1d4d39e82",
}


def git(*args, cwd=UPSTREAM):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def patched():
    for name, expected in PATCHED.items():
        data = (UPSTREAM/name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            return False
    return True


def setup():
    if not (UPSTREAM/".git").exists():
        git("submodule", "update", "--init", "--depth", "1", "upstream", cwd=ROOT)
    if git("rev-parse", "HEAD") != PIN:
        raise SystemExit(f"Expected upstream {PIN}. Check your local changes before switching revisions.")
    if not patched():
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("Local upstream changes found. Preserve them and run setup in a clean clone.")
        git("apply", "--check", "../headless.patch")
        git("apply", "../headless.patch")
    if not patched():
        raise SystemExit("Patch verification failed.")
    print(f"HHMARL 2D {PIN} + headless.patch verified")


if __name__ == "__main__":
    setup()

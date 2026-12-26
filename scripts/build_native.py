#!/usr/bin/env python3
"""Build the MCA-X neural-arith native accelerator (v2+v3, C99, ctypes).

Portable baseline by default (-O3, no -march). Set
MCA_X_NATIVE_MARCH=1 for -march=native (Docker image builds).
Output: mca_x/mxmf/native/_mxna.so (gitignored, never committed).
Without a compiler the pure-Python reference is used (identical bytes).
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "mca_x", "mxmf", "native", "mxna.c")
OUT = os.path.join(ROOT, "mca_x", "mxmf", "native", "_mxna.so")


def main():
    cc = os.environ.get("CC", "cc")
    cmd = [cc, "-O3", "-std=c99", "-Wall", "-Wextra", "-shared", "-fPIC"]
    if os.environ.get("MCA_X_NATIVE_MARCH") == "1":
        cmd.append("-march=native")
    cmd += [SRC, "-o", OUT]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"built {OUT} ({os.path.getsize(OUT)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

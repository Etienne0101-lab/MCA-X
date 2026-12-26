#!/usr/bin/env python3
"""Build the MCA-X neural-arith native accelerator (C99, ctypes).

Host-native by default (-O3 -march=native): the accelerator is
built on the deployment host, and measured decode/encode gains
from native codegen are part of the v0.8.0 unified-mode results.
Falls back to the portable baseline (-O3, no -march) if the
native build fails, and MCA_X_NATIVE_MARCH=0 forces portable.
Docker images keep NATIVE_MARCH=0 by default (image may run on a
different host than it was built on).
Output: mca_x/mxmf/native/_mxna.so (gitignored, never committed).
Without a compiler the pure-Python reference is used (identical bytes).
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "mca_x", "mxmf", "native", "mxna.c")
OUT = os.path.join(ROOT, "mca_x", "mxmf", "native", "_mxna.so")


def _build(cc, march):
    cmd = [cc, "-O3", "-std=c99", "-Wall", "-Wextra", "-shared", "-fPIC"]
    if march:
        cmd.append("-march=native")
    cmd += [SRC, "-o", OUT]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    cc = os.environ.get("CC", "cc")
    march_env = os.environ.get("MCA_X_NATIVE_MARCH")
    if march_env == "0":
        _build(cc, march=False)
    else:
        try:
            _build(cc, march=True)
        except subprocess.CalledProcessError:
            print("native build failed; falling back to portable baseline")
            _build(cc, march=False)
    print(f"built {OUT} ({os.path.getsize(OUT)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

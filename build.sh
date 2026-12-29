#!/bin/sh
# Build the two C kernels used by qec.py and fastdec.py.
# Portable flags: -mpopcnt enables the hardware bit-count instruction, available on every
# x86-64 CPU since about 2008. No CPU-specific tuning (-march=native) is used, so the
# comparison with the prebuilt HiGHS package is fair.
set -e
cd "$(dirname "$0")"
CFLAGS="-O3 -mpopcnt -shared -fPIC"
gcc $CFLAGS -o libhier.so hier.c
gcc $CFLAGS -o libdec2.so dec2.c
echo "built libhier.so and libdec2.so with $CFLAGS"

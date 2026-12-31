#!/bin/sh
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

# Privatize AOCL's bundled Xbyak: oneDNN also ships Xbyak into libpace_cpp.so;
# colliding weak symbols make AOCL's JIT call the wrong copy and SIGSEGV on
# bf16/fp16 GEMM. Partial-link also keeps AOCL static JIT registrars without
# --whole-archive. aocl_* C API symbols are left alone.
#
# args: <ld> <objcopy> <nm> <aocl_static_lib> <out_object> <work_dir>
set -e
LD="$1"
OBJCOPY="$2"
NM="$3"
AOCL_A="$4"
OUT="$5"
WORK="$6"
PARTIAL="$WORK/aocl_dlp_partial.o"
MAP="$WORK/aocl_dlp_xbyak_redef.txt"

"$LD" -r --whole-archive "$AOCL_A" --no-whole-archive -o "$PARTIAL"

"$NM" "$PARTIAL" | awk '{print $NF}' | grep "Xbyak" | sort -u \
    | awk '{print $1" __aocldlp_"$1}' > "$MAP"

if [ ! -s "$MAP" ]; then
    echo "isolate_aocl_xbyak: no Xbyak symbols found in $AOCL_A" >&2
    exit 1
fi

"$OBJCOPY" --redefine-syms="$MAP" "$PARTIAL" "$OUT"

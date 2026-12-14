#!/usr/bin/env bash
set -euo pipefail

VER=$(awk "/NVRM version:/{for(i=1;i<=NF;i++) if(\$i~/^[0-9]+\\.[0-9]+(\\.[0-9]+)?$/){print \$i; exit}}" /proc/driver/nvidia/version)
if [[ -z "$VER" ]]; then
  echo "ERROR: Could not parse NVRM version from /proc/driver/nvidia/version" >&2
  exit 1
fi

DEST="$HOME/.local/lib/nvidia-active"
mkdir -p "$DEST"

if [[ -f "/usr/lib/aarch64-linux-gnu/libcuda.so.$VER" ]]; then
  SRC="/usr/lib/aarch64-linux-gnu"
elif [[ -f "$HOME/.local/lib/nvidia-$VER/libcuda.so.$VER" ]]; then
  SRC="$HOME/.local/lib/nvidia-$VER"
else
  echo "ERROR: No user-space NVIDIA libraries found matching kernel NVRM $VER" >&2
  exit 1
fi

for base in libcuda.so libnvidia-ml.so libnvidia-ptxjitcompiler.so libnvidia-nvvm.so libnvidia-gpucomp.so libnvidia-tls.so; do
  if [[ -f "$SRC/${base}.${VER}" ]]; then
    cp -fu "$SRC/${base}.${VER}" "$DEST/${base}"
    cp -fu "$SRC/${base}.${VER}" "$DEST/${base}.${VER}"
  fi
done

if [[ -f "/usr/lib/aarch64-linux-gnu/libnvidia-nvvm70.so.4" ]]; then
  cp -fu "/usr/lib/aarch64-linux-gnu/libnvidia-nvvm70.so.4" "$DEST/libnvidia-nvvm70.so.4"
elif [[ -f "$SRC/libnvidia-nvvm70.so.4" ]]; then
  cp -fu "$SRC/libnvidia-nvvm70.so.4" "$DEST/libnvidia-nvvm70.so.4"
fi

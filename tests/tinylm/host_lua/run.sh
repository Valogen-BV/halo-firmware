#!/bin/sh
# Checks lua_tinylm.c and show_story.lua on a host computer: run.sh <tinylm_weights.bin>
set -e
here=$(cd "$(dirname "$0")" && pwd); root=$here/../../..; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
xxd -i < "$1" > "$tmp/tinylm_weights.inc"
lua=$(ls "$root"/modules/lua/src/*.c | grep -vE '/(lua|luac|onelua|ltests|lpm|lport)\.c')
cc -w -O1 -fsanitize=address,undefined -DLUA_USE_POSIX -I"$tmp" -I"$here" -I"$root/modules/halo/include" \
  -I"$root/modules/lua/src" "$here/main.c" "$root/modules/halo/src/lua_tinylm.c" "$root/modules/halo/src/tinylm.c" \
  $lua -lm -o "$tmp/run"
"$tmp/run" "$here/checks.lua" "$here/../show_story.lua"

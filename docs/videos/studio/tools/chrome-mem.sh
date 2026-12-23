#!/bin/sh
# Print the memory of a Chrome process tree as macOS accounts it (top's MEM,
# which counts compressed pages), and how much of the machine is in use.
# Usage: ./chrome-mem.sh <chrome pid>
top -l 1 -stats pid,ppid,mem -n 3000 | awk -v root="$1" '
  function bytes(s) { n = s + 0; if (s ~ /G/) return n * 1024; if (s ~ /K/) return n / 1024; return n }
  $1 == root || $2 == root { total += bytes($3); if (bytes($3) > top) top = bytes($3) }
  /^PhysMem/ { phys = $0 }
  END { printf "chrome tree %.0f MB (largest process %.0f MB) | %s\n", total, top, phys }'

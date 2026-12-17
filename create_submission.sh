#!/usr/bin/env bash
# Clean build products and pack the assignment for hand-in.
set -euo pipefail
cd "$(dirname "$0")"

for d in saxpy scan render tutorial; do
    if [ -f "$d/Makefile" ]; then
        make -C "$d" clean
    fi
done

rm -f asst3.tar.gz
tar -czf asst3.tar.gz \
    --exclude='objs' --exclude='*.o' --exclude='logs' --exclude='__pycache__' \
    --exclude='*.ppm' --exclude='.git' \
    saxpy scan render tutorial common scripts README.md create_submission.sh 2>/dev/null

echo "Created asst3.tar.gz. Remember to rebuild (make) before running again."

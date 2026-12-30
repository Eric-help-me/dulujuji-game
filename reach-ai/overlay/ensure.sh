#!/bin/bash
# Keep in foreground under the command session. Kernel lock prevents two writers.
set -eu
cd "$(dirname "$0")"
test ! -f STOP || { echo 'STOP set'; exit 0; }
chmod +x katago
if flock -n live/writer.lock true; then
  if [ -f live/worker.log ] && [ "$(stat -c %s live/worker.log)" -gt 3000000 ]; then mv -f live/worker.log live/previous.log; fi
  exec python3 -u trainer.py >>live/worker.log 2>&1
else
  python3 trainer.py status
fi

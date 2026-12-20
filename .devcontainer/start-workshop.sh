#!/usr/bin/env bash
# Starts the workshop each time a client attaches to the codespace (postAttachCommand in devcontainer.json), in a
# terminal of its own. When the workshop is already listening on 5173 (a second client, or a reattach), it says so and
# exits: a second `npm start` stops at once with "Port 5173 is already in use".
set -u
cd "$(dirname "$0")/../course" || exit 1
if (exec 3<>/dev/tcp/127.0.0.1/5173) 2>/dev/null; then
  echo "The workshop is already running. Open port 5173 (Workshop) from the Ports panel."
  exit 0
fi
exec npm start

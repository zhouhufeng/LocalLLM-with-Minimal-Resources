#!/bin/zsh
# Double-click: pick a project folder, then Qwen Code opens there on the local Bonsai model.
BONSAI="${0:A:h:h}/bonsai"
DIR=$(osascript -e 'POSIX path of (choose folder with prompt "Open Qwen Code (Bonsai) in which folder?" default location (path to home folder))' 2>/dev/null)
[[ -z "$DIR" ]] && exit 0
cd "$DIR" && exec "$BONSAI"

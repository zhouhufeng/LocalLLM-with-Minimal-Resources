#!/bin/zsh
# Double-click: start the local Bonsai server if needed and open the chat page.
"${0:A:h:h}/bonsai" chat && echo "You can close this window; the server keeps running." 

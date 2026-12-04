#!/bin/bash
# Sets up the shared-skills service on the joshua.earth server. Run it ON THE SERVER as your user (sudo asks for your password);
# run it again after an update of these files:
#   bash install-server.sh
# It copies receiver.py and skillcheck.py to /opt/joshua-skills, starts them as a service, tells the web server to pass
# https://ask.joshua.earth/skills/ to it, and asks you for the password of the review page (https://ask.joshua.earth/skills/admin).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ME="$(id -un)"
sudo mkdir -p /opt/joshua-skills /var/lib/joshua-skills/pending
CHECK="$HERE/skillcheck.py"; [ -f "$CHECK" ] || CHECK="$HERE/../joshua/skillcheck.py"
sudo cp "$HERE/receiver.py" "$CHECK" /opt/joshua-skills/
sudo chown -R "$ME" /var/lib/joshua-skills
sudo tee /etc/systemd/system/joshua-skills.service >/dev/null <<EOF
[Unit]
Description=Joshua skill receiver
After=network.target
[Service]
User=$ME
ExecStart=/usr/bin/python3 /opt/joshua-skills/receiver.py
Restart=always
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable joshua-skills
sudo systemctl restart joshua-skills  # also picks up a new version of the code
echo "✓ receiver running on 127.0.0.1:8765"

if command -v nginx >/dev/null && [ -d /etc/nginx ]; then
  CONF=$(sudo grep -rl "ask.joshua.earth" /etc/nginx/sites-enabled /etc/nginx/conf.d 2>/dev/null | head -1 || true)
  if [ -n "$CONF" ] && ! sudo grep -q "location /skills/" "$CONF"; then
    sudo cp "$CONF" "$CONF.bak-skills"
    # inside the first "server {" block for ask.joshua.earth that listens on 443
    sudo python3 - "$CONF" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
block = "    location /skills/ {\n        proxy_pass http://127.0.0.1:8765/skills/;\n        proxy_set_header X-Forwarded-For $remote_addr;\n        client_max_body_size 64k;\n    }\n"
i = s.find("server_name ask.joshua.earth")
j = s.find("\n", i) + 1 if i >= 0 else -1
if j <= 0: sys.exit("no server block for ask.joshua.earth")
open(p, "w").write(s[:j] + block + s[j:])
PY
    sudo nginx -t && sudo systemctl reload nginx && echo "✓ nginx passes /skills/submit to the receiver (backup: $CONF.bak-skills)"
  else
    echo "nginx: add this inside the server block of ask.joshua.earth, then reload nginx:"
    echo "    location = /skills/submit { proxy_pass http://127.0.0.1:8765/skills/submit; proxy_set_header X-Forwarded-For \$remote_addr; client_max_body_size 64k; }"
  fi
elif command -v apache2 >/dev/null; then
  sudo a2enmod proxy proxy_http >/dev/null
  CONF=$(sudo grep -rl "ServerName ask.joshua.earth" /etc/apache2/sites-enabled | head -1)
  if [ -n "$CONF" ] && ! sudo grep -q "ProxyPass /skills/ " "$CONF"; then
    sudo cp "$CONF" "$CONF.bak-skills"
    # inside the https block (*:443) of ask.joshua.earth, right after its ServerName; older /skills/submit lines are replaced
    sudo python3 - "$CONF" <<'PY2'
import re, sys
p = sys.argv[1]; s = open(p).read()
s = re.sub(r"\n[ \t]*ProxyPass(Reverse)? /skills/submit [^\n]*", "", s)
m = re.search(r"<VirtualHost \*:443>.*?ServerName ask\.joshua\.earth[^\n]*\n", s, re.S)
if not m: sys.exit("no https block for ask.joshua.earth")
add = "    ProxyPass /skills/ http://127.0.0.1:8765/skills/\n    ProxyPassReverse /skills/ http://127.0.0.1:8765/skills/\n"
open(p, "w").write(s[:m.end()] + add + s[m.end():])
PY2
    if sudo apache2ctl configtest; then
      sudo systemctl reload apache2 && echo "✓ apache passes /skills/ to the service (backup: $CONF.bak-skills)"
    else
      sudo cp "$CONF.bak-skills" "$CONF" && echo "✗ apache didn't accept the change: the old settings are back, nothing changed"
    fi
  else
    echo "apache: /skills/ already passed to the service"
  fi
fi
curl -s -X POST -H 'Content-Type: application/json' -d '{"name":"test"}' https://ask.joshua.earth/skills/submit && echo "  ← the receiver answers (a 'needs a name, a description and instructions' error is right)"
[ -f /var/lib/joshua-skills/config.json ] && grep -q pw_hash /var/lib/joshua-skills/config.json || {
  echo; echo "Choose the password for the review page (https://ask.joshua.earth/skills/admin):"
  python3 /opt/joshua-skills/receiver.py --set-password
}
echo; echo "Review page: https://ask.joshua.earth/skills/admin"
echo "Optional, a cloud model that reads every new skill:  python3 /opt/joshua-skills/receiver.py --set-model"

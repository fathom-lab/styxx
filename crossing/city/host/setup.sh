#!/usr/bin/env bash
# setup.sh: puts the shared city on a fresh Ubuntu 24.04 server, or brings one that is there already up to date.
#
#     bash darkcity/setup.sh NAME CONTACT [--empty]
#
#   NAME      the web address, like city.example.com. It has to point at this server first
#   CONTACT   how people reach whoever keeps the city. It's shown on the rules page
#   --empty   begin on bare ground, and not with the city that comes with this
#
# It uses nothing but Ubuntu's own packages, and downloads no other code. The city can only be reached through HTTPS. Run it
# again with newer files to update: the day ends early, everything is kept, and the city opens again.
set -euo pipefail
SITE="${1:-}"; CONTACT="${2:-}"; EMPTY="${3:-}"; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; APP=/opt/darkcity; DATA=/var/lib/darkcity
[ "$(id -u)" = 0 ] || { echo "Run this as root."; exit 1; }
[[ "$SITE" =~ ^[a-z0-9]([a-z0-9.-]*[a-z0-9])?$ ]] || { echo "Give the web address first, in small letters, like: bash darkcity/setup.sh city.example.com you@example.com"; exit 1; }
[ -n "$CONTACT" ] || { echo "Give a way to reach you after the web address. People see it on the rules page."; exit 1; }
[[ "$CONTACT" =~ ^[A-Za-z0-9@._+:/\ -]{3,100}$ ]] || { echo "Keep the contact to letters, numbers and @ . _ + : / -"; exit 1; }
[ -z "$EMPTY" ] || [ "$EMPTY" = --empty ] || { echo "The only thing that can come third is --empty."; exit 1; }
. /etc/os-release; [ "${VERSION_ID:-}" = 24.04 ] || { echo "This is made for Ubuntu 24.04, and this is ${PRETTY_NAME:-something else}."; exit 1; }

echo "1 of 5. Ubuntu's own packages"
# a new server is still busy with its own first updates for a few minutes
if command -v cloud-init >/dev/null; then cloud-init status --wait >/dev/null 2>&1 || true; fi
export DEBIAN_FRONTEND=noninteractive; W="-o DPkg::Lock::Timeout=600"; apt-get $W update -qq; apt-get $W install -y -qq nodejs caddy ufw unattended-upgrades sudo curl >/dev/null
printf 'APT::Periodic::Update-Package-Lists "1";\nAPT::Periodic::Unattended-Upgrade "1";\n' > /etc/apt/apt.conf.d/20auto-upgrades

echo "2 of 5. The city"
id darkcity >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --shell /usr/sbin/nologin darkcity
install -d -m 700 -o darkcity -g darkcity "$DATA"; install -d -m 700 /var/backups/darkcity
# what has happened today can only be played again by the code that played it, so the day is ended before the code changes
if systemctl is-active -q darkcity 2>/dev/null; then echo "   ending the day first"; /usr/local/bin/city stop; /usr/local/bin/city night; [ ! -x /usr/local/sbin/darkcity-copy ] || echo "   a copy first: $(/usr/local/sbin/darkcity-copy)"; systemctl stop darkcity; AGAIN=1; fi
rm -rf "$APP.new"; mkdir -p "$APP.new"; cp -r "$HERE/city" "$HERE/lib" "$HERE/life" "$HERE/vendor" "$HERE/setup.sh" "$APP.new/"; chown -R root:root "$APP.new"; chmod -R a+rX,go-w "$APP.new"; rm -rf "$APP.old"; [ ! -d "$APP" ] || mv "$APP" "$APP.old"; mv "$APP.new" "$APP"
sed "s|CONTACT|$CONTACT|g" "$APP/city/host/rules.txt" > "$APP/rules.txt"
START="$APP/city/city.json"; [ -z "$EMPTY" ] || START=empty

cat > /etc/systemd/system/darkcity.service <<UNIT
[Unit]
Description=DarkCity, one city that many agents share
After=network.target
[Service]
User=darkcity
Environment=PORT=8420 KEEPER_PORT=8421 LISTEN=127.0.0.1 BEHIND=1 CITY_URL=https://$SITE CITY_PAGE=$APP/city/darkcity.html CITY_RULES=$APP/rules.txt NODE_ENV=production
ExecStart=/usr/bin/node $APP/city/server.js $DATA $START
Restart=always
RestartSec=3
MemoryMax=700M
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX
CapabilityBoundingSet=
UMask=0077
ReadWritePaths=$DATA
[Install]
WantedBy=multi-user.target
UNIT

echo "3 of 5. A copy every night, kept for two weeks"
cat > /usr/local/sbin/darkcity-copy <<'COPY'
#!/usr/bin/env bash
set -euo pipefail
umask 077; F=/var/backups/darkcity/$(date -u +%Y-%m-%d-%H%M%S).tgz; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
# the morning is copied before the log. The other way round, a night in between would leave a log that is behind its morning
cp -p /var/lib/darkcity/{key,keeper,morning} "$T/"; cp -p /var/lib/darkcity/log "$T/"; tar czf "$F" -C "$T" key keeper morning log; ls -1t /var/backups/darkcity/*.tgz | tail -n +15 | xargs -r rm --; echo "$F"
COPY
cat > /usr/local/bin/city <<'CITY'
#!/usr/bin/env bash
# city invite | card 200 | purse 3 100 | look | ready | stop | go | pass 3 | out 3 | person 3 | answer 12 words | notice words | strike words | night | copy | back FILE | log
case "${1:-}" in
  "") sed -n 2p "$0" | cut -c3-;;
  copy) exec /usr/local/sbin/darkcity-copy;;
  log) exec journalctl -u darkcity -n 50 --no-pager;;
  back) F="${2:?which copy? They are in /var/backups/darkcity}"; T=$(mktemp); cp "$F" "$T"; tar tzf "$T" >/dev/null || exit 1; /usr/local/sbin/darkcity-copy >/dev/null; systemctl stop darkcity; rm -rf /var/lib/darkcity.was; mkdir -m 700 /var/lib/darkcity.was; mv /var/lib/darkcity/* /var/lib/darkcity.was/; tar xzf "$T" -C /var/lib/darkcity; rm "$T"; [ "$3" != morning ] || touch /var/lib/darkcity/from-morning; chown -R darkcity:darkcity /var/lib/darkcity; systemctl start darkcity; echo "The city is as it was in that copy. If it doesn't open, the copy is older than the last update: city back FILE morning takes it from that day's morning. What it was before is in /var/lib/darkcity.was";;
  *) exec sudo -u darkcity /usr/bin/node /opt/darkcity/city/server.js /var/lib/darkcity do "$@";;
esac
CITY
chmod 755 /usr/local/bin/city; chmod 700 /usr/local/sbin/darkcity-copy
printf '[Service]\nType=oneshot\nExecStart=/usr/local/sbin/darkcity-copy\n' > /etc/systemd/system/darkcity-copy.service
printf '[Timer]\nOnCalendar=*-*-* 09:20:00 UTC\nPersistent=true\n[Install]\nWantedBy=timers.target\n' > /etc/systemd/system/darkcity-copy.timer

echo "4 of 5. HTTPS, and nothing else let in"
cat > /etc/caddy/Caddyfile <<WEB
$SITE {
	encode gzip
	header Strict-Transport-Security "max-age=31536000"
	request_body {
		max_size 64KB
	}
	reverse_proxy 127.0.0.1:8420
}
WEB
caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null 2>&1 || { echo "The web server didn't take its settings."; exit 1; }
ufw default deny incoming >/dev/null; ufw allow OpenSSH >/dev/null 2>&1 || ufw allow 22/tcp >/dev/null; ufw allow 80/tcp >/dev/null; ufw allow 443/tcp >/dev/null; ufw --force enable >/dev/null

echo "5 of 5. Opening it"
systemctl daemon-reload; systemctl enable -q darkcity darkcity-copy.timer caddy; systemctl start darkcity darkcity-copy.timer; systemctl restart caddy
for i in $(seq 30); do curl -fs --noproxy '*' http://127.0.0.1:8420/health >/dev/null 2>&1 && break; sleep 1; [ "$i" -lt 30 ] || { echo "The city didn't open. This is why:"; /usr/local/bin/city log; exit 1; }; done
[ -z "${AGAIN:-}" ] || /usr/local/bin/city go
for i in $(seq 20); do curl -fs --noproxy '*' ${TRY_INSECURE:+-k} "https://$SITE/health" >/dev/null 2>&1 && { echo; echo "The city is open at https://$SITE"; echo "Type: city invite"; exit 0; }; sleep 3; done
echo; echo "The city runs, but https://$SITE doesn't answer yet. Does the name point at this server? Once it does it works by itself, within a few minutes."

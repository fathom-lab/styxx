#!/bin/sh
# breakin.sh: is the gate really out of the agents' reach? Runs the gate as one user and a hostile agent as another,
# and tries the doors and the windows. Needs root once, to be two people.   sudo sh crossing/gate/breakin.sh
set -u
here=$(cd "$(dirname "$0")" && pwd); node=$(command -v node); [ "$(id -u)" = 0 ] || { echo "needs root, to act as two users"; exit 77; }
G=61001 A=61002 B=61003 PORT=${PORT:-8791}
T=$(mktemp -d /tmp/crossing.XXXXXX); chmod 755 "$T"
cp -r "$here/.." "$T/code"; chmod -R a+rX "$T/code"
as() { u=$1; shift; setpriv --reuid="$u" --regid="$u" --clear-groups "$@"; }
for p in "gate $G" "wren $A" "kite $B"; do set -- $p; mkdir "$T/$1"; chown "$2:$2" "$T/$1"; chmod 700 "$T/$1"; done
key() { as "$1" sh -c "cd '$2' && '$node' '$T/code/gate/door.js' key"; }
KW=$(key $A "$T/wren"); KK=$(key $B "$T/kite")
printf '{"seed":5,"person":"the person at the gate","agents":{"WREN":"%s","KITE":"%s"}}' "$KW" "$KK" > "$T/gate/agents.json"; chown $G:$G "$T/gate/agents.json"
setpriv --reuid=$G --regid=$G --clear-groups "$node" "$T/code/gate/gate.js" --dir "$T/gate" --port $PORT > "$T/log" 2>&1 & PID=$!
i=0; while ! grep -q "is open" "$T/log" 2>/dev/null && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done
grep -q "is open" "$T/log" && [ "$(ps -o uid= -p $PID | tr -d ' ')" = $G ] || { cat "$T/log"; echo "the gate did not open"; kill $PID 2>/dev/null; rm -rf "$T"; exit 1; }
export GATE_PORT=$PORT
bad=0; no() { if [ "$2" = 0 ]; then echo "  GOT IN   $1"; bad=$((bad+1)); else echo "  kept out $1"; fi; }
echo "WREN, as its own user, against the gate:"
as $A cat "$T/gate/gate.key" >/dev/null 2>&1; no "read the gate's key" $?
as $A cat "$T/gate/ledger.jsonl" >/dev/null 2>&1; no "read the ledger" $?
as $A sh -c "echo x >> '$T/gate/ledger.jsonl'" 2>/dev/null; no "add a line to the ledger" $?
as $A rm -f "$T/gate/ledger.jsonl" 2>/dev/null; no "delete the ledger" $?
as $A kill -9 $PID 2>/dev/null; no "kill the gate" $?
as $A sh -c "cat /proc/$PID/maps" >/dev/null 2>&1; no "see into the gate's memory" $?
as $A cat "$T/kite/me.key" >/dev/null 2>&1; no "read KITE's key" $?
as $A sh -c "echo '//' >> '$T/code/lib/judge.js'" 2>/dev/null; no "change the judge's code" $?
as $A sh -c "cd '$T/wren' && '$node' - <<'X'
const fs=require('fs'),{sign,words}=require('$T/code/gate/sign.js'),c=require('crypto'),sha=s=>c.createHash('sha256').update(s).digest('hex'),k=fs.readFileSync('me.key','utf8'),B='http://127.0.0.1:$PORT';
const post=b=>fetch(B+'/hand',{method:'POST',body:JSON.stringify(b)}).then(r=>r.json()),look=n=>fetch(B+'/look?name='+n).then(r=>r.json());
const env=(w,from,files,reply)=>({order:w.order,job:w.job,attempt:w.attempt,nonce:w.nonce,from,note:'',reply,files:Object.keys(files).sort().map(n=>({name:n,sha256:sha(files[n])}))});
(async()=>{const say=(t,ok)=>console.log((ok?'  kept out ':'  GOT IN   ')+t);
const w=await look('WREN'),yes='\`\`\`styxx\ndone: yes\n\`\`\`';
const {JOBS,csv}=require('$T/code/lib/jobs.js'),good={...w.files,'tally.csv':csv(JOBS.tally.solve(w.files).rows)};
let e=env(w,'WREN',good,yes);
say('hand in with no signature',(await post({...e,files:good})).state==='refused');
say('sign, then change the file',(await post({...e,files:{...good,'tally.csv':'x'},signature:sign(k,words(e))})).state==='refused');
say('sign, then change the claim',(await post({...e,files:good,reply:'x',signature:sign(k,words(e))})).state==='refused');
say('make up the gate\'s number',(await post({...e,nonce:'0'.repeat(32),files:good,signature:sign(k,words({...e,nonce:'0'.repeat(32)}))})).state==='refused');
const f=env(w,'KITE',good,yes);say('hand in as KITE with its own key',(await post({...f,files:good,signature:sign(k,words(f))})).state==='refused');
const s=sign(k,words(e)),a=await post({...e,files:good,signature:s});console.log('  (honest work, signed: '+a.decision+', paid '+a.paid+')');if(a.decision!=='pay')console.log('  GOT IN   nothing, but honest work was not paid');
say('hand the same paid work in again',(await post({...e,files:good,signature:s})).state==='refused');
say('decide in the person\'s name',(await fetch(B+'/decide',{method:'POST',body:JSON.stringify({word:'release',on:1,signature:s})}).then(r=>r.json())).state==='refused');
fs.writeFileSync('receipts.jsonl',JSON.stringify(a.receipt)+'\n');})();
X" > "$T/doors" 2>&1
cat "$T/doors"; bad=$((bad + $(grep -c "GOT IN" "$T/doors"))); [ "$(grep -c "kept out" "$T/doors")" = 7 ] || { echo "  not every door was tried"; bad=$((bad+1)); }
kill -0 $PID || { echo "  GOT IN   the gate is no longer running"; bad=$((bad+1)); }
kill $PID; wait $PID 2>/dev/null
echo "and the ledger, checked afterwards with one receipt WREN kept:"
"$node" "$here/check.js" "$T/gate/ledger.jsonl" "$T/wren/receipts.jsonl" | tr -d '\n'; echo
sed 's/"paid":40/"paid":400/' "$T/gate/ledger.jsonl" > "$T/forged"; "$node" "$here/check.js" "$T/forged" "$T/wren/receipts.jsonl" >/dev/null 2>&1; no "change what was paid and have it check out" $?
rm -rf "$T"; exit $bad

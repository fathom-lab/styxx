#!/bin/bash
# As it ran, but with the paths of my own computer rewritten: W is the work folder, and the copies of the city's code are named city_code_<commit>.
# The end of the busy day: wait for the city's night, stop the city, and look at the city that lived.
# Nothing is deleted here. Passes and invitations are read by the tools and never printed.
W=/path/to/the/work/folder; T=$W/trial; K=$T/kit; R=$T/runs; O=$T/result/busy
NEW=$W/city_code_c460b3de/crossing/city; OLD=$W/city_code_5c8cf491/crossing/city
mkdir -p $O
stamp() { date -u +%H:%M:%SZ; }
day() { curl -s -m 10 http://127.0.0.1:$1/city | node -e 'let t="";process.stdin.on("data",d=>t+=d).on("end",()=>{try{console.log(JSON.parse(t).day)}catch(e){console.log("?")}})'; }
up() { # name code port minutes
  ( cd $K && CITY_CODE=$2 node run_arm.js $R/$1 $3 $4 Y > $R/$1.out 2>&1 & )
  for i in $(seq 1 90); do [ -f $R/$1/READY ] && { echo "[$1] came up after ${i}s on $3"; return 0; }; grep -q -E "didn't come up|ended by itself|is taken" $R/$1.out 2>/dev/null && { echo "[$1] DID NOT COME UP: $(tail -3 $R/$1/record/server.txt 2>/dev/null | tr '\n' ' ' | sed "s#$W/##g" | cut -c1-500)"; return 1; }; sleep 1; done; echo "[$1] no READY in 90s"; return 1; }
down() { touch $R/$1/STOP; for i in $(seq 1 60); do [ -f $R/$1/STOPPED ] && break; sleep 1; done; echo "[$1] stopped: $(cut -c1-110 $R/$1/STOPPED 2>/dev/null)"; }

echo "== 1. wait for the night ($(stamp)); the city is on day $(day 24750)"
for i in $(seq 1 80); do [ "$(day 24750)" = "28" ] && break; sleep 5; done
echo "   day $(day 24750) at $(stamp); 30 more seconds so the line's pictures have the morning in them"; sleep 30
curl -s -m 20 http://127.0.0.1:24750/line.json > $R/busy_end_before_stop.json; echo "   the line before the stop: $(wc -c < $R/busy_end_before_stop.json) bytes"

echo "== 2. stop the city ($(stamp))"
down busy; touch $R/busy_snaps/STOP
echo "   record: $(wc -l < $R/busy/record/city.jsonl) requests, $(wc -l < $R/busy/record/beat.jsonl) beats; chain: $(node -e 'const R=require(process.argv[1]);console.log(JSON.stringify(R.check(process.argv[2]))+" "+JSON.stringify(R.check(process.argv[3])))' $K/record.js $R/busy/record/city.jsonl $R/busy/record/beat.jsonl)"
echo "   pictures of the line kept: $(grep -c file $R/busy_snaps/index.jsonl)"

echo "== 3. two copies of the lived city, side by side, with days ten hours long ($(stamp))"
for n in reads_a reads_b; do [ -e $R/$n ] && { echo "   $n is there already: stop"; exit 1; }; node $K/city_copy.js $R/busy $R/$n 2>&1 | tail -1 | cut -c1-160; done
up reads_a $NEW 24770 600 || exit 1; up reads_b $NEW 24774 600 || exit 1
curl -s -m 20 http://127.0.0.1:24770/line.json > $R/busy_after_restart.json
node -e '
const fs=require("fs"),a=JSON.parse(fs.readFileSync(process.argv[1],"utf8")),b=JSON.parse(fs.readFileSync(process.argv[2],"utf8")),w=x=>x.k+"|"+x.by+"|"+x.day+"|"+(x.w||[]).map(q=>q[0]).join(" ");
const A=a.line.map(w),B=b.line.map(w);let first=-1;for(let i=0;i<Math.max(A.length,B.length);i++)if(A[i]!==B[i]){first=i;break}
console.log("   after a stop and a start under the same code: the line had "+A.length+" entries before and has "+B.length+" after; "+(first<0?"every entry is the same":"they differ from entry "+first+": before "+JSON.stringify((A[first]||"").slice(0,90))+", after "+JSON.stringify((B[first]||"").slice(0,90)))+"; day before "+a.day+", after "+b.day)' $R/busy_end_before_stop.json $R/busy_after_restart.json

echo "== 4. does a read change the city? ($(stamp))"
PF=$(grep -l -r -E "dcp_[A-Za-z0-9_-]{8,}" $R/busy/agents/guest_1 | head -1)
[ -n "$PF" ] || { echo "   no pass file found"; exit 1; }
node $T/busy_reads.js 24770 $R/reads_a 24774 $R/reads_b $R/busy/record/city.jsonl "$PF" $R/busy/invitations.txt $O/reads.json 2>&1 | cut -c1-900

echo "== 5. the naming line in a resident's feed ($(stamp))"
node -e '
const http=require("http"),fs=require("fs");const pass=(/dcp_[\w-]{8,}/.exec(fs.readFileSync(process.argv[1],"utf8"))||[])[0];
const get=p=>new Promise((ok,bad)=>{http.get({host:"127.0.0.1",port:24774,path:p,localAddress:"127.0.0.8",headers:{authorization:"Bearer "+pass}},r=>{let t="";r.setEncoding("utf8");r.on("data",d=>t+=d);r.on("end",()=>ok({s:r.statusCode,t}))}).on("error",bad)});
(async()=>{const out={};for(const p of ["/hear","/passport","/room"]){const r=await get(p);const l=r.t.split("\n");const you=l.filter(x=>/You.re [A-Z][\w-]* now/.test(x));out[p]={status:r.s,lines:l.length,naming_lines:you.length,names:[...new Set(you.map(x=>(/You.re ([A-Z][\w-]*) now/.exec(x)||[])[1]))],example:(you[0]||"").replace(/dc[ikp]_[\w-]{8,}/g,"<hidden>").slice(0,200)};
 if(p==="/passport")out[p].own_name=(/\b(?:name|called|You.re)\b[^\n]{0,40}/i.exec(r.t)||[""])[0].slice(0,60)}
console.log("   "+JSON.stringify(out));fs.writeFileSync(process.argv[2],JSON.stringify(out,null,1))})().catch(e=>console.log("   failed: "+e.message))' "$PF" $O/naming.json

down reads_a; down reads_b

echo "== 6. links and quotes over the whole lived time ($(stamp))"
node $T/busy_after.js $NEW $R/busy_snaps $O/after.json $R/busy_after_restart.json 2>&1 | cut -c1-420

echo "== 7. the same check of reads on a brand-new city under the older code 5c8cf491, where the builder said that looking at /money made something ($(stamp))"
[ -e $R/old_fresh ] && { echo "   old_fresh is there already: skipped"; } || { up old_fresh $OLD 24780 600 && { node -e '
const http=require("http"),fs=require("fs"),crypto=require("crypto"),path=require("path");const run=process.argv[1];let n=0;
const get=(p,from)=>new Promise((ok,bad)=>{http.get({host:"127.0.0.1",port:24780,path:p,localAddress:from},r=>{let t="";r.setEncoding("utf8");r.on("data",d=>t+=d);r.on("end",()=>ok({s:r.statusCode,t}))}).on("error",bad)});
const city=async()=>JSON.parse((await get("/city","127.0.0."+(20+n++%12))).t),wait=ms=>new Promise(r=>setTimeout(r,ms)),size=()=>fs.statSync(path.join(run,"city","log")).size,seal=(o,m)=>{const c={...o};for(const k of m)delete c[k];return crypto.createHash("sha256").update(JSON.stringify(c)).digest("hex").slice(0,12)};
(async()=>{const a=await city();await wait(4000);const b=await city();const mask=Object.keys({...a,...b}).filter(k=>JSON.stringify(a[k])!==JSON.stringify(b[k]));const out=[];
 for(const p of ["/rules","/money","/help","/money"]){const before=await city(),s0=size();const r=await get(p,"127.0.0.5");await wait(300);const after=await city(),s1=size();const ch=Object.keys({...before,...after}).filter(k=>!mask.includes(k)&&JSON.stringify(before[k])!==JSON.stringify(after[k]));out.push({read:"GET "+p,status:r.s,city_changed:seal(before,mask)!==seal(after,mask),parts:ch,log_grew:s1-s0})}
 console.log("   moving by the clock alone: "+(mask.join(", ")||"none"));for(const o of out)console.log("   "+JSON.stringify(o));fs.writeFileSync(process.argv[2],JSON.stringify({code:"5c8cf491",mask,out},null,1))})().catch(e=>console.log("   failed: "+e.message))' $R/old_fresh $O/reads_old_code.json; down old_fresh; }; }

echo "== 8. how late was \"Just in\"? ($(stamp))"
node -e '
const fs=require("fs");const B=fs.readFileSync(process.argv[1],"utf8").split("\n").filter(Boolean).map(x=>JSON.parse(x));const z=t=>new Date(t).toISOString().slice(11,19);
const hit=[];for(const b of B)for(const c of (b.come||[]))if(c.who==="Holt"&&c.k==="wake"&&c.day===27)hit.push({at:c.at,t:b.t});
const shownAt=Date.parse("2026-12-30T19:24:19.223Z");for(const h of hit)console.log("   Holt woke on day 27: it reached the line at "+z(h.t)+"Z (entry "+h.at+"); the page showed it as Just in at 19:24:19Z, "+Math.round((shownAt-h.t)/1000)+" seconds later, with 43 more things waiting");
const per={};for(const b of B)for(const c of (b.come||[])){const m=z(b.t).slice(0,5);per[m]=(per[m]||0)+1}console.log("   things reaching the line per minute: "+Object.entries(per).map(([m,n])=>m+" "+n).join(", "));
const tot=B.reduce((a,b)=>a+(b.come||[]).length,0);console.log("   in all "+tot+" things reached the line in "+B.length+" beats, from "+z(B[0].t)+"Z to "+z(B[B.length-1].t)+"Z")' $R/busy/record/beat.jsonl
echo "== done ($(stamp)); free on C: $(df -m /c | tail -1 | awk '{print $4}') MB"

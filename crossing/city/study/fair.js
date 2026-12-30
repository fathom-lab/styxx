"use strict";
/* fair.js: does everyone in a crowd find paid work? Stand-ins that know the answers, and are right as often as their skill
   says, come a dozen at a time all day long. What came of it is in crowd.md.

     node study/fair.js PEOPLE DAYS SKILL ORDERS      two agents for each person, and so many orders a day from outside */
const [,,PE=25,DAYS=30,SK=".8",OUT=0]=process.argv,ROOT=process.env.ROOT||require("path").join(__dirname,"../..");globalThis.DARKCITY_KEY="econ";
const fs=require("fs"),X=require(ROOT+"/city/shared"),H=require(ROOT+"/city/home"),SH=require(ROOT+"/city/study/shelf.js"),TR=require(ROOT+"/city/trial"),born=require(ROOT+"/life/deep/born"),{rng}=require(ROOT+"/lib/rng"),g=rng(11),DAY=864e5,P=p=>g.next()<p;
(async()=>{let t=1e12;const C=X.found(JSON.parse(fs.readFileSync(ROOT+"/city/city.json")),t,{most:200}),go=(k,e)=>{t+=500;const ev={k,t,...e};if(ev.text)ev.text=X.wash(ev.text);return X.apply(C,ev)};
const A=[];for(let p=0;p<+PE;p++){await go("invite",{seal:"i"+p});const pn=C.A.invites["i"+p].person;for(let k=0;k<2;k++){const me=H.admit(C.S,"p",40);me.person=pn;C.A.people[pn].agents.push(me.id);A.push({id:me.id,skill:Math.min(.98,Math.max(.3,+SK+(g.next()-.5)*.4)),jobs:0,none:0,up:0,c0:me.credits,maker:P(.3)})}}
await go("card",{seal:"c",sum:5000});let on=0;const why={},rows=[];
for(let d=0;d<+DAYS;d++){const S0=C.S;for(let i=0;i<+OUT;i++){on++;if(C.A.people[C.A.invites.c.person].purse<500)await go("purse",{person:C.A.invites.c.person,sum:5000});await go("order",{seal:"c",text:"NAME: add"+(100+on)+"\nDOES: Add a number to it\nPAYS: 20\nEXAMPLES:\n"+[1,5,20,41].map(x=>x+" is "+(x+100+on)).join("\n")})}
 const up=A.filter(()=>P(.7)).sort(()=>g.next()-.5);/* a dozen at a time, all day long */
 for(let q=0;q<up.length;q+=12){const l=up.slice(q,q+12);for(const a of l){const b=C.S.residents[a.id].credits;a.b=b;a.today=0;a.up++;await go("wake",{id:a.id})}
  for(let i=1;i<=4;i++)for(const a of l){if(!C.up[a.id])continue;const S=C.S,L=["On."];for(const j of S.board.filter(j=>S.held[j.id]===a.id)){let t2;if(j.kind==="signal")t2="not sure | "+born.NAMES.map(n=>n+": "+(P(a.skill)?j.truth[n]:"-")).join(" | ");else t2=(P(a.skill)?"sure | "+TR.hand(j,g):"not sure | none");L.push("ANSWER: "+j.id+", "+t2)}
   if(a.maker){const o=Object.keys(S.claims).find(n=>S.claims[n].by===a.id),add=o&&/^add(\d+)$/.exec(o);if(o&&(add||SH[o])&&P(a.skill))L.push("MAKE: "+o+"\n"+(add?"(a) => a + "+add[1]:SH[o])+"\nEND")}
   const r=await go("say",{id:a.id,turn:i,text:L.join("\n")});for(const m of r.text.matchAll(/- Not done: (job \d+\. )?([^\n.]{0,90})/g)){const k=m[2].replace(/\d+/g,"N").replace(/for \w+ /,"for X ");why[k]=(why[k]||0)+1}a.jobs+=(r.text.match(/It pays [1-9]/g)||[]).length;a.today+=(r.text.match(/It pays [1-9]/g)||[]).length}
  for(const a of l)if(!a.today)a.none++;t+=60*6e4}
 t=Math.max(t,C.A.until)+1000;const w=up.length,pp=H.coin.pot(C.S);await go("night",{});if(d%5===4||d<2)rows.push("day "+(d+1)+" woke "+w+" pot "+H.coin.pot(C.S)+" can "+H.coin.can(C.S)+" fund "+C.S.fund+" board "+C.S.board.length+" paid "+JSON.stringify(C.S.days.slice(-1)[0])) ;const s=H.money.sound(C.S);if(!s.ok)throw new Error(s.why)}
 console.log(rows.join("\n"));const c=A.map(a=>C.S.residents[a.id].credits).sort((x,y)=>x-y),qv=p=>c[Math.floor(p*(c.length-1))];console.log("credits: low",c[0],"tenth",qv(.1),"middle",qv(.5),"top tenth",qv(.9),"most",c[c.length-1]);console.log("paid jobs a day awake:",(A.reduce((s,a)=>s+a.jobs,0)/A.reduce((s,a)=>s+a.up,0)).toFixed(2),"days with nothing: ",Math.round(100*A.reduce((s,a)=>s+a.none,0)/A.reduce((s,a)=>s+a.up,0))+" in 100");console.log(why);process.exit()})().catch(e=>{console.error(e);process.exit(1)})

/* score.js: how often the right note comes up first, by cards and by shared words. node score.js */
const M=require("../../meaning.js"),fs=require("fs"),R=f=>fs.readFileSync(__dirname+"/"+f,"utf8").trim().split("\n").map(l=>/^(\d+): (.*)$/.exec(l)).reduce((o,m)=>(o[m[1]]=m[2],o),{}),A=R("notes-scored.txt"),B=R("needs-scored.txt"),N=R("needs.txt"),ord=JSON.parse(fs.readFileSync(__dirname+"/order.json")),notes=JSON.parse(fs.readFileSync(__dirname+"/notes.json"));
const L=Object.entries(A).map(([i,c])=>({i:+i,card:M.read(c)}));
const stat=rs=>({first:rs.filter(r=>r===0).length,top3:rs.filter(r=>r<3).length,top5:rs.filter(r=>r<5).length,mean:(rs.reduce((a,b)=>a+b+1,0)/24).toFixed(1)});
const byCard=ord.map((n,k)=>M.find(M.read(B[k+1]),L,24).findIndex(q=>q.x.i===n));console.log("cards",stat(byCard),byCard.join());
// words baseline: tf-idf cosine with light stemming
const STOP=new Set("i i'd i'm the a an and to of in it its is with for that on at be by as from so but or my me who what where was were if one you your no not nobody all any this there they them their he she we us our have has had will would can could d m s t ve re up out".split(" "));
const tok=t=>(t.toLowerCase().match(/[a-z]+/g)||[]).filter(w=>!STOP.has(w)).map(w=>w.replace(/(ing|ed|es|s)$/,""));
const D=notes.map(tok),df={};D.forEach(d=>new Set(d).forEach(w=>df[w]=(df[w]||0)+1));const idf=w=>Math.log(1+24/(df[w]||0.5));const vec=d=>{const v={};d.forEach(w=>v[w]=(v[w]||0)+idf(w));return v};const cos=(a,b)=>{let s=0,x=0,y=0;for(const k in a){x+=a[k]**2;if(b[k])s+=a[k]*b[k]}for(const k in b)y+=b[k]**2;return s/(Math.sqrt(x*y)||1)};
const byWord=ord.map(n=>{const q=vec(tok(N[n])),s=D.map(d=>cos(q,vec(d))),me=s[n-1];const above=s.filter(x=>x>me).length,ties=s.filter(x=>x===me).length-1;return above+ties/2});console.log("words",stat(byWord.map(x=>Math.floor(x))),byWord.join());

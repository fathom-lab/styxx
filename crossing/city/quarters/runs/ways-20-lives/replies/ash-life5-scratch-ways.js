const bc=x=>{let c=0;while(x){c+=x&1;x>>=1}return c};
const N='semi caps end order num quoted gap checked'.split(' ');
const all=[...Array(256).keys()], C0=all.filter(x=>bc(x)==3);
const hist=process.argv.slice(2).map(a=>{const[w,m]=a.split(':');return[w.split('+').reduce((s,n)=>s|1<<N.indexOf(n),0),+m]});
const C=C0.filter(c=>hist.every(([q,m])=>bc(c&~q)==m));
const nm=x=>N.filter((_,i)=>x>>i&1).join('+');
function split(C,q){const p={};for(const c of C)(p[bc(c&~q)]??=[]).push(c);return p}
// greedy win count with d hand-ins left (top k queries explored)
function best(C,d,k){if(C.length==1)return[1,C[0]];if(d==1)return[1,C[0]];
 let r=all.map(q=>{const p=split(C,q);return[Object.values(p).reduce((s,a)=>s+a.length**2,0)-(C.includes(q)?1:0),q]}).sort((a,b)=>a[0]-b[0]).slice(0,k);
 let b=[-1];for(const[,q]of r){const p=split(C,q);let w=0;for(const m in p){w+=(m==0&&bc(q)==3)?1:best(p[m],d-1,k)[0]}if(w>b[0])b=[w,q]}return b}
console.log(C.length,C.length<13?C.map(nm):'');
for(const d of [4,3,2,1]){const b=best(C,d,d==4?12:40);console.log(d,'left: win',b[0],'/',C.length,nm(b[1]))}

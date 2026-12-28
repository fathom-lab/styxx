"use strict";
/* gpu.js: the same mold as gl.js, on WebGPU, for browsers that have it. Compute shaders move several times as many
   particles through a finer trail, and add their light up pixel by pixel instead of drawing dots. Same rules, same
   record, same functions for the page to call. */
async function makeGPU(canvas, o) {
  const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); if (!ad) return null;
  if (ad.info && ad.info.isFallbackAdapter && !o.force) return null;
  const big = Math.min(ad.limits.maxStorageBufferBindingSize, 268435456), dev = await ad.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: big, maxBufferSize: Math.min(ad.limits.maxBufferSize, 268435456) } });
  const N = Math.round(o.count * (o.more || 2.4)), V = o.vol.map(v => Math.round(v * 1.2 / 8) * 8), B = o.box, fmt = navigator.gpu.getPreferredCanvasFormat(), U = GPUBufferUsage, X = GPUTextureUsage; let lost = false, failed = null;
  dev.lost.then(() => { lost = true; }); dev.addEventListener("uncapturederror", e => { if (!failed) { failed = e.error.message; console.warn("WebGPU:", failed); } });
  const ctx = canvas.getContext("webgpu"); if (!ctx) return null; ctx.configure({ device: dev, format: fmt, alphaMode: "opaque" });
  const fl = x => Number(x).toFixed(6), HEAD = `
const VOL=vec3f(${V.map(fl)});const VI=vec3i(${V});const BMIN=vec3f(${B.min.map(fl)});const BSIZE=vec3f(${B.size.map(fl)});
struct G{vp:mat4x4f,inv:mat4x4f,lamp:array<vec4f,4>,lampc:array<vec4f,4>,eye:vec3f,now:f32,right:vec3f,dt:f32,up:vec3f,tick:f32,ink:vec3f,text:f32,ink2:vec3f,textn:f32,
 res:vec2f,foodn:f32,share:f32, flood:f32,speed:f32,sense:f32,turn:f32, jit:f32,keep:f32,mixy:f32,feed:f32, slime:f32,focus:f32,blur:f32,px:f32, gain:f32,dim:f32,fog:f32,bloom:f32, linger:f32,expose:f32,fade:f32,live:f32, touch:vec4f, beat:f32,wave:f32,flow:f32,core:f32};
@group(0)@binding(0) var<uniform> g:G;
fn pcg(a:vec3u)->vec3u{var v=a*1664525u+1013904223u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;v=v^(v>>vec3u(16u));v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;return v;}
fn rnd(a:u32,b:u32,c:u32)->vec3f{return vec3f(pcg(vec3u(a,b,c)))/4294967295.0;}
fn ball(r:vec3f)->vec3f{let z=r.x*2.-1.;let a=r.y*6.2831853;let s=sqrt(max(0.,1.-z*z));return vec3f(cos(a)*s,sin(a)*s,z);}
`, TR = `@group(0)@binding(1) var trail:texture_3d<f32>;@group(0)@binding(2) var smp:sampler;
fn vol(p:vec3f)->vec4f{return textureSampleLevel(trail,smp,(p-BMIN)/BSIZE,0.);}
`, PT = `struct P{p:vec4f,d:vec4f};
`, FD = `struct F{a:vec4f,b:vec4f};
fn alive(f:F)->f32{let t=g.now-f.a.w;if(t<0.){return 0.;}return min(1.,t*2.5+.15)*(1.-smoothstep(f.b.w-3.,f.b.w,g.now));}
fn run(f:F)->f32{let c=.5+.5*cos(6.2831853*(fract(f.b.z)-g.beat));let w=(f.a.w-g.wave)/5.;return mix(1.,.34+3.6*c*c*c*c*c*c,g.flow)+4.5*exp(-w*w);}
fn tint(b:vec4f)->vec3f{let q=floor(b.y+.5);let r=floor(q/256.);return pow(vec3f(r,q-r*256.,floor(b.z))/255.,vec3f(2.2));}
`, SC = "4096.", LAY = `fn put(q:vec3f,c:vec3f,w:f32){let v=clamp(vec3i(floor(q)),vec3i(0),VI-1);let k=u32(v.x+VI.x*(v.y+VI.y*v.z))*4u;atomicAdd(&dep[k],u32(c.x*w*${SC}));atomicAdd(&dep[k+1u],u32(c.y*w*${SC}));atomicAdd(&dep[k+2u],u32(c.z*w*${SC}));atomicAdd(&dep[k+3u],u32(w*${SC}));}
`;
  const FULL = `struct O{@builtin(position) p:vec4f};@vertex fn vs(@builtin(vertex_index) i:u32)->O{var o:O;o.p=vec4f(f32((i<<1u)&2u)*2.-1.,f32(i&2u)*2.-1.,0.,1.);return o;}
`;
  const code = {
    move: HEAD + TR + PT + FD + `@group(0)@binding(3) var<storage,read_write> ps:array<P>;@group(0)@binding(4) var<storage,read> food:array<F>;@group(0)@binding(5) var<storage,read> letters:array<vec4f>;@group(0)@binding(6) var<storage,read_write> dep:array<atomic<u32>>;
${LAY}
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid:vec3u){let id=gid.x+gid.y*8388480u;if(id>=u32(g.live)){return;}let tk=u32(g.tick);var p=ps[id].p.xyz;var d=ps[id].d.xyz;var life=ps[id].p.w;let seed=ps[id].d.w;let r=rnd(id,tk,7u);let r2=rnd(id,tk,19u);
 if(g.text>.001&&g.textn>.5&&seed<g.text){let k=u32(fract(seed*7919.13+f32(id%4096u)*.000244)*g.textn);let T=letters[k];let to=T.xyz-p;let q=length(to);var v=d*g.speed;v=mix(v,to*(2.2+3.4*fract(seed*91.7)),min(1.,g.dt*6.));v+=(r-.5)*.02*min(1.,q*3.);p+=v*g.dt*1.6;ps[id]=P(vec4f(p,1.+T.w),vec4f(v/max(g.speed,1e-4),seed));return;}
 life-=g.dt*(.3+.5*seed);let idle=fract(seed*531.7)>g.share&&seed<=.94;if(ps[id].p.w>=1.){life=.08+.34*r.x;d=ball(r2);p+=d*.03*r.y;}
 if(idle&&life<0.){ps[id]=P(vec4f(p,.004),vec4f(d,seed));return;}
 if(length(d)>1.6){d=normalize(d+1e-4);}
 if(life<0.||g.flood>r2.z){for(var i=0u;i<5u;i++){let f=food[u32(rnd(id,tk,31u+i).x*g.foodn)];let w=alive(f);if(w*(.35+f.b.x)>rnd(id,tk,61u+i).y*1.6){p=f.a.xyz+ball(r)*.022*pow(r.z,.33);d=ball(r2);life=.55+.45*r2.z;break;}}
  if(life<0.){if(seed>.94){p=BMIN+BSIZE*r;d=ball(r2);life=.99;}else{life=.03*r.x;}}}
 let f=normalize(d+vec3f(1e-5));let s=normalize(cross(f,select(vec3f(1,0,0),vec3f(0,1,0),abs(f.y)<.9)));let t=cross(f,s);let ro=r.x*6.2831853;var best=vol(p+f*g.sense).a*1.04;var go=f;
 for(var i=0;i<4;i++){let a=ro+f32(i)*1.5707963;let q=normalize(f*.72+(s*cos(a)+t*sin(a))*.7);let v=vol(p+q*g.sense).a;if(v>best){best=v;go=q;}}
 d=normalize(mix(f,go,g.turn)+ball(r2)*g.jit);let h=vol(p);p+=d*g.speed*g.dt*select(1.,.35,seed>.94)*(.55+.9*fract(seed*37.7));life-=g.dt*.5*step(h.a,.012)*step(seed,.94);
 let tq=g.touch.xyz-p;let tr=dot(tq,tq);let tf=g.touch.w*exp(-tr*9.);if(tf>.003){let tc=cross(vec3f(0,1,0),tq)/sqrt(tr+.01);p+=(tc*1.1+tq*1.3)*tf*g.dt*(.5+seed);life+=g.dt*tf*.4;}
 let lo=BMIN+.02;let hi=BMIN+BSIZE-.02;if(any(p<lo)||any(p>hi)){p=clamp(p,lo,hi);d=-d;}
 ps[id]=P(vec4f(p,life),vec4f(d,seed));
 if(life>.1&&h.a>.004&&seed<=.94){let w=g.slime;put((p-BMIN)/BSIZE*VOL+(r2-.5),h.rgb/max(h.a,1e-4),w+rnd(id,tk,91u).x/${SC});}}`,
    feed: HEAD + FD + `@group(0)@binding(4) var<storage,read> food:array<F>;@group(0)@binding(6) var<storage,read_write> dep:array<atomic<u32>>;
${LAY}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u){let i=gid.x;if(f32(i)>=g.foodn){return;}let f=food[i];let w=alive(f)*run(f)*f.b.x*g.feed*${fl(Math.pow(V[0] / 80, 2) * 0.72)};if(w>0.){for(var k=0u;k<3u;k++){put((f.a.xyz-BMIN)/BSIZE*VOL+(rnd(i,u32(g.tick),3u+k)-.5)*1.3,tint(f.b),w/3.);}}}`,
    spread: HEAD + `@group(0)@binding(1) var trail:texture_3d<f32>;@group(0)@binding(6) var<storage,read_write> dep:array<atomic<u32>>;@group(0)@binding(7) var next:texture_storage_3d<rgba16float,write>;
fn T(v:vec3i)->vec4f{return textureLoad(trail,clamp(v,vec3i(0),VI-1),0);}
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) id:vec3u){let v=vec3i(id);let k=u32(v.x+VI.x*(v.y+VI.y*v.z))*4u;
 let m=T(v);let s=T(v+vec3i(1,0,0))+T(v-vec3i(1,0,0))+T(v+vec3i(0,1,0))+T(v-vec3i(0,1,0))+T(v+vec3i(0,0,1))+T(v-vec3i(0,0,1));
 let a=vec4f(f32(atomicExchange(&dep[k],0u)),f32(atomicExchange(&dep[k+1u],0u)),f32(atomicExchange(&dep[k+2u],0u)),f32(atomicExchange(&dep[k+3u],0u)))/${SC};textureStore(next,v,min(vec4f(60000.),mix(m,s/6.,g.mixy)*g.keep+a));}`,
    splat: HEAD + TR + PT + `@group(0)@binding(3) var<storage,read> ps:array<P>;@group(0)@binding(6) var<storage,read_write> acc:array<atomic<u32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) gid:vec3u){let id=gid.x+gid.y*8388480u;if(id>=u32(g.live)){return;}let q=ps[id];let p=q.p.xyz;let seed=q.d.w;if(q.p.w<=.005){return;}let h=vol(p);let word=g.text>.001&&seed<g.text;let dist=length(p-g.eye);
 var c=h.rgb/max(h.a,1e-3);var e=min(1.6,.12+pow(h.a,.62)*.62);if(seed>.94&&h.a<.05){c=vec3f(.34,.28,.62);e=.10;}
 let sat=fract(seed*173.3);c=mix(c,vec3f(dot(c,vec3f(.33))),-.12);if(sat>.996){e*=3.2;c=mix(c,vec3f(1.),.5);}
 for(var i=0;i<4;i++){let v=g.lamp[i].xyz-p;c+=g.lampc[i].rgb*g.lamp[i].w*.010/(dot(v,v)+.006)*min(1.,h.a*3.+.1);}
 if(word){c=select(g.ink,g.ink2,q.p.w>1.5);e=.62+.5*sat;}else{e*=g.dim;}
 let coc=select(abs(dist-g.focus)/dist*g.blur,0.,word);var s=max(g.px*1.9/dist*(.55+.75*sat*sat),1.);if(word){s=min(s,max(1.,g.px*.62));}let S=min(s+coc,60.);
 let small=min(1.,(g.px*1.9/dist)*(g.px*1.9/dist));let flux=e*g.gain*smoothstep(0.,.12,q.p.w)*smoothstep(.12,.5,dist)*small*min(1.,s*s/(S*S)*1.5)*S*S*.3;
 let w=g.vp*vec4f(p,1.);if(w.w<=.05){return;}let xy=vec2f(w.x/w.w*.5+.5,.5-w.y/w.w*.5)*g.res;let n=u32(clamp(S*S*.4,1.,8.));let k=c*flux/f32(n)*${SC};
 for(var i=0u;i<n;i++){let r=rnd(id,u32(g.tick),40u+i);let a=r.x*6.2831853;let rad=sqrt(r.y)*S*.5;let z=xy+vec2f(cos(a),sin(a))*rad+(rnd(id,u32(g.tick),70u+i).xy-.5)*.9;if(z.x<0.||z.y<0.||z.x>=g.res.x||z.y>=g.res.y){continue;}
  let j=(u32(z.x)+u32(z.y)*u32(g.res.x))*3u;let v=vec3u(k+r);atomicAdd(&acc[j],v.x);atomicAdd(&acc[j+1u],v.y);atomicAdd(&acc[j+2u],v.z);}}`,
    // the food itself, drawn as a fine bright line inside the glow; the second half of the instances is its reflection in the ground
    core: HEAD + FD + `@group(0)@binding(4) var<storage,read> food:array<F>;struct V{@builtin(position) p:vec4f,@location(0) c:vec3f,@location(1) q:vec2f};
@vertex fn vs(@builtin(vertex_index) vi:u32,@builtin(instance_index) ii:u32)->V{let n=u32(g.foodn);let f=food[ii%n];let flip=ii>=n;var w=alive(f)*f.b.x*run(f);var p=f.a.xyz;if(flip){if(p.y<.02){w=0.;}p.y=-p.y;}
 let d=length(p-g.eye);let s=g.px*2.2/d;let q=vec2f(f32(vi&1u),f32((vi>>1u)&1u))*2.-1.;var o:V;o.q=q;o.c=tint(f.b)*min(w,3.)*g.core*min(1.,s*s)*smoothstep(.12,.6,d)*select(1.,.34*exp(p.y*2.2),flip);
 let c=g.vp*vec4f(p,1.);o.p=select(vec4f(0.,0.,-9.,1.),vec4f(c.xy+q*max(1.,min(s,14.))/g.res*c.w,c.zw),w>0.);return o;}
@fragment fn fs(v:V)->@location(0) vec4f{let r=dot(v.q,v.q);return vec4f(v.c*exp(-2.*r)*step(r,1.),0.);}`,
    fog: HEAD + TR + FULL + `struct W{res:vec2f};@group(0)@binding(8) var<uniform> w:W;
@fragment fn fs(@builtin(position) fc:vec4f)->@location(0) vec4f{let n=vec2f(fc.x/w.res.x*2.-1.,1.-fc.y/w.res.y*2.);let a=g.inv*vec4f(n,1.,1.);let d=normalize(a.xyz/a.w-g.eye);let lo=(BMIN-g.eye)/d;let hi=(BMIN+BSIZE-g.eye)/d;let mn=min(lo,hi);let mx=max(lo,hi);let t0=max(.02,max(mn.x,max(mn.y,mn.z)));let t1=min(mx.x,min(mx.y,mx.z));var c=vec3f(0.);var T=1.;
 if(t1>t0){let N=${o.steps || 56};let st=(t1-t0)/f32(N);let j=rnd(u32(fc.x),u32(fc.y),u32(g.tick)).x;for(var i=0;i<N;i++){let p=g.eye+d*(t0+(f32(i)+j)*st);let h=vol(p);let s=min(h.a,1.4);var e=h.rgb/max(h.a,1e-3)*s*s*1.5;
  for(var k=0;k<4;k++){let q=g.lamp[k].xyz-p;e+=g.lampc[k].rgb*g.lamp[k].w*(.006/(dot(q,q)+.004))*(.03+s*1.1);}c+=e*T*st;T*=exp(-s*st*2.6);}}
 for(var k=0;k<4;k++){let q=g.lamp[k].xyz-g.eye;let b=dot(q,d);let r2=dot(q,q)-b*b;if(b>0.){c+=g.lampc[k].rgb*g.lamp[k].w*(.00022/(r2+.00016)+.0016/(r2+.012))*T;}}return vec4f(c*g.fog,T);}`,
    gather: HEAD + FULL + `@group(0)@binding(1) var prev:texture_2d<f32>;@group(0)@binding(6) var<storage,read> acc:array<u32>;
@fragment fn fs(@builtin(position) fc:vec4f)->@location(0) vec4f{let v=vec2u(fc.xy);let j=(v.x+v.y*u32(g.res.x))*3u;return vec4f(vec3f(f32(acc[j]),f32(acc[j+1u]),f32(acc[j+2u]))/${SC}+textureLoad(prev,v,0).rgb*g.linger,1.);}`,
    down: FULL + `struct W{res:vec2f,pix:vec2f,k:f32,pad:f32,pad2:vec2f};@group(0)@binding(8) var<uniform> w:W;@group(0)@binding(1) var t:texture_2d<f32>;@group(0)@binding(2) var smp:sampler;
@fragment fn fs(@builtin(position) fc:vec4f)->@location(0) vec4f{let u=fc.xy*w.pix*2.;var c=textureSampleLevel(t,smp,u-w.pix,0.).rgb+textureSampleLevel(t,smp,u+w.pix,0.).rgb+textureSampleLevel(t,smp,u+w.pix*vec2f(1,-1),0.).rgb+textureSampleLevel(t,smp,u+w.pix*vec2f(-1,1),0.).rgb;c*=.25;if(w.k>0.){c*=min(1.,w.k/max(max(c.r,max(c.g,c.b)),1e-3));}return vec4f(c,1.);}`,
    up: FULL + `struct W{res:vec2f,pix:vec2f,k:f32,pad:f32,pad2:vec2f};@group(0)@binding(8) var<uniform> w:W;@group(0)@binding(1) var t:texture_2d<f32>;@group(0)@binding(2) var smp:sampler;
fn s(u:vec2f)->vec3f{return textureSampleLevel(t,smp,u,0.).rgb;}
@fragment fn fs(@builtin(position) fc:vec4f)->@location(0) vec4f{let u=fc.xy/w.res;let p=w.pix;var c=s(u)*4.+(s(u+p*vec2f(1,0))+s(u-p*vec2f(1,0))+s(u+p*vec2f(0,1))+s(u-p*vec2f(0,1)))*2.;c+=s(u-p)+s(u+p)+s(u+p*vec2f(1,-1))+s(u+p*vec2f(-1,1));return vec4f(c/16.*w.k,0.);}`,
    show: HEAD + FULL + `@group(0)@binding(1) var t:texture_2d<f32>;@group(0)@binding(2) var smp:sampler;@group(0)@binding(3) var bl:texture_2d<f32>;@group(0)@binding(4) var fo:texture_2d<f32>;
fn film(a:vec3f)->vec3f{let x=a*.72;return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),vec3f(0.),vec3f(1.));}
@fragment fn fs(@builtin(position) fc:vec4f)->@location(0) vec4f{let u=fc.xy/g.res;let q=u-.5;let r=dot(q,q);let sh=q*r*.010;var c=vec3f(textureSampleLevel(t,smp,u-sh,0.).r,textureSampleLevel(t,smp,u,0.).g,textureSampleLevel(t,smp,u+sh,0.).b);c+=textureSampleLevel(fo,smp,u,0.).rgb+textureSampleLevel(bl,smp,u,0.).rgb*g.bloom;
 c=c*g.expose+mix(vec3f(.0042,.0026,.0062),vec3f(.0012,.0008,.0028),smoothstep(0.,.45,r));c*=1.-r*.55;c=mix(vec3f(dot(c,vec3f(.25,.6,.15))),c,1.06);let mx=max(c.r,max(c.g,c.b))+1e-5;c=mix(film(c),c*(film(vec3f(mx)).r/mx),.8);c=pow(max(c,vec3f(0.)),vec3f(1./2.2));c+=(rnd(u32(fc.x),u32(fc.y),u32(g.tick)).x-.5)*.022*(1.-c);return vec4f(c*g.fade,1.);}`
  };
  const mod = {}; for (const k in code) mod[k] = dev.createShaderModule({ code: code[k], label: k });
  const comp = k => dev.createComputePipelineAsync({ layout: "auto", compute: { module: mod[k], entryPoint: "main" } }), draw2 = (k, f, blend) => dev.createRenderPipelineAsync({ layout: "auto", vertex: { module: mod[k], entryPoint: "vs" }, primitive: { topology: k === "core" ? "triangle-strip" : "triangle-list" }, fragment: { module: mod[k], entryPoint: "fs", targets: [{ format: f, ...(blend ? { blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } } } : {}) }] } });
  const names = ["move", "feed", "spread", "splat", "fog", "gather", "down", "up", "show", "core"], H = "rgba16float", made = await Promise.all([comp("move"), comp("feed"), comp("spread"), comp("splat"), draw2("fog", H), draw2("gather", H), draw2("down", H), draw2("up", H, true), draw2("show", fmt), draw2("core", H, true)]), P = Object.fromEntries(names.map((n, i) => [n, made[i]]));
  const buffer = (size, usage, data) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage: usage | U.COPY_DST }); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
  const smp = dev.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });
  let trail = [0, 1].map(() => dev.createTexture({ size: V, dimension: "3d", format: H, usage: X.TEXTURE_BINDING | X.STORAGE_BINDING }));
  const init = new Float32Array(N * 8); for (let i = 0; i < N; i++) { for (let k = 0; k < 3; k++) { init[i * 8 + k] = B.min[k] + Math.random() * B.size[k]; init[i * 8 + 4 + k] = Math.random() - 0.5; } init[i * 8 + 3] = Math.random() * 0.5; init[i * 8 + 7] = Math.random(); }
  const ps = buffer(init.byteLength, U.STORAGE, init), dep = buffer(V[0] * V[1] * V[2] * 16, U.STORAGE), blank = buffer(32, U.STORAGE), GN = 32 + 32 + 44 + 8, gb = [], G = new Float32Array(GN);
  let live = N, tick = 1, food = null, words = null, view = null, enc = null, turn = 0;
  const bind = (p, list) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: list.map(([binding, r]) => ({ binding, resource: r instanceof GPUBuffer ? { buffer: r } : r })) });
  const tex2 = (w, h) => { const t = dev.createTexture({ size: [w, h], format: H, usage: X.TEXTURE_BINDING | X.RENDER_ATTACHMENT }); return { t, v: t.createView(), w, h }; };
  /* one small buffer of numbers for every step of every frame, taken in turn */
  const globals = () => { const i = turn++ % 12; if (!gb[i]) gb[i] = buffer(GN * 4, U.UNIFORM); dev.queue.writeBuffer(gb[i], 0, G); return gb[i]; };
  const set = (at, ...v) => G.set(v, at), E = 64;                             // the two matrices, the lamps, then the rest
  function resize(w, h) {
    while (w * h * 12 > big) { w = Math.floor(w * 0.9); h = Math.floor(h * 0.9); } if (view && view.w === w && view.h === h) return; if (view) { [...view.hdr, view.fog, ...view.mips].forEach(x => x.t.destroy()); view.acc.destroy(); }
    const mips = []; let a = w, b = h; for (let i = 0; i < 6 && Math.min(a, b) > 12; i++) { a = Math.ceil(a / 2); b = Math.ceil(b / 2); mips.push(tex2(a, b)); }
    const W4 = (x, from, k) => { const u = buffer(32, U.UNIFORM); dev.queue.writeBuffer(u, 0, new Float32Array([x.w, x.h, 1 / from.w, 1 / from.h, k, 0, 0, 0])); return u; }, hdr = [tex2(w, h), tex2(w, h)], fog = tex2(Math.ceil(w * 0.34), Math.ceil(h * 0.34));
    view = { w, h, hdr, fog, mips, acc: buffer(w * h * 12, U.STORAGE), fogU: W4(fog, fog, 0), dn: mips.map((m, i) => W4(m, i ? mips[i - 1] : hdr[0], i ? 0 : 6)), un: mips.map((m, i) => (i + 1 < mips.length ? W4(m, mips[i + 1], 0.85) : null)), fresh: true };
  }
  const pack = c => c.map(v => Math.round(255 * Math.pow(Math.max(0, Math.min(1, v)), 1 / 2.2)));
  function points(list) { const A = new Float32Array(list.length * 8); list.forEach((q, i) => { const c = pack(q.c); const f = (q.s || 0) / 0.62; A.set([q.x, q.y, q.z, q.born, q.w, c[0] * 256 + c[1], c[2] + Math.min(0.99, f - Math.floor(f)), q.dies], i * 8); }); return { n: list.length, A, b: buffer(A.byteLength, U.STORAGE, A) }; }
  function letters(xyz, kind) { const n = Math.floor(xyz.length / 3), A = new Float32Array(n * 4); for (let i = 0; i < n; i++) A.set([xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2], kind ? kind[i] : 0], i * 4); words = n ? { n, b: buffer(A.byteLength, U.STORAGE, A) } : null; }
  function step(s) {
    if (lost) return; tick++; const k = s.dt * 30, tn = tick % 16000000;
    set(E + 3, s.now); set(E + 7, s.dt); set(E + 11, tn); set(E + 15, words ? s.text : 0); set(E + 19, words ? words.n : 0); set(E + 22, food ? food.n : 0, s.share === undefined ? 1 : s.share, s.flood || 0, s.speed || 0.34, s.sense || 0.045, 1 - Math.pow(0.45, k), (s.jit || 0.16) * Math.sqrt(k), Math.pow(s.keep || 0.9, k), (s.mix === undefined ? 0.3 : s.mix) * k, (s.feed || 0.05) * k, (s.slime || 0.0006) * k * 300000 / live * Math.pow(V[0] / 80, 2)); set(E + 43, live); set(E + 44, ...(s.touch || [0, 0, 0, 0]), s.beat || 0, s.wave === undefined ? -99 : s.wave, s.flow === undefined ? 1 : s.flow);
    const u = globals(), own = !enc; enc = enc || dev.createCommandEncoder(); const c = enc.beginComputePass(), F = food ? food.b : blank, a = trail[0].createView(), b = trail[1].createView();
    c.setPipeline(P.move); c.setBindGroup(0, bind(P.move, [[0, u], [1, a], [2, smp], [3, ps], [4, F], [5, words ? words.b : blank], [6, dep]])); const g = Math.ceil(live / 128); c.dispatchWorkgroups(Math.min(g, 65535), Math.ceil(g / 65535));
    if (food) { c.setPipeline(P.feed); c.setBindGroup(0, bind(P.feed, [[0, u], [4, F], [6, dep]])); c.dispatchWorkgroups(Math.ceil(food.n / 64)); }
    c.setPipeline(P.spread); c.setBindGroup(0, bind(P.spread, [[0, u], [1, a], [6, dep], [7, b]])); c.dispatchWorkgroups(...V.map(v => Math.ceil(v / 4))); c.end(); trail.reverse(); dev.queue.submit([enc.finish()]); enc = null;
  }
  function draw(s) {
    if (lost || !view) return; const v = view; G.fill(0, 32, 64); G.set(s.vp, 0); G.set(s.inv, 16); (s.lamps || []).slice(0, 4).forEach((l, i) => { G.set([...l.p, l.a], 32 + i * 4); G.set(l.c, 48 + i * 4); });
    const ling = v.fresh ? 0 : s.linger || 0; v.fresh = false; set(E, ...s.eye); set(E + 4, ...s.right); set(E + 8, ...s.up); set(E + 12, ...(s.ink || [1, 0.9, 0.75])); set(E + 15, words ? s.text : 0); set(E + 16, ...(s.ink2 || [0.2, 0.42, 1])); set(E + 20, v.w, v.h);
    set(E + 33, s.focus, (s.blur === undefined ? 14 : s.blur) * v.h / 900, v.h / 900 * (s.dot || 2.1), (s.gain || 0.34) * (1 - ling) * 300000 / live, s.dim === undefined ? 1 : s.dim, s.fog === undefined ? 1 : s.fog, s.bloom === undefined ? 0.16 : s.bloom, ling, s.expose || 1, s.fade === undefined ? 1 : s.fade, live); set(E + 51, (s.core || 0) * (1 - ling));
    const u = globals(), e = dev.createCommandEncoder(), tr = trail[0].createView(), pass = (to, pipe, list, keep) => { const r = e.beginRenderPass({ colorAttachments: [{ view: to, loadOp: keep ? "load" : "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] }); r.setPipeline(pipe); r.setBindGroup(0, bind(pipe, list)); r.draw(3); r.end(); };
    e.clearBuffer(v.acc); const c = e.beginComputePass(); c.setPipeline(P.splat); c.setBindGroup(0, bind(P.splat, [[0, u], [1, tr], [2, smp], [3, ps], [6, v.acc]])); const g = Math.ceil(live / 128); c.dispatchWorkgroups(Math.min(g, 65535), Math.ceil(g / 65535)); c.end();
    pass(v.fog.v, P.fog, [[0, u], [1, tr], [2, smp], [8, v.fogU]]); pass(v.hdr[1].v, P.gather, [[0, u], [1, v.hdr[0].v], [6, v.acc]]); v.hdr.reverse();
    if (s.core && food) { const r = e.beginRenderPass({ colorAttachments: [{ view: v.hdr[0].v, loadOp: "load", storeOp: "store" }] }); r.setPipeline(P.core); r.setBindGroup(0, bind(P.core, [[0, u], [4, food.b]])); r.draw(4, food.n * (s.mirror ? 2 : 1)); r.end(); }
    let from = v.hdr[0]; v.mips.forEach((m, i) => { pass(m.v, P.down, [[1, from.v], [2, smp], [8, v.dn[i]]]); from = m; }); for (let i = v.mips.length - 2; i >= 0; i--) pass(v.mips[i].v, P.up, [[1, v.mips[i + 1].v], [2, smp], [8, v.un[i]]], true);
    pass(ctx.getCurrentTexture().createView(), P.show, [[0, u], [1, v.hdr[0].v], [2, smp], [3, v.mips[0].v], [4, v.fog.v]]); dev.queue.submit([e.finish()]);
  }
  // nothing is shown until one whole step has run without a complaint; otherwise the page falls back to WebGL2
  resize(64, 64); setTest(); await dev.queue.onSubmittedWorkDone(); await new Promise(r => setTimeout(r, 0)); if (failed) throw new Error(failed);
  function setTest() { step({ now: 0, dt: 1 / 30, text: 0 }); }
  return { kind: "WebGPU", points, free(f) { dev.queue.onSubmittedWorkDone().then(() => f.b.destroy(), () => {}); }, letters, setFood(f) { food = f; },
    shift(f, from, xyz) { const n = xyz.length / 3; for (let i = 0; i < n; i++) { const k = (from + i) * 8; f.A[k] = xyz[i * 3]; f.A[k + 1] = xyz[i * 3 + 1]; f.A[k + 2] = xyz[i * 3 + 2]; } dev.queue.writeBuffer(f.b, from * 32, f.A, from * 8, n * 8); }, step, draw, resize, get dead() { return lost || failed; }, get count() { return live; }, set count(n) { live = Math.max(20000, Math.min(N, Math.round(n))); }, max: N, volume: V, dev };
}
module.exports = { makeGPU };

"use strict";
/* gl.js: the living part, on WebGL2. A slime mold in three dimensions.

   Each particle smells the trail ahead of it, turns towards the strongest, moves, and leaves a little trail of its own.
   Food is laid along the lines the record gives (world.js), so what grows follows the record; everything between is
   the mold finding its own way. The trail is a real volume, kept as slices in one flat texture. */
const PACKET = 0.62;                                                          // how far apart the packets of light are
function makeGL(gl, o) {
  if (!(gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float"))) return null;
  const HALF = gl.HALF_FLOAT, V = o.vol, COLS = Math.ceil(Math.sqrt(V[2] * V[1] / V[0])), ROWS = Math.ceil(V[2] / COLS), AW = V[0] * COLS, AH = V[1] * ROWS, B = o.box;
  const fl = x => Number(x).toFixed(6), COMMON = `#version 300 es
precision highp float;precision highp int;precision highp sampler2D;
const vec3 VOL=vec3(${V.map(fl)});const float COLS=${fl(COLS)};const vec2 ATLAS=vec2(${fl(AW)},${fl(AH)});
const vec3 BMIN=vec3(${B.min.map(fl)}),BSIZE=vec3(${B.size.map(fl)});
uvec3 pcg(uvec3 v){v=v*1664525u+1013904223u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;v^=v>>16u;v.x+=v.y*v.z;v.y+=v.z*v.x;v.z+=v.x*v.y;return v;}
vec3 rnd(uint a,uint b,uint c){return vec3(pcg(uvec3(a,b,c)))/4294967295.0;}
vec3 ball(vec3 r){float z=r.x*2.-1.,a=r.y*6.2831853,s=sqrt(max(0.,1.-z*z));return vec3(cos(a)*s,sin(a)*s,z);}
vec2 cell(vec2 xy,float z){return(xy+vec2(mod(z,COLS),floor(z/COLS))*VOL.xy)/ATLAS;}
`, SAMPLE = `uniform sampler2D uTrail;
vec4 vol(vec3 p){vec3 q=(p-BMIN)/BSIZE*VOL;vec2 xy=clamp(q.xy,vec2(.5),VOL.xy-.5);float z=clamp(q.z-.5,0.,VOL.z-1.),z0=floor(z);
return mix(textureLod(uTrail,cell(xy,z0),0.),textureLod(uTrail,cell(xy,min(z0+1.,VOL.z-1.)),0.),z-z0);}
`;
  const shader = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(x) + "\n" + s.split("\n").map((l, i) => i + 1 + " " + l).slice(0, 60).join("\n")); return x; };
  const program = (v, f, back) => { const p = gl.createProgram(); gl.attachShader(p, shader(gl.VERTEX_SHADER, COMMON + v)); gl.attachShader(p, shader(gl.FRAGMENT_SHADER, COMMON + f)); gl.bindAttribLocation(p, 0, "aP"); gl.bindAttribLocation(p, 1, "aD"); if (back) gl.transformFeedbackVaryings(p, back, gl.INTERLEAVED_ATTRIBS); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(p)); const u = {}; for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) { const a = gl.getActiveUniform(p, i); u[a.name.replace("[0]", "")] = [gl.getUniformLocation(p, a.name), a.type, a.size]; } return { p, u }; };
  const use = (P, vals) => { gl.useProgram(P.p); let unit = 0; for (const k in vals) { const q = P.u[k]; if (!q) continue; const v = vals[k], [loc, type, n] = q; if (type === gl.SAMPLER_2D) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, v); gl.uniform1i(loc, unit++); } else if (type === gl.FLOAT) n > 1 ? gl.uniform1fv(loc, v) : gl.uniform1f(loc, v); else if (type === gl.INT) gl.uniform1i(loc, v); else if (type === gl.UNSIGNED_INT) gl.uniform1ui(loc, v); else if (type === gl.FLOAT_VEC2) gl.uniform2fv(loc, v); else if (type === gl.FLOAT_VEC3) gl.uniform3fv(loc, v); else if (type === gl.FLOAT_VEC4) gl.uniform4fv(loc, v); else if (type === gl.FLOAT_MAT4) gl.uniformMatrix4fv(loc, false, v); } };
  const QUAD = `void main(){vec2 p=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));gl_Position=vec4(p*2.-1.,0,1);}`;

  const FOOD = `uniform sampler2D uFoodA,uFoodB;uniform float uNow,uBeat,uWave,uFlow;uniform int uFoodN;
float alive(vec4 a,vec4 b){float t=uNow-a.w;return t<0.?0.:min(1.,t*2.5+.15)*(1.-smoothstep(b.w-3.,b.w,uNow));}
// a packet of light runs along every thread the way it was laid; a slower wave passes over the threads in the order they were made
float run(vec4 a,vec4 b){float c=.5+.5*cos(6.2831853*(fract(b.z)-uBeat)),w=(a.w-uWave)/5.;return mix(1.,.34+3.6*c*c*c*c*c*c,uFlow)+4.5*exp(-w*w);}
vec3 tint(vec4 b){float q=floor(b.y+.5),r=floor(q/256.);return pow(vec3(r,q-r*256.,floor(b.z))/255.,vec3(2.2));}
`;
  const P = {
    move: program(`layout(location=0)in vec4 aP;layout(location=1)in vec4 aD;out vec4 oP;out vec4 oD;
${SAMPLE}${FOOD}uniform uint uTick;uniform vec4 uTouch;uniform float uShare,uJit,uDt,uSpeed,uSense,uTurn,uText,uTextN,uFlood;uniform sampler2D uText2;
void main(){uint id=uint(gl_VertexID);vec3 p=aP.xyz,d=aD.xyz;float life=aP.w,seed=aD.w;vec3 r=rnd(id,uTick,7u),r2=rnd(id,uTick,19u);
 bool word=uText>.001&&uTextN>.5&&seed<uText;
 if(word){int k=int(fract(seed*7919.13+float(id%4096u)*.000244)*uTextN);vec4 T=texelFetch(uText2,ivec2(k%512,k/512),0);
  vec3 to=T.xyz-p;float q=length(to);vec3 v=d*uSpeed;v=mix(v,to*(2.2+3.4*fract(seed*91.7)),min(1.,uDt*6.));v+=(r-.5)*.02*min(1.,q*3.);float sp=length(v);
  p+=v*uDt*1.6;d=v/max(uSpeed,1e-4);oP=vec4(p,1.+T.w);oD=vec4(d,seed);gl_Position=vec4(0);return;}
 life-=uDt*(.3+.5*seed);bool idle=fract(seed*531.7)>uShare&&seed<=.94;if(aP.w>=1.){life=.08+.34*r.x;d=ball(r2);p+=d*.03*r.y;}
 if(idle&&life<0.){oP=vec4(p,.004);oD=vec4(d,seed);gl_Position=vec4(0);return;}if(length(d)>1.6)d=normalize(d+1e-4);
 if(life<0.||uFlood>r2.z){for(int i=0;i<5;i++){int k=int(rnd(id,uTick,uint(31+i)).x*float(uFoodN));ivec2 c=ivec2(k%256,k/256);vec4 a=texelFetch(uFoodA,c,0),b=texelFetch(uFoodB,c,0);
   float w=alive(a,b);if(w*(.35+b.x)>rnd(id,uTick,uint(61+i)).y*1.6){p=a.xyz+ball(r)*.022*pow(r.z,.33);d=ball(r2);life=.55+.45*r2.z;break;}}
  if(life<0.){if(seed>.94){p=BMIN+BSIZE*r;d=ball(r2);life=.99;}else life=.03*r.x;}}
 vec3 f=normalize(d+vec3(1e-5)),s=normalize(cross(f,abs(f.y)<.9?vec3(0,1,0):vec3(1,0,0))),t=cross(f,s);float ro=r.x*6.2831853,best=vol(p+f*uSense).a*1.04;vec3 go=f;
 for(int i=0;i<3;i++){float a=ro+float(i)*2.0943951;vec3 q=normalize(f*.72+(s*cos(a)+t*sin(a))*.7);float v=vol(p+q*uSense).a;if(v>best){best=v;go=q;}}
 vec3 here=vec3(0);d=normalize(mix(f,go,uTurn)+(ball(r2)*uJit));
 float dens=vol(p).a;p+=d*uSpeed*uDt*(seed>.94?.35:1.)*(.55+.9*fract(seed*37.7));life-=uDt*.5*step(dens,.012)*step(seed,.94);
 vec3 tq=uTouch.xyz-p;float tr=dot(tq,tq),tf=uTouch.w*exp(-tr*9.);if(tf>.003){vec3 tc=cross(vec3(0,1,0),tq)/sqrt(tr+.01);p+=(tc*1.1+tq*1.3)*tf*uDt*(.5+seed);life+=uDt*tf*.4;}
 vec3 lo=BMIN+.02,hi=BMIN+BSIZE-.02;if(any(lessThan(p,lo))||any(greaterThan(p,hi))){p=clamp(p,lo,hi);d=-d;}
 oP=vec4(p,life);oD=vec4(d,seed);gl_Position=vec4(0);}`, `void main(){}`, ["oP", "oD"]),
    spread: program(QUAD, `${SAMPLE}uniform float uKeep,uMix;out vec4 o;
void main(){vec2 g=gl_FragCoord.xy,c=floor(g/VOL.xy);vec2 xy=g-c*VOL.xy;float z=c.x+c.y*COLS;if(z>=VOL.z){o=vec4(0);return;}
#define T(X,Y,Z) texelFetch(uTrail,ivec2(clamp(xy+vec2(X,Y),vec2(.5),VOL.xy-.5)+vec2(mod(clamp(z+float(Z),0.,VOL.z-1.),COLS),floor(clamp(z+float(Z),0.,VOL.z-1.)/COLS))*VOL.xy),0)
vec4 m=T(0,0,0),s=T(1,0,0)+T(-1,0,0)+T(0,1,0)+T(0,-1,0)+T(0,0,1)+T(0,0,-1);o=max(vec4(0),mix(m,s/6.,uMix)*uKeep);}`),
    feed: program(`${FOOD}uniform uint uTick;uniform float uAmt;out vec4 vC;void main(){ivec2 c=ivec2(gl_VertexID%256,gl_VertexID/256);vec4 a=texelFetch(uFoodA,c,0),b=texelFetch(uFoodB,c,0);float w=alive(a,b)*b.x*uAmt*run(a,b);
vec3 q=(a.xyz-BMIN)/BSIZE*VOL+(rnd(uint(gl_VertexID),uTick,3u)-.5);float z=clamp(floor(q.z),0.,VOL.z-1.);vec2 uv=cell(clamp(q.xy,vec2(.5),VOL.xy-.5),z);vC=vec4(tint(b)*w,w);gl_Position=w>0.?vec4(uv*2.-1.,0,1):vec4(9);gl_PointSize=1.;}`, `in vec4 vC;out vec4 o;void main(){o=vC;}`),
    leave: program(`layout(location=0)in vec4 aP;layout(location=1)in vec4 aD;${SAMPLE}uniform uint uTick;uniform float uAmt,uText;out vec4 vC;void main(){vec4 h=vol(aP.xyz);vec3 q=(aP.xyz-BMIN)/BSIZE*VOL+(rnd(uint(gl_VertexID),uTick,5u)-.5);float z=clamp(floor(q.z),0.,VOL.z-1.);
float w=uAmt*step(.1,aP.w)*step(.004,h.a)*step(aD.w,.94)*step(uText,aD.w);vC=vec4(h.rgb/max(h.a,1e-4)*w,w);gl_Position=w>0.?vec4(cell(clamp(q.xy,vec2(.5),VOL.xy-.5),z)*2.-1.,0,1):vec4(9);gl_PointSize=1.;}`, `in vec4 vC;out vec4 o;void main(){o=vC;}`),
    dots: program(`layout(location=0)in vec4 aP;layout(location=1)in vec4 aD;${SAMPLE}uniform mat4 uVP;uniform vec3 uEye;uniform float uFocus,uBlur,uPx,uGain,uText,uTime,uDim;uniform vec3 uInk,uInk2;uniform uint uTick;uniform vec4 uLamp[4];uniform vec3 uLampC[4];out vec4 vC;
void main(){vec3 p=aP.xyz;vec4 h=vol(p);bool word=uText>.001&&aD.w<uText,dust=aD.w>.94;float dist=length(p-uEye);vec3 c=h.rgb/max(h.a,1e-3);float e=min(1.6,.12+pow(h.a,.62)*.62);
 if(dust&&h.a<.05){c=vec3(.34,.28,.62);e=.10;}
 float sat=fract(aD.w*173.3);c=mix(c,vec3(dot(c,vec3(.33))),-.12);if(sat>.996){e*=3.2;c=mix(c,vec3(1),.5);}
 for(int i=0;i<4;i++){vec3 q=uLamp[i].xyz-p;c+=uLampC[i]*uLamp[i].w*.010/(dot(q,q)+.006)*min(1.,h.a*3.+.1);}
 float sp=length(aD.xyz);if(word){c=aP.w>1.5?uInk2:uInk;e=.62+.5*sat;}else e*=uDim;
 float coc=word?0.:abs(dist-uFocus)/dist*uBlur;float s=max(uPx*1.9/dist*(.55+.75*sat*sat+(sat>.996?.6:0.)),1.);if(word)s=min(s,max(1.,uPx*.62));float S=s+coc;e*=min(1.,(s*s)/(S*S)*1.5);
 float fade=smoothstep(0.,.12,aP.w)*smoothstep(.12,.5,dist);vec4 g=uVP*vec4(p,1);gl_Position=g;gl_PointSize=min(S,48.);float small=min(1.,(uPx*1.9/dist)*(uPx*1.9/dist));vC=vec4(c*e*uGain*fade*small,coc/S);}`, `in vec4 vC;out vec4 o;void main(){vec2 q=gl_PointCoord*2.-1.;float r=dot(q,q);if(r>1.)discard;o=vec4(vC.rgb*mix(exp(-2.4*r),.62+.3*smoothstep(.5,1.,r),vC.a),0);}`),
    // the food itself, drawn as a fine bright line inside the glow. `uFlip` draws it upside down under the ground, as a reflection
    core: program(`${FOOD}uniform mat4 uVP;uniform vec3 uEye;uniform float uPx,uGain,uFlip;out vec3 vC;void main(){ivec2 c=ivec2(gl_VertexID%256,gl_VertexID/256);vec4 a=texelFetch(uFoodA,c,0),b=texelFetch(uFoodB,c,0);float w=alive(a,b)*b.x*run(a,b);vec3 p=a.xyz;if(uFlip>0.){if(p.y<.02)w=0.;p.y=-p.y;}float d=length(p-uEye),s=uPx*2.2/d,q=max(1.,s);
vC=tint(b)*min(w,3.)*uGain*min(1.,s*s)*smoothstep(.12,.6,d)*(uFlip>0.?uFlip*exp(p.y*2.2):1.);gl_Position=w>0.?uVP*vec4(p,1):vec4(9);gl_PointSize=min(q,14.);}`, `in vec3 vC;out vec4 o;void main(){vec2 q=gl_PointCoord*2.-1.;o=vec4(vC*exp(-2.*dot(q,q)),0);}`),
    fog: program(QUAD, `${SAMPLE}uniform mat4 uInv;uniform vec3 uEye;uniform vec2 uRes;uniform float uFog,uTime;uniform uint uTick;uniform vec4 uLamp[4];uniform vec3 uLampC[4];out vec4 o;
void main(){vec2 n=gl_FragCoord.xy/uRes*2.-1.;vec4 a=uInv*vec4(n,1,1);vec3 d=normalize(a.xyz/a.w-uEye),lo=(BMIN-uEye)/d,hi=(BMIN+BSIZE-uEye)/d,mn=min(lo,hi),mx=max(lo,hi);float t0=max(.02,max(mn.x,max(mn.y,mn.z))),t1=min(mx.x,min(mx.y,mx.z));vec3 c=vec3(0);float T=1.;
 if(t1>t0){const int N=${o.steps || 36};float st=(t1-t0)/float(N),j=rnd(uint(gl_FragCoord.x),uint(gl_FragCoord.y),uTick).x;
  for(int i=0;i<N;i++){vec3 p=uEye+d*(t0+(float(i)+j)*st);vec4 h=vol(p);float s=min(h.a,1.4);vec3 e=h.rgb/max(h.a,1e-3)*s*s*1.5;
   for(int k=0;k<4;k++){vec3 q=uLamp[k].xyz-p;float r2=dot(q,q);e+=uLampC[k]*uLamp[k].w*(.006/(r2+.004))*(.03+s*1.1);}
   c+=e*T*st;T*=exp(-s*st*2.6);}}
 for(int k=0;k<4;k++){vec3 q=uLamp[k].xyz-uEye;float b=dot(q,d),r2=dot(q,q)-b*b;if(b>0.)c+=uLampC[k]*uLamp[k].w*(.00022/(r2+.00016)+.0016/(r2+.012))*T;}
 o=vec4(c*uFog,T);}`),
    black: program(QUAD, `out vec4 o;void main(){o=vec4(0);}`),
    down: program(QUAD, `uniform sampler2D uT;uniform vec2 uPix;uniform float uKnee;out vec4 o;void main(){vec2 u=gl_FragCoord.xy*uPix*2.;vec3 c=vec3(0);
c+=textureLod(uT,u+uPix*vec2(-1,-1),0.).rgb+textureLod(uT,u+uPix*vec2(1,-1),0.).rgb+textureLod(uT,u+uPix*vec2(-1,1),0.).rgb+textureLod(uT,u+uPix*vec2(1,1),0.).rgb;c*=.25;if(uKnee>0.){float m=max(c.r,max(c.g,c.b));c*=min(1.,uKnee/max(m,1e-3));}o=vec4(c,1);}`),
    up: program(QUAD, `uniform sampler2D uT;uniform vec2 uPix,uRes;uniform float uAmt;out vec4 o;void main(){vec2 u=gl_FragCoord.xy/uRes;vec3 c=textureLod(uT,u,0.).rgb*4.;
c+=(textureLod(uT,u+uPix*vec2(-1,0),0.).rgb+textureLod(uT,u+uPix*vec2(1,0),0.).rgb+textureLod(uT,u+uPix*vec2(0,-1),0.).rgb+textureLod(uT,u+uPix*vec2(0,1),0.).rgb)*2.;
c+=textureLod(uT,u+uPix*vec2(-1,-1),0.).rgb+textureLod(uT,u+uPix*vec2(1,-1),0.).rgb+textureLod(uT,u+uPix*vec2(-1,1),0.).rgb+textureLod(uT,u+uPix*vec2(1,1),0.).rgb;o=vec4(c/16.*uAmt,0);}`),
    show: program(QUAD, `uniform sampler2D uT,uBloom,uFogT;uniform vec2 uRes;uniform float uTime,uBloomAmt,uExpose,uFade,uCenter;uniform uint uTick;out vec4 o;
vec3 film(vec3 x){x*=.72;return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
void main(){vec2 u=gl_FragCoord.xy/uRes,q=u-.5;float r=dot(q,q);vec2 sh=q*r*.010;vec3 c=vec3(textureLod(uT,u-sh,0.).r,textureLod(uT,u,0.).g,textureLod(uT,u+sh,0.).b);c+=textureLod(uFogT,u,0.).rgb+textureLod(uBloom,u,0.).rgb*uBloomAmt;
 vec3 back=mix(vec3(.0042,.0026,.0062),vec3(.0012,.0008,.0028),smoothstep(0.,.45,r));c=c*uExpose+back;c*=1.-r*.55;c=mix(vec3(dot(c,vec3(.25,.6,.15))),c,1.06);float mx=max(c.r,max(c.g,c.b))+1e-5;c=mix(film(c),c*(film(vec3(mx)).r/mx),.8);c=pow(c,vec3(1./2.2));float n=rnd(uint(gl_FragCoord.x),uint(gl_FragCoord.y),uTick).x-.5;c+=n*.022*(1.-c);o=vec4(c*uFade,1);}`)
  };

  const tex = (w, h, inner, fmt, type, filter, data) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, fmt, type, data || null); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, filter); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t; };
  const target = (w, h) => { const t = tex(w, h, gl.RGBA16F, gl.RGBA, HALF, gl.LINEAR), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE; gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); return { t, f, w, h, ok, free() { gl.deleteTexture(t); gl.deleteFramebuffer(f); } }; };
  let trail = [target(AW, AH), target(AW, AH)]; if (!trail[0].ok) return null;
  const N = o.count, init = new Float32Array(N * 8); for (let i = 0; i < N; i++) { init[i * 8] = B.min[0] + Math.random() * B.size[0]; init[i * 8 + 1] = B.min[1] + Math.random() * B.size[1]; init[i * 8 + 2] = B.min[2] + Math.random() * B.size[2]; init[i * 8 + 3] = Math.random() * 0.5; init[i * 8 + 4] = Math.random() - 0.5; init[i * 8 + 5] = Math.random() - 0.5; init[i * 8 + 6] = Math.random() - 0.5; init[i * 8 + 7] = Math.random(); }
  const buf = [0, 1].map(i => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, i ? init.byteLength : init, gl.DYNAMIC_COPY); return b; });
  const vao = buf.map(b => { const v = gl.createVertexArray(); gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b); for (let i = 0; i < 2; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 4, gl.FLOAT, false, 32, i * 16); } return v; }), none = gl.createVertexArray(), tf = gl.createTransformFeedback();
  gl.bindVertexArray(null); gl.bindBuffer(gl.ARRAY_BUFFER, null);
  let at = null, live = N, cur = 0, tick = 1, food = null, words = null, view = null;
  const blank = tex(1, 1, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST, new Float32Array(4));

  const tri = () => { gl.bindVertexArray(none); gl.drawArrays(gl.TRIANGLES, 0, 3); }, onto = t => { gl.bindFramebuffer(gl.FRAMEBUFFER, t ? t.f : null); if (t) gl.viewport(0, 0, t.w, t.h); };
  function resize(w, h) { if (view && view.w === w && view.h === h) return; if (view) [view.hdr, view.fog, ...view.mips].forEach(x => x.free()); const mips = []; let a = w, b = h; for (let i = 0; i < 6 && Math.min(a, b) > 12; i++) { a = Math.ceil(a / 2); b = Math.ceil(b / 2); mips.push(target(a, b)); } const k = o.fogScale || 0.25; view = { w, h, hdr: target(w, h), fog: target(Math.ceil(w * k), Math.ceil(h * k)), mips, fresh: true }; }
  const pack = c => c.map(v => Math.round(255 * Math.pow(Math.max(0, Math.min(1, v)), 1 / 2.2)));
  function points(list) { const n = list.length, h = Math.max(1, Math.ceil(n / 256)), A = new Float32Array(256 * h * 4), C = new Float32Array(256 * h * 4); list.forEach((q, i) => { A.set([q.x, q.y, q.z, q.born], i * 4); const c = pack(q.c); const f = (q.s || 0) / PACKET; C.set([q.w, c[0] * 256 + c[1], c[2] + Math.min(0.99, f - Math.floor(f)), q.dies], i * 4); }); return { n, A, a: tex(256, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST, A), b: tex(256, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST, C) }; }
  function letters(xyz, kind) { if (words) gl.deleteTexture(words.t); const n = Math.floor(xyz.length / 3), h = Math.max(1, Math.ceil(n / 512)), A = new Float32Array(512 * h * 4); for (let i = 0; i < n; i++) { A[i * 4] = xyz[i * 3]; A[i * 4 + 1] = xyz[i * 3 + 1]; A[i * 4 + 2] = xyz[i * 3 + 2]; A[i * 4 + 3] = kind ? kind[i] : 0; } words = n ? { n, t: tex(512, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST, A) } : null; }

  function step(s) {
    tick++; gl.disable(gl.BLEND); const k = s.dt * 30;
    const F = food || { n: 0, a: blank, b: blank }, base = { uTrail: trail[0].t, uFoodA: F.a, uFoodB: F.b, uNow: s.now, uBeat: s.beat || 0, uWave: s.wave === undefined ? -99 : s.wave, uFlow: s.flow === undefined ? 1 : s.flow, uFoodN: F.n, uTick: tick, uDt: s.dt, uText: words ? s.text : 0 };
    at = base; onto(trail[1]); use(P.move, { ...base, uJit: (s.jit || 0.16) * Math.sqrt(k), uSpeed: s.speed || 0.34, uSense: s.sense || 0.045, uTurn: 1 - Math.pow(0.45, k), uTextN: words ? words.n : 0, uText2: words ? words.t : blank, uFlood: s.flood || 0, uShare: s.share === undefined ? 1 : s.share, uTouch: s.touch || [0, 0, 0, 0] });
    gl.bindVertexArray(vao[cur]); gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, tf); gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, buf[1 - cur]); gl.enable(gl.RASTERIZER_DISCARD); gl.beginTransformFeedback(gl.POINTS); gl.drawArrays(gl.POINTS, 0, live); gl.endTransformFeedback(); gl.disable(gl.RASTERIZER_DISCARD); gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null); gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null); cur = 1 - cur;
    onto(trail[1]); use(P.spread, { uTrail: trail[0].t, uKeep: Math.pow(s.keep || 0.9, k), uMix: (s.mix === undefined ? 0.3 : s.mix) * k }); tri();
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    if (F.n) { use(P.feed, { ...base, uAmt: (s.feed || 0.05) * k }); gl.bindVertexArray(none); gl.drawArrays(gl.POINTS, 0, F.n); }
    use(P.leave, { ...base, uAmt: (s.slime || 0.0006) * k * 300000 / live }); gl.bindVertexArray(vao[cur]); gl.drawArrays(gl.POINTS, 0, live);
    trail.reverse();
  }
  function draw(s) {
    const v = view, lamps = new Float32Array(16), lampC = new Float32Array(12); (s.lamps || []).slice(0, 4).forEach((l, i) => { lamps.set([...l.p, l.a], i * 4); lampC.set(l.c, i * 3); });
    const eye = s.eye, L = { uLamp: lamps, uLampC: lampC, uTrail: trail[0].t, uEye: eye, uTick: tick, uTime: s.time };
    gl.disable(gl.BLEND); onto(v.fog); use(P.fog, { ...L, uInv: s.inv, uRes: [v.fog.w, v.fog.h], uFog: s.fog === undefined ? 1 : s.fog }); tri();
    const ling = s.linger || 0; onto(v.hdr); gl.enable(gl.BLEND); if (ling && !v.fresh) { gl.blendColor(ling, ling, ling, ling); gl.blendFunc(gl.ZERO, gl.CONSTANT_COLOR); use(P.black, {}); tri(); } else { gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); } v.fresh = false; gl.blendFunc(gl.ONE, gl.ONE);
    use(P.dots, { ...L, uVP: s.vp, uFocus: s.focus, uBlur: (s.blur === undefined ? 14 : s.blur) * v.h / 900, uPx: v.h / 900 * (s.dot || 2.1), uGain: (s.gain || 0.34) * (1 - ling) * 300000 / live, uText: words ? s.text : 0, uInk: s.ink || [1, 0.9, 0.75], uInk2: s.ink2 || [0.2, 0.42, 1], uDim: s.dim === undefined ? 1 : s.dim }); gl.bindVertexArray(vao[cur]); gl.drawArrays(gl.POINTS, 0, live);
    if (s.core && food && at) for (const flip of s.mirror ? [0, s.mirror] : [0]) { use(P.core, { ...at, uVP: s.vp, uEye: eye, uPx: v.h / 900 * (s.dot || 2.1), uGain: s.core * (1 - ling), uFlip: flip }); gl.bindVertexArray(none); gl.drawArrays(gl.POINTS, 0, food.n); }
    gl.disable(gl.BLEND); let from = v.hdr; v.mips.forEach((m, i) => { onto(m); use(P.down, { uT: from.t, uPix: [1 / from.w, 1 / from.h], uKnee: i ? 0 : 6 }); tri(); from = m; });
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); for (let i = v.mips.length - 1; i > 0; i--) { const a = v.mips[i], b = v.mips[i - 1]; onto(b); use(P.up, { uT: a.t, uPix: [1 / a.w, 1 / a.h], uRes: [b.w, b.h], uAmt: 0.85 }); tri(); }
    gl.disable(gl.BLEND); onto(null); gl.viewport(0, 0, v.w, v.h); use(P.show, { uT: v.hdr.t, uBloom: v.mips[0].t, uFogT: v.fog.t, uRes: [v.w, v.h], uTime: s.time, uTick: tick, uBloomAmt: s.bloom === undefined ? 0.16 : s.bloom, uExpose: s.expose || 1, uFade: s.fade === undefined ? 1 : s.fade }); tri();
  }
  return { kind: "WebGL2", points, free(f) { gl.deleteTexture(f.a); gl.deleteTexture(f.b); }, letters, setFood(f) { food = f; },
    // new places [x y z] for the points from `from` on; `from` has to be the start of a row (a multiple of 256)
    shift(f, from, xyz) { const n = xyz.length / 3, rows = Math.ceil(n / 256), A = f.A.subarray(from * 4, (from + rows * 256) * 4); for (let i = 0; i < n; i++) { A[i * 4] = xyz[i * 3]; A[i * 4 + 1] = xyz[i * 3 + 1]; A[i * 4 + 2] = xyz[i * 3 + 2]; } gl.bindTexture(gl.TEXTURE_2D, f.a); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, from / 256, 256, rows, gl.RGBA, gl.FLOAT, A); },
    step, draw, resize, get count() { return live; }, set count(n) { live = Math.max(20000, Math.min(N, Math.round(n))); }, max: N, volume: V };
}
module.exports = { makeGL };

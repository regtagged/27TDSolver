/**
 * Solves the bets after the second draw, the last draw and the last bets together, on the graphics
 * card, with every card each side has held. The same method as draw.js, which does only the last
 * draw: each side is a sample of actual hands with their discards, each may stand pat or draw one or
 * two and catches a few sampled hands, and what a line is worth against the other side comes from
 * slices by strength with how much of each has held each of the 52 cards. Each of the nine ways the
 * first round can be called has a last draw of its own. gpu/turn.cpp is the same thing for a CPU.
 * Where the pot is split each half has slices of its own, by its own hand, and pays half.
 *
 * It learns by CFR+ from the stored strategy, averages weighted by the square of the pass.
 */
import { DRAWS } from './draw.js';

const NO = -99; const G = 200; const ORDER = [0, 1, 2, 6, 3, 7, 4, 8, 5, 9];
const pop = (x) => { let n = 0; for (; x; x &= x - 1) n += 1; return n; };

/** A device with room for this, or null where there is none. */
export async function device() {
  try {
    const a = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: 'high-performance' }); if (!a) return null; const l = a.limits;
    if (l.maxStorageBufferBindingSize < 5e8 || l.maxStorageBuffersPerShaderStage < 10) return null;
    const dev = await a.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize, maxStorageBuffersPerShaderStage: l.maxStorageBuffersPerShaderStage } });
    dev.slow = await slow(dev); return dev;
  } catch { return null; }
}

/**
 * Whether this is a small chip that draws the screen as well, such as the graphics built into a processor. While one job runs there nothing on the
 * screen moves, and a count hand against hand is a job of 1 to 12 s. So such a chip gets its work in slices (Turn.slices), and the processor
 * gives the first answer (engine.js). Goes by the best of a few tries at a fixed sum, so that something else running does not decide it: about
 * 30 ms on Intel's UHD 770, 2 or 3 on a 3070.
 */
const SLOW = 12;
async function slow(dev) {
  const out = dev.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
  const pipe = await dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code: '@group(0) @binding(0) var<storage,read_write> o:vec4f;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { var x=vec4f(f32(id.x))*1e-6; let y=x.yzwx+0.5; for (var i=0u;i<16384u;i++) { x=fma(x,y,x.wxyz*0.25); } if (x.x==7.123) { o=x; } }' }), entryPoint: 'main' } });
  const group = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }] }); let best = Infinity;
  for (let i = 0; i < 5 && best > SLOW; i += 1) { const e = dev.createCommandEncoder(); const p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, group); p.dispatchWorkgroups(1024); p.end(); const from = performance.now(); dev.queue.submit([e.finish()]); await dev.queue.onSubmittedWorkDone(); best = Math.min(best, performance.now() - from); }
  out.destroy(); return best > SLOW;
}

/** The betting tree as WGSL constants. Ends 0 to 16 are ways a round can end; 17 stands for getting to it at all. */
function shape(tree) {
  const { who, next, foldPay, linePay } = tree; const ends = []; const mine = [0, 0]; const row = who.map((q) => { const r = mine[q]; mine[q] += 1; return r; });
  for (let nd = 0; nd < 10; nd += 1) for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x < 0 && x !== NO) ends.push({ nd, a, line: x === -1 ? -1 : -x - 2 }); }
  const at = (nd, a) => ends.findIndex((e) => e.nd === nd && e.a === a);
  const list = (t, x) => `array<${t},${x.length}>(${x.join(',')})`; const f = (x) => (Number.isInteger(x) ? `${x}.0` : String(x));
  return { ends, row, wgsl: `
const WHO=${list('u32', who.map((x) => `${x}u`))}; const ROW=${list('u32', row.map((x) => `${x}u`))}; const ORD=${list('u32', ORDER.map((x) => `${x}u`))};
const NEXT=${list('i32', next.flatMap((x, nd) => x.map((y, a) => (y === NO ? -99 : y >= 0 ? y : 100 + at(nd, a)))))};
const ENODE=${list('u32', ends.map((e) => `${e.nd}u`))}; const ELINE=${list('i32', ends.map((e) => e.line))};
const EPAY=${list('f32', ends.map((e) => f(e.line < 0 ? foldPay[e.nd] : linePay[e.line])))};` };
}

// The numbers of the spot (n: hands and catches of each side, f: fair() and after those what is in at the start, lc: in after each line, b: where
// each cell's catches start) come with the uniforms, so that a shader is made once and does for every solve after it.
const HEAD = (tree, d) => `
struct P { me:u32, iw:f32, srcMe:u32, srcOpp:u32, act:u32, lo:u32, hi:u32, warm:f32, some:u32, phase:u32, x0:u32, x1:u32, n:vec4u, f:array<vec4f,3>, lc:array<vec4f,3>, b:array<vec4u,5> };
@group(0) @binding(0) var<uniform> u:P;
const E=17u; const S=201u; const LN=${d.lines}u; const SP=${d.split ? 1 : 0}u;
${tree}
// Where the table for cell x keeps slice s: every end together for each card, which is how they are read.
fn T0(x:u32,s:u32)->u32 { return (x*S+s)*954u; }
fn first(q:u32,c:u32)->u32 { let i=q*10u+c; return u.b[i>>2u][i&3u]; }
fn cellOf(q:u32,g:u32)->u32 { var c=0u; loop { if (g<first(q,c+1u)) { return c; } c++; } return 8u; }
// With u.some set only about that many of the other side's catches in each cell stand for all of them, evenly spread over strength: every how many.
fn gap(q:u32,c:u32)->u32 { if (u.some==0u) { return 1u; } return max(1u,(first(q,c+1u)-first(q,c))/u.some); }
// Lines left out of this pass: hardly anyone comes there. x1 says which slice this is, and is 0 but on a slow card; gpu/card.cu never gets slices:
// from its lowest bit 16 for the group it starts at, 8 for which part of the other side is counted, 8 for how many parts there are.
fn skip(l:u32)->bool { return ((u.x0>>l)&1u)==1u; }
fn start()->u32 { return (u.x1&0xffffu)*64u; }
`;
const B = (i, name, type = 'f32', w = 'read') => `@group(0) @binding(${i}) var<storage,${w}> ${name}:array<${type}>;\n`;
// Chances from regrets or sums, one node.
const RM = `fn norm3(x:vec3f, nd:u32)->vec3f { let z=x.x+x.y+x.z; if (z>0.0) { return x/z; } let ok=vec3f(select(0.0,1.0,NEXT[nd*3u]!=-99),select(0.0,1.0,NEXT[nd*3u+1u]!=-99),select(0.0,1.0,NEXT[nd*3u+2u]!=-99)); return ok/(ok.x+ok.y+ok.z); }\n`;

// Each step: what it binds, and its body. "A" is the side learning, "B" the other; q is 0 or 1.
const STEPS = {
  // How often each hand gets to each line by its own choices, and to each fold.
  top: { bind: ['tregA', 'tsumA', 'tregB', 'tsumB', 'inA:w', 'inB:w', 'foldB:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=id.y; let h=id.x; if (h>=u.n[q]) { return; } let isMe=q==u.me; var r:array<f32,10>;
 r[0]=select(select(0.0,1.0/f32(u.hi-u.lo),h>=u.lo&&h<u.hi),1.0,isMe); var line:array<f32,9>; var fold:array<f32,8>; var fi=0u;
 for (var o=0u;o<10u;o++) { let nd=ORD[o]; let own=WHO[nd]==q; var p=vec3f(1.0); if (own) { let at=(h*5u+ROW[nd])*3u; var x:vec3f; if (isMe) { if (u.srcMe==0u) { x=vec3f(tregA[at],tregA[at+1u],tregA[at+2u]); } else { x=vec3f(tsumA[at],tsumA[at+1u],tsumA[at+2u]); } } else { if (u.srcOpp==0u) { x=vec3f(tregB[at],tregB[at+1u],tregB[at+2u]); } else { x=vec3f(tsumB[at],tsumB[at+1u],tsumB[at+2u]); } } p=norm3(x,nd); }
  for (var a=0u;a<3u;a++) { let t=NEXT[nd*3u+a]; if (t==-99) { continue; } let y=r[nd]*p[a]; if (t<100) { r[t]=y; } else { let e=u32(t-100); if (ELINE[e]>=0) { line[ELINE[e]]=y; } else if (!isMe) { foldB[e*u.n[q]+h]=y; } } } }
 for (var l=0u;l<9u;l++) { if (isMe) { inA[l*u.n[q]+h]=line[l]; } else { inB[l*u.n[q]+h]=line[l]; } } }` },
  // The same where the last draw is all there is.
  flat: { bind: ['inA:w', 'inB:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=id.y; let h=id.x; if (h>=u.n[q]) { return; } if (q==u.me) { inA[h]=1.0; } else { inB[h]=select(0.0,1.0/f32(u.hi-u.lo),h>=u.lo&&h<u.hi); } }` },
  topFold: { bind: ['foldB', 'maskB:u', 'part:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=1u-u.me; let e=id.y; let at=(e*256u+id.x)*53u; var t:array<f32,53>; if (ELINE[e]<0) { for (var h=u.lo+id.x;h<u.hi;h+=256u) { let y=foldB[e*u.n[q]+h]; if (y<=0.0) { continue; } t[52]+=y; for (var w=0u;w<2u;w++) { var x=maskB[h*2u+w]; loop { if (x==0u) { break; } t[w*26u+countTrailingZeros(x)]+=y; x&=x-1u; } } } } for (var c=0u;c<53u;c++) { part[at+c]=t[c]; } }` },
  foldSum: { bind: ['part', 'tfold:w'], code: `
@compute @workgroup_size(53) fn main(@builtin(global_invocation_id) id:vec3u) { if (u.me>1u) { return; } var z=0.0; for (var i=0u;i<256u;i++) { z+=part[(id.y*256u+i)*53u+id.x]; } tfold[id.y*53u+id.x]=z; }` },
  // The chance of each draw.
  drawP: { bind: ['dregA', 'dsumA', 'dregB', 'dsumB', 'dpA:w', 'dpB:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=id.y; let i=id.x; if (i>=u.n[q]*3u) { return; } let isMe=q==u.me; for (var l=0u;l<LN;l++) { let at=(l*u.n[q]*3u+i)*3u; var x:vec3f; if (isMe) { if (u.srcMe==0u) { x=vec3f(dregA[at],dregA[at+1u],dregA[at+2u]); } else { x=vec3f(dsumA[at],dsumA[at+1u],dsumA[at+2u]); } } else { if (u.srcOpp==0u) { x=vec3f(dregB[at],dregB[at+1u],dregB[at+2u]); } else { x=vec3f(dsumB[at],dsumB[at+1u],dsumB[at+2u]); } }
  let z=x.x+x.y+x.z; if (z>0.0) { x=x/z; } else { x=vec3f(1.0/3.0); } for (var k=0u;k<3u;k++) { if (isMe) { dpA[at+k]=x[k]; } else { dpB[at+k]=x[k]; } } } }` },
  // How often the other side's catches get to each end of the last round, from their choices.
  reach: { bind: ['catB:u4', 'inB', 'dpB', 'regB', 'sumB', 'y:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=1u-u.me; let l=id.y; let g=id.x+start()+id.z*4194240u; if (g>=u.n[2u+q]||skip(l)) { return; } let c=cellOf(q,g); let k=select(c/3u,c%3u,q==1u); let nd0=select(0u,c/3u,q==1u); let ct=catB[g]; let h=ct.x&0xffffffu; let many=f32(ct.x>>24u); let o=(l*u.n[2u+q]+g)*18u;
 var w=0.0; let few=gap(q,c); if (h>=u.lo&&h<u.hi&&(g-first(q,c))%few==u.phase%few) { w=f32(few)*u.f[c>>2u][c&3u]*inB[l*u.n[q]+h]*dpB[((l*u.n[q]+h)*3u+nd0)*3u+k]/many; } if (w<=0.0) { for (var e=0u;e<18u;e++) { y[o+e]=0.0; } return; }
 var r:array<f32,10>; r[0]=w; y[o+17u]=w; for (var i=0u;i<10u;i++) { let nd=ORD[i]; var p=vec3f(1.0); if (WHO[nd]==q) { let at=((l*u.n[2u+q]+g)*5u+ROW[nd])*3u; var x:vec3f; if (u.srcOpp==0u) { x=vec3f(regB[at],regB[at+1u],regB[at+2u]); } else { x=vec3f(sumB[at],sumB[at+1u],sumB[at+2u]); } p=norm3(x,nd); }
  for (var a=0u;a<3u;a++) { let t=NEXT[nd*3u+a]; if (t==-99) { continue; } let v=r[nd]*p[a]; if (t<100) { r[t]=v; } else { y[o+u32(t-100)]=v; } } } }` },
  // Those, by slice of strength and card held.
  tab: { bind: ['catB:u4', 'soffB:u', 'y', 't:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=1u-u.me; let e=id.x%18u; let s=id.x/18u; let l=id.z%LN; let part=id.z/LN; if (s>=200u||skip(l)) { return; } let c=id.y; var x:array<f32,53>; let k=select(c/3u,c%3u,q==1u); let o=k*201u+s+SP*603u*(1u+part); let b=first(q,c); for (var j=soffB[o];j<soffB[o+1u];j++) { var g=b+j; if (SP==1u) { g=b+soffB[j]; } let v=y[(l*u.n[2u+q]+g)*18u+e]; if (v<=0.0) { continue; } x[52]+=v; for (var w=0u;w<2u;w++) { var m=catB[g][1u+w]; loop { if (m==0u) { break; } x[w*26u+countTrailingZeros(m)]+=v; m&=m-1u; } } }
 let at=T0(id.z*9u+c,s+1u)+e; for (var i=0u;i<53u;i++) { t[at+i*18u]=x[i]; } }` },
  prefix: { bind: ['t:w'], code: `
@compute @workgroup_size(53) fn main(@builtin(global_invocation_id) id:vec3u) { if (u.me>1u||skip(id.z%LN)) { return; } let at=T0(id.z*9u+id.y/18u,0u)+id.x*18u+id.y%18u; var z=0.0; t[at]=0.0; for (var s=1u;s<S;s++) { z+=t[at+s*954u]; t[at+s*954u]=z; } }` },
  // Regrets to start from: the stored chances, as many bb of them as the other side comes here.
  warm: { bind: ['t', 'regA:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let g=id.x+start()+id.z*4194240u; let l=id.y; if (g>=u.n[2u+q]) { return; } let c=cellOf(q,g); for (var nd=0u;nd<10u;nd++) { if (WHO[nd]!=q) { continue; } var e=17u; for (var a=0u;a<3u;a++) { let n=NEXT[nd*3u+a]; if (n>=100) { e=u32(n-100); } } let m=t[T0(l*9u+c,200u)+936u+e]/u.f[c>>2u][c&3u]; let at=((l*u.n[2u+q]+g)*5u+ROW[nd])*3u; for (var a=0u;a<3u;a++) { regA[at+a]*=u.warm*max(m,0.01); } } }` },
  // What each of my catches wins, learning from it.
  value: { bind: ['catA:u4', 't', 'inA', 'dpA', 'regA:w', 'sumA:w', 'v:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let l=id.y; let g=id.x+start()+id.z*4194240u; if (g>=u.n[2u+q]||skip(l)) { return; } let c=cellOf(q,g); let k=select(c/3u,c%3u,q==1u); let nd0=select(0u,c/3u,q==1u); let other=select(c%3u,c/3u,q==1u); let ct=catA[g]; let h=ct.x&0xffffffu;
 var cards:array<u32,20>; var nc=0u; for (var w=0u;w<2u;w++) { var m=ct[1u+w]; loop { if (m==0u) { break; } cards[nc]=w*26u+countTrailingZeros(m); nc++; m&=m-1u; } }
 let pot=u.lc[l>>2u][l&3u]; var val:array<f32,17>;
 for (var part=0u;part<=SP;part++) { var cuts=ct.w; if (part==1u) { cuts=catA[u.n[2u+q]+g].x; } let sl=(cuts>>(8u*other))&255u; let last=T0((part*LN+l)*9u+c,200u); let lo=T0((part*LN+l)*9u+c,sl); let hi=lo+954u; var win:array<f32,17>; var lose:array<f32,17>; var iw:array<f32,17>; var il:array<f32,17>;
 for (var e=0u;e<17u;e++) { let all=t[last+936u+e]; if (ELINE[e]<0) { if (part==1u) { continue; } win[e]=all; iw[e]=select(0.0,1.0/all,all>1e-12); if (all<=1e-12) { win[e]=0.0; } continue; } let eps=max(all*2e-6,1e-12); let x=t[lo+936u+e]; let y=all-t[hi+936u+e]; if (x>eps) { lose[e]=x; il[e]=1.0/x; } if (y>eps) { win[e]=y; iw[e]=1.0/y; } }
 for (var i=0u;i<nc;i++) { let x=cards[i]*18u; for (var e=0u;e<17u;e++) { let z=t[last+x+e]; if (ELINE[e]<0) { win[e]*=max(0.0,1.0-z*iw[e]); } else { lose[e]*=max(0.0,1.0-t[lo+x+e]*il[e]); win[e]*=max(0.0,1.0-(z-t[hi+x+e])*iw[e]); } } }
 for (var e=0u;e<17u;e++) { var pay=pot+2.0*EPAY[e]; if (SP==1u&&ELINE[e]>=0) { pay*=0.5; } val[e]+=select(pay,-pay,ELINE[e]<0&&WHO[ENODE[e]]==q)*(win[e]-lose[e]); } }
 let base=(l*u.n[2u+q]+g)*15u; var p:array<vec3f,10>; var r:array<f32,10>; r[0]=max(inA[l*u.n[q]+h]*dpA[((l*u.n[q]+h)*3u+nd0)*3u+k],1e-4);
 for (var i=0u;i<10u;i++) { let nd=ORD[i]; let my=WHO[nd]==q; p[nd]=vec3f(1.0); if (my) { let at=base+ROW[nd]*3u; var x:vec3f; if (u.srcMe==0u) { x=vec3f(regA[at],regA[at+1u],regA[at+2u]); } else { x=vec3f(sumA[at],sumA[at+1u],sumA[at+2u]); } p[nd]=norm3(x,nd); if (u.act==1u) { for (var a=0u;a<3u;a++) { sumA[at+a]+=u.iw*max(r[nd],1e-6)*p[nd][a]; } } } for (var a=0u;a<3u;a++) { let n=NEXT[nd*3u+a]; if (n>=0&&n<100) { r[n]=r[nd]*p[nd][a]; } } }
 var w:array<f32,10>; for (var i=10u;i>0u;i--) { let nd=ORD[i-1u]; let my=WHO[nd]==q; var x=vec3f(0.0); var ok=vec3<bool>(); for (var a=0u;a<3u;a++) { let n=NEXT[nd*3u+a]; if (n==-99) { continue; } ok[a]=true; if (n<100) { x[a]=w[n]; } else { x[a]=val[n-100]; } } var z=dot(p[nd],x);
  if (my&&u.act==1u) { let at=base+ROW[nd]*3u; for (var a=0u;a<3u;a++) { if (ok[a]) { regA[at+a]=max(0.0,regA[at+a]+x[a]-z); } } }
  if (my&&u.act==2u) { var b=3u; for (var a=0u;a<3u;a++) { if (ok[a]&&(b==3u||x[a]>x[b])) { b=a; } } let at=base+ROW[nd]*3u; for (var a=0u;a<3u;a++) { regA[at+a]=select(0.0,1.0,a==b); } z=x[b]; } w[nd]=z; }
 v[l*u.n[2u+q]+g]=w[0]; }` },
  // What each way the last bets can end wins, counted hand against hand. The products above get blockers wrong by enough
  // to cost about 1.4 bb/100 in 2-7. When not learning, only hands past the ones dealt to the other side are counted: those are the ones being scored (gpu/late.mjs). valueX is value with that put in: warm 1 takes the counts and keeps how far the products are off, warm 0 adds that. With warm 2, for a sample, valueX goes first and neither plays on it: iw is how much of the difference is this sample's, the rest what was kept.
  exact: { bind: ['catA:u4', 'catB:u4', 'rankA:u', 'rankB:u', 'y', 'offA:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let l=id.y; let g=id.x+start()+id.z*4194240u; if (g>=u.n[2u+q]||skip(l)) { return; } if (u.act!=1u && (catA[g].x&0xffffffu)<u.hi) { return; } let c=cellOf(q,g); let a=catA[g].y; let b=catA[g].z; let st=rankA[g]; var st2=0u; if (SP==1u) { st2=rankA[u.n[2u+q]+g]; } let n=first(1u-q,c+1u); var x:array<f32,17>;
 let few=gap(1u-q,c); let part=(u.x1>>16u)&255u; let hop=few*max(1u,u.x1>>24u); for (var j=first(1u-q,c)+u.phase%few+few*part;j<n;j+=hop) { if (((catB[j].y&a)|(catB[j].z&b))!=0u) { continue; } let o=(l*u.n[2u+1u-q]+j)*18u; if (y[o+17u]<=0.0) { continue; } let s=rankB[j]; var w=select(select(0.0,-1.0,s<st),1.0,s>st); if (SP==1u) { let s2=rankB[u.n[2u+1u-q]+j]; w=0.5*(w+select(select(0.0,-1.0,s2<st2),1.0,s2>st2)); } for (var e=0u;e<17u;e++) { x[e]+=y[o+e]*select(1.0,w,ELINE[e]>=0); } }
 for (var e=0u;e<17u;e++) { let pay=u.lc[l>>2u][l&3u]+2.0*EPAY[e]; let z=select(pay,-pay,ELINE[e]<0&&WHO[ENODE[e]]==q)*x[e]; let i=(l*u.n[2u+q]+g)*17u+e; if (u.warm>1.0) { offA[i]+=u.iw*z; } else if (part>0u) { offA[i]+=z; } else { offA[i]=z; } } }` },
  // The mean of those in each slice, then what each hand's draw is worth: by strength over all it can catch, put right by the sampled ones.
  mean: { bind: ['soffA:u', 'v', 'm:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let s=id.x; if (s>=200u||skip(id.z)) { return; } let c=id.y; let l=id.z; let k=select(c/3u,c%3u,q==1u); let o=k*201u+s; let a=soffA[o]; let b=soffA[o+1u]; var z=0.0; for (var j=a;j<b;j++) { z+=v[l*u.n[2u+q]+first(q,c)+j]; } m[(l*9u+c)*200u+s]=select(0.0,z/f32(b-a),b>a); }` },
  hand: { bind: ['idxA:u', 'posA:u', 'distA:u', 'distPA', 'fillA:u', 'v', 'm', 'hv:w'], code: `
fn c1(b:u32,k:u32,s:u32)->f32 { let f=fillA[k*200u+s]; return mix(m[b+(f&255u)],m[b+((f>>8u)&255u)],f32(f>>16u)/65535.0); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let h=id.x+start(); if (h>=u.n[q]||skip(id.z)) { return; } let c=id.y; let l=id.z; let k=select(c/3u,c%3u,q==1u); let b=(l*9u+c)*200u; let i=(k*u.n[q]+h)*4u; let p0=idxA[i]; let p1=idxA[i+1u]; var z=0.0; for (var j=p0;j<p1;j++) { let x=posA[j]; let g=first(q,c)+(x>>8u); z+=v[l*u.n[2u+q]+g]-c1(b,k,x&255u); } z=z/f32(p1-p0); for (var j=idxA[i+2u];j<idxA[i+3u];j++) { z+=distPA[j]*c1(b,k,distA[j]); } hv[(l*9u+c)*u.n[q]+h]=z; }` },
  draw: { bind: ['hv', 'dpA', 'inA', 'dregA:w', 'dsumA:w', 'lvA:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let h=id.x+start(); let l=id.y; if (h>=u.n[q]||skip(l)) { return; } var all=0.0; let w=u.iw*max(inA[l*u.n[q]+h],1e-4); for (var nd=0u;nd<select(1u,3u,q==1u);nd++) { var x=vec3f(0.0); for (var k=0u;k<3u;k++) { if (q==1u) { x[k]=hv[(l*9u+nd*3u+k)*u.n[q]+h]; } else { for (var b=0u;b<3u;b++) { x[k]+=hv[(l*9u+k*3u+b)*u.n[q]+h]; } } } let at=((l*u.n[q]+h)*3u+nd)*3u; let p=vec3f(dpA[at],dpA[at+1u],dpA[at+2u]); var z=dot(p,x);
  if (u.act==1u) { for (var k=0u;k<3u;k++) { dsumA[at+k]+=w*p[k]; dregA[at+k]=max(0.0,dregA[at+k]+x[k]-z); } } if (u.act==2u) { var b=0u; if (x.y>x.x) { b=1u; } if (x.z>x[b]) { b=2u; } for (var k=0u;k<3u;k++) { dregA[at+k]=select(0.0,1.0,k==b); } z=x[b]; } all+=z; } lvA[l*u.n[q]+h]=all; }` },
  up: { bind: ['tfold', 'maskA:u', 'lvA', 'tregA:w', 'tsumA:w', 'out:w'], code: `
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let h=id.x; if (h>=u.n[q]) { return; } var val:array<f32,17>; for (var e=0u;e<17u;e++) { if (ELINE[e]>=0) { val[e]=lvA[u32(ELINE[e])*u.n[q]+h]; continue; } let all=tfold[e*53u+52u]; if (all<=0.0) { val[e]=0.0; continue; } var x=all; for (var w=0u;w<2u;w++) { var m=maskA[h*2u+w]; loop { if (m==0u) { break; } x*=max(0.0,1.0-tfold[e*53u+w*26u+countTrailingZeros(m)]/all); m&=m-1u; } } let pay=u.f[2].w+2.0*EPAY[e]; val[e]=select(pay,-pay,WHO[ENODE[e]]==q)*x; }
 var p:array<vec3f,10>; var r:array<f32,10>; r[0]=1.0; for (var i=0u;i<10u;i++) { let nd=ORD[i]; p[nd]=vec3f(1.0); if (WHO[nd]==q) { let at=(h*5u+ROW[nd])*3u; var x:vec3f; if (u.srcMe==0u) { x=vec3f(tregA[at],tregA[at+1u],tregA[at+2u]); } else { x=vec3f(tsumA[at],tsumA[at+1u],tsumA[at+2u]); } p[nd]=norm3(x,nd); if (u.act==1u) { for (var a=0u;a<3u;a++) { tsumA[at+a]+=u.iw*max(r[nd],1e-4)*p[nd][a]; } } } for (var a=0u;a<3u;a++) { let n=NEXT[nd*3u+a]; if (n>=0&&n<100) { r[n]=r[nd]*p[nd][a]; } } }
 var w:array<f32,10>; for (var i=10u;i>0u;i--) { let nd=ORD[i-1u]; let my=WHO[nd]==q; var x=vec3f(0.0); var ok=vec3<bool>(); for (var a=0u;a<3u;a++) { let n=NEXT[nd*3u+a]; if (n==-99) { continue; } ok[a]=true; if (n<100) { x[a]=w[n]; } else { x[a]=val[n-100]; } out[(h*10u+nd)*4u+a]=x[a]; } var z=dot(p[nd],x); let at=(h*5u+ROW[nd])*3u;
  if (my&&u.act==1u) { for (var a=0u;a<3u;a++) { if (ok[a]) { tregA[at+a]=max(0.0,tregA[at+a]+x[a]-z); } } } if (my&&u.act==2u) { var b=3u; for (var a=0u;a<3u;a++) { if (ok[a]&&(b==3u||x[a]>x[b])) { b=a; } } for (var a=0u;a<3u;a++) { tregA[at+a]=select(0.0,1.0,a==b); } z=x[b]; } w[nd]=z; out[(h*10u+nd)*4u+3u]=z; } }` },
};

{ const v = STEPS.value; const from = ' let base=(l*u.n[2u+q]+g)*15u;'; const add = ' if (u.act==1u||h>=u.hi) { for (var e=0u;e<17u;e++) { let i=(l*u.n[2u+q]+g)*17u+e; if (u.warm>1.0) { offA[i]=offA[i]*(1.0-u.iw)-u.iw*val[e]; } else if (u.warm>0.0) { let x=offA[i]; offA[i]=x-val[e]; val[e]=x; } else { val[e]+=offA[i]; } } if (u.warm>1.0) { return; } }\n'; STEPS.valueX = { bind: [...v.bind, 'offA:w'], code: v.code.replace(from, add + from) }; }

// Slices on a slow card: ms each, how many it may have at a time (with two it stood idle in between), how many groups of 64 keep all of it busy, and
// which steps go by hand and which by line.
const SLICE = 4; const WAITING = 3; const FULL = 64;
const BY_HAND = new Set(['reach', 'warm', 'value', 'valueX', 'exact', 'hand', 'draw']); const BY_LINE = new Set(['tab', 'prefix']);

/** Sums turned into chances, three at a time. */
const shares = (x) => { for (let i = 0; i < x.length; i += 3) { const z = x[i] + x[i + 1] + x[i + 2]; if (z > 0) { x[i] /= z; x[i + 1] /= z; x[i + 2] /= z; } } return x; };

/** One side's catches after each number thrown, as the shaders want them: sorted by slice. For split pots that is the slice by both halves
 * draws are judged by (`mix`), and after soff come the same offsets for each half, counted from the start, and the catches those are of. */
function lay(sets, others) {
  const maps = []; const n = sets[0].hands; const soff = new Uint32Array(DRAWS * 201); const fill = new Uint32Array(DRAWS * G); const idx = new Uint32Array(DRAWS * n * 4); const pos = []; const dist = []; const distP = []; const cat = []; const rank = []; const cuts = []; const rank2 = []; const split = !!sets[0].cut2; const by = [[], []]; let end = 1809;
  sets.forEach((s, k) => {
    const o = soff.subarray(k * 201, k * 201 + 201); const slice = s.mix ?? s.slice; for (let j = 0; j < s.n; j += 1) o[slice[j] + 1] += 1; for (let x = 0; x < G; x += 1) o[x + 1] += o[x];
    const put = o.slice(); const to = new Uint32Array(s.n); const c = new Uint32Array(s.n * 4); const e = new Uint32Array(s.n); const c2 = new Uint32Array(split ? s.n * 4 : 0); const e2 = new Uint32Array(split ? s.n : 0);
    for (let j = 0; j < s.n; j += 1) { const at = put[slice[j]]; put[slice[j]] += 1; to[j] = at; e[at] = s.str[j]; const h = s.own[j]; let w = 0; if (split) { e2[at] = s.str2[j]; others.forEach((x, i) => { w |= x.cut2[s.str2[j]] << (8 * i); }); c2[at * 4] = w; w = 0; } others.forEach((x, i) => { w |= x.cut[s.str[j]] << (8 * i); }); c.set([h | (s.off[h + 1] - s.off[h]) << 24, s.lo[j], s.hi[j], w], at * 4); }
    if (split) { cuts.push(c2); rank2.push(e2); for (const [p, z] of [s.slice, s.slice2].entries()) { const f = new Uint32Array(201); for (let j = 0; j < s.n; j += 1) f[z[j] + 1] += 1; for (let x = 0; x < G; x += 1) f[x + 1] += f[x]; const go = f.slice(); const list = new Uint32Array(s.n); for (let j = 0; j < s.n; j += 1) { list[go[z[j]]] = to[j]; go[z[j]] += 1; } by[p][k] = { f, list }; } }
    cat.push(c); rank.push(e); maps.push(to); let last = -1; const near = []; for (let x = 0; x < G; x += 1) if (o[x + 1] > o[x]) near.push(x);
    for (let x = 0; x < G; x += 1) { while (last + 1 < near.length && near[last + 1] <= x) last += 1; const a = last < 0 ? near[0] : near[last]; const b = last + 1 < near.length ? near[last + 1] : a; fill[k * G + x] = (a | b << 8 | Math.round((b > a && x > a ? (x - a) / (b - a) : 0) * 65535) << 16) >>> 0; }
    for (let h = 0; h < n; h += 1) { const i = (k * n + h) * 4; idx[i] = pos.length; for (let j = s.off[h]; j < s.off[h + 1]; j += 1) pos.push((to[j] << 8 | slice[j]) >>> 0); idx[i + 1] = pos.length; idx[i + 2] = dist.length; for (let j = s.doff[h]; j < s.doff[h + 1]; j += 1) { dist.push(s.ds[j]); distP.push(s.dp[j]); } idx[i + 3] = dist.length; }
  });
  let all = soff; if (split) { all = new Uint32Array(1809 + 2 * sets.reduce((x, s) => x + s.n, 0)); all.set(soff); by.forEach((x, p) => x.forEach(({ f, list }, k) => { all.set(f.map((y) => y + end), 603 * (1 + p) + k * 201); all.set(list, end); end += list.length; })); }
  return { n, cuts, rank2, split, soff: all, fill, idx, pos: Uint32Array.from(pos), dist: Uint32Array.from(dist), distP: Float32Array.from(distP), cat, rank, maps, sizes: sets.map((s) => s.n) };
}

const STORED = (head, groups) => `${head}${B(1, 'cls', 'u32')}${B(2, 'p0')}${B(3, 'reg', 'f32', 'read_write')}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) { let q=u.me; let g=id.x+id.z*4194240u; let l=id.y; if (g>=u.n[2u+q]) { return; } let c=cellOf(q,g); for (var r=0u;r<5u;r++) { let src=((((l*9u+c)*5u+r)*${groups}u)+cls[g])*3u; let at=((l*u.n[2u+q]+g)*5u+r)*3u; for (var a=0u;a<3u;a++) { reg[at+a]=p0[src+a]; } } }`;
const STEP = (head, name) => { const s = STEPS[name]; return `${head}${RM}${s.bind.map((b, i) => { const [k, t = ''] = b.split(':'); return B(i + 1, k, t === 'u' ? 'u32' : t === 'u4' ? 'vec4u' : 'f32', t === 'w' ? 'read_write' : 'read'); }).join('')}${s.code}`; };
/** A shader ready to run, kept with the device for the solves to come. about: the numbers of the spot, for gpu/card.mjs, which has nothing to compile. */
function pipeline(dev, label, code, about) {
  const make = () => dev.createComputePipeline({ label, layout: 'auto', compute: { module: dev.createShaderModule({ code, about }), entryPoint: 'main' } }); if (dev.card) return make();
  const kept = dev.made ??= new Map(); let p = kept.get(code); if (!p) kept.set(code, p = make()); return p;
}
/** Makes them all beforehand, one at a time: the first solve would spend seconds on it. On a slow card that would hold up the screen, so there it is done on the side. */
export async function prepare(dev, { tree, split, groups, which = [9, 1] }) {
  const { wgsl } = shape(tree);
  if (dev.slow) {
    dev.making = (dev.making ?? Promise.resolve()).then(async () => { const kept = dev.made ??= new Map(); for (const lines of which) { const head = HEAD(wgsl, { lines, split }); const whole = ['top', 'topFold', 'foldSum', 'up']; for (const name of ['stored', ...Object.keys(STEPS)]) if (lines === 9 ? name !== 'flat' : !whole.includes(name)) { const code = name === 'stored' ? STORED(head, groups) : STEP(head, name); if (!kept.has(code)) kept.set(code, await dev.createComputePipelineAsync({ label: name, layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } })); } } }).catch(() => {});
    await dev.making; return;
  }
  for (const lines of which) { const head = HEAD(wgsl, { lines, split }); const whole = ['top', 'topFold', 'foldSum', 'up']; for (const name of ['stored', ...Object.keys(STEPS)]) if (lines === 9 ? name !== 'flat' : !whole.includes(name)) { pipeline(dev, name, name === 'stored' ? STORED(head, groups) : STEP(head, name)); await dev.queue.onSubmittedWorkDone(); await new Promise((ok) => { setTimeout(ok, 0); }); } }
}

/**
 * tree: the betting round. c: what each side has in at the start; lineC what it has after each of
 * the nine lines, or just what it has now where the last draw is all there is: then top is left out. sides: for the big blind then the button { n, lo, hi, sets } with sets from
 * catches(). f: fair() for each pair of draws. top[q]: stored chances [(hand * 5 + own node) * 3 + action].
 * draws[q]: [((line * n + hand) * 3 + the big blind's draw) * 3 + draw]. bets(q, line, cell, own node)
 * gives stored chances by group [group * 3 + action], and group[class].
 * exact: room to count hand against hand, on top of the solver's own way with shared cards.
 * bets: the draws are over, and only the first of the nine rounds is there (riverFrom() in engine.js).
 */
export class Turn {
  constructor(dev, { tree, c, lineC, sides, f, live, groupOf, groups, stored, top, draws, bets = false, exact = true }) {
    this.dev = dev; this.slow = !!dev.slow; this.pace = dev.pace ??= {}; this.busy = dev.busy ??= []; this.quit = null; this.only = bets; this.every = exact ? 15 : 0; this.some = bets ? 0 : top ? 4096 : 8192; this.rate = 0.5; this.few = 0; this.wait = 2; this.live = live; this.lines = lineC.length; this.whole = !!top; this.tree = tree; this.f = f; this.sets = sides.map((x) => x.sets); const sh = shape(tree); this.sh = sh; const L = [lay(sides[0].sets, sides[1].sets), lay(sides[1].sets, sides[0].sets)]; this.lay = L; const n = L.map((x) => x.n); this.n = n;
    const base = L.map((x, q) => { const b = [0]; for (let i = 0; i < 9; i += 1) b.push(b[i] + x.sizes[q ? i % 3 : (i / 3) | 0]); return b; }); const g = base.map((b) => b[9]); this.g = g; this.base = base; this.groups = groups; this.halves = L[0].split ? 2 : 1;
    this.head = HEAD(sh.wgsl, { lines: this.lines, split: L[0].split });
    this.spot = new ArrayBuffer(240); new Uint32Array(this.spot, 48, 4).set([...n, ...g]); const nums = new Float32Array(this.spot, 64, 24); nums.set(f); nums[11] = c; nums.set(lineC, 12); new Uint32Array(this.spot, 160, 20).set(base.flat());
    this.about = { LN: this.lines, SP: L[0].split ? 1 : 0, TC: c, N: n, GC: g, BASE: base.flat(), FC: f, LC: lineC }; const U = GPUBufferUsage; this.bytes = 0; this.all = [];
    const buf = (size, data = null, usage = U.STORAGE | U.COPY_SRC | U.COPY_DST) => { const b = dev.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage }); this.bytes += size; this.all.push(b); if (data) dev.queue.writeBuffer(b, 0, data); return b; };
    this.side = L.map((x, q) => {
      const cat = new Uint32Array(g[q] * 4 * this.halves); const rank = new Uint32Array(g[q] * this.halves); for (let i = 0; i < 9; i += 1) { const k = q ? i % 3 : (i / 3) | 0; cat.set(x.cat[k], base[q][i] * 4); rank.set(x.rank[k], base[q][i]); if (x.split) { cat.set(x.cuts[k], (g[q] + base[q][i]) * 4); rank.set(x.rank2[k], g[q] + base[q][i]); } }
      const mask = new Uint32Array(n[q] * 2); for (let h = 0; h < n[q]; h += 1) { mask[h * 2] = sides[q].lo[h]; mask[h * 2 + 1] = sides[q].hi[h]; }
      return { cat: buf(cat.byteLength, cat), mask: buf(mask.byteLength, mask), soff: buf(x.soff.byteLength, x.soff), fill: buf(x.fill.byteLength, x.fill), idx: buf(x.idx.byteLength, x.idx), pos: buf(x.pos.byteLength, x.pos), dist: buf(x.dist.byteLength, x.dist), distP: buf(x.distP.byteLength, x.distP),
        treg: buf(n[q] * 60, top?.[q]), tsum: buf(n[q] * 60), dreg: buf(this.lines * n[q] * 36, draws[q]), dsum: buf(this.lines * n[q] * 36, bets ? draws[q] : null), dp: buf(this.lines * n[q] * 36), in: buf(this.lines * n[q] * 4), lv: buf(this.lines * n[q] * 4), reg: buf(this.lines * g[q] * 60), sum: buf(this.lines * g[q] * 60), ...(exact ? { rank: buf(rank.byteLength, rank), off: buf(this.lines * g[q] * 68) } : {}) };
    });
    const big = Math.max(...g); const wide = Math.max(...n);
    this.one = { y: buf(this.lines * big * 72), t: buf(this.halves * this.lines * 9 * 18 * 201 * 53 * 4), v: buf(this.lines * big * 4), m: buf(this.lines * 1800 * 4), hv: buf(this.lines * 9 * wide * 4), foldB: buf(17 * wide * 4), tfold: buf(17 * 53 * 4), part: buf(17 * 256 * 53 * 4), out: buf(wide * 160) };
    this.pipes = {}; this.uni = [];
    // The stored chances of the last round come by group of hands, and are spread over the catches here.
    const code = STORED(this.head, groups);
    const pipe = pipeline(dev, 'stored', code, this.about);
    for (let q = 0; q < 2; q += 1) {
      const cls = new Uint32Array(g[q]); for (let i = 0; i < 9; i += 1) { const s = sides[q].sets[q ? i % 3 : (i / 3) | 0]; const to = L[q].maps[q ? i % 3 : (i / 3) | 0]; for (let j = 0; j < s.n; j += 1) cls[base[q][i] + to[j]] = groupOf[s.cl[j]]; }
      const e = dev.createCommandEncoder(); const p = e.beginComputePass(); p.setPipeline(pipe); p.setBindGroup(0, dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [this.param({ me: q }), buf(cls.byteLength, cls), buf(stored[q].byteLength, stored[q]), this.side[q].reg].map((buffer, binding) => ({ binding, resource: { buffer } })) })); p.dispatchWorkgroups(Math.ceil(g[q] / 64), this.lines); p.end(); dev.queue.submit([e.finish()]);
    }
  }

  param({ me = 0, iw = 0, srcMe = 0, srcOpp = 0, act = 0, lo = 0, hi = this.live, warm = 0, some = 0, from = 0, skip = 0, x1 = 0 }) {
    const b = this.dev.createBuffer({ size: 240, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); const x = this.spot.slice(0); new Uint32Array(x).set([me, 0, srcMe, srcOpp, act, lo, hi, 0, some, from, skip, x1]); const y = new Float32Array(x); y[1] = iw; y[7] = warm; this.dev.queue.writeBuffer(b, 0, x); if (this.slow) b.of = arguments[0]; this.uni.push(b); return b;
  }

  buffer(name, me) { const m = /^(.*)([AB])$/.exec(name); if (m && name !== 'foldB') return this.side[m[2] === 'A' ? me : 1 - me][m[1]]; return this.one[name]; }

  step(pass, name, uni, me, x, y = 1, z = 1) {
    if (Array.isArray(pass)) { pass.push([name, uni.of, me, x, y, z]); return; } const s = STEPS[name]; this.pipes[name] ??= pipeline(this.dev, name, STEP(this.head, name), this.about);
    const pipe = this.pipes[name]; const key = `${name}${me}`; this.groupsOf ??= {}; const made = this.groupsOf[key] ??= new Map(); let g = made.get(uni);
    if (!g) { g = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uni } }, ...s.bind.map((b, i) => ({ binding: i + 1, resource: { buffer: this.buffer(b.split(':')[0], me) } }))] }); if (made.size > 8) made.clear(); made.set(uni, g); }
    pass.setPipeline(pipe); pass.setBindGroup(0, g); pass.dispatchWorkgroups(x, y, z);
  }

  /**
   * On a slow card: does the steps one at a time, the long ones over a few hands or one line at a time, with only a few slices waiting on the
   * card, so that the screen can be drawn in between. The sums are the same. How much goes in a slice follows from how long that step took last time.
   */
  async slices(list) {
    // ms: from when the card was done with the slice before, or had this one, to when it was done with it. Summed over a step, as slices can be reported together.
    const go = async (took, name, o, me, x, y, z) => {
      const e = this.dev.createCommandEncoder(); const p = e.beginComputePass(); this.step(p, name, this.param(o), me, x, y, z); p.end(); const at = performance.now(); this.dev.queue.submit([e.finish()]); this.tidy(); took.left += 1;
      this.busy.push(this.dev.queue.onSubmittedWorkDone().then(() => { const now = performance.now(); took.ms += now - Math.max(at, this.dev.idle ?? 0); this.dev.idle = now; took.left -= 1; if (took.all && !took.left) took.end?.(took.ms); })); while (this.busy.length >= WAITING) await this.busy.shift(); return this.quit?.() !== true;
    };
    for (const [name, o, me, x, y, z] of list) {
      const took = { ms: 0, left: 0, all: false, end: null }; const key = `${name} ${o.some ?? 0} ${this.lines} ${this.live}`; // kept with the device, for the next solve of that size
      if (BY_LINE.has(name) && this.lines > 1) { for (let l = 0; l < this.lines; l += 1) if (!((o.skip ?? 0) >> l & 1) && !await go(took, name, { ...o, skip: 511 & ~(1 << l) }, me, x, y, z)) return; continue; }
      if (!BY_HAND.has(name)) { if (!await go(took, name, o, me, x, y, z)) return; continue; }
      // Counting goes over all of the other side for each hand, so there a slice is enough hands to keep the card busy against a part of those.
      const count = name === 'exact'; const many = count ? Math.max(1, Math.ceil(FULL / y)) : this.pace[key] ?? 8; const parts = count ? this.pace[key] ?? 32 : 1;
      took.end = (ms) => { this.pace[key] = count ? Math.min(255, Math.max(1, Math.ceil(ms * many / x / SLICE))) : Math.max(1, Math.floor(x * SLICE / Math.max(ms, 0.5))); };
      for (let at = 0; at < x; at += many) for (let k = 0; k < parts; k += 1) { if (at + many >= x && k === parts - 1) took.all = true; if (!await go(took, name, { ...o, x1: at | k << 16 | (count ? parts << 24 : 0) }, me, Math.min(many, x - at), y, z)) return; }
    }
  }

  /** How many catches of seat q matter: with the draws over only the first of its nine cells is played, though the others hold the same hands. */
  size(q) { return this.only ? this.base[q][1] : this.g[q]; }

  /** What the other side does, down to the tables. */
  down(p, u, me) {
    const op = 1 - me; const wide = Math.max(...this.n); if (this.whole) { this.step(p, 'top', u, me, Math.ceil(wide / 64), 2); this.step(p, 'topFold', u, me, 4, 17); this.step(p, 'foldSum', u, me, 1, 17); } else this.step(p, 'flat', u, me, Math.ceil(wide / 64), 2); this.step(p, 'drawP', u, me, Math.ceil(wide * 3 / 64), 2);
    this.step(p, 'reach', u, me, Math.ceil(this.size(op) / 64), this.lines); this.step(p, 'tab', u, me, Math.ceil(3600 / 64), 9, this.lines * this.halves); this.step(p, 'prefix', u, me, 1, 162, this.lines * this.halves);
  }

  /**
   * One turn for `me`: act 0 only values the play, 1 learns, 2 finds the best play and leaves it where the regrets were.
   * count: true counts hand against hand now, false goes by the last time that was done, and left out it is never done.
   * On a slow card wait for what this returns.
   * some: count against about this many in each of the nine cells, 0 all of them; the products for the same few are what they are set against. rate: how much of what is kept is this sample's.
   */
  turn(o) {
    const { me } = o; const count = o.count !== undefined; const part = o.count && o.some; const u = this.param(count ? { ...o, some: 0, warm: part ? 0 : Number(o.count) } : o); const e = this.slow ? null : this.dev.createCommandEncoder(); const p = e ? e.beginComputePass() : [];
    if (part) { const w = this.param({ ...o, warm: 2, iw: o.rate }); this.down(p, w, me); this.step(p, 'valueX', w, me, Math.ceil(this.size(me) / 64), this.lines); this.step(p, 'exact', w, me, Math.ceil(this.size(me) / 64), this.lines); }
    this.down(p, u, me); const nw = Math.ceil(this.n[me] / 64);
    if (o.count && !part) this.step(p, 'exact', u, me, Math.ceil(this.size(me) / 64), this.lines); this.step(p, count ? 'valueX' : 'value', u, me, Math.ceil(this.size(me) / 64), this.lines); if (this.only) { if (!e) return this.slices(p); p.end(); this.dev.queue.submit([e.finish()]); return; } this.step(p, 'mean', u, me, 4, 9, this.lines); this.step(p, 'hand', u, me, nw, 9, this.lines); this.step(p, 'draw', u, me, nw, this.lines); if (this.whole) this.step(p, 'up', u, me, nw); if (!e) return this.slices(p); p.end(); this.dev.queue.submit([e.finish()]);
  }

  /** The lines by which less than `few` of what reaches the last draw comes, one bit each. Beware: a line can look rare only because
   * the stored strategy is poor, and with 0.03 and every fourth pass a badugi spot came out three times worse. */
  async rare() {
    const all = []; for (const [q, s] of this.side.entries()) { const x = await this.read(s.in); all.push(Array.from({ length: this.lines }, (_, l) => { let z = 0; for (let h = 0; h < this.live; h += 1) z += x[l * this.n[q] + h]; return z; })); }
    const both = all[0].map((x, l) => x * all[1][l]); const z = both.reduce((x, y) => x + y, 0); return both.reduce((m, x, l) => m | (x < this.few * z) << l, 0);
  }

  /** Which of those to leave out of pass t: each has its turn every `wait` passes, and all are counted anew every third count. */
  left(rare, t) { if (this.every && t % this.every === 1 % this.every) return t % (3 * this.every) === 1 % this.every ? 0 : rare; let m = rare; for (let l = 0; l < this.lines; l += 1) if ((t + l) % this.wait === 0) m &= ~(1 << l); return m; }

  /** Stops early once `budget` ms are gone, so a slow card still answers. quit() is true once it is no longer wanted, and 'enough' once `least` passes will do. Returns the passes made.
   * early: [passes, what to do then], with the play so far already worth having. */
  async solve(passes, warm = 2, budget = Infinity, quit = null, least = passes, early = null, hold = null) {
    const from = performance.now(); let held = 0; const look = this.slow ? 1 : hold && this.whole ? 2 : 8; this.quit = quit; // hold: gives way to something more urgent; budget does not count that
    if (warm) await this.warm(warm); let rare = 0;
    for (let t = 1; t <= passes; t += 1) { for (let me = 0; me < 2; me += 1) await this.turn({ me, iw: t * t, act: 1, skip: this.left(rare, t), count: this.every ? t % this.every === 1 % this.every : undefined, some: this.some, rate: Math.max(this.rate, 1 / (1 + Math.floor((t - 1) / Math.max(1, this.every)))), from: (t / Math.max(1, this.every) | 0) * 89 + me * 41 }); if (this.whole && this.few && (t === 1 || t % 8 === 0)) rare = await this.rare(); if (t % look === 0) { await this.dev.queue.onSubmittedWorkDone(); this.tidy(); if (hold) { const h = performance.now(); await hold(); held += performance.now() - h; } const q = quit?.(); if (performance.now() - from - held > budget || q === true || q && t >= least) return t; if (early && t === early[0] && t < passes) await early[1](t); } }
    await this.dev.queue.onSubmittedWorkDone(); this.tidy(); this.quit = null; return passes;
  }

  /**
   * Turns the stored chances into regrets, each spot's scaled by how often the other side comes there,
   * and at least a little: with none a hand would play at random where nobody has come yet.
   * Scaling a hand's regrets does not change what it plays, so the sides can go one at a time.
   */
  async warm(warm) {
    const { dev, live, n } = this; if (!this.whole) { for (let q = 0; q < 2; q += 1) { await this.lead(q, warm); const d = await this.read(this.side[q].dreg); dev.queue.writeBuffer(this.side[q].dreg, 0, d.map((x) => x * warm)); } return; } const { who, next } = this.tree; const { row } = this.sh;
    for (let q = 0; q < 2; q += 1) { await this.lead(q, warm); }
    const top = [await this.read(this.side[0].treg), await this.read(this.side[1].treg)];
    for (let q = 0; q < 2; q += 1) {
      const op = 1 - q; const m = new Float64Array(10); const lines = new Float64Array(this.lines); const r = new Float64Array(10);
      for (let h = 0; h < live; h += 1) { r[0] = 1 / live; for (const nd of ORDER) { m[nd] += r[nd]; for (let a = 0; a < 3; a += 1) { const x = next[nd][a]; if (x === NO) continue; const y = who[nd] === op ? r[nd] * top[op][(h * 5 + row[nd]) * 3 + a] : r[nd]; if (x >= 0) r[x] = y; else if (x < -1) lines[-x - 2] += y; } } }
      const t = top[q].slice(); for (let h = 0; h < n[q]; h += 1) for (let nd = 0; nd < 10; nd += 1) if (who[nd] === q) for (let a = 0; a < 3; a += 1) t[(h * 5 + row[nd]) * 3 + a] *= warm * Math.max(m[nd], 0.01); dev.queue.writeBuffer(this.side[q].treg, 0, t);
      const d = await this.read(this.side[q].dreg); for (let l = 0; l < this.lines; l += 1) for (let i = l * n[q] * 9; i < (l + 1) * n[q] * 9; i += 1) d[i] *= warm * Math.max(lines[l], 0.01); dev.queue.writeBuffer(this.side[q].dreg, 0, d);
    }
  }

  /** The step of that on the card, for seat q. */
  async lead(q, warm) {
    const u = this.param({ me: q, warm }); const e = this.slow ? null : this.dev.createCommandEncoder(); const p = e ? e.beginComputePass() : []; this.down(p, u, q); this.step(p, 'warm', u, q, Math.ceil(this.g[q] / 64), this.lines);
    if (!e) { await this.slices(p); return; } p.end(); this.dev.queue.submit([e.finish()]);
  }

  tidy() { for (const b of this.uni) b.destroy(); this.uni = []; for (const k of Object.keys(this.groupsOf ?? {})) this.groupsOf[k].clear(); }

  async read(b, size = b.size) {
    const { dev } = this; const to = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }); const e = dev.createCommandEncoder(); e.copyBufferToBuffer(b, 0, to, 0, size); dev.queue.submit([e.finish()]); await to.mapAsync(GPUMapMode.READ); const x = new Float32Array(to.getMappedRange().slice(0)); to.destroy(); return x;
  }

  /** The average play before the last draw: chances as [(hand * 5 + own node) * 3 + action], own nodes in this.sh.row. */
  async bets(q) { return shares(await this.read(this.side[q].tsum)); }

  /** How often each hand draws each number: [((line * n + hand) * 3 + the big blind's draw) * 3 + draw]. */
  async draws(q) { return shares(await this.read(this.side[q].dsum)); }

  /** The average play of seat q after each pair of draws, as draw.js keeps it. Only where the last draw is all there is. */
  async plays(q) {
    const all = shares(await this.read(this.side[q].sum)); const { who } = this.tree; const { row } = this.sh; const out = [];
    for (let c = 0; c < 9; c += 1) { const k = q ? c % 3 : (c / 3) | 0; const to = this.lay[q].maps[k]; const n = to.length; const p = new Float32Array(who.length * 3 * n); const b = this.base[q][c]; who.forEach((w, nd) => { if (w === q) for (let j = 0; j < n; j += 1) { const at = ((b + to[j]) * 5 + row[nd]) * 3; for (let a = 0; a < 3; a += 1) p[(nd * 3 + a) * n + j] = all[at + a]; } }); out.push(p); }
    return out;
  }

  /** The same where only the last bets are left: [(node * 3 + action) * n + hand]. */
  async lastPlay(q) {
    const all = shares(await this.read(this.side[q].sum)); const { who } = this.tree; const { row } = this.sh; const to = this.lay[q].maps[0]; const n = to.length; const p = new Float32Array(who.length * 3 * n);
    who.forEach((w, nd) => { if (w === q) for (let j = 0; j < n; j += 1) { const at = (to[j] * 5 + row[nd]) * 3; for (let a = 0; a < 3; a += 1) p[(nd * 3 + a) * n + j] = all[at + a]; } }); return p;
  }

  /** What each choice before the last draw is worth to hand i of seat q playing as well as it can (with act 0 as its own average does, which leaves the solve fit to go on) against the other's average: [node * 4 + action], all times how often the two meet there. */
  async worth(q, i, act = 2) { this.quit = null; await this.turn({ me: q, srcMe: 1, srcOpp: 1, act }); await this.dev.queue.onSubmittedWorkDone(); return (await this.read(this.one.out, this.n[q] * 160)).slice(i * 40, i * 40 + 40); }

  free() { for (const b of this.all) b.destroy(); this.tidy(); }
}

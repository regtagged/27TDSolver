"""Builds a self-contained range viewer. python gpu/viewer.py solves/heads-up.csv solves/heads-up.html"""
import csv, json, sys
R = '23456789TJQKA'
rows = list(csv.DictReader(open(sys.argv[1]))); N = {n: {} for n in '0234'}
for r in rows:
    if r['node'] in N: N[r['node']][r['hand'] + ('s' if r['flush'] == '1' else '')] = r
def bucket(g):
    """The class a group is filed under in the viewer."""
    k, name = g
    if k == 0: return 'Pat ' + {'T': 'ten'}.get(name[4], name[4])
    if k == 4: return name if name[0] == 'N' else 'One low card: 2 or 3' if name[-1] in '23' else 'One low card: 4 to 8'
    return ('Draw one, ', 'Draw two, ', 'Draw three, ')[k - 1] + ('with a 2' if '2' in name else 'without a 2')
def group(h, fl):
    d = sorted(set(h), key=R.index); low = [c for c in d if R.index(c) <= 6]
    st = len(d) == 5 and R.index(h[0]) - R.index(h[4]) == 4
    if len(d) == 5 and not fl and not st and R.index(h[0]) <= 8: return 0, f'Pat {h[0]}-{h[1]}'
    k = max(1, 5 - len(low))
    if k == 5: return 4, 'No card 8 or lower'
    if k == 4: return 4, 'One low card: ' + low[0]
    return k, ''.join(reversed(low[:5 - k]))
G, gi, hands = [], {}, {}
for h, r in N['0'].items():
    g = group(r['hand'], r['flush'] == '1')
    if g not in gi: gi[g] = len(G); G.append(g)
    combos = int(r['combos']); fr = [[float(N[n][h][a]) for a in ('fold', 'call', 'raise')] for n in '0234']
    reach = [combos, combos, combos * fr[0][2], combos * fr[1][2]]      # who actually gets there
    ev = [sum(f * float(N[n][h]['ev_' + a]) for f, a in zip(x, ('fold', 'call', 'raise'))) for n, x in zip('0234', fr)]
    hands[h] = [gi[g], [round(x, 2) for x in reach], [[round(1000 * v) for v in x[1:]] for x in fr], [round(e, 2) for e in ev], fr, combos,
                [round(float(N[n][h]['ev_raise']) - float(N[n][h]['ev_call']), 2) for n in '23']]
agg = [[[0.0] * 5 for _ in G] for _ in range(4)]
for h, (g, reach, _, ev, fr, _, _) in hands.items():
    for n in range(4):
        a = agg[n][g]; a[0] += reach[n]; a[4] += reach[n] * ev[n]
        for i in range(3): a[1 + i] += reach[n] * fr[n][i]
tot = [[sum(a[i] for a in agg[n]) for i in range(5)] for n in range(4)]
for n, t in enumerate(tot): print(['open', 'BB v raise', 'BTN v 3-bet', 'BB v 4-bet'][n], *(f'{x / t[0]:.1%}' for x in t[1:4]))
data = {'g': G, 'b': [bucket(g) for g in G], 'a': [[[round(x, 4) for x in ([a[0] / tot[n][0]] + [v / a[0] if a[0] else 0 for v in a[1:]])] for a in agg[n]] for n in range(4)],
        't': [[round(v / t[0], 4) for v in t[1:4]] for t in tot], 'h': {h: [v[0], v[2], v[3], v[5], v[6]] for h, v in hands.items()}}
page = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Heads-up 2-7 triple draw: preflop</title><style>
:root{color-scheme:light dark;--page:#f9f9f9;--surf:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--call:#257de0;--raise:#f47230;--fold:#d4d4d4}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--surf:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#303030;--call:#338ced;--raise:#e76624;--fold:#474747}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 system-ui,sans-serif}main{max-width:860px;margin:auto;padding:24px 16px 60px}
h1{font-size:22px;margin:0 0 2px}p{color:var(--ink2);margin:0 0 16px}h2{font-size:15px;margin:24px 0 6px}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px}button{font:inherit;padding:8px 13px;border:1px solid var(--line);border-radius:8px;background:var(--surf);color:var(--ink);cursor:pointer}button[aria-pressed=true]{background:var(--ink);color:var(--page)}
.card{background:var(--surf);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:12px}.sum{display:flex;gap:28px;flex-wrap:wrap;margin-bottom:10px}.sum b{display:block;font-size:26px;font-weight:600}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}.bar{display:flex;gap:2px;height:14px;min-width:60px}.bar i{border-radius:3px;min-width:0}.big{height:20px}
.r,.hd{display:grid;grid-template-columns:205px 1fr 46px 46px 46px 54px 62px 58px;gap:10px;align-items:center;padding:4px 0;font-variant-numeric:tabular-nums}.r{border-top:1px solid var(--line)}.r:hover{background:var(--page)}.r>span:nth-child(n+3),.hd>span:nth-child(n+3){text-align:right}.hd{color:var(--ink2);font-size:13px}
label{display:block;margin-bottom:6px}.ctl{display:flex;gap:20px;flex-wrap:wrap;margin-bottom:12px}select{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--page);color:var(--ink)}summary{cursor:pointer;list-style:none;font-weight:600}summary::-webkit-details-marker{display:none}summary .r>span:first-child::before{content:"\25B8";display:inline-block;width:16px;color:var(--ink2)}details[open]>summary .r>span:first-child::before{content:"\25BE"}details>.r>span:first-child{padding-left:16px}details details>summary{font-weight:400}details details>summary .r>span:first-child{padding-left:14px}details details>.r>span:first-child{padding-left:44px;color:var(--ink2)}input{font:inherit;padding:8px 10px;width:150px;border:1px solid var(--line);border-radius:8px;background:var(--page);color:var(--ink);text-transform:uppercase}#hit{margin-top:10px}
@media(max-width:560px){.r,.hd{grid-template-columns:1fr 36px 36px 36px 40px 42px;gap:4px;font-size:12px}.r>.bar,.hd>span:nth-child(2){display:none}.hd>span{font-size:11px}.r>span:nth-child(7),.hd>span:nth-child(7){display:none}}</style></head><body><main>
<h1>Heads-up 2-7 triple draw: preflop</h1><p>Fixed limit, 0.5/1 blinds, four-bet cap, button raises or folds. EV is in big blinds.</p>
<div class="tabs" id="tabs"></div><div class="card"><div class="sum" id="sum"></div><div class="bar big" id="tot"></div></div>
<div class="card"><label for="q">Look up a hand (five ranks, such as 2347K; add S if all one suit)</label><input id="q" maxlength="6" autocomplete="off" spellcheck="false"><div id="hit" aria-live="polite"></div></div>
<div class="card"><div class="ctl"><div><label for="by">Show</label><select id="by"><option value="b">Hand classes</option><option value="g">Hand groups</option></select></div><div><label for="sort">Sort by</label><select id="sort"><option value="share">Where the folds come from</option><option value="fold">Fold %</option><option value="raise">Raise %</option><option value="call">Call %</option><option value="gap">Raise vs call</option><option value="ev">EV, high to low</option><option value="hand">Hand order</option></select></div></div><p id="note"></p><div id="list"></div></div></main><script>const D=__DATA__;
const T=['Button opens','BB facing a raise','Button facing a 3-bet','BB facing a 4-bet'],R='23456789TJQKA';let n=0;const $=i=>document.getElementById(i),P=x=>Math.round(x*100)+'%';
const bar=(f,c,r)=>[['raise',r],['call',c],['fold',f]].filter(x=>x[1]>.004).map(x=>`<i style="flex:${x[1]} 0 0;background:var(--${x[0]})"></i>`).join('');
const row=(l,f,c,r,e,t,s,d)=>`<div class="r" title="${t||''}"><span>${l}</span><div class="bar">${bar(f,c,r)}</div><span>${P(r)}</span><span>${P(c)}</span><span>${P(f)}</span><span>${(e<0?'\u2212':'+')+Math.abs(e).toFixed(2)}</span><span>${d==null?'':(d<0?'\u2212':'+')+Math.abs(d).toFixed(2)}</span>${s==null?"<span></span>":`<span>${s>0&&s<.0005?"<0.1":(s*100).toFixed(1)}%</span>`}</div>`;
const head='<div class="hd"><span>Hand</span><span></span><span>Raise</span><span>Call</span><span>Fold</span><span>EV</span><span>Raise vs call</span><span>Of folds</span></div>';
function key(g){return g[1].startsWith('Pat')?R.indexOf(g[1][4])*13+R.indexOf(g[1][6]):g[1].startsWith('One')?R.indexOf(g[1].slice(-1)):g[1].startsWith('No')?99:[...g[1]].reduce((a,c)=>a*13+R.indexOf(c),0)}
const gap=h=>n==1||n==2?h[4][n-1]:null,reach=h=>h[3]*(n==2?h[1][0][1]:n==3?h[1][1][1]:1000)/1000;
function look(){let q=$('q').value.toUpperCase().replace(/10/g,'T').trim(),s=q.endsWith('S');q=q.replace(/S$/,'');if(!q){$('hit').textContent='';return}if(q.length<5){$('hit').textContent='Enter five ranks.';return}
const k=[...q].sort((a,b)=>R.indexOf(b)-R.indexOf(a)).join('')+(s?'s':''),h=D.h[k];if(!h){$('hit').textContent='Not a possible hand.';return}const[c,r]=h[1][n];$('hit').innerHTML=head+row(k,Math.max(0,1000-c-r)/1000,c/1000,r/1000,h[2][n],'',null,gap(h))}
function draw(){$('tabs').innerHTML=T.map((t,i)=>`<button aria-pressed="${i==n}" data-i="${i}">${t}</button>`).join('');const[f,c,r]=D.t[n];$('sum').innerHTML=[['Raise','raise',r],['Call','call',c],['Fold','fold',f]].map(x=>`<div><span class="sw" style="background:var(--${x[1]})"></span>${x[0]}<b>${(x[2]*100).toFixed(1)}%</b></div>`).join('');$('tot').innerHTML=bar(f,c,r);
const exact=(i,w,F)=>{const q=Object.entries(D.h).filter(([,h])=>h[0]==i).map(([k,h])=>[k,h,reach(h)]).filter(z=>z[2]>.5),T=q.reduce((a,z)=>a+z[2],0)||1,x=q.map(([k,h,z])=>{const[c,r]=h[1][n],fo=Math.max(0,1000-c-r)/1000;return{n:k.endsWith('s')?k.slice(0,5)+' one suit':k,o:[...k.slice(0,5)].reduce((a,c)=>a*13+R.indexOf(c),0),w:w*z/T,fold:fo,call:c/1000,raise:r/1000,ev:h[2][n],gap:gap(h),share:w*z/T*fo/F}});return{x,gap:gap(D.h['75432'])==null?null:x.reduce((a,y)=>a+y.w*y.gap,0)/(w||1)}};
const F=f||1,g=D.g.map((x,i)=>({k:x[0],n:(['','Draw 1: ','Draw 2: ','Draw 3: ',''][x[0]])+x[1],o:x[0]*1e6+key(x),b:D.b[i],i,v:D.a[n][i]})).filter(x=>x.v[0]>.00002).map(x=>({...x,w:x.v[0],fold:x.v[1],call:x.v[2],raise:x.v[3],ev:x.v[4],share:x.v[0]*x.v[1]/F,...exact(x.i,x.v[0],F)}));
const by=$('sort').value,ord=(a,b)=>by=='hand'?a.o-b.o:(b[by]-a[by])||a.o-b.o,line=x=>row(x.n,x.fold,x.call,x.raise,x.ev,(x.w*100).toFixed(2)+'% of hands that reach this spot',f>.0005?x.share:null,x.gap),grp=(x,o,q)=>`<details data-b="${x.n}" ${o.has(x.n)?'open':''}><summary>${line(x)}</summary>${q}</details>`,full=(x,o)=>grp(x,o,x.x.sort(ord).map(line).join(''));
$('note').textContent=(f>.0005?(f*100).toFixed(1)+'% of hands fold here. \u201cOf folds\u201d is each row\u2019s part of that, so the column adds up to 100%.':'Almost nothing folds in this spot.')+(n==1||n==2?' "Raise vs call" is how much more raising earns, in big blinds. Treat anything within '+(n==1?'0.05':'0.10')+' as a tie.':'')+' Open any row to see exact hands.';
const open=new Set([...document.querySelectorAll('details[open]')].map(d=>d.dataset.b));if($('by').value=='g')$('list').innerHTML=head+g.sort(ord).map(x=>full(x,open)).join('');else{const m={};g.forEach(x=>(m[x.b]??=[]).push(x));
$('list').innerHTML=head+Object.entries(m).map(([b,q])=>{const w=q.reduce((a,x)=>a+x.w,0),z=i=>q.reduce((a,x)=>a+x.w*x[i],0)/w;return{n:b,q,w,o:Math.min(...q.map(x=>x.o)),fold:z('fold'),call:z('call'),raise:z('raise'),ev:z('ev'),gap:q[0].gap==null?null:z('gap'),share:q.reduce((a,x)=>a+x.share,0)}}).sort(ord).map(x=>grp(x,open,x.q.sort(ord).map(y=>full(y,open)).join(''))).join('')}look()}
$('tabs').onclick=e=>{if(e.target.dataset.i){n=+e.target.dataset.i;draw()}};$('q').oninput=look;$('by').onchange=$('sort').onchange=draw;draw()</script></body></html>"""
open(sys.argv[2], 'w', encoding='utf8', newline='\n').write(page.replace('__DATA__', json.dumps(data, separators=(',', ':'))))

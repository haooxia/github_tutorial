import re, html, csv, pathlib, statistics
from collections import Counter
src=pathlib.Path(r'E:\Desktop\hongloumeng-source\ch_cgb')
out=pathlib.Path(r'E:\Desktop\红楼梦情绪分析'); out.mkdir(exist_ok=True)
files=sorted(src.glob('*.md')); assert len(files)==120
texts=[re.sub(r'<[^>]+>','',p.read_text(encoding='utf-8')) for p in files]
(out/'红楼梦全文_程高本.txt').write_text('\n\n'.join(texts),encoding='utf-8')
lex={'喜悦':['欢喜','喜欢','高兴','喜悦','得意','笑','欣喜','快活','喜爱','愉快'], '悲伤':['伤心','悲伤','悲痛','悲哀','难过','流泪','落泪','眼泪','哭','泪','呜咽','伤感','痛哭','悲'], '愤怒':['生气','恼怒','愤怒','发怒','气恼','恼','怒','气愤','发狠'], '焦虑':['担心','忧虑','担忧','惟恐','恐怕','害怕','心神不宁','着急','焦急','忧愁','忧心','不安']}
rows=[]
for i,txt in enumerate(texts,1):
    s=[x.strip() for x in re.split(r'(?<=[。！？；\n])',txt) if x.strip()]
    idx=set()
    for j,t in enumerate(s):
        if re.search('黛玉|林姑娘|林妹妹|潇湘妃子',t):
            idx.add(j)
            if j+1<len(s): idx.add(j+1)
    context=''.join(s[j] for j in sorted(idx)); n=len(context)
    counts={k:sum(len(re.findall(re.escape(w),context)) for w in sorted(v,key=len,reverse=True) if len(w)>1) for k,v in lex.items()}
    # Single-character words are counted separately only when not part of a listed longer term.
    for k,v in lex.items():
        stripped=context
        for w in sorted((w for w in v if len(w)>1),key=len,reverse=True): stripped=stripped.replace(w,' ' * len(w))
        counts[k]+=sum(stripped.count(w) for w in v if len(w)==1)
    rows.append([i,n,*[counts[k] for k in lex],*[round(counts[k]*1000/n,3) if n else '' for k in lex]])
with (out/'逐回情绪统计.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['回数','相关语句字数','喜悦词数','悲伤词数','愤怒词数','焦虑词数','喜悦每千字','悲伤每千字','愤怒每千字','焦虑每千字']); w.writerows(rows)
# 10-chapter pooled rates, weighted by available context; gaps mean no context.
bins=[]
for start in range(0,120,10):
    subset=rows[start:start+10]; n=sum(r[1] for r in subset); bins.append((n,[sum(r[2+j] for r in subset)*1000/n if n else None for j in range(4)]))
colors=['#d9a32e','#4c78a8','#ce6260','#9c76b2']; W,H=1200,620; left,right,top,bottom=90,1140,130,490
maxv=max(v for n,vals in bins for v in vals if v is not None); ymax=max(2, int(maxv+1))
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#f7f5f0"/><text x="90" y="55" font-size="29" fill="#26343b" font-family="Microsoft YaHei, sans-serif">林黛玉 · 情绪词轨迹</text><text x="90" y="86" font-size="15" fill="#6c7c80" font-family="Microsoft YaHei, sans-serif">每十回合并 · 每千字相关语句的词频，非心理测量</text>']
for t in range(0,ymax+1,2):
 y=bottom-(bottom-top)*t/ymax; svg.append(f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#dce1df"/><text x="75" y="{y+5}" text-anchor="end" font-size="13" fill="#718084">{t}</text>')
for j,(n,vals) in enumerate(bins):
 x=left+(right-left)*j/11; svg.append(f'<text x="{x}" y="{bottom+26}" text-anchor="middle" font-size="12" fill="#718084">{j*10+1}–{j*10+10}</text>')
for k,(label,color) in enumerate(zip(lex,colors)):
 points=[]
 for j,(n,vals) in enumerate(bins):
  if vals[k] is None:
   if points: svg.append(f'<polyline points="{chr(32).join(points)}" fill="none" stroke="{color}" stroke-width="3"/>'); points=[]
   continue
  x=left+(right-left)*j/11; y=bottom-(bottom-top)*vals[k]/ymax; points.append(f'{x:.1f},{y:.1f}'); svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
 if points: svg.append(f'<polyline points="{chr(32).join(points)}" fill="none" stroke="{color}" stroke-width="3"/>')
 svg.append(f'<circle cx="{100+k*160}" cy="555" r="6" fill="{color}"/><text x="{114+k*160}" y="560" font-size="16" fill="#26343b" font-family="Microsoft YaHei, sans-serif">{label}</text>')
svg.append('</svg>'); (out/'情绪趋势图.svg').write_text(''.join(svg),encoding='utf-8')
for k in range(4):
 valid=[(j+1,v[k]) for j,(n,v) in enumerate(bins) if n]; print(list(lex)[k], sorted(valid,key=lambda z:z[1],reverse=True)[:3])
print('no context chapters:',[r[0] for r in rows if not r[1]])
print('bin context:',[n for n,v in bins])

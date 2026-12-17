from pathlib import Path
import csv, statistics, json, math

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'data'
rows=[]
for f in sorted(DATA.glob('timing_p*.csv')):
    with f.open() as stream:
        for row in csv.DictReader(stream):
            rows.append({k:(int(v) if k in ['n','p','b','q','repeat','correct'] else float(v)) for k,v in row.items()})
assert len(rows)==294 and all(r['correct']==1 for r in rows)
groups={}
for r in rows:groups.setdefault((r['n'],r['p']),[]).append(r)
agg={}
for key,items in sorted(groups.items()):
    times=[r['total_s']*1000 for r in items]
    agg[key]={'n':key[0],'p':key[1],'b':items[0]['b'],'q':items[0]['q'],
              'ms':statistics.median(times),'lo':statistics.quantiles(times,n=4,method='inclusive')[0],'hi':statistics.quantiles(times,n=4,method='inclusive')[2],
              **{name:statistics.median(r[name+'_s']*1000 for r in items) for name in ['scatter','local','network','gather']}}
for p in [1,2,3,4,6,8]:
    with (DATA/f'curve_p{p}.dat').open('w') as f:
        f.write('n ms lo hi\n')
        for (n,proc),r in sorted(agg.items()):
            if proc==p:f.write(f"{n} {r['ms']:.9f} {r['lo']:.9f} {r['hi']:.9f}\n")
for n in sorted(set(r['n'] for r in rows)):
    with (DATA/f'scaling_n{n}.dat').open('w') as f:
        f.write('p ms speed efficiency\n')
        for p in [1,2,3,4,6,8]:
            r=agg[n,p];s=agg[n,1]['ms']/r['ms']
            f.write(f"{p} {r['ms']:.9f} {s:.9f} {100*s/p:.9f}\n")
with (DATA/'phase.dat').open('w') as f:
    f.write('p scatter local network gather\n')
    for p in [1,2,3,4,6,8]:
        r=agg[4194304,p]
        f.write(str(p)+' '+ ' '.join(f'{r[k]:.6f}' for k in ['scatter','local','network','gather'])+'\n')
with (DATA/'aggregate.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(next(iter(agg.values())).keys()));w.writeheader();w.writerows(agg.values())
tab=[]
for n in sorted(set(r['n'] for r in rows)):
    tab.append(f'$2^{{{int(math.log2(n))}}}$ & '+' & '.join(f"{agg[n,p]['ms']:.3f}" for p in [1,2,3,4,6,8])+r' \\')
(DATA/'timing_table.tex').write_text(r'\begin{tabular}{@{}rrrrrrr@{}}\toprule'+'\n'+r'$n$ & $p=1$ & $p=2$ & $p=3$ & $p=4$ & $p=6$ & $p=8$\\\midrule'+'\n'+'\n'.join(tab)+'\n'+r'\bottomrule\end{tabular}'+'\n',encoding='utf-8')
largest=4194304
best=min([1,2,3,4,6,8],key=lambda p:agg[largest,p]['ms'])
summary={'cases':6192,'timed_runs':294,'n_max':largest,'best_p':best,
         'T1_ms':agg[largest,1]['ms'],'Tbest_ms':agg[largest,best]['ms'],
         'best_speed':agg[largest,1]['ms']/agg[largest,best]['ms'],
         'p8_speed':agg[largest,1]['ms']/agg[largest,8]['ms'],
         'p4_speed':agg[largest,1]['ms']/agg[largest,4]['ms']}
for name in ['T1_ms','Tbest_ms','best_speed','p8_speed','p4_speed']:summary[name]=round(summary[name],3)
(DATA/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
macros={'BestP':str(best),'LargestN':f'{largest:,}'.replace(',','\\,'),
        'SingleTime':f"{agg[largest,1]['ms']:.1f}",'BestTime':f"{agg[largest,best]['ms']:.1f}",
        'BestSpeed':f"{summary['best_speed']:.2f}",'EightSpeed':f"{summary['p8_speed']:.2f}",
        'FourSpeed':f"{summary['p4_speed']:.2f}"}
(DATA/'results.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items()),encoding='utf-8')

def schedule(left,length):
    out=[]
    def merge(left,length,step):
        double=step*2
        if double<length:
            merge(left,length,double);merge(left+step,length,double)
            for i in range(left+step,left+length-step,double):out.append((i,i+step))
        else:out.append((left,left+step))
    def sort(left,length):
        if length>1:
            h=length//2;sort(left,h);sort(left+h,h);merge(left,length,1)
    sort(left,length);return out
comparators=schedule(0,8);last=[0]*8;layers={}
for a,b in comparators:
    k=max(last[a],last[b])+1;layers.setdefault(k,[]).append((a,b));last[a]=last[b]=k
lines=[r'\begin{tikzpicture}[x=.96cm,y=.49cm, every node/.style={font=\scriptsize}]']
values=[7,3,6,1,8,2,5,4]
for i,v in enumerate(values):
    lines.append(fr'\draw[gray] (0,{-i}) -- (10.7,{-i});')
    lines.append(fr'\node[left] at (0,{-i}) {{{v}}};')
    lines.append(fr'\node[right] at (10.7,{-i}) {{{i+1}}};')
for k,pairs in layers.items():
    center=.7+(k-1)*1.65
    lines.append(fr'\node at ({center+.2},.7) {{{k}}};')
    for j,(a,b) in enumerate(pairs):
        x=center+j*.17
        lines.extend([fr'\draw[structure.fg,very thick] ({x},{-a}) -- ({x},{-b});',
                      fr'\fill[structure.fg] ({x},{-a}) circle (1.5pt);',fr'\fill[structure.fg] ({x},{-b}) circle (1.5pt);'])
lines.append(r'\end{tikzpicture}')
(ROOT/'figures'/'network8.tex').write_text('\n'.join(lines),encoding='utf-8')

source=(ROOT/'src'/'batcher_core.hpp').read_text(encoding='utf-8')
for name in ['batcherSort','oddEvenMerge']:
    start=source.index('void '+name+'(');opening=source.index('{',start);depth=1;end=opening+1
    while depth:
        if source[end]=='{':depth+=1
        elif source[end]=='}':depth-=1
        end+=1
    (ROOT/'src'/f'{name}.cpp').write_text(source[start:end]+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print((DATA/'timing_table.tex').read_text())

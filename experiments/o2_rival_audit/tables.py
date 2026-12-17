import csv,statistics
from pathlib import Path
def read(name):
    return list(csv.DictReader(Path(name+'.csv').open()))
def avg(part,k):
    return statistics.mean(float(r[k]) for r in part)
rows=read('pooled')
seeds=read('by_seed')
for ds in ['iemocap','meld','f1','f4']:
    for old in read(ds):
        old["ds"]=old["dataset"]
        if old['group'] not in ('all','error'):continue
        r,=[r for r in seeds if all(old[k]==r[k] for k in ['ds','split','seed','group'])]
        assert old['n']==r['n'] and round(float(r['mismatch'])*int(r['n']))==int(old['different'])
        assert round(float(r['positive_agree'])*int(r['n']))==int(old['slot_agree'])
def table(title,headers,body):
    print('\n## '+title+'\n')
    print('| '+' | '.join(headers.split())+' |')
    print('|'+'---|'*len(headers.split()))
    for line in body:print('| '+' | '.join(map(str,line))+' |')
def pct(r,k):return f'{100*float(r[k]):.2f}'
def vec(r,keys):return '/'.join(f'{float(r[k]):.3f}' for k in keys.split())
def triplet(r,k):return vec(r,' '.join(k+'_'+j for j in 'tav'))
def tag(r):return r['ds']+' '+r['split']
print('# O2 师生竞争类与槽位证据诊断\n\n三学生种子 0、1、42。按话语与学生种子配对计数。概率为三教师概率均值，槽位及干预为各教师原始间隔的均值。向量顺序均为 T/A/V。')
body=[]
for a in rows:
    if a['group']!='all':continue
    b,c,d=[[x for x in rows if tag(x)==tag(a) and x['group']==k][0] for k in ['error','mismatch','error_diff']]
    body.append([tag(a),pct(a,'mismatch'),pct(b,'mismatch'),c['n'],vec(c,'qy qt qs'),d['n'],vec(d,'qy qt qs')])
table('竞争类错配与教师概率（真类/教师竞争类/学生竞争类）','数据 全部错配% 错例错配% 错配数 全部错配概率 错例错配数 错例错配概率',body)
table('主导槽位与输入干预','数据 一致% 正值一致% 教师平均贡献 主导比例 删输入间隔下降 删历史下降',[[tag(r),pct(r,'agree'),pct(r,'positive_agree'),triplet(r,'teacher'),triplet(r,'top'),triplet(r,'drop'),vec(r,'drop_history')] for r in rows if r['group']=='all'])
table('教师均值判对、学生判错','数据 数量 一致% 教师贡献 学生贡献 去均值差 删输入下降 删历史下降',[[tag(r),r['n'],pct(r,'agree'),triplet(r,'teacher'),triplet(r,'student'),triplet(r,'centered_gap'),triplet(r,'drop'),vec(r,'drop_history')] for r in rows if r['group']=='rescue'])
matched=read('matched')
body=[]
for t in sorted(set(map(tag,matched))):
    part=[r for r in matched if tag(r)==t]
    body.append([t,len(part)]+[round(avg(part,k),3) for k in 'tv lead_error lead_correct norm_error norm_correct'.split()])
table('同一竞争类下的匹配对照','数据 配对数 平均TV 主导槽缺口_错 主导槽缺口_对 去均值距离_错 去均值距离_对',body)
print('\n限制在教师正确且师生竞争类相同的话语。同数据、同种子、同真类和竞争类内，用教师分布总变差距离最近且不超过 0.05 的学生正确样本作对照，可重复使用。主导槽缺口为教师减学生的三槽差向量减去其分量均值后，在教师主导槽上的值。正值表示学生相对少用该槽。距离为去均值差的 L2 范数。')

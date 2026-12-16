"""Standalone design study. Run with Python from the repository."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, Arc, Ellipse

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[2] / 'results'
mpl.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
ink, teal, rust, pale, slate = '#192f47', '#067773', '#ae481c', '#dfe7ed', '#50647a'


def read(file):
    with (DATA / file).open() as f:
        return list(csv.DictReader(f))


def canvas(height):
    fig = plt.figure(figsize=(240/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 240), ylim=(height, 0))
    ax.axis('off')
    return ax


def finish(ax, name):
    ax.figure.savefig(OUT / (name+'.pdf'), metadata={'CreationDate': None})
    plt.close(ax.figure)


def label(ax, x, y, text, size=8, color=ink, weight='normal', align='left'):
    ax.text(x, y, text, fontsize=size, va='center', ha=align, color=color, weight=weight)


def box(ax, x, y, w, h, color, radius=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                                facecolor=color, edgecolor='none'))


def rule(ax, x, y, end, color=pale):
    ax.plot([x, end], [y, y], color=color, lw=.6, zorder=0)


def portrait(ax, x, y, exuberant):
    skin, hair = '#ffcf9d', '#30304a'
    def oval(dx, dy, w, h, color):
        ax.add_patch(Ellipse((x+dx, y+dy), w, h, color=color, lw=0))
    def arc(dx, dy, w, h, start, end):
        ax.add_patch(Arc((x+dx, y+dy), w, h, theta1=start, theta2=end,
                         lw=1, color=hair, capstyle='round'))
    oval(0, 0, 38, 38, '#fff0dc' if exuberant else '#e2f1f2')
    oval(0, -2, 27, 29, hair)
    oval(-11, -11, 10, 10, hair)
    oval(0, 12, 24, 13, teal)
    oval(0, 9, 7, 8, skin)
    oval(0, -1, 21, 23, skin)
    oval(-7, -10, 16, 8, hair)
    oval(7, -10, 12, 9, hair)
    for s in [-1, 1]:
        oval(7*s, 3, 4, 2, '#f29877')
        if exuberant:
            arc(s*4.4, 1, 4, 4, 198, 342)
        else:
            oval(s*4.3, 0, 1.6, 2.3, hair)
    if exuberant:
        oval(0, 5, 6, 5, '#8d3840')
        oval(0, 6.4, 3.7, 1.6, '#fc9883')
        for i in range(3):
            ax.plot([x+12+i*2.6,x+13+i*3.5],[y-12+i*3,y-16+i*4],
                    color=rust, lw=1.2, solid_capstyle='round')
    else:
        arc(0, 3, 6.5, 4.5, 22, 158)


def turns():
    ax = canvas(155)
    for x, situation, cue in [(0,'You got the part!', 'Rising pitch'),
                                            (124,'I saved you a seat.', 'Gentle smile')]:
        box(ax, x+1, 2, 114, 20, '#edf1f5', 6)
        ax.add_patch(Polygon([(x+11,19),(x+10,27),(x+21,19)],color='#edf1f5'))
        label(ax,x+58,12,situation,8.4,ink,'normal','center')
        portrait(ax,x+20,51,x==0)
        box(ax,x+44,32,71,21,'#d9efeb',6)
        ax.add_patch(Polygon([(x+47,43),(x+39,49),(x+48,50)],color='#d9efeb'))
        label(ax,x+79.5,42.5,'Oh, thank you!',7.8,ink,'bold','center')
        label(ax,x+79,63,cue,8,slate,'normal','center')
    rule(ax,1,84,78)
    rule(ax,162,84,239)
    label(ax,120,84,'Label: Happy',9,ink,'bold','center')
    for x, alt in [(1,'Excited'), (125,'Neutral')]:
        label(ax,x,102,'Happy   80%',8,teal,'bold')
        box(ax,x,111,114*.8,9,teal)
        box(ax,x+114*.8,111,114*.2,9,'#d66b38')
        ax.plot([x+102.6,x+102.6],[121,127],lw=.8,color=rust)
        label(ax,x+113,135,alt+'   20%',9,rust,'bold','right')
    label(ax,120,150,'Illustrative teacher distributions',7.5,slate,'normal','center')
    finish(ax,'turns')


def agreement():
    ax=canvas(147)
    records=[r for r in read('o2_kd_consensus/summary.csv')
             if r['dataset']=='iemocap' and r['group'].startswith('label_')]
    assert len(records)==6
    box(ax,2,4,10,5,teal)
    label(ax,16,6.5,'Same turn',7.7)
    box(ax,69,4,10,5,'#99aec2')
    label(ax,83,6.5,'Within class',7.7)
    label(ax,238,6.5,'Gap (pp)',7.7,ink,'bold','right')
    for i,row in enumerate(sorted(records,key=lambda r:float(r['shuffled_pct'])-float(r['common_pct']))):
        y=26+21.3*i
        rule(ax,1,y-10.5,239)
        label(ax,1,y,row['group'][6:].title(),7.8)
        a,b=float(row['common_pct']),float(row['shuffled_pct'])
        for dy,v,c in [(-4,a,teal),(4,b,'#99aec2')]:
            box(ax,53,y+dy-2.6,1.17*v,5.2,c)
            label(ax,56+1.17*v,y+dy,f'{v:.1f}%',7.1,slate if dy>0 else ink)
        label(ax,238,y,f'+{a-b:.1f}',8.3,ink,'bold','right')
    finish(ax,'agreement')


def paired():
    ax=canvas(133)
    data={(r['dataset'],r['mode'],int(r['seed'])):float(r['wf1']) for r in read('o2_candidate/peaks.csv')}
    for x,txt in [(14,'Seed'),(50,'Random'),(104,'Strongest'),(182,'WF1 gain (points)')]:
        label(ax,x,6,txt,7.5,slate,'bold','center')
    for i,d in enumerate(['iemocap','meld']):
        y=22+59*i
        box(ax,0,y-7,240,14,'#edf3f6',2)
        label(ax,4,y,d.upper(),8,ink,'bold')
        diff=[]
        for j,seed in enumerate([0,1,42]):
            a,b=data[d,'K5',seed],data[d,'K4',seed]
            diff.append(b-a)
            z=y+15+13.5*j
            label(ax,14,z,str(seed),7.7,slate,'normal','center')
            label(ax,50,z,f'{a:.2f}',8,slate,'normal','center')
            label(ax,77,z,'→',9,slate,'normal','center')
            label(ax,104,z,f'{b:.2f}',8,ink,'bold','center')
            box(ax,136,z-2.8,23*(b-a),5.6,teal)
            label(ax,238,z,f'+{b-a:.2f}',7.9,teal,'bold','right')
        label(ax,236,y,f'Mean  +{sum(diff)/3:.2f}',8,ink,'bold','right')
    finish(ax,'paired')


if __name__=='__main__':
    turns()
    agreement()
    paired()

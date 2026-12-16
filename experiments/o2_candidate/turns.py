"""Vector schematic for Figure 1. Requires the TeX Gyre Termes X fonts."""
from pathlib import Path
from subprocess import check_output

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle

OUTPUT = Path(__file__).resolve().parents[2] / "paper" / "turns.pdf"
fonts = {key: FontProperties(fname=check_output(
    ["kpsewhich", f"TeXGyreTermesX-{style}.otf"], text=True).strip())
    for key, style in [('r','Regular'), ('b','Bold'), ('i','Italic')]}
fig = plt.figure(figsize=(240/72, 155/72))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0,240), ylim=(155,0))
ax.axis('off')


def text(x, y, s, size=9, style='r'):
    ax.text(x, y, s, fontproperties=fonts[style], fontsize=size,
            ha='center', va='center')


def panel(x, y, w, h, color, r=3, dashed=False):
    ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle=f'round,pad=0,rounding_size={r}',
                 fc=color, ec='black', lw=.55, ls=(0,(4,3)) if dashed else '-'))


def line(x, y, x2, y2, width=.48):
    ax.plot([x,x2],[y,y2], color='black', lw=width, solid_capstyle='round')


def face(x,y,excited):
    ax.add_patch(Circle((x,y),7.1,fc='#ffdc86',ec='black',lw=.55))
    for side in (-1,1):
        ax.add_patch(Circle((x+2.4*side,y-1.5),.68,fc='black'))
    if excited:
        ax.add_patch(Circle((x,y+2.4),1.85,fc='#853a2e',ec='black',lw=.5))
        for dy in (-3,0,3):
            line(x+8.6,y+dy,x+11,y+dy*1.5,.62)
    else:
        ax.add_patch(Arc((x,y+.3),7,6.2,theta1=23,theta2=157,lw=.7))


def example(x, title, prompt, cue, excited):
    panel(x,1,116,78,'#e9f3e3' if excited else '#fff1df',8)
    text(x+58,10,title,9.4,'b')
    panel(x+6,19,104,37,'white',4)
    ax.add_patch(Circle((x+15,29),3.15,fc='#2e8b6e',ec='black',lw=.42))
    ax.add_patch(Polygon([(x+15,41),(x+18.6,45),(x+15,49),(x+11.4,45)],
                         fc='#d96b6b', ec='black', lw=.42))
    text(x+61,29,prompt,9.2)
    text(x+61,45,'“Oh, thank you!”',9.6,'b')
    face(x+25,67,excited)
    text(x+70,67,cue,9.2,'i')
    line(x+58,79,x+58,92)
    ax.add_patch(Polygon([(x+56.3,91),(x+59.7,91),(x+58,94.5)],fc='black'))
    for i,(name,prob) in enumerate(zip(['Happy','Excited','Neutral'],
                                         [80,20,0] if excited else [80,0,20])):
        cx=x+22+36*i
        h=.32*prob
        if prob:
            ax.add_patch(Rectangle((cx-8,138-h),16,h,
                         fc='#ddebf7' if i==0 else '#89b4e5',ec='black',lw=.48))
        text(cx,132-h,f'{prob}%',8.5,'b' if prob==20 else 'r')
        text(cx,147,name,8.4,'b' if prob==20 else 'r')
    line(x+6,138,x+110,138)


panel(1,95,238,59,'#f1ebf8',7,True)
example(1,'(a) Good news','“You got the part!”','Rising pitch',True)
example(123,'(b) A small favor','“I saved you a seat.”','Gentle smile',False)
line(120,99,120,148,.35)
text(120,87,'Shared label — Happy',9.1,'b')
fig.savefig(OUTPUT, metadata={'CreationDate':None})

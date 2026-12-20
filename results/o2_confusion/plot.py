"""Run from any directory. Input: per-seed counts from biggpu O2_KDHigh_20261213/iemocap/T1_A1/runs/iemocap_O2_seed*/best_test_predictions.json."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

root = Path(__file__).resolve().parent
with (root / 'iemocap.csv').open() as f:
    header, *rows = csv.reader(f)
assert [r[1] for r in rows] == header[2:] * 3
assert [r[0] for r in rows[::6]] == ['0','1','42']
counts = np.array([r[2:] for r in rows], int).reshape(3,6,6)
assert np.all(counts.sum(axis=2) == [144,245,384,170,299,381])
rates = (100*counts/counts.sum(axis=2,keepdims=True)).mean(axis=0)
font = next(Path.home().glob('.TinyTeX/**/texgyreheros-regular.otf'),None)
if font:
    fm.fontManager.addfont(font)
    plt.rcParams['font.family'] = fm.FontProperties(fname=font).get_name()
plt.rcParams.update({'font.size':8.5,'pdf.fonttype':42})
fig, ax = plt.subplots(figsize=(3.1,2.47))
ax.set_position([.227,.015,.768,.81])
ax.imshow(rates,cmap='Blues',vmin=0,vmax=100,aspect='auto')
ax.set_xticks(range(6),['Hap','Sad','Neu','Ang','Exc','Fru'])
ax.set_yticks(range(6),['Happy','Sad','Neutral','Angry','Excited','Frustrated'])
ax.xaxis.tick_top()
ax.set_title('Predicted emotion',pad=6,fontsize=9)
ax.tick_params(length=0,pad=3)
for spine in ax.spines.values(): spine.set_visible(False)
for x in np.arange(.5,5):
    ax.axhline(x,color='white',lw=.8)
    ax.axvline(x,color='white',lw=.8)
for (i,j),v in np.ndenumerate(rates):
    ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>65 else '#132c44')
fig.savefig(root.parent.parent/'paper/confusion.pdf')
fig.savefig(root/'preview.png',dpi=190)
print(rates.round(1))

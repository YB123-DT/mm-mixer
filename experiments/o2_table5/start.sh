set -eu
source ../O2_ThreeViews_20261215/env.sh
sed "s/('full','mass')/('teacher','view','six')/" ../O2_LOMOStudents_20261216/student.py >student.py
sed -e "s/('full','mass')/('teacher','view','six')/" -e "s/('iemocap','f4','f1','meldA','meldB')/('iemocap','f4','meldB')/" -e "s/('teacher','view','six')\]/('teacher','view')]/" -e 's/gpu==5/gpu==3/' ../O2_LOMOStudents_20261216/lanes.py >lanes.py
sed -e 's/iemocap f4 f1 meld/iemocap f4 meld/' ../O2_LOMOSix_20261216/targets.sh >targets.sh
"$py" - <<'PY'
from pathlib import Path
s=Path('../O2_LOMOSix_20261216/prepare.py').read_text()
s=s.replace("['meldA','meldB']","['meldB']")
a,b=s.split("    mode,w='brier',weights[name]\n")
Path('prepare.py').write_text(a+"""    for mode,w in [('brier',weights[name]),('teacher',[.5,1/6,1/6,1/6]),('view',[.25]*4)]:
"""+'\n'.join('    '+l for l in b.splitlines()).replace('        torch.save(save,dest)',"""        if mode=='brier':
            old_bank=torch.load(base/'O2_LOMOSix_20261216'/dest,map_location='cpu',weights_only=False)
            assert hashes==read(base/'O2_LOMOSix_20261216'/dest.with_suffix('.json'))['teachers']
            assert list(old_bank)==keys
            for key in keys:
                assert torch.equal(old_bank[key][0],save[key][0])
            continue
        torch.save(save,dest)"""))
PY
sha256sum *.py *.sh ../O2_ThreeViews_20261215/three.py ../O2_LOMOStudents_20261216/weights.json > hashes
"$py" -m pip freeze >environment.txt
bash targets.sh >targets.log 2>&1 &
prep=$!
"$py" lanes.py student >students.log 2>&1 &
train=$!
wait "$prep" || { kill "$train"; exit 1; }
wait "$train"

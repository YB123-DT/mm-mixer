"""Private train-only annotation counts. Do not commit the per-turn files."""
from pathlib import Path
import json
import re
import sys

IEM_LABELS = 'Happiness Sadness Neutral Anger Excited Frustration'.split()
CODES = 'hap sad neu ang exc fru'.split()
M3_LABELS = 'Happy Neutral Sad Disgust Anger Fear Surprise'.split()


def tally(labels, choices):
    assert len(choices) >= 2
    hits = [sum(label in row for row in choices) for label in labels]
    assert all(0 <= count <= len(choices) for count in hits)
    return [len(choices), *hits]


def iem_train(root, summarize=tally):
    raw = {}
    for path in sorted(root.glob('Session[1-4]/dialog/EmoEvaluation/*.txt')):
        for line in path.read_text(errors='replace').splitlines():
            if line.startswith('['):
                _,uid,label,_ = line.split('\t')
                assert uid not in raw and uid[:5] in ('Ses01','Ses02','Ses03','Ses04')
                raw[uid] = (label,[])
            elif line.startswith('C-'):
                raw[uid][1].append(set(re.split(r';\s*',line.split('\t')[1].strip()))-{''})
    assert len(raw)>5810
    return {k:[label,*summarize(IEM_LABELS, v)] for k,(label,v) in raw.items() if label in CODES+['xxx']}


def m3_train(root, summarize=tally):
    annotated = m3_annotations(root, 'train', summarize)
    assert sum(map(len,annotated.values()))==17427
    return annotated


def m3_annotations(root, split, summarize=tally):
    if split not in ('train', 'val'):
        raise ValueError(split)
    data=json.loads((root/'annotation.json').read_text())
    out={}
    for movie in (root/f'movie_list_{split}.txt').read_text().split():
        for key,dialogue in data[movie].items():
            assert key not in out
            out[key] = []
            for row in dialogue['Dialog'].values():
                ann=row['EmoAnnotation']
                votes=[set(ann['EmoAnnotator'+str(j)].split(',')) for j in (1,2,3)]
                assert set.union(*votes)<=set(M3_LABELS+['Other'])
                out[key].append([M3_LABELS.index(ann['final_main_emo']),*summarize(M3_LABELS, votes)])
    return out


if __name__=='__main__':
    rows=iem_train(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(rows,sort_keys=True))
    print('Private IEMOCAP training annotation records',len(rows))

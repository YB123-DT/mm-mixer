"""Finite experiment batch with isolated jobs on predeclared hosts/UUIDs."""
import os
from pathlib import Path
import subprocess
import sys
import time


def slot(card):
    result = subprocess.check_output(
        ['nvidia-smi', '-i', str(card), '--query-gpu=index,uuid,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True)
    index, uuid, free, util = (a.strip() for a in result.split(','))
    assert int(index) == card and card != 4 and uuid.startswith('GPU-')
    if int(free) >= 5000 and int(util) <= 92:
        return uuid
    return None


def batch(script, jobs, cards):
    pending = jobs.copy()
    live = {}
    failed = []
    while pending or live:
        for proc, (_, key) in list(live.items()):
            if proc.poll() is not None:
                del live[proc]
                print(time.ctime(), key, 'exit', proc.returncode, flush=True)
                if proc.returncode:
                    failed.append(key)
        if failed:
            pending.clear()
        for card in cards:
            if not pending or sum(i == card for i,_ in live.values()) >= 2:
                continue
            uuid = slot(card)
            if not uuid:
                continue
            job = pending.pop(0)
            key = '_'.join(map(str, job))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
            command = [sys.executable, script, *map(str, job)]
            with open(key+'.log', 'x') as file:
                proc = subprocess.Popen(command, env=env, stdout=file, stderr=subprocess.STDOUT)
            live[proc] = (card,key)
            print(time.ctime(), command, card, uuid, proc.pid, flush=True)
        if live or pending:
            time.sleep(4)
    if failed:
        raise RuntimeError(failed)


if __name__ == '__main__':
    group = sys.argv[1]
    cards = tuple(map(int, sys.argv[2:]))
    assert cards and set(cards) <= {0,1,2,3,5,6,7} and len(cards) == len(set(cards))
    seeds = (0, 1, 42)
    if group == 'count':
        batch('count.py', [('extra', s) for s in (2, 3, 4)], cards)
        batch('count.py', [('cache', 0)], cards)
        batch('count.py', [(mode, s) for s in seeds for mode in ('six', 'tvonly')], cards)
        assert len(list(Path.cwd().glob('*/verified'))) == 9
    elif group == 'reuse':
        batch('reuse.py', [('cache', 0)], cards)
        batch('reuse.py', [('student', s) for s in seeds], cards)
        assert len(list(Path.cwd().glob('*/verified'))) == 3
    elif group == 'reuse_cross':
        batch('reuse.py', [('cache', 0, 'f1')], cards)
        batch('css.py', [('cache', ds, 'reuse', 0) for ds in ('iemocap', 'meld')], cards)
        batch('reuse.py', [('student', s, 'f1') for s in seeds], cards)
        batch('css.py', [('student', ds, 'reuse', s) for s in seeds
                         for ds in ('iemocap', 'meld')], cards)
        assert len(list(Path.cwd().glob('*/verified'))) == 9
    elif group == 'replicate':
        batch('preflight.py', [('replicate.py','both','tv',s) for s in seeds], cards)
        batch('preflight.py', [('replicate.py',ds,'cache',0) for ds in ('f3','f2')], cards)
        batch('preflight.py', [('replicate.py',ds,m,s) for s in seeds
                               for ds in ('f3','f2') for m in ('mean','mix')], cards)
        assert len(list(Path.cwd().glob('*/verified'))) == 15
    elif group == 'factor':
        batch('factor.py', [(ds, mode, s) for s in seeds for mode in ('mass','rivals')
                            for ds in ('f4', 'f1')], cards)
        batch('css.py', [('student', ds, mode, s) for s in seeds for mode in ('mass','rivals')
                         for ds in ('iemocap','meld')], cards)
        assert len(list(Path.cwd().glob('*/verified'))) == 24
    elif group == 'css':
        datasets = ('iemocap', 'meld')
        for teacher, modes in [('tv', ('mix','mask')), ('la', ('laonly',))]:
            batch('css.py', [('teacher', ds, teacher, s) for s in seeds for ds in datasets], cards)
            batch('css.py', [('cache', ds, teacher, 0) for ds in datasets], cards)
            students = [('student', ds, mode, s) for mode in modes for s in seeds for ds in datasets]
            if teacher == 'tv':
                students.extend(('student','meld','masktext',s) for s in seeds)
            batch('css.py', students, cards)
        assert len(list(Path.cwd().glob('*/verified'))) == 33
    else:
        raise ValueError(group)

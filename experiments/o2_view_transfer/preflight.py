"""Initialize CUDA in the training process before any job can write a run directory."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


def launch(script, args):
    uuid = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert script in ('factor.py', 'css.py', 'replicate.py') and Path(script).is_file()
    assert uuid.startswith('GPU-') and ',' not in uuid
    table = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                     '--format=csv,noheader'], text=True)
    ids = {key: int(i) for i, key in (row.split(', ') for row in table.splitlines())}
    assert ids[uuid] in (0, 1, 2, 3, 5, 6, 7)
    if args[0] == '--ready':
        import torch
        torch.zeros(1, device='cuda').cpu()
        assert torch.cuda.device_count() == 1
        print(time.ctime(), 'CUDA ready', ids[uuid], uuid, flush=True)
        print('BEGIN_TRAINING', flush=True)
        sys.argv = [script, *args[1:]]
        runpy.run_path(script, run_name='__main__')
        return

    # If and only if driver startup fails before training, probe in a fresh process.
    for pause in (0, 6, 15, 30):
        if pause:
            time.sleep(pause)
        with subprocess.Popen([sys.executable, __file__, script, '--ready', *args],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
            entered = transient = False
            for line in child.stdout:
                entered |= line.strip() == 'BEGIN_TRAINING'
                transient |= 'CUDA driver initialization failed' in line
                print(line, end='', flush=True)
            status = child.wait()
        if not status:
            return
        if entered or not transient:
            raise SystemExit(status)
        print(time.ctime(), 'Driver failed before the run', uuid, flush=True)
    raise RuntimeError('CUDA probe exhausted. No training process started.')


if __name__ == '__main__':
    launch(sys.argv[1], sys.argv[2:])

from launch import queue

# Three prior, independently replayed P0 runs are read directly by report.py.
queue([f'{s}-P1' for s in (0,1,42)] +
      [f'{s}-{p}' for s in (43,44,45) for p in ('P0','P1')])

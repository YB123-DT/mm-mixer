from launch import queue
queue([f'{s}-{p}-3-5' for s in (0,1,42,43,44,45) for p in ('R02','R10','R30')])

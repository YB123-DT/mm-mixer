from launch import queue,seeds
queue([f'{s}-{s}-{p}' for p in (7,8,9,10) for s in seeds])

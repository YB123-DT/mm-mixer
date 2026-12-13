from launch import queue,seeds
from itertools import permutations
queue([f'{s}-{s}-0' for s in seeds]+
      [f'{s}-{d}-{i}' for i in (2,1,3,4,5,6) for s,d in permutations(seeds,2)])

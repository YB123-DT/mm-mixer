from pathlib import Path
p=Path('run.py')
s=p.read_text()
a='        args.axis_mode=mode'
assert s.count(a)==1
p.write_text(s.replace(a,a+'''
        args.batch_size=int("".join(i for i in mode if i.isdigit()))
        args.angle_init_std_degrees=3 if mode=="init32" else 0
        args.angle_multiplier=10 if mode=="fast32" else 1'''))

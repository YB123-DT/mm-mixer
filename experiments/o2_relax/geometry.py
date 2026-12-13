from run import *
from dialogue_mixer.spectral import RADII

torch.set_num_threads(1)
os.environ['KD_MODE']='baseline'
for p in sorted(Path('runs').glob('*/verify.json')):
    folder=p.parent
    cfg=read(folder/'config.json')
    policy=cfg['training']['policy']
    os.environ['POLICY']=policy
    model=build_model(MixerConfig(**cfg['model']))
    path=folder/'best_test.pt'
    assert sha(path)==read(p)['sha']
    ck=torch.load(path,map_location='cpu')
    model.load_state_dict(ck['model'],strict=True)
    rows=[]
    for block in model.blocks:
        mixer=block.modality.mixer
        w=mixer(None).detach().double()*3**.5
        sv=torch.linalg.svdvals(w)
        norm=(sv-1).norm().item()
        assert norm<=RADII[policy]+1e-6
        rows.append(dict(relative_sv=sv.tolist(),deviation=norm,
                         used=norm/RADII[policy],max_abs=(sv-1).abs().max().item()))
    (folder/'geometry.json').write_text(json.dumps(rows,indent=2)+'\n')

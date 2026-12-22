"""Test-only counterfactual KL gradients at T=1. Never train on these targets."""
import textwrap
from pathlib import Path

source = Path(__file__).with_name('score.py').read_text()
prefix, body = source.split("for ds in ['iemocap','f4']:")
exec(prefix)

def conditional(scores):
    scores = np.where(mask, -np.inf, scores.astype(float))
    a = np.exp(scores - scores.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)

rows = []
for ds in ('iemocap', 'f4'):
    exec(textwrap.dedent(body.split('    pool=')[0]))
    z = np.load('../mm_decode1222/label/'+ds+'.npz')
    q = np.load('../mm_retrieve1222/'+ds+'/retrieved.npz')
    for r in (q, z):
        np.testing.assert_array_equal(r['y'], y)
    scores = dict(zip(q['choices'], q['out']))
    scores['full'] = z['out'][0,:,1]
    recent = conditional(scores.pop('recent'))
    active = np.arange(len(y)) - first[doc] > 5
    labeled = active & use
    teacher = p[:3].astype(float).mean(0)
    np.testing.assert_allclose(teacher.sum(1), 1, atol=1e-5)
    mass = teacher[mask][:,None]
    base = mass*mask + (1-mass)*recent
    for policy, s in scores.items():
        alt = conditional(s)
        target = mass*mask + (1-mass)*alt
        # grad KL(target || student) minus grad KL(base || student)
        delta = base - target
        np.testing.assert_allclose(delta.sum(1), 0, atol=1e-10)
        assert (delta[mask] == 0).all()
        shift = -(delta*human).sum(1)
        count = np.bincount(doc[labeled], minlength=D)
        total = np.bincount(doc[labeled], weights=shift[labeled], minlength=D)
        bounds = np.percentile((W@total)/(W@count), [2.5,97.5])
        metrics = [(alt.argmax(1)!=recent.argmax(1))[active].mean(),
                   .5*abs(delta[active]).sum(1).mean(), shift[labeled].mean(), *bounds]
        rows.append([ds,policy,active.sum(),labeled.sum(),*np.round(np.array(metrics)*100,3)])
with (dest/'retrieval_gradient.csv').open('w') as f:
    writer = csv.writer(f,lineterminator='\n')
    writer.writerow('dataset,vs_recent,turns,annotated,flip_pct,half_grad_L1_x100,human_mass_change_pp,lo,hi'.split(','))
    writer.writerows(rows)

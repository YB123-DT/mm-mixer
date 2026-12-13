"""Isolate one subset of the initial CPU parameters without advancing RNG."""
import torch


def group(name):
    prefixes = ('projections.', '.modality.mixer.', '.modality.value.',
                '.temporal.', '.ffn.', 'classifier.')
    for i, prefix in enumerate(prefixes, 1):
        if prefix in name:
            return i
    return 0


@torch.no_grad()
def swap(model, config, args, build):
    before = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.donor)
        donor = dict(build(config).named_parameters())
    assert torch.equal(before, torch.get_rng_state())
    changed = {}
    for name, param in model.named_parameters():
        if torch.equal(param, donor[name]):
            continue
        target = group(name)
        assert target, name
        if target == args.part:
            param.copy_(donor[name])
            changed[name] = param.numel()
    assert bool(changed) == (args.part != 0)
    if args.part == 2:
        assert sum(changed.values()) == 18
    args.transplanted = changed
    return model

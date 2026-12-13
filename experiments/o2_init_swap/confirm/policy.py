"""Initialize only two trainable signed matrices, preserving the training RNG."""
import torch


@torch.no_grad()
def swap(model, config, args, build):
    if args.part==0:
        args.transplanted={}
        return model
    assert args.part in (7,8,9,10)
    args.transplanted = {}
    before = torch.get_rng_state()
    for name, x in model.named_parameters():
        if '.modality.mixer.' not in name:
            continue
        assert x.shape == (3,3)
        if args.part == 7:
            x.copy_(torch.eye(3))
        elif args.part == 8:
            # Strict row diagonal dominance, absolute off-diagonal sum = 0.2.
            x.copy_(x.sign()*.1)
            x.fill_diagonal_(1.)
        elif args.part == 9:
            x.fill_(0.)
        else:
            # Haar orthogonal matrix with the same expected squared norm as Linear(3,3).
            torch.nn.init.orthogonal_(x,gain=3**(-.5))
        args.transplanted[name] = x.numel()
    torch.set_rng_state(before)
    assert sum(args.transplanted.values()) == 18
    return model

"""Isolated two-hop path correction for the archived two-block O2."""
from pathlib import Path
import hashlib
import shutil

base=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


method='''
    @torch.no_grad()
    def path_messages(self, x, active, speakers, factual, state):
        # Each middle slot has two different incoming sources. In this
        # block L and D never mix slots, so three cuts can run together.
        second = self.blocks[1].modality
        def project(h):
            return second.value(second.norm(h) * active.unsqueeze(-1))
        original = project(factual)
        messages = []
        for sign in (1, -1):
            cut = torch.eye(3, device=x.device, dtype=torch.bool).roll(sign, dims=1)
            if state is not None:
                self.set_rng(x, state)
            h, _ = self.blocks[0](x, active, speakers, cut)
            messages.append(original - project(h))
        return messages

    @staticmethod
    def set_rng(x, state):
        if x.is_cuda:
            torch.cuda.set_rng_state(state, x.device)
        else:
            torch.set_rng_state(state)
'''

if __name__=='__main__':
    shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
    path=Path('code/dialogue_mixer/model.py')
    assert sha(path)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
    text=path.read_text()
    def replace(a,b):
        global text
        assert text.count(a)==1,a
        text=text.replace(a,b)
    replace('            update = route @ self.value(x)\n        else:', '''            if torch.is_tensor(uncertainty):
                route = route.masked_fill(uncertainty, 0.)
            update = route @ self.value(x)
            if isinstance(uncertainty, list):
                # Rows are destinations, columns middle slots. For each
                # middle slot, source = (middle + sign) mod 3.
                for idx, (sign, delta) in enumerate(zip((1,-1), uncertainty)):
                    src = (self.middle + sign) % 3
                    relay = (self.dest != src).long()
                    coeff = self.path_coeff[idx, self.middle, relay]
                    correction = coeff * allowed * (self.dest != self.middle)
                    update = update + correction @ delta
        else:''')
    replace('        if self.weighted_fusion:\n            self.aggregate_norm', '''        assert config.block_order == "O2" and config.layers == 2
        assert config.static_groups == 1 and config.modality_mixing_mode == "static"
        assert not self.uses_auxiliary_heads and config.ffn_sharing == "shared"
        self.use_paths = True
        second = self.blocks[1].modality
        second.path_coeff = nn.Parameter(torch.zeros(2,3,2))
        second.register_buffer("middle", torch.arange(3).view(1,3), persistent=False)
        second.register_buffer("dest", torch.arange(3).view(3,1), persistent=False)
        if self.weighted_fusion:
            self.aggregate_norm''')
    replace('    def forward(self, batch, *, dropped_available_override=None):',method+'\n    def forward(self, batch, *, dropped_available_override=None):')
    replace('        routes = []\n        for index, block in enumerate(self.blocks):','''        routes = []
        projected_input = hidden
        state = None
        if self.use_paths and self.training:
            state = torch.cuda.get_rng_state(hidden.device) if hidden.is_cuda else torch.get_rng_state()
        for index, block in enumerate(self.blocks):
            if index == 1 and self.use_paths:
                routing_uncertainty = self.path_messages(projected_input, dropped, speakers, hidden, state)''')
    path.write_text(text)
    Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+source12-'+sha(path)+'\n')

from pathlib import Path
import hashlib
import shutil

base=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


helpers='''
def rank128(layer):
    # Factorize the same randomly initialized baseline, without perturbing the RNG.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        a = nn.Linear(layer.in_features, 128, bias=False)
        b = nn.Linear(128, layer.out_features)
        u, s, vt = torch.linalg.svd(layer.weight, full_matrices=False)
        a.weight.copy_(vt[:128] * s[:128].sqrt()[:, None])
        b.weight.copy_(u[:, :128] * s[:128].sqrt())
        b.bias.copy_(layer.bias)
        return nn.Sequential(a, b)


def configure_axes(model):
    import os
    mode = os.environ['AXIS_MODE']
    assert model.config.block_order == 'O2' and model.config.causal
    if mode == 'share':
        model.blocks[1] = model.blocks[0]
    elif mode == 'rank':
        for block in model.blocks:
            for idx in (0, 3):
                block.ffn[idx] = rank128(block.ffn[idx])
    elif mode == 'joint':
        for block in model.blocks:
            t = block.temporal
            t.joint = nn.Parameter(torch.eye(3).repeat(2, t.heads, 1, 1))
    elif mode != 'baseline':
        loc, code = mode.split('_')
        assert loc in ('1','2','12') and len(code)==3 and set(code)<=set('HZ')
        for layer in loc:
            model.blocks[int(layer)-1].temporal.source = code
    return model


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
    replace('def build_model(config: MixerConfig):',helpers+'def build_model(config: MixerConfig):')
    replace('        return DialogueMMMixer(config)','        return configure_axes(DialogueMMMixer(config))')
    replace('''        elif self.reverse:
            value, route = self.modality(value, available, uncertainty, *modality_args)
            value = self.temporal(value, available, speakers)''','''        elif self.reverse:
            before = value
            value, route = self.modality(value, available, uncertainty, *modality_args)
            value = self.temporal(value, available, speakers, before)''')
    replace('''    def forward(self, value, available, speakers):
        b, length, modalities, d = value.shape''','''    def forward(self, value, available, speakers, before=None):
        b, length, modalities, d = value.shape''')
    replace('        q, k, v = self.qkv(x).reshape(b * modalities, length, 3, self.heads, d // self.heads).unbind(2)','''        if hasattr(self, 'source'):
            pre = (self.norm(before) * available.unsqueeze(-1)).transpose(1, 2).reshape_as(x)
            parts = [F.linear(pre if tag == 'H' else x, w)
                     for tag,w in zip(self.source,self.qkv.weight.chunk(3,0))]
            q, k, v = [p.reshape(b * modalities,length,self.heads,d // self.heads) for p in parts]
        else:
            q, k, v = self.qkv(x).reshape(b * modalities, length, 3, self.heads, d // self.heads).unbind(2)''')
    replace('''            tracks.append(projection(mixed))''','''            tracks.append(projection(mixed))''')
    replace('''            mixed = (self.attention_dropout(attention) @ v).transpose(1, 2).reshape(b * modalities, length, d)
            tracks.append(projection(mixed))''','''            value_heads = v
            if hasattr(self, 'joint'):
                # Each head and speaker relation mixes V at source time j.
                # Source padding is already zero, and attention masks target support.
                shaped = v.reshape(b, modalities, self.heads, length, -1)
                value_heads = torch.einsum("hmn,bnhld->bmhld", self.joint[index], shaped).reshape_as(v)
            mixed = (self.attention_dropout(attention) @ value_heads).transpose(1, 2).reshape(b * modalities, length, d)
            tracks.append(projection(mixed))''')
    path.write_text(text)
    Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+axes-'+sha(path)+'\n')

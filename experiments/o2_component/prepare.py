from pathlib import Path
import hashlib
import shutil

base=Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == '__main__':
    shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
    path=Path('code/dialogue_mixer/model.py')
    assert sha(path)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
    text=path.read_text()
    def patch(a,b):
        global text
        assert text.count(a)==1,a
        text=text.replace(a,b)
    patch('class StaticModalityMixing', 'import os\n\nclass StaticModalityMixing')
    patch('update = route @ self.value(x)\n        else:', '''if os.environ["AXIS_MODE"] == "no_m":
                route = torch.zeros_like(route)
                update = torch.zeros_like(value)
            else:
                update = route @ self.value(x)
        else:''')
    patch('tracks, has_keys = [], []','''mode = os.environ["AXIS_MODE"]
        if mode == "pooled":
            same = torch.ones_like(same)
        tracks, has_keys = [], []''')
    patch('allowed = valid_pair & relation','''if mode == "no_decay":
                decay = torch.zeros_like(decay)
            allowed = valid_pair & relation''')
    patch('gate = torch.sigmoid(self.gate(torch.cat((x, *tracks), dim=-1)))','''if mode == "fixed_gate":
            gate = torch.full_like(x[..., :1], 0.5)
        else:
            gate = torch.sigmoid(self.gate(torch.cat((x, *tracks), dim=-1)))''')
    patch('elif self.reverse:\n            value, route = self.modality(value, available, uncertainty, *modality_args)\n            value = self.temporal(value, available, speakers)',
          """elif self.reverse:
            value, route = self.modality(value, available, uncertainty, *modality_args)
            if os.environ["AXIS_MODE"] != "no_l":
                value = self.temporal(value, available, speakers)""")
    patch('value = (value + self._feature_update(value)) * available.unsqueeze(-1)',
          """if os.environ["AXIS_MODE"] != "no_d":
            value = (value + self._feature_update(value)) * available.unsqueeze(-1)""")
    path.write_text(text)

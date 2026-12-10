import sys
import unittest
from unittest.mock import patch
from dialogue_mixer import train

class ConvCLITests(unittest.TestCase):
    def test_conv_flag_reaches_config_and_is_default_off(self):
        for ds in ('iemocap','meld'):
            base=['dialogue_mixer','train','--dataset',ds,'--pickle','unused.pkl','--output','unused-output','--temporal-upgrade']
            for options,expected in (([],False),(['--temporal-conv'],True),(['--no-temporal-conv'],False)):
                with self.subTest(dataset=ds,expected=expected),patch.object(sys,'argv',base+options),patch.object(train,'run_training') as run:train.main()
                args,cfg=run.call_args.args
                self.assertIs(args.temporal_conv,expected);self.assertIs(cfg.temporal_conv,expected)

class ConvReplayMetadataTests(unittest.TestCase):
    def test_real_conv_trainer_replay_and_effective_flag_guard(self):
        from contextlib import redirect_stdout
        import io,json,tempfile,subprocess
        from pathlib import Path
        from types import SimpleNamespace
        from dialogue_mixer.model import MixerConfig
        from test_dialogue_mixer_scheduler import write_fixture
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'features.pkl';write_fixture(data);out=root/'run'
            args=SimpleNamespace(output=str(out),epochs=2,batch_size=1,threads=1,lr=.001,
                weight_decay=.0001,auxiliary_weight=.3,seed=0,device='cpu',dataset='iemocap',
                pickle=str(data),train_ids=None,test_ids=None,class_weight=False,server='local',
                lr_scheduler='cosine',temporal_conv=True)
            cfg=MixerConfig('iemocap',dim=8,heads=2,dropout=0.,attention_dropout=0.,modality_dropout=0.,
                auxiliary_context='projection',temporal_upgrade=True,modality_mixing='static',dynamic_modality=False,
                auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',
                fusion_mode='concat',classifier_head='linear',temporal_conv=True)
            with redirect_stdout(io.StringIO()):train.run_training(args,cfg)
            saved=json.loads((out/'config.json').read_text());self.assertTrue(saved['effective_temporal_conv'])
            repo=Path(__file__).resolve().parents[1]
            command=[sys.executable,str(repo/'experiments/dialogue_css_20261209/verify_result.py'),
                     '--code',str(repo),'--run',str(out)]
            ok=subprocess.run(command,text=True,capture_output=True);self.assertEqual(ok.returncode,0,ok.stderr)
            saved['effective_temporal_conv']=False;(out/'config.json').write_text(json.dumps(saved))
            bad=subprocess.run(command,text=True,capture_output=True);self.assertNotEqual(bad.returncode,0)

if __name__=='__main__':unittest.main()

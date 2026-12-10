import sys
import unittest
from unittest.mock import patch
from dialogue_mixer import train

class ExitAdapterCLITests(unittest.TestCase):
    def test_new_ffn_policies_reach_model_configuration(self):
        for dataset in ('iemocap','meld'):
            for mode in ('exit','adapter32'):
                with self.subTest(dataset=dataset,mode=mode):
                    argv=['dialogue_mixer','train','--dataset',dataset,'--pickle','unused.pkl','--output','unused-output','--ffn-sharing',mode,'--fusion-mode','concat','--classifier-head','linear','--temporal-upgrade','--no-auxiliary-entropy','--no-auxiliary-supervision','--router-entropy','none','--fusion-entropy','none','--modality-mixing','static','--no-dynamic-modality','--no-class-weight']
                    with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:
                        train.main()
                    args,config=run.call_args.args
                    self.assertEqual(args.ffn_sharing,mode)
                    self.assertEqual(config.ffn_sharing,mode)
                    self.assertEqual(config.fusion_mode,'concat')
                    self.assertFalse(args.class_weight)

if __name__=='__main__':unittest.main()

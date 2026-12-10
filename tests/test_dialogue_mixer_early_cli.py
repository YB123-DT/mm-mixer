import sys
import unittest
from unittest.mock import patch
from dialogue_mixer import train

class EarlyCLITests(unittest.TestCase):
    def test_early_flag_reaches_model(self):
        for ds in ('iemocap','meld'):
            argv=['dialogue_mixer','train','--dataset',ds,'--pickle','unused.pkl','--output','unused-output','--ffn-sharing','early','--fusion-mode','concat','--classifier-head','linear','--temporal-upgrade','--no-auxiliary-entropy','--no-auxiliary-supervision','--router-entropy','none','--fusion-entropy','none','--modality-mixing','static','--no-dynamic-modality','--no-class-weight']
            with patch.object(sys,'argv',argv),patch.object(train,'run_training') as run:train.main()
            args,cfg=run.call_args.args
            self.assertEqual(cfg.ffn_sharing,'early');self.assertEqual(args.ffn_sharing,'early')
            self.assertEqual(cfg.fusion_mode,'concat');self.assertFalse(args.class_weight)

if __name__=='__main__':unittest.main()

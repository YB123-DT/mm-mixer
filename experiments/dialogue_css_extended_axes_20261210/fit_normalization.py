"""Fit immutable per-feature normalization using explicitly locked training IDs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    parser.add_argument('--code')
    parser.add_argument('--fit-ids')
    parser.add_argument('--output-manifest')
    args=parser.parse_args()
    plan_path=Path(args.plan).resolve();plan=json.loads(plan_path.read_text())
    code=Path(args.code or plan['code_root']).resolve();root=Path(plan['root'])
    ids_path=Path(args.fit_ids or plan['normalization_fit_ids_file']).resolve()
    manifest_path=Path(args.output_manifest or plan['normalization_manifest']).resolve()
    if manifest_path.exists():raise FileExistsError(manifest_path)
    selected=json.loads(ids_path.read_text())
    assert {'iemocap','meld'}<=set(selected)
    queue_path=Path(__file__).resolve().with_name('run_grid.py')
    spec=importlib.util.spec_from_file_location('extended_queue',queue_path)
    queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(code))
    from dialogue_mixer.data import CSSDialogueDataset
    from dialogue_mixer.normalization import FeatureZScore,fit_statistics
    records={}
    for dataset in ('iemocap','meld'):
        policy=plan['datasets'][dataset];ids=selected[dataset]
        assert isinstance(ids,list) and len(ids)==len(set(ids))==policy['normalization_fit_dialogues']
        assert queue.fit_ids_digest(ids)==policy['normalization_fit_ids_sha256']
        raw=CSSDialogueDataset(policy['pickle'],dataset,'train')
        assert len(raw.dialogue_ids)==policy['train_dialogues']
        assert queue.ids_digest(raw.dialogue_ids)==policy['train_ids_sha256']
        assert set(ids)<=set(raw.dialogue_ids), 'normalization fit contains non-training dialogues'
        fit_utterances=sum(len(raw.labels[i]) for i in ids)
        assert fit_utterances==policy['normalization_fit_utterances']
        path=Path(policy['normalization_path']);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError(path)
        fitted=fit_statistics(raw,path,fit_dialogue_ids=ids,epsilon=1e-6,missing_threshold=1e-6)
        loaded=FeatureZScore.load(path,dataset=dataset,feature_sha256=policy['pickle_sha256'])
        assert fitted.sha256==loaded.sha256 and loaded.metadata['fit_ids_sha256']==queue.fit_ids_digest(ids)
        records[dataset]=dict(path=str(path.resolve()),sha256=loaded.sha256,dataset=dataset,
                             feature_sha256=loaded.metadata['feature_sha256'],
                             fit_ids_sha256=loaded.metadata['fit_ids_sha256'],fit_dialogues=len(ids),
                             fit_utterances=fit_utterances,fit_scope=policy['normalization_fit_scope'],
                             epsilon=loaded.metadata['epsilon'],missing_threshold=loaded.metadata['missing_threshold'],
                             counts={m:loaded.metadata['modalities'][m]['count'] for m in 'tav'})
    manifest=dict(state='verified',datasets=records,
                  source_commit=(root/'source_commit.txt').read_text().strip(),
                  fit_ids_file=str(ids_path),fit_ids_file_sha256=hashlib.sha256(ids_path.read_bytes()).hexdigest(),
                  fitting_source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in [Path(__file__).resolve(),queue_path,*(code/'dialogue_mixer').glob('*.py')]},
                  test_statistics_used=False)
    queue.validate_normalization_manifest(plan,manifest)
    manifest_path.parent.mkdir(parents=True,exist_ok=True)
    with manifest_path.open('x') as handle:json.dump(manifest,handle,indent=2);handle.write('\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()

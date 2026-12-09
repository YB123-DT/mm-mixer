# Source: /data2/yb/multimodalERC/IEMOCAP/Model_rawaux_fill53_css_aligned/build_fill53_dataset.py
# Snapshot: local source; see README.md for feature linkage
"""Build a 7433-turn IEMOCAP set while changing only the 53 absent turns.

For matched turns the legacy RawAux loader semantics are preserved exactly,
including zero fill for missing JSON keys.  CSS features are mapped into each
legacy modality space using paired Session 1--4 turns only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


MODALITIES = {
    "t": (3, "text_features.json", 1024),
    "a": (7, "audio_features.json", 1024),
    "v": (8, "visual_features.json", 342),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(1), den, out=np.zeros(len(a)), where=den > 0)


class StandardizedRidge:
    """Fixed-alpha ridge with train-only input/output standardization."""
    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        # One regularized normal-equation factorization is shared across all
        # output dimensions; this is substantially faster than solving 1024
        # independent LSQR systems and is stable because alpha is positive.
        self.model = Ridge(alpha=alpha, solver="cholesky", fit_intercept=False)

    def fit(self, x, y):
        self.x_mean = x.mean(0); self.x_std = x.std(0); self.x_std[self.x_std < 1e-6] = 1
        self.y_mean = y.mean(0); self.y_std = y.std(0); self.y_std[self.y_std < 1e-6] = 1
        self.model.fit((x-self.x_mean)/self.x_std, (y-self.y_mean)/self.y_std)
        return self

    def predict(self, x):
        return (self.model.predict((x-self.x_mean)/self.x_std)*self.y_std+self.y_mean).astype(np.float32)


def load_mapping(path: Path):
    rows = list(csv.DictReader(path.open()))
    return rows, {(r["dialogue_id"], int(r["position"])): r for r in rows}


def load_legacy(data: Path):
    return {
        m: {s: json.load((data/f"{s}_features"/fn).open()) for s in ("train","dev","test")}
        for m, (_, fn, _) in MODALITIES.items()
    }


def legacy_vector(store, modality, row):
    dim = MODALITIES[modality][2]
    value = store[modality][row["old_split"]].get(row["old_id"])
    return np.zeros(dim, np.float32) if value is None else np.asarray(value, np.float32)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pkl", type=Path, required=True); ap.add_argument("--mapping", type=Path, required=True)
    ap.add_argument("--legacy-data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=10.0); a=ap.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    css=pickle.load(a.pkl.open("rb"), encoding="latin1"); ids, labels, train_ids, test_ids=css[0],css[2],list(css[10]),list(css[11])
    rows, by_pos=load_mapping(a.mapping); legacy=load_legacy(a.legacy_data)
    fit_dialogues=set(train_ids); heldout={d for d in train_ids if int(hashlib.sha256(d.encode()).hexdigest()[:8],16)%10==0}
    if not heldout: raise RuntimeError("deterministic heldout is empty")
    metrics={}; models={}
    for m,(css_idx,_,dim) in MODALITIES.items():
        pairs=[]
        for d in train_ids:
            for pos in range(len(ids[d])):
                r=by_pos[(d,pos)]
                if r["source"] == "css_text_fallback": continue
                x=np.asarray(css[css_idx][d][pos],np.float32); y=legacy_vector(legacy,m,r)
                pairs.append((d,x,y))
        tr=[p for p in pairs if p[0] not in heldout]; ho=[p for p in pairs if p[0] in heldout]
        xtr=np.stack([p[1] for p in tr]); ytr=np.stack([p[2] for p in tr]); xho=np.stack([p[1] for p in ho]); yho=np.stack([p[2] for p in ho])
        probe=StandardizedRidge(a.alpha).fit(xtr,ytr); pred=probe.predict(xho)
        metrics[m]={"fit_pairs":len(tr),"heldout_pairs":len(ho),"heldout_dialogues":len(heldout),
                    "cosine_mean":float(cosine_rows(pred,yho).mean()),"r2_variance_weighted":float(r2_score(yho,pred,multioutput="variance_weighted"))}
        # Final mapper still uses only paired Session 1--4 turns, now all of them.
        model=StandardizedRidge(a.alpha).fit(np.stack([p[1] for p in pairs]),np.stack([p[2] for p in pairs])); models[m]=model
        joblib.dump(model,a.output/f"mapper_{m}.joblib",compress=3)
    final={d:{} for d in train_ids+test_ids}; missing=[]; old_missing_keys={m:[] for m in MODALITIES}
    for split,dialogs in (("train",train_ids),("test",test_ids)):
        for d in dialogs:
            accum={m:[] for m in MODALITIES}
            for pos,turn in enumerate(ids[d]):
                r=by_pos[(d,pos)]; is_missing=r["source"]=="css_text_fallback"
                for m,(css_idx,_,_) in MODALITIES.items():
                    value=models[m].predict(np.asarray(css[css_idx][d][pos],np.float32)[None])[0] if is_missing else legacy_vector(legacy,m,r)
                    if not is_missing and r["old_id"] not in legacy[m][r["old_split"]]:
                        old_missing_keys[m].append(r["turn_id"])
                    accum[m].append(value)
                if is_missing: missing.append({"split":split,"dialogue_id":d,"position":pos,"turn_id":turn,"label":int(labels[d][pos])})
            final[d]={m:np.stack(v) for m,v in accum.items()}
    np.savez_compressed(a.output/"fill53_features.npz",**{f"{d}__{m}":x for d,v in final.items() for m,x in v.items()})
    with (a.output/"missing53.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=missing[0]);w.writeheader();w.writerows(missing)
    manifest={"protocol":"7380 legacy vectors unchanged; CSS-to-legacy mapped features for 53 absent happiness turns only",
      "total":sum(len(ids[d]) for d in train_ids+test_ids),"matched_legacy":len(rows)-len(missing),"mapped_css":len(missing),
      "mapped_by_split":{"train":sum(x["split"]=="train" for x in missing),"test":sum(x["split"]=="test" for x in missing)},
      "mapped_labels":sorted(set(x["label"] for x in missing)),"mapper_fit_split":"CSS train / Session1-4 only","mapper_alpha":a.alpha,
      "reconstruction":metrics,"legacy_missing_keys_zero_filled":old_missing_keys,"legacy_missing_key_counts":{m:len(v) for m,v in old_missing_keys.items()},
      "inputs":{"css_pkl_sha256":sha256(a.pkl),"mapping_sha256":sha256(a.mapping)},
      "outputs":{p.name:sha256(p) for p in [*a.output.glob("mapper_*.joblib"),a.output/"fill53_features.npz",a.output/"missing53.csv"]}}
    (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))

if __name__=="__main__": main()

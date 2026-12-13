# M3ED O2 pilot

[RUCM3ED](https://github.com/AIM3-RUC/RUCM3ED) provides annotation.json, splitInfo/movie_list_{train,val,test}.txt and a separate feature share. Place the three split files, annotations and the original Asent_avg_wav2vec_zh-Vsent_avg_affectdenseface-Lsent_avg_robert_base_wwm_chinese.pkl together. The expected ten-field layout follows [MF-EDM](https://github.com/iamshushu/MF-EDM/blob/main/dataloader.py). Only load trusted pickles. The file fingerprint checks identity, not safety.

Use the main emotion, seven classes, dialogue-local speakers A/B. Official train, validation and test contain 685/126/179 dialogues and 17427/2821/4201 utterances. Select by validation WF1. Use the MELD O2 settings, 50 epochs, 32 dialogues, AdamW 6.25e-5, cosine, dropout 0.4. Train three CE teachers (0/1/42), then three fresh students on their mean training probabilities with T=1 and lambda=1. Each evaluation reloads the selected checkpoint. Run from the repository root with a healthy visible GPU, excluding host GPU 4 on biggpu.

```bash
python -m experiments.o2_m3ed.run "$FEATURE_PICKLE" "$NEW_OUTPUT_DIR"
```

Only annotation checks and synthetic smoke tests have run. The actual pickle layout and training results remain unverified.

# Source: review_bundle/meld_ablation_20261009/feature_extraction/legacy_multimodal_feature_extract.py
# Snapshot: dc1a4db2dedbb0911aa0fb68e57a44f5efe4f1fc
from __future__ import annotations
import os, json
import torch
import librosa
from tqdm import tqdm
from transformers import Wav2Vec2Processor, Wav2Vec2Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# review_bundle/meld_ablation_20261009/feature_extraction/legacy_multimodal_feature_extract.py:390
def extract_audio_features(
    input_dir,
    output_json,
    model_name='audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim',
    sample_rate=16000
):
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name)
    model.to(device)
    model.eval()

    audio_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.wav')]
    print(f'{input_dir} has {len(audio_files)} audio files')

    audio_features = {}
    for audio_file in tqdm(audio_files, desc="Processing audio"):
        path = os.path.join(input_dir, audio_file)
        base_name = os.path.splitext(audio_file)[0]
        try:
            wave, sr = librosa.load(path, sr=sample_rate)
        except Exception as exc:
            print(f"Error on {path}: {exc}")
            continue
        inputs = processor(wave, sampling_rate=sample_rate, return_tensors='pt', padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
            hidden = out.last_hidden_state
            feat_vector = hidden.mean(dim=1).squeeze().cpu().numpy()
        audio_features[base_name] = feat_vector.tolist()

    with open(output_json, 'w') as f:
        json.dump(audio_features, f)
    print(f"Audio features saved to {output_json}")


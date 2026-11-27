"""
Script Pembangun Manifest VCTK v2 & Trial Pairs (Speaker-Disjoint)
Forensic Voice Comparison Pipeline

Protokol:
- 48 Speaker unik (24 Laki-laki, 24 Perempuan)
- Split:
  * Development: 24 speaker (12 M, 12 F) -> 192 audio
  * Calibration: 12 speaker (6 M, 6 F) -> 96 audio
  * Validation: 12 speaker (6 M, 6 F) -> 96 audio
- 8 Utterance per speaker (menggunakan mic1: 001_mic1 sampai 008_mic1)
- Total audio: 384 file FLAC (48 kHz mono)
- Trial pairs (Genuine & Impostor) dibentuk deterministik (seed = 2026)
"""

import re
import random
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VCTK_ROOT = PROJECT_ROOT / "data" / "raw" / "vctk" / "wav48_silence_trimmed"
SPEAKER_INFO_FILE = PROJECT_ROOT / "data" / "raw" / "vctk" / "speaker-info.txt"
MANIFEST_DIR = PROJECT_ROOT / "manifests" / "v2"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 2026
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def parse_speaker_info():
    speakers = []
    with open(SPEAKER_INFO_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    
    header = lines[0]
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) >= 3:
            spk_id = parts[0]
            age = parts[1]
            gender = parts[2]
            accent = parts[3] if len(parts) > 3 else "Unknown"
            
            # Cek apakah folder speaker ada di disk
            spk_dir = VCTK_ROOT / spk_id
            if spk_dir.is_dir():
                # Cek apakah memiliki minimal 8 mic1 files
                mic1_files = sorted(list(spk_dir.glob("*_mic1.flac")))
                if len(mic1_files) >= 8:
                    speakers.append({
                        'speaker_id': spk_id,
                        'age': age,
                        'gender': gender,
                        'accent': accent,
                        'path': spk_dir
                    })
    return pd.DataFrame(speakers)

def build_manifest_and_splits():
    df_spk = parse_speaker_info()
    print(f"[INFO] Speaker yang valid (≥8 mic1 files): {len(df_spk)}")
    print(df_spk['gender'].value_counts())
    
    females = df_spk[df_spk['gender'] == 'F'].copy().sample(n=24, random_state=RANDOM_SEED)
    males = df_spk[df_spk['gender'] == 'M'].copy().sample(n=24, random_state=RANDOM_SEED)
    
    # Bagi ke Dev (12 F, 12 M), Cal (6 F, 6 M), Val (6 F, 6 M)
    f_dev, f_cal, f_val = females.iloc[:12], females.iloc[12:18], females.iloc[18:24]
    m_dev, m_cal, m_val = males.iloc[:12], males.iloc[12:18], males.iloc[18:24]
    
    f_dev['split'] = 'development'
    m_dev['split'] = 'development'
    f_cal['split'] = 'calibration'
    m_cal['split'] = 'calibration'
    f_val['split'] = 'validation'
    m_val['split'] = 'validation'
    
    split_df = pd.concat([f_dev, m_dev, f_cal, m_cal, f_val, m_val]).reset_index(drop=True)
    split_df = split_df.sort_values(by=['split', 'speaker_id']).reset_index(drop=True)
    
    # Simpan speaker_split_v2.csv
    split_csv_path = MANIFEST_DIR / "speaker_split_v2.csv"
    split_df[['speaker_id', 'gender', 'age', 'accent', 'split']].to_csv(split_csv_path, index=False)
    print(f"[OK] Speaker split disimpan di: {split_csv_path}")
    print(split_df['split'].value_counts())
    
    # Bangun manifests/utterances_v2.csv
    utterances = []
    target_utt_ids = [f"{i:03d}_mic1.flac" for i in range(1, 9)]  # 001 sampai 008
    
    for _, row in split_df.iterrows():
        spk_id = row['speaker_id']
        spk_dir = VCTK_ROOT / spk_id
        
        # Ambil 8 file mic1 pertama
        available_files = sorted(list(spk_dir.glob("*_mic1.flac")))[:8]
        if len(available_files) < 8:
            raise RuntimeError(f"Speaker {spk_id} memiliki kurang dari 8 mic1 files!")
            
        for idx, fpath in enumerate(available_files, 1):
            utt_id = f"{spk_id}_{idx:03d}"
            # Path relatif dari project root
            rel_path = fpath.relative_to(PROJECT_ROOT).as_posix()
            utterances.append({
                'utt_id': utt_id,
                'speaker_id': spk_id,
                'gender': row['gender'],
                'accent': row['accent'],
                'split': row['split'],
                'path': rel_path,
                'filename': fpath.name
            })
            
    utt_df = pd.DataFrame(utterances)
    utt_csv_path = MANIFEST_DIR / "utterances_v2.csv"
    utt_df.to_csv(utt_csv_path, index=False)
    print(f"[OK] Utterances manifest disimpan di: {utt_csv_path} (Total: {len(utt_df)} utterances)")
    
    # Bangun Trial Pairs untuk masing-masing split: Development, Calibration, Validation
    for split_name in ['development', 'calibration', 'validation']:
        sub_utts = utt_df[utt_df['split'] == split_name]
        spk_list = sorted(sub_utts['speaker_id'].unique())
        
        spk_to_utts = {s: sub_utts[sub_utts['speaker_id'] == s]['utt_id'].tolist() for s in spk_list}
        
        genuine_trials = []
        impostor_trials = []
        
        # 1. Genuine trials: C(8, 2) = 28 per speaker
        for s in spk_list:
            u_list = spk_to_utts[s]
            for i in range(len(u_list)):
                for j in range(i + 1, len(u_list)):
                    genuine_trials.append({
                        'enroll_utt': u_list[i],
                        'test_utt': u_list[j],
                        'enroll_spk': s,
                        'test_spk': s,
                        'label': 1,
                        'split': split_name
                    })
                    
        # 2. Impostor trials: pasangkan antar speaker berbeda
        # Untuk 12 speaker: 66 speaker pairs. Kita ambil k=5 pasang utterance acak per speaker pair -> 330 impostor trials
        # Untuk 24 speaker: 276 speaker pairs. Kita ambil k=2 atau 3 pasang -> ~660 impostor trials
        k_pairs = 5 if len(spk_list) == 12 else 2
        for i in range(len(spk_list)):
            for j in range(i + 1, len(spk_list)):
                s1, s2 = spk_list[i], spk_list[j]
                u1_list, u2_list = spk_to_utts[s1], spk_to_utts[s2]
                
                # Buat kombinasi indeks dan sample k_pairs
                all_possible = [(u1, u2) for u1 in u1_list for u2 in u2_list]
                rng = random.Random(RANDOM_SEED + i * 100 + j)
                chosen = rng.sample(all_possible, min(k_pairs, len(all_possible)))
                
                for u1, u2 in chosen:
                    impostor_trials.append({
                        'enroll_utt': u1,
                        'test_utt': u2,
                        'enroll_spk': s1,
                        'test_spk': s2,
                        'label': 0,
                        'split': split_name
                    })
                    
        all_trials = genuine_trials + impostor_trials
        # Acak urutan trial deterministik
        rng_shuffle = random.Random(RANDOM_SEED)
        rng_shuffle.shuffle(all_trials)
        
        trials_df = pd.DataFrame(all_trials)
        trial_csv_path = MANIFEST_DIR / f"trial_pairs_{split_name}.csv"
        trials_df.to_csv(trial_csv_path, index=False)
        print(f"[OK] {split_name} trials disimpan di: {trial_csv_path}")
        print(f"     Genuine: {len(genuine_trials)}, Impostor: {len(impostor_trials)}, Total: {len(trials_df)}")

if __name__ == "__main__":
    build_manifest_and_splits()

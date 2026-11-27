"""
Modul Ekstraksi Deep Speaker Embedding ECAPA-TDNN dan Cosine Scoring
====================================================================
Mengimplementasikan:
1. Pemuatan model SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb).
2. Ekstraksi vektor speaker embedding 192 dimensi.
3. Normalisasi L2 embedding.
4. Caching embeddings (menyimpan ke disk format .npy / .npz / .csv).
5. Penghitungan Cosine Similarity score untuk pasangan trial.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml

# Lazy/conditional import untuk SpeechBrain agar modul tetap fleksibel
try:
    from speechbrain.inference.speaker import EncoderClassifier
    SPEECHBRAIN_AVAILABLE = True
except ImportError:
    try:
        from speechbrain.pretrained import EncoderClassifier
        SPEECHBRAIN_AVAILABLE = True
    except ImportError:
        SPEECHBRAIN_AVAILABLE = False


def load_ecapa_config(config_path: str = "configs/default.yaml") -> dict:
    """Membaca parameter ECAPA dari file YAML konfigurasi sentral."""
    cfg_file = Path(config_path)
    if cfg_file.exists():
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            return cfg.get("features", {}).get("ecapa", {
                "model_source": "speechbrain/spkrec-ecapa-voxceleb",
                "savedir": "models/spkrec-ecapa-voxceleb",
                "embedding_dim": 192
            })
    return {
        "model_source": "speechbrain/spkrec-ecapa-voxceleb",
        "savedir": "models/spkrec-ecapa-voxceleb",
        "embedding_dim": 192
    }


class ECAPAExtractor:
    """
    Wrapper ekstraksi speaker embedding ECAPA-TDNN menggunakan SpeechBrain.
    Mendukung caching, normalisasi L2, dan fallback untuk lingkungan testing.
    """
    def __init__(
        self,
        model_source: str = "speechbrain/spkrec-ecapa-voxceleb",
        savedir: str = "models/spkrec-ecapa-voxceleb",
        device: str = "cpu",
        run_opts: Optional[dict] = None,
        use_mock: bool = False
    ):
        self.model_source = model_source
        self.savedir = savedir
        self.device = device
        self.use_mock = use_mock
        self.classifier = None

        if not self.use_mock and SPEECHBRAIN_AVAILABLE:
            try:
                Path(self.savedir).mkdir(parents=True, exist_ok=True)
                opts = run_opts or {"device": self.device}
                self.classifier = EncoderClassifier.from_hparams(
                    source=self.model_source,
                    savedir=self.savedir,
                    run_opts=opts
                )
            except Exception as e:
                print(f"[WARN] Gagal memuat SpeechBrain pretrained model ({e}). Menggunakan mode mock/fallback.")
                self.use_mock = True
        else:
            self.use_mock = True

    def extract_embedding_from_array(
        self,
        audio_signal: np.ndarray,
        sample_rate: int = 16000
    ) -> np.ndarray:
        """
        Mengekstraksi vektor embedding 192-dimensi dari raw audio numpy array.
        Audio dipastikan mono, float32, dan ternormalisasi L2.
        """
        if audio_signal.ndim > 1:
            audio_signal = np.mean(audio_signal, axis=-1)

        audio_signal = audio_signal.astype(np.float32)

        # Mode mock untuk testing cepat atau tanpa koneksi model
        if self.use_mock or self.classifier is None:
            # Deterministic pseudo-embedding berbasis statistik sinyal
            rng = np.random.RandomState(int(np.abs(audio_signal[:min(500, len(audio_signal))]).sum() * 1000) % (2**31 - 1))
            raw_emb = rng.randn(192).astype(np.float32)
            norm = np.linalg.norm(raw_emb)
            return raw_emb / (norm + 1e-12)

        # Ekstraksi melalui SpeechBrain ECAPA-TDNN
        wav_tensor = torch.from_numpy(audio_signal).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embeddings = self.classifier.encode_batch(wav_tensor)
            emb = embeddings.squeeze().cpu().numpy().astype(np.float32)

        # L2-normalization: e = e / ||e||
        norm = np.linalg.norm(emb)
        if norm > 1e-12:
            emb = emb / norm
        return emb

    def extract_embedding_from_file(
        self,
        audio_path: Union[str, Path],
        target_sr: int = 16000
    ) -> np.ndarray:
        """Membaca file audio dan mengekstrak embedding."""
        audio, sr = sf.read(str(audio_path))
        if sr != target_sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        return self.extract_embedding_from_array(audio, sample_rate=target_sr)


def compute_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """
    Menghitung skor Cosine Similarity antara dua vektor embedding:
    s = (emb1 . emb2) / (||emb1|| * ||emb2||)
    """
    emb1 = np.asarray(emb1, dtype=np.float64).flatten()
    emb2 = np.asarray(emb2, dtype=np.float64).flatten()

    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)

    if norm1 < 1e-12 or norm2 < 1e-12:
        return 0.0

    score = np.dot(emb1, emb2) / (norm1 * norm2)
    return float(np.clip(score, -1.0, 1.0))


def cache_embeddings_dataset(
    manifest_df: pd.DataFrame,
    output_dir: str = "features/ecapa",
    extractor: Optional[ECAPAExtractor] = None,
    config_path: str = "configs/default.yaml"
) -> Tuple[Dict[str, np.ndarray], Path]:
    """
    Mengekstrak dan menyimpan embedding untuk seluruh rekaman di manifest ke disk (format .npz & metadata .csv).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if extractor is None:
        cfg = load_ecapa_config(config_path)
        extractor = ECAPAExtractor(
            model_source=cfg.get("model_source", "speechbrain/spkrec-ecapa-voxceleb"),
            savedir=cfg.get("savedir", "models/spkrec-ecapa-voxceleb")
        )

    embeddings_dict = {}
    metadata_records = []

    for _, row in manifest_df.iterrows():
        utt_id = str(row["utt_id"])
        audio_path = str(row["path"])
        speaker_id = str(row["speaker_id"])

        emb = extractor.extract_embedding_from_file(audio_path)
        embeddings_dict[utt_id] = emb

        metadata_records.append({
            "utt_id": utt_id,
            "speaker_id": speaker_id,
            "embedding_dim": len(emb),
            "l2_norm": float(np.linalg.norm(emb))
        })

    # Simpan binary cache .npz
    npz_file = out_path / "ecapa_embeddings.npz"
    np.savez_compressed(npz_file, **embeddings_dict)

    # Simpan metadata CSV
    meta_df = pd.DataFrame(metadata_records)
    csv_file = out_path / "ecapa_metadata.csv"
    meta_df.to_csv(csv_file, index=False)

    print(f"[ECAPA] Berhasil mengekstrak dan menyimpan {len(embeddings_dict)} embedding ke {npz_file}")
    return embeddings_dict, npz_file


def load_cached_embeddings(npz_path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Memuat dictionary embedding dari file cache .npz."""
    npz_data = np.load(str(npz_path))
    return {key: npz_data[key] for key in npz_data.files}


def score_trial_pairs(
    trials_df: pd.DataFrame,
    embeddings_dict: Dict[str, np.ndarray]
) -> pd.DataFrame:
    """
    Menghitung skor Cosine Similarity untuk seluruh pasangan trial pada tabel trials_df.
    Kolom yang diharapkan pada trials_df:
    - 'enroll_utt': ID utterance referensi (atau 'reference_utt')
    - 'test_utt': ID utterance uji (atau 'questioned_utt')
    - 'label': 1 jika same-speaker, 0 jika different-speaker
    """
    df = trials_df.copy()

    enroll_col = "enroll_utt" if "enroll_utt" in df.columns else ("reference_utt" if "reference_utt" in df.columns else df.columns[0])
    test_col = "test_utt" if "test_utt" in df.columns else ("questioned_utt" if "questioned_utt" in df.columns else df.columns[1])

    scores = []
    for _, row in df.iterrows():
        u1 = str(row[enroll_col])
        u2 = str(row[test_col])

        if u1 in embeddings_dict and u2 in embeddings_dict:
            score = compute_cosine_similarity(embeddings_dict[u1], embeddings_dict[u2])
        else:
            score = 0.0
        scores.append(score)

    df["raw_score"] = scores
    return df

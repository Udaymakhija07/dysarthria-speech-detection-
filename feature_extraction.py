import librosa
import numpy as np

def extract_features(file_path, max_len=120):

    try:
        y, sr = librosa.load(file_path, sr=16000)

        # 🔥 SKIP VERY SHORT AUDIO
        if len(y) < 2048:
            return None

        # ===== FEATURES =====
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

        # 🔥 SAFE DELTA
        if mfcc.shape[1] > 9:
            delta = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
        else:
            delta = np.zeros_like(mfcc)
            delta2 = np.zeros_like(mfcc)

        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr)

        feature = np.vstack([mfcc, delta, delta2, chroma, mel])

        # normalize
        feature = (feature - np.mean(feature)) / (np.std(feature) + 1e-6)

        # fix length
        if feature.shape[1] < max_len:
            pad = max_len - feature.shape[1]
            feature = np.pad(feature, ((0,0),(0,pad)), mode='constant')
        else:
            feature = feature[:, :max_len]

        return feature.T

    except Exception as e:
        return None

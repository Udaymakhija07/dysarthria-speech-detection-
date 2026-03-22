import os
import numpy as np
from feature_extraction import extract_features

def build_torgo_dataset(path):

    X, y = [], []

    for group in os.listdir(path):

        if group.startswith("."):
            continue

        group_path = os.path.join(path, group)

        if not os.path.isdir(group_path):
            continue

        for speaker in os.listdir(group_path):

            if speaker.startswith("."):
                continue

            spk_path = os.path.join(group_path, speaker)

            if not os.path.isdir(spk_path):
                continue

            for session in os.listdir(spk_path):

                if not session.startswith("Session"):
                    continue

                session_path = os.path.join(spk_path, session)

                wav_path = os.path.join(session_path, "wav_arrayMic")

                if not os.path.exists(wav_path):
                    continue

                for file in os.listdir(wav_path):

                    if file.startswith("."):
                        continue

                    if file.endswith(".wav"):

                        file_path = os.path.join(wav_path, file)

                        feature = extract_features(file_path)
                        if feature is None:
                            continue

                        X.append(feature)

                        # binary label
                        if group in ["FC", "MC"]:
                            y.append(0)
                        else:
                            y.append(1)

    return np.array(X), np.array(y)

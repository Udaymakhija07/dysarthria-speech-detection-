import os
import numpy as np
from feature_extraction import extract_features

HEALTHY = ["F02", "F03", "F04", "F05"]

def build_uaspeech_dataset(path):

    X, y = [], []

    for speaker in os.listdir(path):

        # 🔥 skip hidden files
        if speaker.startswith("."):
            continue

        spk_path = os.path.join(path, speaker)

        # 🔥 ensure folder
        if not os.path.isdir(spk_path):
            continue

        for file in os.listdir(spk_path):

            if file.startswith("."):
                continue

            if file.endswith(".wav"):

                file_path = os.path.join(spk_path, file)
                feature = extract_features(file_path)

             
                if feature is None:
                    continue
     
                X.append(feature)

                # binary label
                if speaker in HEALTHY:
                    y.append(0)
                else:
                    y.append(1)

    return np.array(X), np.array(y)

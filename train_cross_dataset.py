import numpy as np
from dataset_uaspeech import build_uaspeech_dataset
from dataset_torgo import build_torgo_dataset

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Dropout, Bidirectional, LSTM, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# ===== LOAD =====
X_train, y_train = build_uaspeech_dataset("data/audio/original")
X_test, y_test = build_torgo_dataset("data/torgo")

print("UA Speech:", X_train.shape)
print("TORGO:", X_test.shape)

# ===== NORMALIZE =====
mean = np.mean(X_train)
std = np.std(X_train) + 1e-6

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# ===== MODEL =====
model = Sequential([
    Input(shape=(120, X_train.shape[2])),

    Conv1D(128, 5, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(2),

    Conv1D(256, 3, activation='relu'),
    BatchNormalization(),
    MaxPooling1D(2),

    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.3),

    Bidirectional(LSTM(64)),

    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(0.0003),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(
    monitor='loss',
    patience=3,
    restore_best_weights=True
)

# ===== TRAIN =====
model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# ===== TEST =====
loss, acc = model.evaluate(X_test, y_test)

print("\n🔥 FINAL TORGO ACCURACY:", acc * 100)

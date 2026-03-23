import numpy as np
import librosa
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split


def load_audio(folder, limit=200):
    data = []
    for i, file in enumerate(os.listdir(folder)):
        if file.endswith(".wav"):
            signal, sr = librosa.load(os.path.join(folder, file), sr=16000)
            signal = signal[:16000]  # 1 sec clip
            if len(signal) == 16000:
                data.append(signal)
        if len(data) >= limit:
            break
    return np.array(data)

clean_speech = load_audio("clean_speech_folder/")


noise = load_audio("noise_folder/")


noisy_speech = clean_speech + 0.5 * noise[:len(clean_speech)]


clean_speech = clean_speech / np.max(np.abs(clean_speech))
noisy_speech = noisy_speech / np.max(np.abs(noisy_speech))


def to_spectrogram(data):
    specs = []
    for signal in data:
        spec = np.abs(librosa.stft(signal, n_fft=256))
        specs.append(spec)
    return np.array(specs)

X = to_spectrogram(noisy_speech)
y = to_spectrogram(clean_speech)

X = X.reshape(len(X), -1)
y = y.reshape(len(y), -1)


X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

model = models.Sequential([
    layers.Dense(512, activation='relu', input_shape=(X.shape[1],)),
    layers.Dense(256, activation='relu'),
    layers.Dense(512, activation='relu'),
    layers.Dense(X.shape[1])
])

model.compile(optimizer='adam', loss='mse')


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=16
)

plt.plot(history.history['loss'], label='Training Error')
plt.plot(history.history['val_loss'], label='Validation Error')
plt.xlabel('Epochs')
plt.ylabel('Error (MSE)')
plt.title('Epoch vs Error')
plt.legend()
plt.show()


from sklearn.metrics import mean_squared_error

pred = model.predict(X_val)

mse = mean_squared_error(y_val.flatten(), pred.flatten())

accuracy = (1 - mse) * 100

print("MSE:", mse)
print("Accuracy:", accuracy, "%")
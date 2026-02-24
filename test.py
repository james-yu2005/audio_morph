import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob

import librosa
import librosa.display
import IPython.display as ipd  # Fixed the 'p' to 'P'

# Find all mp3 files
audio_files = glob('*.mp3')

# if len(audio_files) > 0:
#     print(f"Found {len(audio_files)} files. Playing: {audio_files[0]}")
#     # Display the audio player
#     ipd.display(ipd.Audio(audio_files[0]))
# else:
#     print("No .mp3 files found in the current directory.")
    
y, sr = librosa.load(audio_files[0])

print(f'Signal shape: {y.shape}')
print(f'Sampling Rate: {sr} Hz')

# plt.figure(figsize=(10,12))
# librosa.display.waveshow(y, sr=sr, color='b')
# plt.show()

# trim audio to remove blank spots
# y_trimmed, _ = librosa.effects.trim(y)
# plt.figure(figsize=(10,12))
# librosa.display.waveshow(y[20000:21000], sr=sr, color='b')
# plt.show()

# spectogram
D = librosa.stft(y)
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

fig,ax = plt.subplots(figsize=(10,5))
img = librosa.display.specshow(S_db, x_axis='time',y_axis='log',ax=ax)
# fig.colorbar(img, ax=ax, format='f')
plt.show()
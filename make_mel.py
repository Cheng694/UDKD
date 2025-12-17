import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os
input_dir = "D:/ShipEar/4/4_0/"        # 输入音频文件夹
output_dir = "D:/DataSets/ShipEar_Mel/E/"         # 输出 mel 图像文件夹
prefix = "E"                      # 自定义前缀

existing_files = [f for f in os.listdir(output_dir) if f.endswith('.jpg')]
start_idx = len(existing_files)

segment_sec = 3               # 每段 3 秒
overlap = 0.5                 # 重叠率 50%

for fname in os.listdir(input_dir):
    if not fname.lower().endswith(('.wav', '.mp3', '.flac')):
        continue
    path = os.path.join(input_dir, fname)
    print("Processing:", path)

    # 不采样， 单声道
    # 1. 读取音频
    y, sr = librosa.load(path, sr=None, mono=True)
    segment_samples = int(segment_sec * sr)
    hop_samples = int(segment_samples * (1 - overlap))
    total_len = len(y)
    start = 0

    while start + segment_samples <= total_len:
        segment = y[start:start + segment_samples]
        # STFT
        D = librosa.stft(segment, n_fft=2048, hop_length=512, window='hann')
        S = np.abs(D) ** 2
        # Mel 滤波
        mel_S = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=128)
        # 转 dB
        mel_dB = librosa.power_to_db(mel_S, ref=np.max)
        fig = plt.figure(figsize=(2.24, 2.24), dpi=100)
        ax = plt.axes([0, 0, 1, 1])
        librosa.display.specshow(mel_dB, sr=sr, hop_length=512, cmap='magma')
        plt.axis('off')

        out_name = f"{prefix}_{start_idx}.jpg"
        out_path = os.path.join(output_dir, out_name)
        plt.savefig(out_path)
        plt.close(fig)

        start_idx += 1
        start += hop_samples

print("全部 Mel 频谱图已保存至：", output_dir)
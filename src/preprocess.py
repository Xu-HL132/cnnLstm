import numpy as np
import pywt
import scipy.signal as signal


def apply_wavelet_denoising(data, wavelet='db5', level=4):
    """论文2.2.1：软阈值小波去噪"""
    coeff = pywt.wavedec(data, wavelet, mode="per", level=level)
    sigma = (1 / 0.6745) * np.median(np.abs(coeff[-1]) - np.median(coeff[-1]))
    ut = sigma * np.sqrt(2 * np.log(len(data)))
    coeff_t = list(map(lambda x: pywt.threshold(x, ut, 'soft'), coeff))
    reconstructed = pywt.waverec(coeff_t, wavelet, mode="per")
    # 确保长度一致
    return reconstructed[:len(data)]


def remove_baseline_drift(data, sr=4000):
    """论文2.2.2：高通滤波替代rLOESS，去除低频位移伪影（截止20Hz）"""
    sos = signal.butter(4, 20, 'hp', fs=sr, output='sos')
    filtered = signal.sosfilt(sos, data)
    return filtered


def z_score_normalize(data):
    """论文2.2.3：Z-score归一化"""
    mean = np.mean(data)
    std = np.std(data)
    if std < 1e-8:
        return data
    return (data - mean) / std


def preprocess_pipeline(audio_data):
    """
    完整预处理流水线
    Input:  numpy array (N,)
    Output: numpy array (1, N)，适配模型输入 [Batch, 1, 20000]
    """
    # 1. 去除基线漂移
    data = remove_baseline_drift(audio_data)

    # 2. 小波去噪（已启用，对应论文步骤）
    data = apply_wavelet_denoising(data)

    # 3. 长度对齐（小波重构可能有±1误差）
    target_len = len(audio_data)
    if len(data) > target_len:
        data = data[:target_len]
    elif len(data) < target_len:
        data = np.pad(data, (0, target_len - len(data)), 'constant')

    # 4. Z-score归一化
    data = z_score_normalize(data)

    return data[np.newaxis, :].astype(np.float32)
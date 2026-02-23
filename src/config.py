import os

# 路径配置
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_DATA_DIR = os.path.join(ROOT_DIR, 'data', 'raw', 'Respiratory_Sound_Database', 'Respiratory_Sound_Database')

# 音频文件所在的文件夹
AUDIO_DIR = os.path.join(BASE_DATA_DIR, 'audio_and_txt_files')

# 诊断文件 (.csv) 的路径
DIAG_FILE_PATH = os.path.join(BASE_DATA_DIR, 'patient_diagnosis.csv')

WEIGHTS_DIR = os.path.join(ROOT_DIR, 'weights')

# 音频参数
SAMPLE_RATE = 4000
DURATION = 5
INPUT_LEN = SAMPLE_RATE * DURATION  # 20000

# 训练参数
BATCH_SIZE = 16        # 从64降低到16，解决OOM
EPOCHS = 50
LEARNING_RATE = 0.001
NUM_CLASSES = 4

# 类别映射
CLASS_MAP = {
    'COPD': 0,
    'Healthy': 1,
    'Pneumonia': 2,
    'Bronchiectasis': 3
}
ID_TO_CLASS = {v: k for k, v in CLASS_MAP.items()}
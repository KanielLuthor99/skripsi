import os
import random
import numpy as np
import torch

def set_seed(seed: int = 2026):
    """
    Kunci seluruh generator angka acak untuk menjamin reproducibility eksperimen.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[REPRODUCIBILITY] Random seed locked to: {seed}")

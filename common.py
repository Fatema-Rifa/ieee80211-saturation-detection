import os
import platform
import random
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

QUICK_RUN = False

QUICK_RUN = QUICK_RUN or os.environ.get("QUICK_RUN", "0") == "1"

SEED = 42

def set_global_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as _tf
        _tf.random.set_seed(seed)
        _tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass

set_global_seed(SEED)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    HAS_TF = True
except ImportError:
    tf = None
    HAS_TF = False
    print("!" * 100)
    print("WARNING: TensorFlow not found. The Hybrid CNN is SKIPPED and the neural meta-learner is replaced by an "
          "sklearn MLP. Results from this run do not follow the reference configuration.")
    print("!" * 100)

import xgboost as xgb
import lightgbm as lgb

def print_environment_report() -> None:
    print("=" * 100)
    print("ENVIRONMENT / REPRODUCIBILITY REPORT")
    print("=" * 100)
    print(f"Python          : {platform.python_version()}")
    print(f"NumPy           : {np.__version__}")
    print(f"Pandas          : {pd.__version__}")
    print(f"TensorFlow      : {tf.__version__ if HAS_TF else 'NOT INSTALLED'}")
    print(f"XGBoost         : {xgb.__version__}")
    print(f"LightGBM        : {lgb.__version__}")
    print(f"Base seed       : {SEED}")
    print(f"QUICK_RUN       : {QUICK_RUN}")
    print("=" * 100)

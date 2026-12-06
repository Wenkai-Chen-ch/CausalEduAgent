import sys
import platform
import numpy
import pandas
import torch
import jax

import avici
from dowhy import gcm
from causalpfn import CATEEstimator, ATEEstimator

print("=" * 50)
print("EduCFM 因果模块环境测试")
print("=" * 50)

print("Python:", sys.version)
print("CPU架构:", platform.machine())
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("PyTorch:", torch.__version__)
print("JAX:", jax.__version__)

print("-" * 50)

print("[OK] AVICI 因果发现模块")
print("[OK] DoWhy GCM 学情诊断模块")
print("[OK] CausalPFN 干预决策模块")

print("=" * 50)
print("三个因果模块导入测试通过")
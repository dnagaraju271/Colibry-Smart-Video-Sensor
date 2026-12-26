import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import sys
from pathlib import Path

from tf_keras.models import load_model as keras_load_model
from colibry_npu.nnpa_compiler import nnpa_compiler as compiler
from colibry_npu.nnpa_compiler import custom_quantization_tf as qat

# Restore the quantization settings expected by serialized QAT wrappers.
qat.ACTIV_NBITS = 8
qat.WEIGHT_NBITS = 8
qat.WEIGHT_SYMMETRIC = False
qat.WEIGHT_PER_AXIS = False

ROOT = Path(__file__).resolve().parents[2]

MODEL = (
    ROOT
    / "runs/mobilenet_npu_deeper_training_v2/"
      "qat_per_tensor_recovery/"
      "mobilenet_v1_person_detector_qat.h5"
)

if not MODEL.is_file():
    raise FileNotFoundError(f"QAT model not found: {MODEL}")

custom_objects = {
    "DenseQuantizeConfig": qat.DenseQuantizeConfig,
    "ConvQuantizeConfig": qat.ConvQuantizeConfig,
    "OutputQuantizeConfig": qat.OutputQuantizeConfig,
    "NoOpQuantizeConfig": qat.NoOpQuantizeConfig,
}

def load_qat_model(path, *args, **kwargs):
    with qat.quantize_scope(custom_objects):
        return keras_load_model(path, *args, **kwargs)

# Register a compatible loader for this compiler process only.
compiler.load_model = load_qat_model

print("Compiling QAT model with a registered custom-object scope:")
print(MODEL)
print("PTQ is not enabled; the existing QAT model will be loaded directly.")

# Pass the same model and verbose option to the compiler CLI.
sys.argv = ["nnpa-compiler", str(MODEL), "--verbose"]
compiler.cli()

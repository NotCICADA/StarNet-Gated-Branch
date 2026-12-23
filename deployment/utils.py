from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]


def norm(rgb):
    mu = np.array([.4914,.4822,.4465], dtype=np.float32)
    sd = np.array([.247,.2435,.2616], dtype=np.float32)
    return np.ascontiguousarray(((rgb.astype(np.float32)/np.float32(255)-mu)/sd).transpose(0,3,1,2))


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

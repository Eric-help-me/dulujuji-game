from pathlib import Path
import ctypes as C
import numpy as np
lib=C.CDLL(str(Path(__file__).resolve().with_name('libnative_spatial.so')))
lib.dj_features.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_size_t]
lib.dj_features.restype=C.c_int
def spatial_features(x):
 x=np.ascontiguousarray(x,dtype=np.float32)
 assert x.shape[-2:]==(10,10) and x.shape[-3]>=4
 y=np.empty((*x.shape[:-3],8,10,10),np.float32)
 if not lib.dj_features(x.ctypes.data,y.ctypes.data,x.size//(x.shape[-3]*100),x.shape[-3]*100):
  raise ValueError('invalid board')
 return y

"""TensorRT 引擎封装，按 execution context 的 IO 顺序发现输入输出。

使用 torch.cuda.current_stream() 执行 execute_async_v3，使输入拷贝与推理
保持在同一 CUDA stream 上，避免缺少同步导致的数据竞争。
"""

import ctypes


class TrtEngine:
    def __init__(self, path, plugin_path=None):
        import tensorrt as trt

        if plugin_path:
            ctypes.CDLL(plugin_path, mode=ctypes.RTLD_GLOBAL)
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, "")
        with open(path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.in_names, self.out_names = [], []
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.in_names.append(n)
            else:
                self.out_names.append(n)

    def infer(self, feeds):
        import torch

        outs = {}
        for n, t in feeds.items():
            t = t.contiguous()
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, int(t.data_ptr()))
            feeds[n] = t
        for n in self.out_names:
            shp = tuple(self.ctx.get_tensor_shape(n))
            outs[n] = torch.empty(shp, device="cuda", dtype=torch.float32)
            self.ctx.set_tensor_address(n, int(outs[n].data_ptr()))
        ok = self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        assert ok, "TRT execute failed"
        torch.cuda.synchronize()
        return outs

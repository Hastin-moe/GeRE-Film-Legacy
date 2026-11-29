import numpy as np


class Simulator:
    created = 0

    def __init__(self, params):
        Simulator.created += 1
        self.p = params

    def process(self, image):
        p = self.p
        x = np.clip(image * 2 ** p.camera.exposure_compensation_ev * p.enlarger.print_exposure, 0, None)
        x = x / (1 + x)                               # 随便一条压缩曲线
        if p.enlarger.y_filter_shift:
            x[..., 2] *= 1 - 0.01 * p.enlarger.y_filter_shift
        return np.clip(x ** (1 / 2.2), 0, 1)

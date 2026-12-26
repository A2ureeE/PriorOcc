"""Six independent JPEGs into one ordered RGB tensor for the camera student.

An outstanding request holds CPU bytes only. It has no access to the student,
temporal state, labels, or metadata for any other frame. Consumers must push
completed frames in the order in which they were received.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch


def decode_one(path):
    with Image.open(path) as im:
        rgb = im if im.mode=='RGB' else im.convert('RGB')
        small = rgb.resize((704,256),Image.BILINEAR)
        return np.asarray(small,dtype=np.uint8)


class CameraReader:
    """Keep per-view decode and resize in the same worker, ordered on collect."""
    def __init__(self, workers=6, decode=decode_one):
        if not 1<=workers<=6:
            raise ValueError('One to six camera workers')
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.decode = decode

    def submit(self, paths):
        if len(paths)!=6:
            raise ValueError('Expected all six camera JPEGs')
        return tuple(self.pool.submit(self.decode,p) for p in paths)

    @staticmethod
    def collect(ticket):
        if len(ticket)!=6:
            raise ValueError('Incomplete set of views')
        array = np.stack([t.result() for t in ticket])
        if array.shape!=(6,256,704,3) or array.dtype!=np.uint8:
            raise ValueError('Expected six RGB byte arrays at camera resolution')
        return torch.from_numpy(array)

    @staticmethod
    def collect_into(ticket,target):
        """Consume a ticket into caller-owned staging storage in camera order."""
        if (len(ticket)!=6 or target.shape!=(6,256,704,3) or target.device.type!='cpu'
                or target.dtype!=torch.uint8 or not target.is_contiguous()):
            raise ValueError('Need six requests and one contiguous CPU camera batch')
        array = target.numpy()
        for j,future in enumerate(ticket):
            view = future.result()
            if view.dtype!=np.uint8 or view.shape!=array[j].shape:
                raise ValueError('Wrong camera frame')
            np.copyto(array[j],view,casting='no')
        return target

    def __call__(self, paths):
        return self.collect(self.submit(paths))

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.pool.shutdown(wait=True)

"""Read single tensors of a Hugging Face Hub checkpoint without downloading its shards.

A .safetensors file starts with an 8-byte header length and a JSON header that lists
every tensor's dtype, shape and byte range. `RemoteCheckpoint` fetches the headers (a few
MB for a multi-terabyte model) and then reads any tensor with one HTTP range request:

    ck = RemoteCheckpoint("moonshotai/Kimi-K3")
    ck.shapes()                                   # {name: (dtype, shape)} for every tensor
    t = ck.tensor("language_model.model.layers.40.block_sparse_moe.experts.0.w1.weight_packed")

This is what lets `bantam fit` count a model's parameters exactly, and the experiments
check the MXFP4 reader on real Kimi K3 expert weights, from a machine that could never
hold the model.
"""
import json
import struct

import torch

from ..qweights import _ST_DTYPES


class RemoteCheckpoint:
    def __init__(self, repo, revision=None, token=None, files=None, fs=None):
        """fs: any fsspec filesystem holding `repo` as a directory (default: the hub)."""
        self.repo, self.revision = repo, revision
        if fs is None:
            from huggingface_hub import HfFileSystem
            fs = HfFileSystem(token=token)
        self.fs = fs
        root = repo if revision is None else f"{repo}@{revision}"
        self.root = root
        if files is None:
            files = sorted(f["name"] for f in self.fs.ls(root, detail=True)
                           if f["name"].endswith(".safetensors"))
        else:
            files = [f"{root}/{f}" for f in files]
        self.files = files
        self._headers = {}
        self._where = None

    def header(self, path):
        """(parsed header, data offset) of one shard; cached."""
        if path not in self._headers:
            with self.fs.open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            self._headers[path] = (h, 8 + n)
        return self._headers[path]

    def index(self, files=None):
        """{tensor name: (shard path, dtype, shape, (start, end))} over the given shards
        (default: all of them; one small request per shard)."""
        out = {}
        for path in (self.files if files is None else files):
            h, base = self.header(path)
            for name, v in h.items():
                a, b = v["data_offsets"]
                out[name] = (path, v["dtype"], tuple(v["shape"]), (base + a, base + b))
        if files is None:
            self._where = out
        return out

    def shapes(self):
        idx = self._where or self.index()
        return {k: (v[1], v[2]) for k, v in idx.items()}

    def tensor(self, name, where=None):
        """One tensor, by a single ranged read."""
        path, dt, shape, (a, b) = (where or self._where or self.index())[name]
        with self.fs.open(path, "rb") as f:
            f.seek(a)
            buf = bytearray(f.read(b - a))
        return torch.frombuffer(buf, dtype=_ST_DTYPES[dt]).reshape(shape)

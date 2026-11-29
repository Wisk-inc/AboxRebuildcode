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
            files = self._model_files(root)
        else:
            files = [f"{root}/{f}" for f in files]
        self.files = files
        self._headers = {}
        self._where = None
        self._flat = None
        self._cache = {}
        self.requests = self.bytes_read = 0        # ranged requests made for tensor data

    def _model_files(self, root):
        """The shards of the model: those model.safetensors.index.json names when there is
        one, else model.safetensors, else every .safetensors file. A repository may hold a
        second copy of the weights in another layout (Mistral's consolidated.safetensors)."""
        names = sorted(f["name"] for f in self.fs.ls(root, detail=True))
        st = [n for n in names if n.endswith(".safetensors")]
        index = f"{root}/model.safetensors.index.json"
        if index in names:
            with self.fs.open(index, "rb") as f:
                listed = sorted(set(json.loads(f.read())["weight_map"].values()))
            return [f"{root}/{n}" for n in listed]
        if f"{root}/model.safetensors" in st:
            return [f"{root}/model.safetensors"]
        return st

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

    @property
    def where(self):
        """{tensor name: (shard, dtype, shape, start, end)}: the layout of
        store.LocalCheckpoint.where, so a hub repository can stand in for a local
        directory as the source of `bantam quantize --remote`."""
        if self._flat is None:
            idx = self._where or self.index()
            self._flat = {k: (v[0], v[1], v[2], v[3][0], v[3][1]) for k, v in idx.items()}
        return self._flat

    def prefetch(self, names, gap=1 << 20, limit=1 << 30):
        """Read the given tensors with as few ranged requests as possible: byte ranges of
        one shard that are at most `gap` apart are fetched together (up to `limit` bytes
        per request). The bytes wait in a cache until tensor() asks for them."""
        idx = self._where or self.index()
        todo = sorted((idx[n][0], idx[n][3][0], idx[n][3][1], n) for n in names if n not in self._cache)
        run = []

        def flush():
            if not run:
                return
            path, a, b = run[0][0], run[0][1], max(r[2] for r in run)
            blob = self.fs.cat_file(path, start=a, end=b) if b > a else b""
            self.requests += 1
            self.bytes_read += b - a
            for _, ta, tb, n in run:
                self._cache[n] = blob[ta - a:tb - a]
            run.clear()

        for item in todo:
            if run and (item[0] != run[0][0] or item[1] - max(r[2] for r in run) > gap
                        or item[2] - run[0][1] > limit):
                flush()
            run.append(item)
        flush()

    def tensor(self, name, where=None, raw=False, index=None):
        """One tensor, by a single ranged read (or from the prefetch cache). raw=True
        returns its bytes as uint8 in its shape (for the 1-byte formats: FP8, packed FP4,
        E8M0 scales). index=i reads only slice i along the first dimension."""
        path, dt, shape, (a, b) = (where or self._where or self.index())[name]
        if index is not None:
            step = (b - a) // shape[0]
            a, b, shape = a + index * step, a + (index + 1) * step, shape[1:]
            buf = bytearray(self.fs.cat_file(path, start=a, end=b))
            self.requests += 1
            self.bytes_read += b - a
        elif name in self._cache and where is None:
            buf = bytearray(self._cache.pop(name))
        else:
            buf = bytearray(self.fs.cat_file(path, start=a, end=b)) if b > a else bytearray()
            self.requests += 1
            self.bytes_read += b - a
        dtype = torch.uint8 if raw else _ST_DTYPES[dt]
        t = torch.frombuffer(buf, dtype=dtype) if buf else torch.empty(0, dtype=dtype)
        return t.reshape(shape)

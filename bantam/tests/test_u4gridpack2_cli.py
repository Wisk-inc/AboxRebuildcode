"""GridPack v2 through the CLI: pack-era5 --format 2, and bantam weather reading it gives
exactly the data (and the training run) that a v1 pack gives."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_weather_cli import CPU, W, hours6, make_era5, train  # noqa: E402

from bantamtrain.cli import pack_era5  # noqa: E402
from bantamtrain.data import gridpack  # noqa: E402


def test_pack_era5_format2_and_weather_reads_it(tmp_path):
    d1 = str(tmp_path / "v1")
    make_era5(d1, hours6("2017-12-20", 80))
    d2 = str(tmp_path / "v2")
    shutil.copytree(d1, d2)
    pack_era5.main(["--data", d1, "--chunk", "16"])
    pack_era5.main(["--data", d2, "--chunk", "16", "--format", "2", "--level", "3"])
    s1 = json.load(open(os.path.join(d1, "pack_stats.json")))
    s2 = json.load(open(os.path.join(d2, "pack_stats.json")))
    assert "format" not in s1 and s2["format"] == 2 and s2["predictor"] == "lpc"
    assert s2["per_channel"] == s1["per_channel"]                # same errors: same values
    g1 = gridpack.GridPack(os.path.join(d1, "fields.gridpack"))
    g2 = gridpack.GridPack(os.path.join(d2, "fields.gridpack"))
    assert (g1.version, g2.version) == (1, 2)
    meta = json.load(open(os.path.join(d2, "meta.json")))
    assert W.field_source(d2, meta)[0] == "gridpack"
    a, b = W.ERA5(d1, CPU), W.ERA5(d2, CPU)
    assert a.source == b.source == "gridpack" and bool((a.x == b.x).all())
    r1 = train(d1, tmp_path / "o1", "w1", budget="2e9")
    r2 = train(d2, tmp_path / "o2", "w2", budget="2e9")
    assert r1["data_source"] == r2["data_source"] == "gridpack"
    assert r1["final"]["val_loss"] == r2["final"]["val_loss"]


def test_pack_era5_default_is_format1(tmp_path):
    d = str(tmp_path)
    make_era5(d, hours6("2017-12-20", 40))
    pack_era5.main(["--data", d, "--chunk", "16"])
    assert open(os.path.join(d, "fields.gridpack"), "rb").read(6) == gridpack.MAGIC
    y = gridpack.GridPack(os.path.join(d, "fields.gridpack")).read_all()
    x = np.load(os.path.join(d, "fields.npy"))
    assert y.shape == x.shape


def test_pack_era5_predictor_needs_format2(tmp_path):
    d = str(tmp_path)
    make_era5(d, hours6("2017-12-20", 20))
    with pytest.raises(SystemExit):
        pack_era5.main(["--data", d, "--predictor", "delta"])     # would silently write v1
    assert not os.path.exists(os.path.join(d, "fields.gridpack"))

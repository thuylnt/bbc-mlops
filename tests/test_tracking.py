import yaml

from common import ROOT
from tracking import choose_uri, flatten, pointer_md5


def test_fallback_when_the_server_is_down(make_cfg):
    cfg = make_cfg("tracking.uri=http://127.0.0.1:9", "tracking.timeout_seconds=0.5").tracking
    assert choose_uri(cfg) == (cfg.fallback_uri, True)


def test_hash_comes_from_the_dvc_pointer(make_cfg):
    pointer = make_cfg().data.raw_pointer
    expected = yaml.safe_load((ROOT / pointer).read_text(encoding="utf-8"))["outs"][0]["md5"]
    assert pointer_md5(pointer) == expected and len(expected) == 32


def test_flatten():
    assert flatten({"model": {"C": 2}, "seed": 42}) == {"model.C": 2, "seed": 42}

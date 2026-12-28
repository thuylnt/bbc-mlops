import pytest
import yaml

from common import ROOT, check_upstream, upstream_config, write_json


@pytest.mark.parametrize("model", ["logreg", "naive_bayes", "lstm"])
def test_each_model_has_a_config_and_a_dvc_stage(make_cfg, model):
    assert make_cfg(f"model={model}").model.name == model
    pipeline = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
    assert model in pipeline["stages"]["train"]["foreach"]


def test_command_line_override(make_cfg):
    assert make_cfg("model=logreg", "model.C=7").model.C == 7


def test_stale_features_are_refused(make_cfg, tmp_path):
    write_json(tmp_path / "config.json", upstream_config(make_cfg()))
    check_upstream(make_cfg(), tmp_path / "config.json", ["preprocessing", "features"])
    with pytest.raises(ValueError, match="preprocessing"):
        check_upstream(make_cfg("preprocessing.normalizer=stem"), tmp_path / "config.json",
                       ["preprocessing", "features"])

import yaml

from utils.options import load_config, to_dict


def test_defaults_lock_the_paper_and_irra_values():
    cfg = load_config()
    assert (cfg.protocol, cfg.seed, cfg.solver.num_epoch) == ("fixed_final_60", 1, 60)
    assert (cfg.data.img_size, cfg.data.text_length, cfg.data.batch_size) == ((384, 128), 77, 64)
    assert (cfg.model.la_hidden, cfg.model.la_dim) == (256, 1024)
    assert (cfg.nta.rate, cfg.nta.p1, cfg.nta.p2, cfg.nta.refresh_max_age) == (0.2, 0.6, 0.8, 5)
    assert (cfg.loss.temperature, cfg.loss.lambda_intra) == (0.02, 0.1)
    assert (cfg.solver.lr, cfg.solver.eps, cfg.solver.la_lr_factor, cfg.solver.precision) == (
        1e-5,
        1e-3,
        5.0,
        "amp_fp16",
    )
    assert (cfg.eval.alpha, cfg.eval.beta, cfg.eval.checkpoint) == (0.25, 0.75, "final")


def test_overrides_after_loading_saved_config():
    saved = to_dict(load_config(overrides=["data.batch_size=32", "nta.enabled=false"]))
    cfg = load_config(raw=saved, overrides=["data.batch_size=16", "seed=2"])
    assert cfg.data.batch_size == 16
    assert cfg.seed == 2
    assert cfg.nta.enabled is False


def test_base_inheritance_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 3\nnta:\n  rate: 0.3\n", encoding="utf-8")
    (tmp_path / "exp.yaml").write_text(
        "_base_: base.yaml\nname: exp\nnta:\n  enabled: false\n", encoding="utf-8"
    )
    cfg = load_config(str(tmp_path / "exp.yaml"), ["runtime.num_workers=0"])
    assert (cfg.name, cfg.seed, cfg.nta.rate, cfg.nta.enabled, cfg.runtime.num_workers) == (
        "exp",
        3,
        0.3,
        False,
        0,
    )


def test_exported_yaml_keeps_defaults(tmp_path):
    path = tmp_path / "local.yaml"
    cfg = load_config()
    path.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8")
    assert load_config(str(path)) == cfg

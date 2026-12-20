import pytest
import torch

from tt_flexray import config

pytestmark = pytest.mark.weights


@pytest.fixture(scope="module")
def flagship():
    from tt_flexray.reference.members import load_member
    return load_member(config.FLAGSHIP)


def test_pinned_files_hash_to_the_pins():
    for m in config.MEMBERS:
        config.member_dir(m)


def test_tampered_file_is_rejected(tmp_path):
    d = tmp_path / "members" / config.FLAGSHIP
    d.mkdir(parents=True)
    src = config.member_dir(config.FLAGSHIP, check=False)
    for f in config.MEMBER_FILES:
        (d / f).write_bytes((src / f).read_bytes()[:64] if f == "model.safetensors" else (src / f).read_bytes())
    with pytest.raises(ValueError, match="sha256"):
        config.member_dir(config.FLAGSHIP, tmp_path)


def test_member_is_the_published_architecture(flagship):
    assert sum(p.numel() for p in flagship.parameters()) == 101_402_493
    assert [b.layers[0].out_channels for b in flagship.down_blocks] == [64, 128, 256, 512, 512, 720, 1024]


def test_device_plan_reproduces_the_flagship_at_256(flagship):
    from tt_flexray.reference.decompositions import forward_plan
    from tt_flexray.tt.layout import prepare_plan
    torch.manual_seed(0)
    x = torch.rand(1, 1, 256, 256)
    with torch.inference_mode():
        ref = flagship(x)
        got = forward_plan(prepare_plan(flagship), x)["logits"]
    assert (got - ref).abs().max() < 1e-3 * ref.abs().max()


def test_ensemble_is_mean_of_member_sigmoids():
    from tt_flexray.reference.members import load_segmenter
    seg = load_segmenter(config.MEMBERS[:2])
    x = torch.rand(1, 1, 256, 256)
    with torch.inference_mode():
        pred = seg.predict(x)
        xp = seg.preprocess(x)
        mean = torch.stack([torch.sigmoid(m(xp)) for m in seg.models]).mean(0)
    assert torch.allclose(pred.probabilities, mean, atol=1e-6)


def test_split_input_is_exact_in_fp32_and_removes_the_input_rounding_error(flagship):
    """The enc0 NRMSE of the device without the split (0.052 on the chest sample) is the bf16 rounding of the
    image; feeding (hi, lo) brings the bf16-input emulation back near fp32."""
    import numpy as np
    from tt_flexray.reference import decompositions as dec
    from tt_flexray._vendor.tt_med_common.unet.compare import metrics
    from tt_flexray.tt.layout import prepare_plan
    goldens = config.Path(__file__).resolve().parents[3] / "goldens/tensors/chest_pa_cc0"
    if not (goldens / "flux0375/enc0.npy").exists():
        pytest.skip("fp32 goldens not generated (not in git): run scripts/make_goldens.py --samples chest_pa_cc0.jpg")
    x = torch.from_numpy(np.load(goldens / "input.npy"))
    ref = torch.from_numpy(np.load(goldens / "flux0375/enc0.npy"))
    errs = {}
    with torch.inference_mode():
        for split in (False, True):
            plan = prepare_plan(flagship, split)
            plan.down = plan.down[:1]
            exact = dec.run_block(plan.down[0], dec.device_input(x, split), plan.eps)[:, :64]
            rounded = dec.run_block(plan.down[0], dec.device_input(x, split).bfloat16().float(), plan.eps)[:, :64]
            assert metrics(exact, ref)["nrmse"] < 1e-5
            errs[split] = metrics(rounded, ref)["nrmse"]
    assert errs[False] > 0.03 and errs[True] < 0.005, errs

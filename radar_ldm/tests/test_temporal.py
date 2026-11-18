"""CPU tests for the temporal multi-frame conditioning (POST-TEST SUPPLEMENTARY, radar_ldm/temporal.py).

Run: python -m pytest radar_ldm/tests/test_temporal.py -q
Real-data tests use TRAIN / VALIDATION frames only (never the test split) and are skipped if the dataset is absent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import radar_ldm.temporal as T  # noqa: E402
from radar_ldm.models import RadarLatentDenoiser  # noqa: E402

DS = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MK = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
LC = Path.home() / "datasets/zjufast/latent_cache_ae_v1"
real = pytest.mark.skipif(not DS.exists(), reason="dataset not available")


def test_trilinear_gather_matches_grid_sample():
    torch.manual_seed(0)
    f = torch.randn(2, 3, 5, 6, 7, dtype=torch.float64)
    coords = torch.rand(2, 5, 6, 7, 3, dtype=torch.float64) * torch.tensor([6.0, 7.0, 8.0], dtype=torch.float64) - 1
    out, cov = T.trilinear_gather(f, coords)
    # grid_sample: grid[...,0]=x (W), [...,1]=y (H), [...,2]=z (D); align_corners=True maps -1..1 to 0..n-1
    n = torch.tensor([7, 6, 5], dtype=torch.float64)
    g = torch.stack([coords[..., 2], coords[..., 1], coords[..., 0]], -1) / (n - 1) * 2 - 1
    ref = F.grid_sample(f, g, mode="bilinear", padding_mode="zeros", align_corners=True)
    assert torch.allclose(out, ref, atol=1e-10)
    inside = ((coords >= 0) & (coords <= torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64))).all(-1)
    assert torch.allclose(cov[:, 0][inside], torch.ones_like(cov[:, 0][inside]))


def test_row_gather_equals_elementwise_gather_values_and_grads():
    """trilinear_gather_rows (TPU-friendly, 2026-11-18) must give the same values and gradients as trilinear_gather."""
    torch.manual_seed(1)
    for dt, tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
        f = torch.randn(2, 5, 6, 7, 9, dtype=dt, requires_grad=True)
        coords = torch.rand(2, 6, 7, 9, 3, dtype=dt) * torch.tensor([8.0, 9.0, 11.0], dtype=dt) - 1.5
        a, ca = T.trilinear_gather(f, coords)
        g = torch.randn_like(a)
        (ga,) = torch.autograd.grad((a * g).sum() + ca.sum(), f)
        b, cb = T.trilinear_gather_rows(f, coords)
        (gb,) = torch.autograd.grad((b * g).sum() + cb.sum(), f)
        assert torch.allclose(a, b, atol=tol, rtol=0) and torch.allclose(ca, cb, atol=tol, rtol=0)
        assert torch.allclose(ga, gb, atol=tol * 10, rtol=0)


def test_model_gather_options_agree():
    torch.manual_seed(2)
    m1 = T.TemporalRadarLatentDenoiser(width=8, K=3, gather="elem")
    m2 = T.TemporalRadarLatentDenoiser(width=8, K=3, gather="rows")
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        m1.frame_logits.copy_(torch.tensor([0.3, -0.1, 0.2]))
        m2.frame_logits.copy_(torch.tensor([0.3, -0.1, 0.2]))
    T_ = np.eye(4); T_[:3, :3] = [[np.cos(0.2), -np.sin(0.2), 0], [np.sin(0.2), np.cos(0.2), 0], [0, 0, 1]]; T_[0, 3] = 0.3
    c = torch.from_numpy(np.stack([T.identity_coords(), T.warp_coords(T_), T.warp_coords(T_ @ T_)])).float()[None]
    inp = {"radar": torch.randn(1, 3, 2, 128, 32, 128), "coords": c, "valid": torch.tensor([[True, True, True]])}
    a, b = m1.encode_radar(inp), m2.encode_radar(inp)
    for x, y in zip(a if isinstance(a, (list, tuple)) else [a], b if isinstance(b, (list, tuple)) else [b]):
        assert torch.allclose(x, y, atol=1e-5)


def test_identity_coords_reproduce_input():
    f = torch.randn(1, 4, *T.FEAT)
    c = torch.from_numpy(T.identity_coords())[None]
    out, cov = T.trilinear_gather(f, c)
    assert torch.allclose(out, f, atol=1e-6) and torch.allclose(cov, torch.ones_like(cov))


def test_identity_transform_gives_identity_coords():
    c = T.warp_coords(np.eye(4))
    ident = T.identity_coords()
    ok = np.ones(c.shape[:3], bool)
    ok[0] = False  # range 0: azimuth/elevation undefined at the origin
    assert np.abs(c[ok] - ident[ok]).max() < 1e-3


def test_pure_yaw_shifts_azimuth_index():
    """A yaw of +2 azimuth feature bins (left) moves a static point to a smaller azimuth in the new frame."""
    da = 2 * AZBIN
    cur_from_world_yaw = np.eye(4)
    c, s = np.cos(da), np.sin(da)
    world_from_cur = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    past_from_cur = world_from_cur  # past = world frame
    coords = T.warp_coords(past_from_cur)
    ident = T.identity_coords()
    d = coords[1:, :, 5:-5, 2] - ident[1:, :, 5:-5, 2]
    assert np.allclose(d, 2.0, atol=1e-3)
    del cur_from_world_yaw


AZBIN = 2 * T.AZ / T.CUBE[2] * T.FEAT_STRIDE[2]


def _copy_weights(src, dst):
    sd = src.state_dict()
    missing, unexpected = dst.load_state_dict(sd, strict=False)
    assert unexpected == [] and missing == ["frame_logits"]


def test_all_past_invalid_equals_single_frame_model():
    torch.manual_seed(0)
    single = RadarLatentDenoiser(width=8).eval()
    temp = T.TemporalRadarLatentDenoiser(width=8, K=3).eval()
    _copy_weights(single, temp)
    with torch.no_grad():
        temp.frame_logits.copy_(torch.tensor([0.3, -1.0, 2.0]))
    r = torch.randn(2, 2, 128, 32, 128)
    inp = {"radar": torch.stack([r, torch.randn_like(r), torch.randn_like(r)], 1),
           "coords": torch.from_numpy(T.identity_coords())[None, None].expand(2, 3, *T.FEAT, 3).clone(),
           "valid": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])}
    with torch.no_grad():
        a = single.encode_radar(r)
        b = temp.encode_radar(inp)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-5)


def test_repeated_current_frames_equal_single_frame():
    torch.manual_seed(1)
    single = RadarLatentDenoiser(width=8).eval()
    temp = T.TemporalRadarLatentDenoiser(width=8, K=3).eval()
    _copy_weights(single, temp)
    r = torch.randn(1, 2, 128, 32, 128)
    inp = {"radar": r[:, None].expand(1, 3, *r.shape[1:]).clone(),
           "coords": torch.from_numpy(T.identity_coords())[None, None].expand(1, 3, *T.FEAT, 3).clone(),
           "valid": torch.ones(1, 3)}
    with torch.no_grad():
        for x, y in zip(single.encode_radar(r), temp.encode_radar(inp)):
            assert torch.allclose(x, y, atol=1e-5)


def test_gradients_reach_fusion_logits_and_past_frames():
    torch.manual_seed(2)
    temp = T.TemporalRadarLatentDenoiser(width=8, K=3)
    r = torch.randn(1, 3, 2, 128, 32, 128, requires_grad=True)
    c = torch.from_numpy(T.identity_coords())[None, None].expand(1, 3, *T.FEAT, 3).clone()
    c[:, 1:, ..., 2] += 0.37  # fractional shift
    feats = temp.encode_radar({"radar": r, "coords": c, "valid": torch.ones(1, 3)})
    sum(f.pow(2).mean() for f in feats).backward()
    assert temp.frame_logits.grad is not None and temp.frame_logits.grad.abs().sum() > 0
    assert r.grad[:, 1:].abs().sum() > 0


@real
def test_dataset_causality_and_validity_rules():
    ds = T.TemporalRadarLidarLatentData(DS, MK, "validation", LC, K=3)
    seqs = {s for s, _ in ds.frames}
    for seq, fid in ds.frames[:: max(1, len(ds.frames) // 400)]:
        for k, pf, rel, reason in ds.past_info(seq, fid):
            if pf is not None:
                assert int(pf) == int(fid) - k  # strictly past, same sequence, exact offset
                assert (DS / seq / "range_image_pairs" / f"{pf}.npz").exists()
                assert reason == "ok"
            if int(fid) - k < 0:
                assert reason == "sequence_start"
    assert all(s in json.load(open(DS / "splits.json"))["sequences"]["validation"] for s in seqs)
    with pytest.raises(PermissionError):
        T.TemporalRadarLidarLatentData(DS, MK, "test", LC, K=3)


@real
def test_dataset_items_and_modes():
    ds = T.TemporalRadarLidarLatentData(DS, MK, "validation", LC, K=3)
    i = 10  # frame 10 of the first validation sequence: two valid past frames
    inp, lat, gr, go, va, idx = ds[i]
    assert inp["radar"].shape == (3, 2, 128, 32, 128) and inp["coords"].shape == (3, *T.FEAT, 3)
    assert inp["valid"].tolist() == [1.0, 1.0, 1.0]
    assert torch.equal(inp["radar"][0], ds.__class__.__mro__[1].__getitem__(ds, i)[0])
    assert not torch.equal(inp["radar"][1], inp["radar"][0])
    ds.mode = "repeat"
    rep = ds[i][0]
    assert torch.equal(rep["radar"][1], rep["radar"][0])
    ds.mode = "single"
    assert ds[i][0]["valid"].tolist() == [1.0, 0.0, 0.0]
    ds.mode, ds.p_drop = "aligned", 1.0
    assert ds[i][0]["valid"].tolist() == [1.0, 0.0, 0.0]


@real
def test_warp_improves_alignment_on_real_pairs():
    """Pose warping of the past radar cube (input resolution) must increase its correlation with the current cube on
    turning motion (|yaw| > 8 deg, frames t-2 -> t, TRAIN split). Also fixes the cube azimuth sign (CUBE_SIGN)."""
    torch.set_num_threads(8)
    train = json.load(open(DS / "splits.json"))["sequences"]["train"]
    rng = np.random.default_rng(1)
    pairs = []
    for s in sorted(train):
        z = np.load(DS / s / "radar_poses.npz")
        W, ok = z["world_from_radar"], z["pose_interpolation_valid"]
        for i in range(2, len(W)):
            rel = np.linalg.inv(W[i - 2]) @ W[i]
            if ok[i] and ok[i - 2] and abs(np.degrees(np.arctan2(rel[1, 0], rel[0, 0]))) > 8:
                pairs.append((s, i))
    sel = [pairs[j] for j in rng.choice(len(pairs), 12, replace=False)]

    def corr(a, b, cov):
        m = (cov[0, 0] > 0.99) & (torch.arange(128).view(128, 1, 1) >= 8)
        x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
        return float((x * y).sum() / torch.sqrt((x * x).sum() * (y * y).sum()))

    better = 0
    for s, i in sel:
        W = np.load(DS / s / "radar_poses.npz")["world_from_radar"]
        cur = torch.from_numpy(np.load(DS / s / "range_image_pairs" / f"{i:06d}.npz")["radar_power"].astype(np.float32))
        past = torch.from_numpy(np.load(DS / s / "range_image_pairs" / f"{i - 2:06d}.npz")["radar_power"].astype(np.float32))
        c = torch.from_numpy(T.warp_coords(np.linalg.inv(W[i - 2]) @ W[i], stride=(1, 1, 1)))[None]
        w, cov = T.trilinear_gather(past[None, None], c)
        i0 = torch.from_numpy(T.identity_coords(stride=(1, 1, 1)))[None]
        w0, cov0 = T.trilinear_gather(past[None, None], i0)
        better += corr(cur, w[0, 0], cov) > corr(cur, w0[0, 0], cov0)
    assert better >= 0.6 * len(sel), better


# ---- input-space alignment (warp_space="input" / gather="input", added 2026-11-18 for TPU throughput) ----
def _rel(yaw=0.12, tx=0.25, ty=-0.05):
    R = np.eye(4)
    R[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    R[:3, 3] = [tx, ty, 0.0]
    return R


def test_warp_cube_equals_trilinear_gather_on_input_grid():
    torch.manual_seed(3)
    r = torch.randn(2, *T.CUBE).half()
    rel = _rel()
    a = T.warp_cube(r, rel).float()
    c = torch.from_numpy(T.warp_coords(rel, stride=(1, 1, 1)))[None]
    b, _ = T.trilinear_gather(r.float()[None], c)
    assert torch.allclose(a, b[0], atol=2e-3, rtol=1e-3)  # fp16 output


def test_feature_coverage_equals_gather_coverage():
    rel = _rel(0.3, 0.6, 0.2)
    cov = T.feature_coverage(rel)
    _, ref = T.trilinear_gather(torch.zeros(1, 1, *T.FEAT), torch.from_numpy(T.warp_coords(rel))[None])
    assert torch.allclose(cov, ref[0], atol=1e-5) and float(cov.min()) < 0.5  # some voxels leave the past FOV


def test_input_mode_model_matches_single_frame_and_trains_fusion():
    torch.manual_seed(4)
    single = RadarLatentDenoiser(width=8).eval()
    temp = T.TemporalRadarLatentDenoiser(width=8, K=3, gather="input").eval()
    _copy_weights(single, temp)
    r = torch.randn(1, 2, 128, 32, 128)
    ones = torch.ones(1, 3, 1, *T.FEAT)
    rep = {"radar": r[:, None].expand(1, 3, *r.shape[1:]).clone(), "cov": ones, "valid": torch.ones(1, 3)}
    drop = {"radar": torch.randn(1, 3, 2, 128, 32, 128), "cov": ones, "valid": torch.tensor([[1.0, 0.0, 0.0]])}
    drop["radar"][:, 0] = r
    with torch.no_grad():
        for x, y, z in zip(single.encode_radar(r), temp.encode_radar(rep), temp.encode_radar(drop)):
            assert torch.allclose(x, y, atol=1e-5) and torch.allclose(x, z, atol=1e-5)
    temp.train()
    rr = torch.randn(1, 3, 2, 128, 32, 128, requires_grad=True)
    cov = ones.clone()
    cov[:, 1, :, :4] = 0.0  # part of the current grid not covered by the past frame
    sum(f.pow(2).mean() for f in temp.encode_radar({"radar": rr, "cov": cov, "valid": torch.ones(1, 3)})).backward()
    assert temp.frame_logits.grad.abs().sum() > 0 and rr.grad[:, 1:].abs().sum() > 0


def test_input_mode_has_no_device_gather():
    """The point of input mode: the model's forward contains no gather/scatter (alignment happens in the loader)."""
    temp = T.TemporalRadarLatentDenoiser(width=8, K=3, gather="input")
    called = []
    orig = torch.gather
    torch.gather = lambda *a, **k: (called.append(1), orig(*a, **k))[1]
    try:
        temp.encode_radar({"radar": torch.randn(1, 3, 2, 128, 32, 128), "cov": torch.ones(1, 3, 1, *T.FEAT),
                           "valid": torch.ones(1, 3)})
    finally:
        torch.gather = orig
    assert not called


@real
def test_input_mode_dataset_items():
    ds = T.TemporalRadarLidarLatentData(DS, MK, "validation", LC, K=3, warp_space="input")
    ref = T.TemporalRadarLidarLatentData(DS, MK, "validation", LC, K=3)
    i = 10
    inp, raw = ds[i][0], ref[i][0]
    assert set(inp) == {"radar", "cov", "valid"} and inp["cov"].shape == (3, 1, *T.FEAT)
    assert inp["valid"].tolist() == [1.0, 1.0, 1.0] and torch.equal(inp["radar"][0], raw["radar"][0])
    seq, fid = ds.frames[i]
    rel = [p[2] for p in ds.past_info(seq, fid)]
    for k in (1, 2):
        assert torch.equal(inp["radar"][k], T.warp_cube(raw["radar"][k], rel[k - 1]))
        assert torch.allclose(inp["cov"][k], T.feature_coverage(rel[k - 1]))
    ds.mode = "noalign"
    na = ds[i][0]
    assert torch.equal(na["radar"][1], raw["radar"][1]) and torch.equal(na["cov"], torch.ones_like(na["cov"]))
    ds.mode = "single"
    assert ds[i][0]["valid"].tolist() == [1.0, 0.0, 0.0]

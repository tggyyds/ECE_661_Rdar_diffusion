"""Does the frozen LiDAR-AE latent encode UNKNOWN-region patterns? (CPU, validation frames only, no training)

Uses the existing AE checkpoint (~/Lotus-range-aware-v2/outputs/lidar_autoencoder_50k/final, same architecture as
the planned AE, trained earlier on unmasked labels) purely as an analysis instrument.

Measurements on N validation frames (seeded, stratified by sequence):
  1. HOLE pattern: per-pixel HOLE frequency map and its column periodicity (is it a fixed sensor pattern?)
  2. Reconstruction at HOLE pixels: mean decoded occupancy prob on HOLE vs OCCUPIED vs FREE pixels
     -> does the AE reproduce the holes (i.e. the latent carries them)?
  3. Latent sensitivity: encode GT and GT-with-HOLEs-filled (mean range of occupied 8-neighbours);
     relative latent change overall and per latent row
  4. OUTFOV latent rows: across-frame std of latent cells whose receptive rows are entirely outside band_any
     vs inside -> constant bias (harmless) or frame-dependent content
Outputs: out/ae_unknown_probe.json, out/V2_ae_unknown.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools" / "vendor"))
from lidar_autoencoder import LidarAutoencoder  # noqa: E402
from obs_mask_io import ObsMaskStore  # noqa: E402

DATA = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
MASKS = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
AE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Lotus-range-aware-v2/outputs/lidar_autoencoder_50k/final/lidar_autoencoder.pt"
TAG = sys.argv[2] if len(sys.argv) > 2 else "old_ae"
OUT = HERE / "out"
H, W = 128, 512


def unpack(b):
    return np.unpackbits(b)[: H * W].reshape(H, W).astype(bool)


def fill_holes(rng, occ, hole):
    """Fill HOLE pixels that have >=1 occupied 8-neighbour with the mean neighbour range (deterministic)."""
    s = np.zeros_like(rng)
    c = np.zeros_like(rng)
    for dh in (-1, 0, 1):
        for dw in (-1, 0, 1):
            if dh or dw:
                s += np.roll(np.roll(rng * occ, dh, 0), dw, 1)
                c += np.roll(np.roll(occ.astype(np.float32), dh, 0), dw, 1)
    fill = hole & (c > 0)
    r2, o2 = rng.copy(), occ.copy()
    r2[fill] = s[fill] / c[fill]
    o2[fill] = True
    return r2, o2, fill


def main(n=240):
    torch.set_num_threads(16)
    splits = json.load(open(DATA / "splits.json"))["sequences"]
    ae = LidarAutoencoder.load(AE).eval()
    store = ObsMaskStore(MASKS)
    band = store.static_band_any
    rng_np = np.random.default_rng(0)
    frames = []
    for seq in splits["validation"]:
        z = np.load(MASKS / f"{seq}.npz")
        for i in rng_np.choice(len(z["frame_ids"]), n // len(splits["validation"]), replace=False):
            frames.append((seq, int(i)))
    hole_freq = np.zeros((H, W))
    rows = {"p_occ@OCC": [], "p_occ@FREE": [], "p_occ@HOLE": [], "p_occ@HOLE_fillable": [],
            "rel_latent_change": [], "filled_frac": []}
    dz_rows = np.zeros(16)
    zs = []
    for seq, i in frames:
        m = np.load(MASKS / f"{seq}.npz")
        fid = str(m["frame_ids"][i])
        occ, free, hole = unpack(m["occ_bits"][i]), unpack(m["free_bits"][i]), unpack(m["hole_bits"][i])
        npz = np.load(DATA / seq / "range_image_pairs" / f"{fid}.npz")
        rng = npz["lidar"][0].astype(np.float32)
        assert np.array_equal(npz["lidar_mask"][0].astype(bool), occ)
        hole_freq += hole
        r2, o2, fill = fill_holes(rng, occ, hole)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]  # noqa: E731
        with torch.no_grad():
            z0 = ae.encode(t(rng), t(occ))
            z1 = ae.encode(t(r2), t(o2))
            logit, _ = ae.decode(z0)
            logit_f, _ = ae.decode(z1)
        p = torch.sigmoid(logit)[0, 0].numpy()
        pf = torch.sigmoid(logit_f)[0, 0].numpy()
        rows.setdefault("filled_input_p_occ@HOLE_fillable", []).append(pf[fill].mean() if fill.any() else np.nan)
        rows.setdefault("filled_input_p_occ@OCC", []).append(pf[occ].mean())
        rows.setdefault("filled_input_p_occ@FREE", []).append(pf[free].mean() if free.any() else np.nan)
        rows["p_occ@OCC"].append(p[occ].mean())
        rows["p_occ@FREE"].append(p[free].mean() if free.any() else np.nan)
        rows["p_occ@HOLE"].append(p[hole].mean() if hole.any() else np.nan)
        rows["p_occ@HOLE_fillable"].append(p[fill].mean() if fill.any() else np.nan)
        dz = (z1 - z0)[0]
        rows["rel_latent_change"].append(float(dz.norm() / z0.norm()))
        rows["filled_frac"].append(float(fill.mean()))
        dz_rows += dz.abs().mean((0, 2)).numpy()
        zs.append(z0[0].numpy())
    zs = np.stack(zs)  # N,4,16,64
    lat_rows_in_band = np.array([band[8 * r:8 * r + 8].any() for r in range(16)])
    std_rows = zs.std(0).mean((0, 2))
    res = {k: float(np.nanmean(v)) for k, v in rows.items()}
    res.update({
        "frames": len(frames), "ae_checkpoint": str(AE),
        "latent_rows_touching_band": np.where(lat_rows_in_band)[0].tolist(),
        "latent_std_across_frames_in_band_rows": float(std_rows[lat_rows_in_band].mean()),
        "latent_std_across_frames_outside_band_rows": float(std_rows[~lat_rows_in_band].mean()),
        "latent_abs_change_from_hole_fill_per_row": dz_rows.tolist(),
    })
    hf = hole_freq / len(frames)
    col = hf[band.any(1)].mean(0)
    spec = np.abs(np.fft.rfft(col - col.mean()))
    k = int(np.argmax(spec[1:]) + 1)
    res["hole_pixel_freq_in_band_mean"] = float(hf[band].mean())
    res["hole_pixel_freq_in_band_p99"] = float(np.percentile(hf[band], 99))
    res["hole_column_profile_dominant_period_px"] = float(W / k)
    res["hole_column_profile_peak_to_mean_spectrum"] = float(spec[k] / spec[1:].mean())
    (OUT / f"ae_unknown_probe_{TAG}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))

    fig, ax = plt.subplots(3, 1, figsize=(10, 7))
    ext = [-78.3, 78.3, -73.0, 73.0]
    im = ax[0].imshow(hf, origin="lower", extent=ext, aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax[0].set(title=f"HOLE frequency over {len(frames)} validation frames (fixed sensor sampling pattern?)", ylabel="el (deg)", ylim=(-25, 45))
    fig.colorbar(im, ax=ax[0], fraction=.02)
    ax[1].plot(np.linspace(-78.3, 78.3, W), col)
    ax[1].set(title=f"in-band HOLE frequency per column (dominant period {W / k:.1f} px)", xlabel="azimuth (deg)", ylabel="freq")
    ax[2].bar(range(16), dz_rows / len(frames), color=["tab:blue" if b else "0.6" for b in lat_rows_in_band])
    ax[2].set(title="mean |Δz| per latent row after filling HOLE pixels (blue = rows touching the LiDAR band)", xlabel="latent row (16)", ylabel="|Δz|")
    fig.tight_layout()
    fig.savefig(OUT / f"V2_ae_unknown_{TAG}.png", dpi=160)
    fig.savefig(OUT / f"V2_ae_unknown_{TAG}.pdf")


if __name__ == "__main__":
    main()

"""Local validation of obsmask_v1 (CPU). Writes review/fov_audit/out/V*_*.png and out/obs_mask_validation.json.

Checks
  1. every manifest frame has exactly one label; frame ids, radar/lidar timestamps match manifest.json
  2. OCCUPIED == stored lidar_mask for every frame (recomputed from bits vs npz)  -> full pass over all frames
  3. OCCUPIED ∩ FREE = ∅;  FREE ⊆ unverified FAR;  FREE has range evidence beyond 7.59 m (by construction)
  4. FREE lies inside the calibration band (static_band_any) -> sanity of geometry
  5. per-split fractions; FAR rejection rate by scene
  6. visual samples (train/val only): label maps, FAR rejected by the parallax check, static band outline
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from obs_mask_io import ObsMaskStore  # noqa: E402

ROOT = Path.home() / "datasets/zjufast/coloradar_cascade_obsmask_v1"
DATA = Path.home() / "datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms"
OUT = Path(__file__).resolve().parent / "out"
H, W = 128, 512
AZ = np.degrees(1.3669834137)
EL = np.degrees(1.27362585068)


def unpack(b):
    return np.unpackbits(b, axis=-1)[..., : H * W].reshape(*b.shape[:-1], H, W).astype(bool)


def main():
    man = json.load(open(DATA / "manifest.json"))
    splits = json.load(open(DATA / "splits.json"))["sequences"]
    split_of = {s: k for k, v in splits.items() for s in v}
    store = ObsMaskStore(ROOT)
    band = store.static_band_any
    by_seq = defaultdict(list)
    for e in man:
        by_seq[e["sequence"]].append(e)
    rep = {"frames_checked": 0, "id_mismatch": 0, "ts_mismatch": 0, "occ_vs_stored_mismatch_pixels": 0,
           "occ_free_overlap_pixels": 0, "free_not_subset_far_pixels": 0, "free_outside_static_band_pixels": 0,
           "per_scene_far_rejected_frac": {}}
    scene_far = defaultdict(lambda: [0, 0])
    for seq, ents in sorted(by_seq.items()):
        z = np.load(ROOT / f"{seq}.npz")
        ents = sorted(ents, key=lambda e: e["output"])
        ids = [Path(e["output"]).stem for e in ents]
        rep["id_mismatch"] += int(list(z["frame_ids"]) != ids)
        rep["ts_mismatch"] += int(not (np.allclose(z["radar_ts"], [e["radar_timestamp_s"] for e in ents])
                                       and np.allclose(z["lidar_ts"], [e["lidar_timestamp_s"] for e in ents])))
        occ, free, far = unpack(z["occ_bits"]), unpack(z["free_bits"]), unpack(z["far_bits"])
        for i, e in enumerate(ents):
            stored = np.load(e["output"])["lidar_mask"][0].astype(bool)
            rep["occ_vs_stored_mismatch_pixels"] += int((stored ^ occ[i]).sum())
        rep["frames_checked"] += len(ents)
        rep["occ_free_overlap_pixels"] += int((occ & free).sum())
        rep["free_not_subset_far_pixels"] += int((free & ~far).sum())
        rep["free_outside_static_band_pixels"] += int((free & ~band[None]).sum())
        scene = seq.split("_", 3)[-1].rsplit("_run", 1)[0]
        scene_far[scene][0] += int(far.sum())
        scene_far[scene][1] += int((far & ~free).sum())
    rep["manifest_frames"] = len(man)
    rep["per_scene_far_rejected_frac"] = {k: (v[1] / v[0] if v[0] else None) for k, v in scene_far.items()}
    meta = json.load(open(ROOT / "obs_mask_manifest.json"))
    rep["per_split_fractions"] = meta["per_split"]
    rep["passed"] = (rep["frames_checked"] == len(man) and rep["id_mismatch"] == 0 and rep["ts_mismatch"] == 0
                     and rep["occ_vs_stored_mismatch_pixels"] == 0 and rep["occ_free_overlap_pixels"] == 0
                     and rep["free_not_subset_far_pixels"] == 0)
    (OUT / "obs_mask_validation.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=1))

    # ---- visual samples (train/val only)
    picks = []
    for scene in ("arpg_lab", "ec_hallways", "longboard", "outdoors", "aspen", "edgar_classroom"):
        cands = [s for s in sorted(by_seq) if scene in s and split_of.get(s) in ("train", "validation")]
        if cands:
            picks.append((cands[0], len(by_seq[cands[0]]) // 2))
    cmap = ListedColormap(["#ffffff", "#d62728", "#2ca02c", "#9467bd"])  # unknown, occupied, free, FAR rejected
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.0 * len(picks)))
    for ax, (seq, i) in zip(np.atleast_1d(axes), picks):
        z = np.load(ROOT / f"{seq}.npz")
        occ, free, far = unpack(z["occ_bits"][i]), unpack(z["free_bits"][i]), unpack(z["far_bits"][i])
        img = np.zeros((H, W), np.uint8)
        img[far & ~free] = 3
        img[free] = 2
        img[occ] = 1
        ax.imshow(img, origin="lower", cmap=cmap, vmin=-.5, vmax=3.5, extent=[-AZ, AZ, -EL, EL], aspect="auto", interpolation="nearest")
        ax.contour(np.linspace(-AZ, AZ, W), np.linspace(-EL, EL, H), band.astype(float), levels=[0.5], colors="k", linewidths=.6)
        ax.set_title(f"{seq} frame {z['frame_ids'][i]} ({split_of.get(seq)}): red OCCUPIED, green FREE (verified), "
                     f"purple FAR rejected by parallax check, white UNKNOWN; black = static FoV band", fontsize=7)
        ax.set_ylabel("el (deg)")
    np.atleast_1d(axes)[-1].set_xlabel("azimuth (deg)")
    fig.tight_layout()
    fig.savefig(OUT / "V1_obs_mask_samples.png", dpi=160)
    fig.savefig(OUT / "V1_obs_mask_samples.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()

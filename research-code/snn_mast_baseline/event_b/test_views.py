"""CPU-only contract checks for views.py.

This file intentionally avoids media, CUDA, ffmpeg, and the remote run root.
It catches shape, identity, view-condition, and deterministic resize mistakes
before the script is copied to the server.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("event_views_under_test", HERE / "views.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


def row(sample_id: str = "a") -> dict:
    return dict(
        sample_id=sample_id,
        ancestor_id="ancestor-" + sample_id,
        expected_sha256="0" * 64,
        label=1,
        split="development_test",
        generator="Pika",
        real_source="",
        native_pts=["0", "1/8", "1/4", "3/8", "1/2", "5/8", "3/4", "7/8"],
        ordinals=list(range(8)),
        rgb_sha256=["1" * 64] * 8,
    )


def test_resize() -> None:
    rgb = torch.arange(8 * 32 * 64 * 3, dtype=torch.uint8).reshape(8, 32, 64, 3)
    out = module._as_224(rgb, 320)
    assert out.shape == (8, 3, 224, 224)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert float(out.min()) >= -1e-6 and float(out.max()) <= 1 + 1e-6
    assert torch.equal(out, module._as_224(rgb, 320))


def test_validation_and_metadata() -> None:
    rows = [row("a"), row("b")]
    x = torch.rand(2, 8, 3, 224, 224)
    metadata = module._metadata(
        x, rows, "scale320",
        [{"render": "scale", "short_edge": 320}, {"render": "scale", "short_edge": 320}],
    )
    assert all(item["condition"] == "scale320" for item in metadata)
    assert all(item["native_pts"] == rows[i]["native_pts"] for i, item in enumerate(metadata))
    batch = dict(
        rows=metadata,
        residual=torch.rand(2, 8, 7, 14, 14),
        video=torch.rand(2, 512),
        trajectory=torch.rand(2, 16),
    )
    # Match the padding/sign contract used by the production residual.
    batch["residual"][:, 0, :5] = 0
    batch["residual"][:, 1, 4] = 0
    batch["residual"][:, 1, 6] = 0
    module._validate(batch, rows, "scale320")
    bad = dict(batch, rows=[dict(metadata[0], condition="crf32"), metadata[1]])
    try:
        module._validate(bad, rows, "scale320")
    except ValueError:
        pass
    else:
        raise AssertionError("condition mismatch was not rejected")


def test_scale_render_path() -> None:
    rgb = torch.zeros(8, 32, 64, 3, dtype=torch.uint8)
    old = module._native_rgb
    module._native_rgb = lambda _row: (rgb, row()["native_pts"])
    try:
        clip, meta = module.render(row(), "scale480")
    finally:
        module._native_rgb = old
    assert clip.shape == (8, 3, 224, 224)
    assert meta["short_edge"] == 480 and meta["rendered_pts"] == row()["native_pts"]


def test_microbatch_builder() -> None:
    rows = [row(str(i)) for i in range(10)]
    old_render, old_forward = module.render, module._forward

    def fake_render(item, view):
        return torch.full((8, 3, 224, 224),int(item["sample_id"])/10), {"render": "fake", "view": view}

    def fake_forward(_model, clips):
        n = clips.shape[0]
        return {
            "residual": torch.zeros(n, 8, 7, 14, 14),
            "video": clips[:,0,0,0,0,None].expand(-1,512).clone(),
            "trajectory": torch.zeros(n, 16),
        }

    module.render, module._forward = fake_render, fake_forward
    try:
        data = module.Clips(rows, "scale320")
        batches = []
        for i in [0,8]:
            ids,x,meta = module.collate([data[j] for j in range(i,min(i+8,len(rows)))])
            assert ids == [k['sample_id'] for k in rows[i:i+8]]
            batches.append(dict(rows=module._metadata(x,rows[i:i+8],"scale320",meta), **fake_forward(None,x)))
        built = module._pack(batches)
        assert module.replay(None,built,rows,"scale320",[0,8]) == 10
        swapped = dict(built,video=built["video"].roll(1,dims=0))
        try:
            module.replay(None,swapped,rows,"scale320",[8])
        except ValueError:
            pass
        else:
            raise AssertionError('tail mismatch was not detected')
    finally:
        module.render, module._forward = old_render, old_forward
    assert [r["sample_id"] for r in built["rows"]] == [str(i) for i in range(10)]
    assert built["residual"].shape == (10, 8, 7, 14, 14)
    module._validate(built, rows, "scale320")


if __name__ == "__main__":
    test_resize()
    test_validation_and_metadata()
    test_scale_render_path()
    test_microbatch_builder()
    print("views-selftest-ok")

"""Native PTS sampling and seven-channel MAST-style feature extraction."""
from fractions import Fraction

import torch
from torch.nn import functional as F

MODEL_ID = "microsoft/xclip-base-patch16"
REVISION = "d6184e3fd8780d04c85d0f1eabe5f94bf44d98f6"


def decode(path, *, allow_repeat=False, match_three_fps=False, timestamps_only=False):
    import av

    frames, timestamps = [], []
    horizon = Fraction(1) if match_three_fps else Fraction(7, 8)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        for frame in container.decode(stream):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"{path}: missing native PTS")
            timestamp = Fraction(frame.pts) * frame.time_base
            if timestamps and timestamp <= timestamps[-1]:
                raise ValueError(f"{path}: non-increasing native PTS")
            if not timestamps_only:
                frames.append(frame)
            timestamps.append(timestamp)
            if timestamp >= timestamps[0] + horizon:
                break
    if not timestamps or timestamps[-1] - timestamps[0] < Fraction(7, 8):
        raise ValueError(f"{path}: fewer than 7/8 seconds of decoded coverage")
    targets = [timestamps[0] + Fraction(i, 8) for i in range(8)]
    if match_three_fps:
        # Reproduce the 3 fps cadence observed in GenVideo-Val MSR-VTT.
        source_offsets = [Fraction(i, 3) for i in (0, 0, 1, 1, 1, 2, 2, 3)]
        targets = [timestamps[0] + offset for offset in source_offsets]
    indices = [min(range(len(timestamps)), key=lambda j: abs(timestamps[j] - t)) for t in targets]
    if match_three_fps and len(set(indices)) != 4:
        raise ValueError(f"{path}: could not select four distinct 3 fps source frames")
    if not match_three_fps and not allow_repeat and len(set(indices)) != 8:
        raise ValueError(f"{path}: repeated sampled frame")
    selected = [timestamps[i] for i in indices]
    tolerance = Fraction(1, 8) if match_three_fps else Fraction(1, 4) if allow_repeat else Fraction(1, 16)
    if max(abs(t - s) for t, s in zip(targets, selected)) > tolerance:
        raise ValueError(f"{path}: sampling error exceeds {tolerance} seconds")
    selected_pts = [str(timestamp) for timestamp in selected]
    if timestamps_only:
        return None, selected_pts
    selected_frames = {i: torch.from_numpy(frames[i].to_ndarray(format="rgb24")) for i in set(indices)}
    pixels = torch.stack([selected_frames[i] for i in indices]).permute(0, 3, 1, 2)
    pixels = F.interpolate(pixels.float() / 255, size=(224, 224), mode="bilinear",
                           align_corners=False, antialias=True)
    return pixels, selected_pts


def pixel_residual(frames):
    batch, time, _, height, width = frames.shape
    red, green, blue = frames.unbind(2)
    luma = (0.299 * red + 0.587 * green + 0.114 * blue).reshape(-1, 1, height, width)
    kernels = frames.new_tensor([[[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                                 [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                 [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]])
    laplace, gx, gy = F.conv2d(luma, kernels[:, None], padding=1).reshape(
        batch, time, 3, height, width
    ).unbind(2)
    edge = (gx.square() + gy.square() + 1e-6).sqrt()
    cb = -0.169 * red - 0.331 * green + 0.5 * blue
    cr = 0.5 * red - 0.419 * green - 0.081 * blue

    def difference(values):
        return torch.cat((torch.zeros_like(values[:, :1]), values.diff(dim=1).abs()), dim=1)

    absdiff = difference(frames).mean(2)
    diff2 = torch.cat((torch.zeros_like(absdiff[:, :2]), absdiff.diff(dim=1)[:, 1:].abs()), 1)
    maps = torch.stack((difference(laplace), difference(edge), difference(cb) + difference(cr),
                        absdiff, diff2), dim=2)
    joint = maps[:, :, :3].mean(dim=(2, 3, 4), keepdim=True)
    separate = maps[:, :, 3:].mean(dim=(3, 4), keepdim=True)
    normalized = torch.cat((maps[:, :, :3] / (joint + 1e-6),
                            maps[:, :, 3:] / (separate + 1e-6)), dim=2)
    return F.adaptive_avg_pool2d(normalized.flatten(0, 1), (14, 14)).reshape(batch, time, 5, 14, 14)


def trajectory_features(patches, frames):
    batch, time, _, _ = patches.shape
    steps = patches.diff(dim=1)
    lengths = steps.norm(dim=-1)
    cosine = F.cosine_similarity(steps[:, 1:], steps[:, :-1], dim=-1)
    angular = torch.where((lengths[:, 1:] > 1e-6) & (lengths[:, :-1] > 1e-6),
                          cosine.clamp(-1, 1).acos(), 0)
    displacement = F.pad(lengths.transpose(1, 2), (1, 0)).transpose(1, 2)
    curvature = F.pad(angular.transpose(1, 2), (2, 0)).transpose(1, 2)
    grid = torch.stack((displacement, curvature), dim=2).reshape(batch, time, 2, 14, 14)
    grid = grid / (grid.mean(dim=(2, 3, 4), keepdim=True) + 1e-6)
    euclidean = frames.diff(dim=1).norm(dim=-1)
    cosine_dist = 1 - F.cosine_similarity(frames[:, 1:], frames[:, :-1], dim=-1)
    sequences = [seq for dist in (euclidean, cosine_dist) for seq in (dist, dist.diff(dim=1))]
    stats = torch.stack([part for seq in sequences for part in (
        seq.mean(1), seq.std(1, unbiased=False), seq.amax(1), seq.amin(1)
    )], dim=-1)
    return grid, stats


def archive_compatible_rgb(frames):
    """Match the X-CLIP RGB storage contract used for the frozen native cache."""
    if frames.ndim != 5 or frames.shape[1:] != (8, 3, 224, 224) or frames.dtype != torch.float32:
        raise ValueError('expected float32 clips of eight 224x224 RGB frames')
    flat = frames.flatten(0, 1).contiguous(memory_format=torch.channels_last)
    return flat.unflatten(0, frames.shape[:2])


@torch.inference_mode()
def encode(backbone, frames):
    batch, time = frames.shape[:2]
    vision = backbone.vision_model(pixel_values=frames.flatten(0, 1))
    patch_tokens = vision.last_hidden_state[:, 1:].unflatten(0, (batch, time))
    frame_tokens = backbone.visual_projection(vision.pooler_output).unflatten(0, (batch, time))
    context = backbone.mit(frame_tokens, return_dict=True)
    clip_tokens = context.pooler_output
    trajectories, stats = trajectory_features(patch_tokens, context.last_hidden_state)
    return dict(residual=torch.cat((pixel_residual(frames), trajectories), dim=2),
                video=clip_tokens, trajectory=stats)


def load_backbone(checkpoint, device):
    from transformers import XCLIPModel

    options = {"revision": REVISION} if checkpoint == MODEL_ID else {"local_files_only": True}
    backbone = XCLIPModel.from_pretrained(checkpoint, **options)
    return backbone.requires_grad_(False).eval().to(device)

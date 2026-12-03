"""Exercise the exported model components with deterministic simulated CPU inputs only."""
import json

import numpy as np
import torch
from torch.nn import functional as F

import center
import direct_angle
import drawings
import localizer
import refinement
import rotation
import shape


def synthetic_inputs():
    rng = np.random.default_rng(240)
    frames = rng.integers(0, 256, (3, 563, 617), dtype=np.uint8)
    anchors = np.array([[200, 300], [265, 300], [265, 310], [235, 260], [282, 238]], dtype=np.float32)
    anchors = anchors[None] + np.array([[0, 0], [10, -8], [-10, 6]], dtype=np.float32)[:, None]
    readers = anchors[:, None] + rng.normal(0., 3., (3, 5, 5, 2)).astype(np.float32)
    return frames, anchors, readers


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    frames, anchors, readers = synthetic_inputs()
    image_count = len(frames)
    rows = np.arange(image_count)
    frame = torch.from_numpy(frames.astype('float32')).unsqueeze(1) / 255.
    # Exercise the base locator. Separate synthetic, nondegenerate anchors provide
    # two distinct lines for the remaining untrained-module checks.
    base = localizer.PointPredictor().eval()
    captured = []
    handle = base.heatmaps.register_forward_hook(lambda _, __, output: captured.append(output))
    with torch.no_grad():
        base_mean, _ = base(F.interpolate(frame, size=(160, 176), mode='bilinear', align_corners=False))
    handle.remove()
    assert base_mean.shape == (image_count, 10)
    assert captured[0].shape == (image_count, 5, 40, 44)

    patch = localizer.batch_arrays(frames, rows, anchors, readers)
    with torch.no_grad():
        corrected = localizer.Geo()({k: torch.from_numpy(v) for k, v in patch.items()})[2].numpy()
    crop, origin, half_span = drawings.crops(frames, corrected)
    image = torch.tensor(crop, dtype=torch.float32) / 255.
    image = ((image - image.mean((2, 3), keepdim=True)) /
             image.std((2, 3), keepdim=True, unbiased=False).clamp_min(.05)).clamp(-5., 5.)
    origin, span = torch.from_numpy(origin), torch.from_numpy(half_span)
    anchor = (torch.from_numpy(corrected) - origin[:, None]) / span[:, None, None]
    truth = (torch.from_numpy(readers) - origin[:, None, None]) / span[:, None, None, None]
    true_angle = drawings.alpha(truth)
    weights = torch.ones(image_count)
    args = image, anchor, truth, true_angle, span, weights

    synthetic_template = (truth - anchor[:, None]).mean(0)
    gen, scorer = drawings.Generator(synthetic_template), drawings.Evidence()
    gen_loss = drawings.warm_loss(gen, args)
    gen_loss.backward()
    scorer_loss = drawings.stage2_objective(gen, scorer, args, update=False)
    scorer_loss.backward()
    assert all(torch.isfinite(v) for v in (gen_loss, scorer_loss))
    assert scorer.net[-1].weight.grad.abs().sum() > 0

    with torch.no_grad():
        pose = gen(image, anchor)
        assert pose.shape == (image_count, 5, 5, 2)
        prob = .90 * scorer(image, pose).softmax(1) + .02
        torch.testing.assert_close(prob.sum(1), torch.ones(image_count))
        native = origin[:, None, None] + span[:, None, None, None] * pose
        features = refinement.image_glimpse(image, pose, span)
        candidate_alpha = drawings.alpha(native)
        features = torch.cat((features, candidate_alpha[..., None]/90, 5*prob[..., None]), -1)
        assert features.shape[-1] == 377
    network = refinement.GeometryRefiner(features.mean((0,1)), features.std((0,1)).clamp_min(.05))
    # Simulate a nonzero correction including five candidate-specific biases.
    with torch.no_grad():
        network.reader.normal_(std=.02)
    target = torch.from_numpy(readers)
    geom_args = dict(features=features, pose=native, target=refinement.centered(target),
                     line_angles=refinement.direction(target), weight=weights)
    geometric_loss = refinement.geometry_loss(network, geom_args, rows, 'cpu')
    geometric_loss.backward()
    with torch.no_grad():
        refined = (native + network(features, native)).double()
    raw = dict(features=features, original_alpha=candidate_alpha,
               native_target=target, line_angles=geom_args['line_angles'], reader_alpha=true_angle,
               weight=weights, pose=native, p_64=prob.numpy())
    packet = rotation.target_bundle(raw, refined, prob.double())
    context = packet['context']
    x = rotation.design(packet, context.mean(0), context.std(0).clamp_min(.025))
    parameters = (torch.randn(2, 2, 6, dtype=torch.float64)*.01).requires_grad_()
    loss = rotation.objective(packet, parameters, x) + rotation.RIDGE * parameters.square().sum()
    loss.backward()
    assert torch.isfinite(parameters.grad).all() and parameters.grad.abs().sum() > 0
    _, turns = rotation.angle_change(packet, parameters.detach(), x, strength=1.)
    result = rotation.rotate(refined, turns)
    torch.testing.assert_close(result[:, :, 4], refined[:, :, 4])
    line_ends = lambda v: v[:, :, [1,2], :] - v[:, :, [0,3], :]
    torch.testing.assert_close(line_ends(result).norm(dim=-1), line_ends(refined).norm(dim=-1))
    metrics = rotation.select_scores(result, packet)
    direct_fit = direct_angle.fit(raw)
    direct = direct_angle.predict(raw, direct_fit)
    assert np.isfinite(direct).all() and direct.shape == (image_count,5)

    rng = np.random.default_rng(81)
    # Geometry-only scoring replaces descriptor columns 12 onward by zeros.
    g, m = rng.normal(0., 2., (8,5,2)), rng.normal(0., 2., (8,2))
    directions = center.rotated(center.directions(center.pose(corrected,g)),m).reshape(image_count,64,2)
    desc = center.descriptors(frames,corrected,directions)
    desc[...,12:] = 0.
    feat = torch.from_numpy(desc)
    feat = ((feat-feat.mean((0,1)))/feat.std((0,1)).clamp_min(.03)).clamp(-15,15)
    classifier = center.PairScore(feat.shape[-1],64)
    prior = classifier(feat).softmax(1).detach().numpy()
    mu = torch.from_numpy((prior*center.alpha(directions)).sum(1))
    angles = drawings.alpha(result)
    sd = ((packet['p']*(angles-(packet['p']*angles).sum(1,keepdim=True)).square()).sum(1)).clamp_min(.25).sqrt()
    boundaries, _, _, q = shape.bounds(torch.zeros(image_count,3,dtype=torch.float64),mu,sd,.12)
    assert (boundaries[:,1]>boundaries[:,0]).all() and torch.isfinite(q).all()
    print(json.dumps(dict(device='cpu', synthetic_images=image_count,
                          base_heatmaps=list(captured[0].shape), drawings=list(result.shape),
                          drawing_loss=float(gen_loss.detach()), scorer_loss=float(scorer_loss.detach()),
                          refinement_loss=float(geometric_loss.detach()), rotation_loss=float(loss.detach()),
                          synthetic_rotation_scores=metrics, shape_endpoints=list(boundaries.shape),
                          status='passed'),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()

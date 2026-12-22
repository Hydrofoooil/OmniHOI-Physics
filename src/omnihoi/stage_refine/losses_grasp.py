"""Area-weighted signed-distance wells for Stage 6 hand-object grasp refinement.

For the object SDF ``phi`` (positive outside) every finger gets one well: a
pad-side attraction ``lambda_attract * (d/sigma_c) * log1p(d/sigma_c)`` with
``d = relu(phi)`` (no ``d0`` offset), plus a repulsion
``lambda_pen * exp(S_f) * area_mean((relu(-phi - d0)/sigma_p)^2)`` that only
starts deeper than ``-d0``.  ``S_f`` is the object surface swallowed by the
wrist-closed hand and attributed to finger ``f``, normalised by the area
reference; its forward value is the hard count, its backward a sigmoid
straight-through occupancy.  The five finger objectives are returned
separately for gradient routing.
"""

from __future__ import annotations

import torch

from omnihoi.stage_refine.losses_physics import FINGER_NAMES, finger_object_surface_area
from omnihoi.stage_refine.sdf_grid import sample_sdf


def finger_grasp_loss(
    verts: torch.Tensor,
    quadrature,
    sdf_pack: dict,
    sdf_t: torch.Tensor,
    *,
    d0_m: float,
    sigma_c_m: float,
    sigma_p_m: float,
    lambda_attract: float,
    lambda_pen: float,
    area_ref_m2: float,
    contact_report_m: float,
    area_softness_m: float,
    object_surface_sampler,
    closed_faces: torch.Tensor,
    closed_face_finger_ids: torch.Tensor,
):
    """Return the mean of the five finger wells, the wells, and diagnostics.

    Current finger quadrature area weights are detached: the integral measure is
    part of the forward definition, not a route for shrinking or stretching MANO
    triangles during backward.
    """
    if d0_m < 0:
        raise ValueError("d0_m must be non-negative")
    if sigma_c_m <= 0 or sigma_p_m <= 0 or area_ref_m2 <= 0:
        raise ValueError("sigmas and area_ref_m2 must be positive")
    if lambda_attract < 0 or lambda_pen < 0 or contact_report_m <= 0:
        raise ValueError("lambda_attract/lambda_pen must be non-negative and contact_report_m positive")
    if area_softness_m <= 0:
        raise ValueError("area_softness_m must be positive")

    points, point_area = quadrature(verts)
    finger_ids, pad_point = quadrature.metadata(verts.device)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or point_area.shape != points.shape[:1]
        or finger_ids.shape != point_area.shape
        or pad_point.shape != point_area.shape
    ):
        raise ValueError("finger quadrature returned inconsistent shapes")

    phi = (
        sdf_pack["_surface"](points)
        if "_surface" in sdf_pack
        else sample_sdf(sdf_t, sdf_pack["lo"], sdf_pack["hi"], points)
    )
    area = point_area.detach()
    (cross_scaled_areas, cross_hard_areas_m2, cross_inside_counts, cross_inside_total) = (
        finger_object_surface_area(
            verts,
            closed_faces,
            closed_face_finger_ids,
            object_surface_sampler,
            area_ref_m2=area_ref_m2,
            sigma_m=area_softness_m,
        )
    )
    # Every finger term is a segment reduction over the quadrature points, so
    # the five fingers are handled with index_add on finger id instead of a
    # Python loop: the same sums in a different association order.
    n_fingers = len(FINGER_NAMES)
    finger_index = finger_ids.long()
    long_zeros = torch.zeros(n_fingers, dtype=torch.long, device=phi.device)
    counts = long_zeros.index_add(0, finger_index, torch.ones_like(finger_index))
    pad_index = finger_index[pad_point]
    pad_counts = long_zeros.index_add(0, pad_index, torch.ones_like(pad_index))
    if bool((counts == 0).any()) or bool((pad_counts == 0).any()):
        missing = next(
            name
            for finger, name in enumerate(FINGER_NAMES)
            if int(counts[finger]) == 0 or int(pad_counts[finger]) == 0
        )
        raise ValueError(f"finger quadrature is missing {missing} points")

    def segment_sum(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        # The order of atomic additions on the GPU is unspecified. A float64
        # accumulator keeps this noise below the precision of the MANO state.
        if "_surface" in sdf_pack:
            acc = torch.zeros(n_fingers, dtype=torch.float64, device=values.device)
            return acc.index_add(0, index, values.double()).to(values.dtype)
        return torch.zeros(n_fingers, dtype=values.dtype, device=values.device).index_add(0, index, values)

    area_sum = segment_sum(area, finger_index)
    # The attraction remains specific to the assigned object. An off-target
    # contact can repel the hand but cannot help satisfy that attraction.
    phi_target = phi
    for surface in sdf_pack.get("_nearby_surfaces", ()):
        phi = torch.minimum(phi, surface(points))
    slack = phi + d0_m
    repulsion = (torch.relu(-slack) / sigma_p_m) ** 2
    repel_t = segment_sum(repulsion * area, finger_index) / area_sum.clamp(min=1e-12)

    pad_area = area[pad_point]
    pad_distance = torch.relu(phi_target[pad_point])
    attraction_distance = pad_distance / sigma_c_m
    attraction = attraction_distance * torch.log1p(pad_distance / sigma_c_m)
    attract_t = segment_sum(attraction * pad_area, pad_index) / segment_sum(pad_area, pad_index).clamp(
        min=1e-12
    )

    inside = phi.detach() < 0
    area_inside_m2 = segment_sum(area * inside.to(area.dtype), finger_index).detach()
    scaled_area_t = cross_scaled_areas
    # Very deep initial enclosures on a thin double-sided mesh can
    # overflow fp32 before the optimizer has taken its first step.
    if torch.any(scaled_area_t.detach() > 64.0):
        scaled_area_t = scaled_area_t.double()
    exp_area_t = torch.exp(scaled_area_t)
    attract_scaled_t = lambda_attract * attract_t
    repel_scaled_t = lambda_pen * exp_area_t * repel_t
    finger_losses_t = attract_scaled_t + repel_scaled_t
    loss = finger_losses_t.mean()

    # Diagnostics: one device-to-host transfer for every per-finger and
    # global statistic instead of one synchronisation per value.
    penetration = torch.relu(-phi.detach())
    near = phi_target.detach().abs() < contact_report_m
    surface_area_m2 = area_sum.detach()
    near_area = segment_sum(area * near.to(area.dtype), finger_index).detach()
    mean_pen = segment_sum(penetration * area, finger_index).detach() / surface_area_m2.clamp(min=1e-12)
    max_pen = torch.zeros(n_fingers, dtype=phi.dtype, device=phi.device)
    max_pen = max_pen.scatter_reduce(0, finger_index, penetration, reduce="amax", include_self=False)
    per_finger = (
        torch.stack(
            [
                finger_losses_t.detach(),
                attract_t.detach(),
                attract_scaled_t.detach(),
                repel_t.detach(),
                area_inside_m2 * 1e4,
                cross_hard_areas_m2.detach() * 1e4,
                scaled_area_t.detach(),
                exp_area_t.detach(),
                repel_scaled_t.detach(),
                surface_area_m2 * 1e4,
                area_inside_m2 / surface_area_m2.clamp(min=1e-12),
                near_area / surface_area_m2.clamp(min=1e-12),
                mean_pen * 1000.0,
                max_pen * 1000.0,
                counts.to(phi.dtype),
                pad_counts.to(phi.dtype),
            ]
        )
        .cpu()
        .numpy()
    )
    stats = {}
    for finger, name in enumerate(FINGER_NAMES):
        column = per_finger[:, finger]
        stats.update(
            {
                f"finger_{name}_loss": float(column[0]),
                f"finger_{name}_attract": float(column[1]),
                f"finger_{name}_attract_scaled": float(column[2]),
                f"finger_{name}_repel": float(column[3]),
                f"finger_{name}_area_cm2": float(column[4]),
                f"finger_{name}_cross_area_cm2": float(column[5]),
                f"finger_{name}_cross_n_points": cross_inside_counts[finger],
                f"finger_{name}_scaled_area": float(column[6]),
                f"finger_{name}_exp_area": float(column[7]),
                f"finger_{name}_repel_scaled": float(column[8]),
                f"finger_{name}_surface_cm2": float(column[9]),
                f"finger_{name}_inside_frac": float(column[10]),
                f"finger_{name}_near_frac": float(column[11]),
                f"finger_{name}_mean_pen_mm": float(column[12]),
                f"finger_{name}_max_pen_mm": float(column[13]),
                f"finger_{name}_n_points": int(column[14]),
                f"finger_{name}_n_pad_points": int(column[15]),
            }
        )

    all_inside = inside
    all_near = near
    all_pad = pad_point
    all_surface_area = area.sum()
    all_pad_area = area[all_pad].sum()
    slack_detached = phi.detach() + d0_m
    global_values = (
        torch.stack(
            [
                attract_t.detach().mean(),
                attract_scaled_t.detach().mean(),
                repel_t.detach().mean(),
                scaled_area_t.detach().sum(),
                exp_area_t.detach().mean(),
                lambda_pen * exp_area_t.detach().mean(),
                repel_scaled_t.detach().mean(),
                (area * all_inside.to(area.dtype)).sum() * 1e4,
                cross_hard_areas_m2.detach().sum() * 1e4,
                all_inside.sum().to(phi.dtype),
                all_surface_area * 1e4,
                ((area[all_pad] * all_near[all_pad].to(area.dtype)).sum() / all_pad_area.clamp(min=1e-12)),
                (all_near & all_pad).sum().to(phi.dtype),
                ((area * all_inside.to(area.dtype)).sum() / all_surface_area.clamp(min=1e-12)),
                penetration.max() * 1000.0,
                torch.relu(-slack_detached).max() * 1000.0,
                phi.detach()[all_pad].median() * 1000.0,
            ]
        )
        .cpu()
        .numpy()
    )
    stats.update(
        {
            "grasp_attract": float(global_values[0]),
            "grasp_attract_scaled": float(global_values[1]),
            "grasp_repel": float(global_values[2]),
            "grasp_s_pen": float(global_values[3]),
            "grasp_exp_s_pen": float(global_values[4]),
            "grasp_repel_weight": float(global_values[5]),
            "grasp_repel_scaled": float(global_values[6]),
            "grasp_pen_area_cm2": float(global_values[7]),
            "grasp_cross_area_cm2": float(global_values[8]),
            "grasp_n_object_inside_finger": int(sum(cross_inside_counts)),
            "grasp_n_object_inside_total": int(cross_inside_total),
            "grasp_n_finger_inside": int(global_values[9]),
            "grasp_finger_surface_cm2": float(global_values[10]),
            "grasp_pad_near_frac": float(global_values[11]),
            "grasp_n_pad_near": int(global_values[12]),
            "grasp_inside_frac": float(global_values[13]),
            "grasp_max_pen_mm": float(global_values[14]),
            "grasp_over_d0_mm": float(global_values[15]),
            "grasp_median_pad_phi_mm": float(global_values[16]),
        }
    )
    return loss, finger_losses_t, stats


FINGER_GRASP_STATS_OFF = {
    "grasp_attract": 0.0,
    "grasp_attract_scaled": 0.0,
    "grasp_repel": 0.0,
    "grasp_s_pen": 0.0,
    "grasp_exp_s_pen": 0.0,
    "grasp_repel_weight": 0.0,
    "grasp_repel_scaled": 0.0,
    "grasp_pen_area_cm2": 0.0,
    "grasp_cross_area_cm2": 0.0,
    "grasp_n_object_inside_finger": 0,
    "grasp_n_object_inside_total": 0,
    "grasp_n_finger_inside": 0,
    "grasp_finger_surface_cm2": 0.0,
    "grasp_pad_near_frac": 0.0,
    "grasp_n_pad_near": 0,
    "grasp_inside_frac": 0.0,
    "grasp_max_pen_mm": 0.0,
    "grasp_over_d0_mm": 0.0,
    "grasp_median_pad_phi_mm": 0.0,
}
for _finger_name in FINGER_NAMES:
    FINGER_GRASP_STATS_OFF.update(
        {
            f"finger_{_finger_name}_loss": 0.0,
            f"finger_{_finger_name}_attract": 0.0,
            f"finger_{_finger_name}_attract_scaled": 0.0,
            f"finger_{_finger_name}_repel": 0.0,
            f"finger_{_finger_name}_area_cm2": 0.0,
            f"finger_{_finger_name}_cross_area_cm2": 0.0,
            f"finger_{_finger_name}_cross_n_points": 0,
            f"finger_{_finger_name}_scaled_area": 0.0,
            f"finger_{_finger_name}_exp_area": 0.0,
            f"finger_{_finger_name}_repel_scaled": 0.0,
            f"finger_{_finger_name}_surface_cm2": 0.0,
            f"finger_{_finger_name}_inside_frac": 0.0,
            f"finger_{_finger_name}_near_frac": 0.0,
            f"finger_{_finger_name}_mean_pen_mm": 0.0,
            f"finger_{_finger_name}_max_pen_mm": 0.0,
            f"finger_{_finger_name}_n_points": 0,
            f"finger_{_finger_name}_n_pad_points": 0,
        }
    )

"""MANO-level finger-crossing repair used by the coupled Stage 5/6 runner.

Depth-based penetration terms saturate on thin objects. This package detects
fingers whose joint polyline crosses an object (pass-through or tip inside)
and projects the hand to the nearest crossing-free pose: finger hinge angles
and the rigid hand placement are coordinates of one vector, the constraints are
the entry-to-tip polyline length, the clearance margin and the deepest finger
vertex, and the metric is the reprojected vertex displacement. ``geometry``
holds the dependency-free ray caster and the crossing classifier (also used by
Stage 7's chain repair), ``repair`` the projection.
"""

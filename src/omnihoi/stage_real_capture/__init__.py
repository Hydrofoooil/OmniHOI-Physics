"""Video capture and reconstruction.

Video frames -> SAM3.1 text masks -> shared metric depth -> SAM 3D object mesh +
FoundationPose tracking -> WiLoR/MANO -> formal Stage 3-6 hand-object
optimisation -> one GLB containing object, final hands, and point cloud.
"""

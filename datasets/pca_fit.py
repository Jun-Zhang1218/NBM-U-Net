import numpy as np
from scipy.spatial import cKDTree

def fit_gt(label, protocol):
    p = protocol['gt_pca']
    positive = label > .5
    supported = positive.reshape(32, 4, 32, 4, 32, 4).any(axis=(1, 3, 5))
    all_zyx = np.argwhere(supported)
    centers = all_zyx[:, ::-1].astype(np.float64) * 4 + 1.5
    radius = p['radius_input_voxels']
    interior = np.all((centers >= radius) & (centers <= 127 - radius), axis=1)
    anchors_zyx, centers = all_zyx[interior], centers[interior]
    gt_xyz = np.argwhere(positive)[:, ::-1].astype(np.float64)
    tree = cKDTree(gt_xyz)
    neighborhoods = tree.query_ball_point(centers, radius, workers=2, return_sorted=True)
    counts = dict(gt_positive_voxels=int(positive.sum()), gt_supported_feature_cells=len(all_zyx),
                  interior_candidates=len(centers), reject_too_few=0, reject_line_or_degenerate=0,
                  reject_not_planar=0, reject_anchor_far_from_plane=0, valid=0)
    ids, normals, centroids, eigenvalues, neighborhood_counts = [], [], [], [], []
    for i, indices in enumerate(neighborhoods):
        if len(indices) < p['minimum_gt_voxels']:
            counts['reject_too_few'] += 1
            continue
        pts = gt_xyz[indices]
        centroid = pts.mean(axis=0)
        centered = pts - centroid
        cov = centered.T @ centered / len(pts)
        lam, vec = np.linalg.eigh(cov)
        if lam[1] <= p['minimum_tangent_eigenvalue'] or lam[2] <= 0 or lam[1] / lam[2] < p['minimum_lambda1_over_lambda2']:
            counts['reject_line_or_degenerate'] += 1
            continue
        if max(lam[0], 0) / lam[1] > p['maximum_lambda0_over_lambda1']:
            counts['reject_not_planar'] += 1
            continue
        normal = vec[:, 0]
        normal *= 1 if normal[np.argmax(np.abs(normal))] >= 0 else -1
        if abs(np.dot(centers[i] - centroid, normal)) > p['maximum_anchor_plane_distance_input_voxels']:
            counts['reject_anchor_far_from_plane'] += 1
            continue
        ids.append(i)
        normals.append(normal)
        centroids.append(centroid)
        eigenvalues.append(lam)
        neighborhood_counts.append(len(indices))
    counts['valid'] = len(ids)
    counts['valid_pct_of_interior'] = 100.0 * len(ids) / max(len(centers), 1)
    counts['valid_pct_of_supported'] = 100.0 * len(ids) / max(len(all_zyx), 1)
    if not ids:
        raise RuntimeError('No reliable GT anchors: stop without changing frozen PCA criteria')
    ids = np.array(ids, dtype=int)
    return dict(feature_zyx=anchors_zyx[ids], center_xyz=centers[ids], gt_normals=np.array(normals),
                gt_centroids=np.array(centroids), eigenvalues=np.array(eigenvalues),
                neighbor_counts=np.array(neighborhood_counts), counts=counts,
                illustrative_gt_points=gt_xyz[neighborhoods[ids[len(ids)//2]]])

# -*-coding:utf8-*-

# convert sequence of embeddings to a fixed multi-dimensional space

import torch
import torch.nn.functional as F
import numpy as np
import copy

from memory import memory_functions


# ======================= Compute dimension base vectors for input data =======================


def sequence_kmeans(emb_array, n_clusters, n_init=10, max_iter=300, tol=1e-4, init="k-means++",
                    random_state=None, return_inertia=True, use_cuda=False):
    """
    k-means cluster based on step embeddings.
    :return:
    """
    n_samples = emb_array.shape[0]
    if n_clusters < 1 or n_clusters > n_samples:  # no need to cluster.
        best_centers = emb_array.tolist()
        best_labels = np.arange(len(best_centers))
        return best_labels, best_centers, None
    rng_master = np.random.default_rng(random_state)

    best_inertia = np.inf
    best_labels = None
    best_centers = None
    ori_embed_array = copy.deepcopy(emb_array)

    for _ in range(n_init):
        centers = sequence_init_centers(
            method=init, rng_master=rng_master, n_samples=n_samples, n_clusters=n_clusters, emb_array=ori_embed_array)
        centers = torch.tensor(np.stack(centers, axis=0), dtype=torch.float32, requires_grad=False)
        emb_array = torch.tensor(ori_embed_array, dtype=torch.float32, requires_grad=False)
        if use_cuda:
            emb_array = emb_array.cuda()
            centers = centers.cuda()
        # normalize embedding array.
        centers = F.normalize(centers, dim=-1, p=2.0)
        emb_array = F.normalize(emb_array, dim=-1, p=2.0)
        for _ in range(max_iter):
            # Assign
            d2 = torch_cosine_distance(centers=centers, samples=emb_array)
            labels = torch.argmin(d2, dim=1).cpu().numpy()

            # Compute new centers; handle empty clusters
            new_centers = []
            for k in range(n_clusters):
                mask = (labels == k)
                if np.any(mask):
                    new_centers.append(emb_array[mask].mean(axis=0))
                else:
                    # Re-seed empty cluster to the farthest point from its assigned center
                    far_idx = torch.argmax(torch.min(d2, dim=1).values)
                    new_centers.append(emb_array[far_idx, :])
            new_centers = torch.stack(new_centers, dim=0)
            new_centers = F.normalize(new_centers, dim=-1, p=2.0)

            # Check convergence by centroid movement
            shift_array = new_centers - centers
            shift = F.normalize(shift_array, dim=1, p=2.0).max()
            shift = shift.cpu().numpy()
            centers = new_centers
            if shift <= tol:
                break

        # Final inertia for this init
        d2_final = torch_cosine_distance(centers=centers, samples=emb_array)
        inertia = torch.sum(torch.min(d2_final, dim=1).values).cpu().numpy()
        inertia = float(inertia)

        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = torch.argmin(d2_final, dim=1)
            best_labels = best_labels.cpu().numpy()
            # convert to list of numpy arrays
            centers = centers.cpu().numpy()
            list_centers = []
            for j in range(centers.shape[0]):
                list_centers.append(centers[j, :])
            centers = list_centers
            best_centers = copy.deepcopy(centers)

    if return_inertia:
        return best_labels, best_centers, best_inertia
    else:
        return best_labels, best_centers, None


def sequence_init_centers(method, rng_master, n_samples, n_clusters, emb_array, use_cuda=False):
    centers = []
    temp_array = torch.tensor(emb_array, dtype=torch.float32)
    if use_cuda:
        temp_array = temp_array.cuda()
    if method == "random":
        idx = rng_master.choice(n_samples, size=n_clusters, replace=False)
        for i in idx:
            centers.append(emb_array[i, :])
    elif method == "k-means++":
        # pick first center uniformly
        idx0 = rng_master.integers(0, n_samples)
        centers.append(emb_array[idx0, :])
        # pick remaining with prob proportional to D^2
        closest_sq = torch_embed_distance(embedding=temp_array[idx0, :], matrix=temp_array).detach().cpu().numpy()
        for j in range(1, n_clusters):
            # if all distances are zero (duplicate points), fall back to random
            probs = closest_sq.clip(min=0)
            s = probs.sum()
            if s == 0:
                idx = rng_master.integers(0, n_samples)
            else:
                idx = rng_master.choice(n_samples, p=probs / s)
            centers.append(emb_array[idx, :])
            # update closest distances
            new_d = torch_embed_distance(embedding=temp_array[idx, :], matrix=temp_array).detach().cpu().numpy()
            closest_sq = np.minimum(closest_sq, new_d)
    else:
        raise ValueError("init must be 'k-means++' or 'random'")
    del temp_array
    return centers


def embed_cosine_distance(embedding, matrix):
    cos = memory_functions.compute_cos_sim(embedding=embedding, matrix=matrix)
    dist = 0.5 * (1.0 - cos)  # constrain distance in [0, 1]
    return dist


def torch_embed_distance(embedding, matrix):
    embed = F.normalize(torch.unsqueeze(embedding, dim=0), dim=-1, p=2.0)
    mat = F.normalize(matrix, dim=-1, p=2.0)
    cos = torch.sum(embed * mat, dim=-1)
    dist = 0.5 * (1.0 - cos)  # constrain distance in [0, 1]
    return dist


def torch_cosine_distance(centers, samples):
    """
    compute similarity based on torch CUDA.
    :param centers: matrix of shape [num-clusters, feat-dim]
    :param samples: matrix of shape [n-samples, feat-dim]
    :return: cosine distance of shape [n-samples, num-clusters]
    """
    # L2 norm.
    normed_centers = F.normalize(centers, dim=-1, p=2.0)
    normed_samples = F.normalize(samples, dim=-1, p=2.0)
    # inner product to compute cosine similarity.
    cos_sim = normed_samples @ normed_centers.t()
    # covert to distance
    cos_dist = 0.5 * (1.0 - cos_sim)
    return cos_dist


# ======================= Convert sequence to fixed dimensional space =======================


class SequenceConverter(torch.nn.Module):
    """
    Convert sequence of chunk embeddings into embedding similarities.
    """
    def __init__(self, weight_matrix):
        super().__init__()
        self.weight_matrix = F.normalize(weight_matrix, dim=-1, p=2.0)
        self.transform_layer = torch.nn.Linear(
            in_features=weight_matrix.shape[1], out_features=weight_matrix.shape[0], bias=False)
        self.transform_layer.weight = torch.nn.Parameter(self.weight_matrix, requires_grad=False)

    def forward(self, x, pool=False):
        x = F.normalize(x, dim=-1, p=2.0)
        out = self.transform_layer(x)
        if pool:
            out = max_pool(out)
        return out


def max_pool(x):
    out = torch.max(x, dim=0, keepdim=False)
    return out.values


def batch_convert(converter, data, max_len, use_cuda):
    """
    convert sequence of embeddings into fixed dimensional space with batch computation
    :return:
    """
    # concatenate all embeddings with length.
    id2pos = []
    start = 0
    for i, di in enumerate(data):
        end = start + di.shape[0]
        id2pos.append([start, end])
        start = end
    all_data = np.concatenate(data, axis=0)
    all_data = torch.tensor(all_data, dtype=torch.float32)
    all_data = F.normalize(all_data, dim=-1, p=2.0)
    # split into batches.
    samples = []
    start = 0
    steps = int(all_data.shape[0] // max_len)
    for i in range(steps):
        end = start + max_len
        samples.append(all_data[start:end, :])
        start = end
    if start < all_data.shape[0]:
        last_sample = all_data[start:, :]
    else:
        last_sample = None
    # convert to fixed dimensional space.
    if use_cuda:
        converter.cuda()
    outputs = []
    for sp in samples:
        if use_cuda:
            sp = sp.cuda()
        out = converter(sp).cpu().detach()
        outputs.append(out)
    if last_sample is not None:
        if use_cuda:
            last_sample = last_sample.cuda()
        out = converter(last_sample).cpu().detach()
        outputs.append(out)
    if use_cuda:
        converter.cpu()
    outputs = torch.cat(outputs, dim=0)
    assert outputs.shape[0] == all_data.shape[0]
    # split into samples by position.
    out_samples = []
    for di in id2pos:
        start, end = di
        # max pooling for each sample.
        out_sample = max_pool(outputs[start:end, :])
        out_samples.append(out_sample)
    return out_samples

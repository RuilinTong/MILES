# -*-coding:utf8-*-

import numpy as np
import copy
import torch
import torch.nn.functional as F
import random

from mcts import mcts_functions


# Part 1: ========================= embedding operations for summarizing steps =========================


def compute_cos_sim(embedding, matrix):
    # l2 normalize
    normed_emb = embedding / np.linalg.norm(embedding, ord=2)
    normed_mat = matrix / np.expand_dims(np.linalg.norm(matrix, ord=2, axis=1), axis=1)
    # compute inner product
    sim = np.sum(np.expand_dims(normed_emb, axis=0) * normed_mat, axis=1)
    return sim


def compute_step_similarity(step_emb, obj_emb, emb_array, obj_emb_array, alpha):
    """
    compute similarity considering both objective similarity and step similarity.
    :return:
    """
    sims = compute_cos_sim(embedding=step_emb, matrix=emb_array)
    # summarize similar steps with similar objectives.
    obj_sims = compute_cos_sim(embedding=obj_emb, matrix=obj_emb_array)
    sims = sims + alpha * obj_sims
    return sims


def cosine_distance(step_emb, obj_emb, emb_array, obj_emb_array, alpha):
    """
    compute distance between steps based on cosine similarity.
    :return:
    """
    sims = compute_step_similarity(
        step_emb=step_emb, obj_emb=obj_emb, emb_array=emb_array, obj_emb_array=obj_emb_array, alpha=alpha)
    return 0.5 * (1.0 - sims)


def batch_cosine_distance(centers, steps, objs, alpha):
    """
    compute similarity based on torch CUDA.
    :param centers: matrix of shape [num-clusters, feat-dim]
    :param steps: matrix of shape [n-samples, feat-dim]
    :param objs: matrix of shape [n-samples, feat-dim]
    :param alpha: distance factor.
    :return: cosine distance of shape [n-samples, num-clusters]
    """
    # L2 norm.
    step_centers, obj_centers = centers
    normed_steps = F.normalize(steps, dim=-1, p=2.0)
    normed_objs = F.normalize(objs, dim=-1, p=2.0)
    # inner product to compute cosine similarity.
    step_cos_sim = normed_steps @ step_centers.t()
    obj_cos_sim = normed_objs @ obj_centers.t()
    cos_sim = step_cos_sim + alpha * obj_cos_sim
    # covert to distance
    cos_dist = 0.5 * (1.0 - cos_sim)
    return cos_dist


def kmeans(emb_array, obj_emb_array, alpha, n_clusters, n_init=10, max_iter=300, tol=1e-4,
           init="k-means++", random_state=None, use_cuda=True):
    """
    k-means cluster based on step embeddings.
    :return:
    """
    # change operation on torch CUDA.
    n_samples = emb_array.shape[0]
    if n_clusters < 1 or n_clusters > n_samples:
        raise ValueError("n_clusters must be in [1, n_samples].")
    rng_master = np.random.default_rng(random_state)

    best_inertia = np.inf
    best_labels = None
    best_centers = None

    for _ in range(n_init):
        centers = init_centers(
            method=init, rng_master=rng_master, n_samples=n_samples, n_clusters=n_clusters,
            emb_array=emb_array, obj_emb_array=obj_emb_array, alpha=alpha
        )
        step_centers = torch.tensor(centers[0], dtype=torch.float32, requires_grad=False)
        obj_centers = torch.tensor(centers[1], dtype=torch.float32, requires_grad=False)
        if use_cuda:
            step_centers = step_centers.cuda()
            obj_centers = obj_centers.cuda()
        step_centers = F.normalize(step_centers, dim=-1, p=2.0)
        obj_centers = F.normalize(obj_centers, dim=-1, p=2.0)
        centers = [step_centers, obj_centers]
        torch_emb_array = torch.tensor(emb_array, dtype=torch.float32, requires_grad=False)
        torch_obj_array = torch.tensor(obj_emb_array, dtype=torch.float32, requires_grad=False)
        if use_cuda:
            torch_emb_array = torch_emb_array.cuda()
            torch_obj_array = torch_obj_array.cuda()
        torch_emb_array = F.normalize(torch_emb_array, dim=-1, p=2.0)  # normalize for computing new center.
        torch_obj_array = F.normalize(torch_obj_array, dim=-1, p=2.0)
        for _ in range(max_iter):
            # Assign
            d2 = batch_cosine_distance(centers=centers, steps=torch_emb_array, objs=torch_obj_array, alpha=alpha)
            labels = torch.argmin(d2, dim=1).cpu().numpy()

            # Compute new centers; handle empty clusters.
            new_step_centers = []
            new_obj_centers = []
            for k in range(n_clusters):
                mask = (labels == k)
                if np.any(mask):
                    # normalize for new center.
                    step_center = F.normalize(torch_emb_array[mask].mean(dim=0), dim=-1, p=2.0)
                    obj_center = F.normalize(torch_obj_array[mask].mean(dim=0), dim=-1, p=2.0)
                else:
                    # Re-seed empty cluster to the farthest point from its assigned center.
                    far_idx = torch.argmax(torch.min(d2, dim=1).values)
                    step_center = torch_emb_array[far_idx]
                    obj_center = torch_obj_array[far_idx]
                new_step_centers.append(step_center)
                new_obj_centers.append(obj_center)
            new_step_centers = torch.stack(new_step_centers, dim=0)
            new_obj_centers = torch.stack(new_obj_centers, dim=0)
            new_centers = [new_step_centers, new_obj_centers]

            # Check convergence by centroid movement.
            step_shift_array = new_centers[0] - centers[0]
            obj_shift_array = new_centers[1] - centers[1]
            step_shift = F.normalize(step_shift_array, dim=1, p=2.0).max()
            obj_shift = F.normalize(obj_shift_array, dim=1, p=2.0).max()
            shift = step_shift + alpha * obj_shift
            shift = shift.cpu().numpy()
            centers = new_centers
            if shift <= tol:
                break

        # Final inertia for this init.
        d2_final = batch_cosine_distance(centers=centers, steps=torch_emb_array, objs=torch_obj_array, alpha=alpha)
        inertia = torch.sum(torch.min(d2_final, dim=1).values).cpu().numpy()
        inertia = float(inertia)

        if inertia < best_inertia:  # update best centers.
            best_inertia = inertia
            best_labels = torch.argmin(d2_final, dim=1)
            best_labels = best_labels.cpu().numpy()
            if use_cuda:
                cpu_centers = [centers[0].cpu(), centers[1].cpu()]
            else:
                cpu_centers = centers
            best_centers = copy.deepcopy(cpu_centers)

    # covert to numpy centers.
    final_centers = []
    for i in range(best_centers[0].shape[0]):
        final_centers.append([best_centers[0][i].numpy(), best_centers[1][i].numpy()])

    return best_labels, final_centers, best_inertia


def init_centers(method, rng_master, n_samples, n_clusters, emb_array, obj_emb_array, alpha):
    centers = []
    if method == "random":
        idx = rng_master.choice(n_samples, size=n_clusters, replace=False)
        for i in idx:
            step_emb = emb_array[i, :]
            obj_emb = obj_emb_array[i, :]
            centers.append([step_emb, obj_emb])
    elif method == "k-means++":
        # pick first center uniformly
        idx0 = rng_master.integers(0, n_samples)
        step_emb = emb_array[idx0, :]
        obj_emb = obj_emb_array[idx0, :]
        centers.append([step_emb, obj_emb])
        # pick remaining with prob proportional to D^2
        closest_sq = cosine_distance(
            step_emb=step_emb, obj_emb=obj_emb, emb_array=emb_array,
            obj_emb_array=obj_emb_array, alpha=alpha
        )
        for j in range(1, n_clusters):
            # if all distances are zero (duplicate points), fall back to random
            probs = closest_sq.clip(min=0)
            s = probs.sum()
            if s == 0:
                idx = rng_master.integers(0, n_samples)
            else:
                idx = rng_master.choice(n_samples, p=probs / s)
            step_emb = emb_array[idx, :]
            obj_emb = obj_emb_array[idx, :]
            centers.append([step_emb, obj_emb])
            # update closest distances
            new_d = cosine_distance(
                step_emb=step_emb, obj_emb=obj_emb, emb_array=emb_array,
                obj_emb_array=obj_emb_array, alpha=alpha
            )
            closest_sq = np.minimum(closest_sq, new_d)
    else:
        raise ValueError("init must be 'k-means++' or 'random'")
    step_centers = []
    obj_centers = []
    for ci in centers:
        step_centers.append(ci[0])
        obj_centers.append(ci[1])
    step_centers = np.stack(step_centers, axis=0)
    obj_centers = np.stack(obj_centers, axis=0)
    new_centers = [step_centers, obj_centers]
    return new_centers


# Part 2: ========================= Cluster variance and balance cluster =========================


def remove_large_cluster(centers, labels, step_emb_array, obj_emb_array, min_sample, alpha):
    """
    remove sample of centers with have members greater than min-sample.
    used for cluster on rest sample to keep cluster balance.
    :return:
    """
    remove_ids = set()
    retain_centers = {}
    for i in range(len(centers)):
        cluster_size = np.sum(labels == i)
        if cluster_size < min_sample:
            continue
        retain_centers[i] = [centers[i], []]  # [center, index]
        member_idx = np.where(labels == i)
        step_member = step_emb_array[member_idx]
        obj_member = obj_emb_array[member_idx]
        step_ci, obj_ci = centers[i]
        # compute similarities on members.
        sim = compute_step_similarity(
            step_emb=step_ci, obj_emb=obj_ci, emb_array=step_member, obj_emb_array=obj_member, alpha=alpha)
        sorted_ids = np.flip(np.argsort(sim), axis=0)[:min_sample]
        for idx in sorted_ids:
            ori_idx = int(member_idx[idx])
            remove_ids.add(ori_idx)
            # identified indexes are used for summarizing instruction and initial similarity.
            retain_centers[i][1].append(ori_idx)
    # remove identified members
    rest_ids = []
    for i in range(step_emb_array.shape[0]):
        if i not in remove_ids:
            rest_ids.append(i)
    rest_ids = np.array(rest_ids, dtype=np.int32)
    new_step_embs = step_emb_array[rest_ids]
    new_obj_embs = obj_emb_array[rest_ids]
    return retain_centers, new_step_embs, new_obj_embs


# Part 3: ========================= Summarize steps into instruction =========================


def summarize_instruction(generator, steps, instruction, gen_params):
    """
    summarize instructions from similar steps.
    :return:
    """
    text_steps = '\n\n'.join(steps)
    text_in = instruction.replace("[[reason-steps]]", text_steps)
    output = generator.io.generate(
        text_input=text_in, max_tokens=gen_params['max_tokens'],
        n=gen_params['num_return'], temperature=gen_params['temp'],
    )
    out_instruct = mcts_functions.extract_by_markers(
            markers=['<general_instruction>', '</general_instruction>'], text=output)
    if out_instruct is None:
        out_instruct = output
    return out_instruct


def extract_instruction(sumed_step):
    instruction = copy.deepcopy(sumed_step)
    if '<general_instruction>' in instruction:
        instruction = instruction.replace('<general_instruction>', '')
    if '</general_instruction>' in instruction:
        instruction = instruction.replace('</general_instruction>', '')
    instruction = instruction.strip()
    return instruction


def summarize_action(centers, labels, step_list, obj_embed_array, min_sample, sum_num, llm_gen, gen_params,
                     sum_instruct, data_indexes, d_server, min_samples):
    """
    summarize steps into instruction, objective-center and initial similarities.
    :return:
    """
    new_actions = {}
    for i in range(len(centers)):
        cluster_size = np.sum(labels == i)
        if cluster_size < min_sample:
            continue
        member_idx = np.squeeze(np.where(labels == i))
        obj_center = np.mean(obj_embed_array[member_idx, :], axis=0)
        # compute initial similarity
        obj_sims = compute_cos_sim(embedding=obj_center, matrix=obj_embed_array[member_idx]).tolist()
        cand_idx = []
        slt_indexes = []
        branches = 0
        for idx in member_idx:
            cand_idx.append(int(idx))
            slt_indexes.append(data_indexes[int(idx)])
            branches += d_server.get_index_branch(index=data_indexes[int(idx)])
        if branches < min_samples:  # need minimum samples.
            continue
        sum_ids = random.sample(cand_idx, min(sum_num, len(cand_idx)))
        step_to_sum = []
        for idx in sum_ids:
            step_to_sum.append(step_list[idx])
        for j in range(3):
            sumed_instruct = summarize_instruction(
                generator=llm_gen, steps=step_to_sum, instruction=sum_instruct, gen_params=gen_params)
            if len(sumed_instruct) > 20:  # prevent too short instruction.
                new_actions[i] = [sumed_instruct, obj_center, obj_sims, slt_indexes]
                break
    return new_actions

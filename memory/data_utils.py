# -*-coding:utf8-*-

import os
import pickle
import copy
import numpy as np


def load_cxt2obj(tree_path, tree_id, min_crt):
    """
    only load context and objective for boosting training data for matching condition.
    :return:
    """
    path_file = os.path.join(tree_path, 'paths.pkl')
    with open(path_file, 'rb') as fr:
        all_paths = pickle.load(fr)
    cxt2obj = {}
    cxt2data = {}  # {context: [sample-id, node-id, sub-step]}
    for pi_crt in all_paths:
        cxt = ''
        pi, crt = pi_crt  # path and correctness.
        for nid in pi:
            node_file = os.path.join(tree_path, 'node_data_' + str(nid) + '.pkl')
            with open(node_file, 'rb') as fr:
                save_dict = pickle.load(fr)
            solution_trace = save_dict['solution_trace']
            action_id = save_dict['action_id']
            objective = save_dict['objective']
            # compute success rate.
            uct_data = save_dict['reward']
            reward, visit = uct_data
            success_rate = reward / visit
            depth = len(solution_trace)
            cur_step = solution_trace[depth]
            if depth == 1:  # root node
                cxt = cxt + cur_step + '\n\n'
                continue
            # combine embeddings for context.
            if action_id is not None:
                for i, di in enumerate(action_id):  # process context and context embedding.
                    aid, pos = di
                    start, end = pos
                    a_cxt = copy.deepcopy(cxt) + cur_step[:start]
                    # only collect positive or negative actions with success rate is high enough.
                    if success_rate >= min_crt:  # only boost data from high accuracy data.
                        cur_dpos = '_'.join([str(tree_id), str(nid), str(i)])
                        if a_cxt not in cxt2obj:
                            cxt2obj[a_cxt] = [objective[i][1]]
                            cxt2data[a_cxt] = [cur_dpos]
                        else:
                            cxt2obj[a_cxt].append(objective[i][1])
                            cxt2data[a_cxt].append(cur_dpos)
            cxt = cxt + solution_trace[depth] + '\n\n'  # make context for actions.
    return cxt2obj, cxt2data


def load_all_cxt2obj(mcts_path, min_crt):
    tree_paths = [os.path.join(mcts_path, fi) for fi in os.listdir(mcts_path) if fi.startswith('mcts_')]
    all_cxt2obj = {}
    all_cxt2data = {}
    for fi in sorted(tree_paths):  # need to sort.
        if not os.path.isdir(fi):
            continue
        tree_id = os.path.basename(fi).split('_')[-1]
        cxt2obj, cxt2data = load_cxt2obj(tree_path=fi, tree_id=tree_id, min_crt=min_crt)
        for ci in cxt2obj.keys():
            if ci not in all_cxt2obj:
                all_cxt2obj[ci] = cxt2obj[ci]
                all_cxt2data[ci] = cxt2data[ci]
            else:
                all_cxt2obj[ci] = all_cxt2obj[ci] + cxt2obj[ci]
                all_cxt2data[ci] = all_cxt2data[ci] + cxt2data[ci]
    return all_cxt2obj, all_cxt2data


def get_negative_samples(aid2embed, cxt2obj, cxt2data, proportion, obj2id, memory_path, aid2cluster):
    """
    compute negative samples based on current context and objective, to improve data efficiency.
    we do not consider effective range of actions since initial actions may have large variances.
    :return: data index for target action ids.
    """
    aid_list = []
    obj_embed_array = []
    for aid in aid2embed.keys():
        aid_list.append(aid)
        obj_embed_array.append(aid2embed[aid])
    obj_embed_array = np.stack(obj_embed_array, axis=0)
    temp_aid2cluster = copy.deepcopy(aid2cluster)
    for aid in temp_aid2cluster.keys():
        temp_aid2cluster[aid] = set(temp_aid2cluster[aid])
    neg_aid2data = {}
    neg_aid2cxt = {}
    slt_acts = int(obj_embed_array.shape[0] * proportion)
    # load all obj2embed
    all_ids = set()
    for oi in obj2id.keys():
        all_ids.add(obj2id[oi])
    all_obj2embed = {}
    for tree_id in all_ids:
        obj_file = os.path.join(memory_path, 'obj2embed_' + str(tree_id) + '.pkl')
        with open(obj_file, 'rb') as fr:
            obj2embed = pickle.load(fr)
        for obj in obj2embed.keys():
            all_obj2embed[obj] = obj2embed[obj]
    for ci in cxt2obj.keys():
        for j, obj in enumerate(cxt2obj[ci]):
            obj_embed = all_obj2embed[obj]
            sim = compute_cos_sim(embedding=obj_embed, matrix=obj_embed_array)
            sorted_ids = np.argsort(sim)
            slt_aid = copy.deepcopy(aid_list[int(sorted_ids[-1])])
            for i in range(slt_acts):
                neg_aid = aid_list[int(sorted_ids[i])]
                if neg_aid in temp_aid2cluster[slt_aid]:
                    # if one of actions is in the cluster are selected, do not count as negative sample.
                    continue
                if neg_aid not in neg_aid2data:
                    neg_aid2data[neg_aid] = [cxt2data[ci][j]]
                else:
                    neg_aid2data[neg_aid].append(cxt2data[ci][j])
                if neg_aid not in neg_aid2cxt:
                    neg_aid2cxt[neg_aid] = {}
                if ci not in neg_aid2cxt[neg_aid]:
                    neg_aid2cxt[neg_aid][ci] = []
                neg_aid2cxt[neg_aid][ci].append(False)
    return neg_aid2data, neg_aid2cxt


def compute_cos_sim(embedding, matrix):
    # l2 normalize
    normed_emb = embedding / np.linalg.norm(embedding, ord=2)
    normed_mat = matrix / np.expand_dims(np.linalg.norm(matrix, ord=2, axis=1), axis=1)
    # compute inner product
    sim = np.sum(np.expand_dims(normed_emb, axis=0) * normed_mat, axis=1)
    return sim

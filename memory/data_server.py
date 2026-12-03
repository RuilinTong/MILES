# -*-coding:utf8-*-

import os
import copy
import pickle
import numpy as np


class DataServer(object):
    """
    Definition:
        each data-item contains: [context, objective, action-id, step, input-condition]
        each element in data-item have corresponding embeddings.
        each data-item should be indexed by: [sample-id, node-id, action-id, sub-step]
    Functions:
        1. keep meta-data for each action.
        2. keep OOD data for cluster, update action-id for OOD data for new actions.
        3. retrieve data based on action-id or sample-id.
    """
    def __init__(self, local_path, mcts_path):
        self.local_path = local_path
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        self.mcts_path = mcts_path

        # indexes:
        self.aid_index = {}  # by action id
        self.ood_index = {}  # by sample id
        self.pos2branch = {}  # position to number of branches, aims to get training data of one action.

    def update_data_index(self, action_id, sample_id, node_id, sub_step):
        """
        update the usage of each action during training, to keep track on each action or OOD data.
        :return:
        """
        index = '_'.join([str(action_id), str(sample_id), str(node_id), str(sub_step)])
        if action_id == -1:  # OOD data case
            if sample_id not in self.ood_index:
                self.ood_index[sample_id] = set()
            self.ood_index[sample_id].add(index)
        else:
            if action_id not in self.aid_index:
                self.aid_index[action_id] = set()
            self.aid_index[action_id].add(index)

    def update_pos2branch(self, sample_id, nid2branch):
        """
        update position branch number for each node.
        :param sample_id:
        :param nid2branch:
        :return:
        """
        for nid in nid2branch.keys():
            pos = '_'.join([str(sample_id), str(nid)])
            self.pos2branch[pos] = nid2branch[nid]

    def remove_sample_indexes(self, sample_id):
        """
        remove indexes of target sample when there is error occurs in MCTS.
        :return:
        """
        for action_id in self.aid_index.keys():
            new_indexes = []
            for index in self.aid_index[action_id]:
                aid, sid, node_id, sub_step = index.split('_')
                if int(sid) != sample_id:
                    new_indexes.append(index)
            self.aid_index[action_id] = set(new_indexes)
        if sample_id in self.ood_index:
            del self.ood_index[sample_id]

    def remove_action(self, action_id):
        """
        remove action is the variance is too high, put the data into OOD data.
        :return: data-index of previous tasks.
        """
        if action_id not in self.aid_index:
            return
        indexes = copy.deepcopy(self.aid_index[action_id])
        for index in indexes:
            aid, sample_id, node_id, sub_step = index.split('_')
            new_index = '_'.join([str(-1), sample_id, node_id, sub_step])  # zero-shot action have '-1' action-id
            sample_id = int(sample_id)
            if sample_id not in self.ood_index:
                self.ood_index[sample_id] = set()
            self.ood_index[sample_id].add(new_index)
        del self.aid_index[action_id]

    def add_action(self, action_id, indexes):
        """
        add indexes to aid-index, and remove indexes in OOD data.
        :return:
        """
        new_indexes = []
        for index in indexes:  # change action id
            aid, sample_id, node_id, sub_step = index.split('_')
            new_index = '_'.join([str(action_id), sample_id, node_id, sub_step])
            new_indexes.append(new_index)
        self.aid_index[action_id] = set(copy.deepcopy(new_indexes))
        # remove indexes from OOD
        for index in indexes:
            aid, sample_id, node_id, sub_step = index.split('_')
            sid = int(sample_id)
            new_index = '_'.join([str(-1), sample_id, node_id, sub_step])  # zero-shot action have '-1' action-id
            self.ood_index[sid].remove(new_index)

    def get_ood_samples(self):
        total = 0
        branches = 0
        for si in self.ood_index.keys():
            total += len(self.ood_index[si])
            for index in self.ood_index[si]:
                aid, sample_id, node_id, sub_step = index.split('_')
                pos = '_'.join([sample_id, node_id])
                branches += self.pos2branch[pos]
        return total, branches

    def get_index_branch(self, index):
        aid, sample_id, node_id, sub_step = index.split('_')
        pos = '_'.join([sample_id, node_id])
        branches = self.pos2branch[pos]
        return branches

    def get_action_samples(self, action_id):
        all_branches = 0
        for index in self.aid_index[action_id]:
            aid, sample_id, node_id, sub_step = index.split('_')
            pos = '_'.join([sample_id, node_id])
            all_branches += self.pos2branch[pos]
        return all_branches

    def get_action_positions(self, action_id):
        indexes = self.aid_index[action_id]
        positions = []
        for index in indexes:
            aid, sample_id, node_id, sub_step = index.split('_')
            pos = '_'.join([sample_id, node_id, sub_step])
            positions.append(pos)
        return positions

    def get_pos2aid(self):
        pos2aid = {}  # one position only has one action-id.
        for action_id in self.aid_index.keys():
            for index in self.aid_index[action_id]:
                aid, sample_id, node_id, sub_step = index.split('_')
                pos = '_'.join([sample_id, node_id, sub_step])
                if pos in pos2aid:
                    print('\t WARNING: duplicated position')
                pos2aid[pos] = int(aid)
        return pos2aid

    def load_data_by_position(self, positions, mcts_path):
        """
        load data for training with index.
        since action-id may change, we only refer to action-data in data-server.
        :return:
        """
        pos2aid = self.get_pos2aid()
        sid2idx = {}
        for index in positions:
            sample_id, node_id, sub_step = index.split('_')
            sample_id = int(sample_id)
            if sample_id not in sid2idx:
                sid2idx[sample_id] = [index]
            else:
                sid2idx[sample_id].append(index)
        # load related embeddings.
        all_aid2cxt = {}
        all_cxt2embed = {}
        all_aid2input = {}
        all_input2embed = {}
        all_cxt2obj = {}
        for sid in sid2idx.keys():
            tree_path = os.path.join(mcts_path, 'mcts_' + str(sid))
            pos2data, cxt2embed, input2embed, cxt2obj = load_data_by_index(
                tree_path=tree_path, sample_id=str(sid), indexes=sid2idx[sid])
            for dpos in pos2data.keys():
                if dpos in pos2aid:
                    action_id = pos2aid[dpos]
                else:
                    action_id = -1
                cxt, crts, inputs = pos2data[dpos]
                for crt in crts:
                    if action_id not in all_aid2cxt:
                        all_aid2cxt[action_id] = [[cxt, crt]]
                    else:
                        all_aid2cxt[action_id].append([cxt, crt])
                if action_id not in all_aid2input:
                    all_aid2input[action_id] = [inputs]
                else:
                    all_aid2input[action_id].append(inputs)
            for ci in cxt2obj.keys():
                all_cxt2obj[ci] = cxt2obj[ci]
            for ci in cxt2embed.keys():  # convert list embeddings into np.array
                all_cxt2embed[ci] = np.stack(cxt2embed[ci], axis=0)
            for a_in in input2embed.keys():  # convert list embeddings into np.array
                all_input2embed[a_in] = np.stack(input2embed[a_in], axis=0)
        return all_aid2cxt, all_aid2input, all_cxt2embed, all_input2embed, all_cxt2obj

    def load_action_step_data(self, action_id, mcts_path, memory_path, obj2id):
        """
        load action step data for splitting actions.
        :return:
        """
        indexes = self.aid_index[action_id]
        sid2idx = {}
        for index in indexes:
            aid, sample_id, node_id, sub_step = index.split('_')
            sample_id = int(sample_id)
            if sample_id not in sid2idx:
                sid2idx[sample_id] = [index]
            else:
                sid2idx[sample_id].append(index)
        all_steps = []
        all_step_embeds = []
        all_objs = []
        all_indexes = []
        for sid in sid2idx.keys():
            tree_path = os.path.join(mcts_path, 'mcts_' + str(sid))
            steps, step_embeds, objs, indexes = load_step_data(tree_path=tree_path, indexes=sid2idx[sid])
            all_steps = all_steps + steps
            all_step_embeds = all_step_embeds + step_embeds
            all_objs = all_objs + objs
            all_indexes = all_indexes + indexes
        all_obj_embeds = load_all_obj_embeds(all_objs=all_objs, memory_path=memory_path, obj2id=obj2id)
        return all_steps, all_step_embeds, all_objs, all_obj_embeds, all_indexes

    def load_ood_step_data(self, mcts_path, memory_path, obj2id):
        """
        load OOD data for cluster, need related objective and step embeddings and texts.
        :return:
        """
        all_steps = []
        all_step_embeds = []
        all_objs = []
        all_indexes = []
        for sid in self.ood_index.keys():
            tree_path = os.path.join(mcts_path, 'mcts_' + str(sid))
            steps, step_embeds, objs, indexes = load_step_data(tree_path=tree_path, indexes=self.ood_index[sid])
            all_steps = all_steps + steps
            all_step_embeds = all_step_embeds + step_embeds
            all_objs = all_objs + objs
            all_indexes = all_indexes + indexes
        all_obj_embeds = load_all_obj_embeds(all_objs=all_objs, memory_path=memory_path, obj2id=obj2id)
        return all_steps, all_step_embeds, all_objs, all_obj_embeds, all_indexes

    def load_action_obj2crt(self, action_id, mcts_path, memory_path, obj2id):
        indexes = self.aid_index[action_id]
        sid2idx = {}
        for index in indexes:
            aid, sample_id, node_id, sub_step = index.split('_')
            sample_id = int(sample_id)
            if sample_id not in sid2idx:
                sid2idx[sample_id] = [index]
            else:
                sid2idx[sample_id].append(index)
        all_obj2crt = {}
        all_objs = set()
        for sid in sid2idx.keys():
            tree_path = os.path.join(mcts_path, 'mcts_' + str(sid))
            obj2crt = load_obj2crt(tree_path=tree_path, indexes=sid2idx[sid])
            for obj in obj2crt.keys():
                if obj not in all_obj2crt:
                    all_obj2crt[obj] = obj2crt[obj]
                else:
                    all_obj2crt[obj][0] += obj2crt[obj][0]
                    all_obj2crt[obj][1] += obj2crt[obj][1]
                all_objs.add(obj)
        all_objs = list(all_objs)
        all_obj_embeds = load_all_obj_embeds(all_objs=all_objs, memory_path=memory_path, obj2id=obj2id)
        return all_objs, all_obj_embeds, all_obj2crt

    def dump_index(self):
        dump_file = os.path.join(self.local_path, 'data_index.pkl')
        with open(dump_file, 'wb') as fw:
            pickle.dump(self.aid_index, fw)
            pickle.dump(self.ood_index, fw)
            pickle.dump(self.pos2branch, fw)

    def load_index(self):
        dump_file = os.path.join(self.local_path, 'data_index.pkl')
        if os.path.exists(dump_file):
            print('--- load data index ---')
            with open(dump_file, 'rb') as fr:
                aid_index = pickle.load(fr)
                ood_index = pickle.load(fr)
                pos2branch = pickle.load(fr)
            for aid in aid_index.keys():
                self.aid_index[aid] = set(aid_index[aid])
            for sid in ood_index.keys():
                self.ood_index[sid] = set(ood_index[sid])
            self.pos2branch = pos2branch


def load_data_by_index(tree_path, sample_id, indexes):
    """
    load all related embedding data from given sample.
    since actions may change, we only refer to action data in the data-server.
    :return:
    """
    # collect all node-id and sub-steps.
    all_nids = {}
    for index in indexes:
        _, node_id, sub_step = index.split('_')
        node_id = int(node_id)
        sub_step = int(sub_step)
        if node_id not in all_nids:
            all_nids[node_id] = [sub_step]
        else:
            all_nids[node_id].append(sub_step)
    # load path data
    path_file = os.path.join(tree_path, 'paths.pkl')
    with open(path_file, 'rb') as fr:
        all_paths = pickle.load(fr)
    pos2data = {}  # {position: [context, [correctness-list], input]}
    cxt2embed = {}
    cxt2obj = {}
    input2embed = {}
    for pi_crt in all_paths:
        cxt = ''
        all_embeddings = []
        pi, crt = pi_crt  # path and correctness.
        max_depth = -1  # maximum depth for loading node.
        for j, nid in enumerate(pi):
            if nid in all_nids:
                max_depth = j
        if max_depth == -1:  # if the whole path does not contain target nodes, skip this path.
            continue
        for k in range(max_depth + 1):  # only load nodes until max depth.
            nid = pi[k]
            node_file = os.path.join(tree_path, 'node_data_' + str(nid) + '.pkl')
            with open(node_file, 'rb') as fr:
                save_dict = pickle.load(fr)
            solution_trace = save_dict['solution_trace']
            action_id = save_dict['action_id']
            chunk_embeddings = save_dict['chunk_embeddings']
            remove_prv_chunks = save_dict['remove_prv_chunks']
            start2chunk = save_dict['start2chunk']
            objective = save_dict['objective']
            # input embeddings.
            act_input_data = save_dict['aid2inputs']  # load action related inputs and conditions.
            if len(act_input_data) > 0:
                act_inputs, in2emb = act_input_data
            else:
                act_inputs = []
                in2emb = {}
            depth = len(solution_trace)
            cur_step = solution_trace[depth]
            if depth == 1:  # root node
                cxt = cxt + cur_step + '\n\n'
                all_embeddings = all_embeddings + chunk_embeddings
                continue
            # combine embeddings for context.
            if remove_prv_chunks > 0:
                all_embeddings = all_embeddings[:-remove_prv_chunks] + chunk_embeddings
            else:
                all_embeddings = all_embeddings + chunk_embeddings
            if action_id is not None and nid in all_nids:  # only load embeddings from indexes.
                target_steps = set(all_nids[nid])
                for i in range(len(action_id)):
                    if i not in target_steps:
                        continue
                    aid, pos = action_id[i]
                    start, end = pos
                    a_cxt = copy.deepcopy(cxt) + cur_step[:start]
                    if a_cxt not in cxt2obj:
                        cxt2obj[a_cxt] = []
                    cxt2obj[a_cxt].append(objective[i][1])  # load related objective.
                    rep_pos, rep_embed = start2chunk[start]
                    a_embed = all_embeddings[:rep_pos] + rep_embed
                    cxt2embed[a_cxt] = a_embed  # one context should have one unique embeddings.
                    # process input and embeddings.
                    aid, inputs = act_inputs[i]
                    cur_dpos = '_'.join([str(sample_id), str(nid), str(i)])
                    if cur_dpos not in pos2data:  # update position data.
                        pos2data[cur_dpos] = [a_cxt, [crt], inputs]
                    else:
                        pos2data[cur_dpos][1].append(crt)
                for a_in in in2emb.keys():
                    if a_in not in input2embed:
                        input2embed[a_in] = in2emb[a_in]
            cxt = cxt + solution_trace[depth] + '\n\n'  # make context for actions.
    return pos2data, cxt2embed, input2embed, cxt2obj


def load_step_data(tree_path, indexes):
    """
    load objective and steps for given target aid
    :return:
    """
    all_steps = []
    all_step_embeds = []
    all_objs = []
    all_indexes = []
    for index in indexes:
        action_id, sample_id, node_id, sub_step = index.split('_')
        sub_step = int(sub_step)
        node_file = os.path.join(tree_path, 'node_data_' + node_id + '.pkl')
        with open(node_file, 'rb') as fr:
            save_dict = pickle.load(fr)
        # load steps and embeddings.
        solution_trace = save_dict['solution_trace']
        step_item = save_dict['step_embeds']
        si = step_item[sub_step]
        aid, _, pos, emb = si
        start, end = pos
        depth = len(solution_trace)
        full_step_txt = solution_trace[depth]
        step_txt = full_step_txt[start:end]
        all_steps.append(step_txt)
        all_step_embeds.append(emb)
        # load objectives.
        obj_item = save_dict['objective']
        aid, obj = obj_item[sub_step]
        all_objs.append(obj)
        # record index order
        all_indexes.append(index)
    return all_steps, all_step_embeds, all_objs, all_indexes


def load_obj2crt(tree_path, indexes):
    """
    load objective and correctness to update objective embeddings.
    :return:
    """
    obj2crt = {}
    for index in indexes:
        action_id, sample_id, node_id, sub_step = index.split('_')
        sub_step = int(sub_step)
        node_file = os.path.join(tree_path, 'node_data_' + node_id + '.pkl')
        with open(node_file, 'rb') as fr:
            save_dict = pickle.load(fr)
        # load steps and embeddings.
        obj_item = save_dict['objective']
        reward_info = save_dict['reward']
        aid, obj = obj_item[sub_step]
        reward, visit = reward_info
        obj2crt[obj] = [reward, visit - reward]  # [correct branches, incorrect branches]
    return obj2crt


def load_all_obj_embeds(all_objs, memory_path, obj2id):
    """
    load objective embeddings from memory path.
    :return:
    """
    id2objs = {}
    for obj in all_objs:
        sid = obj2id[obj]
        if sid not in id2objs:
            id2objs[sid] = [obj]
        else:
            id2objs[sid].append(obj)
    all_obj2embed = {}
    for sid in id2objs.keys():
        obj_embed_file = os.path.join(memory_path, 'obj2embed_' + str(sid) + '.pkl')
        with open(obj_embed_file, 'rb') as fr:
            obj2embed = pickle.load(fr)
        for obj in id2objs[sid]:
            all_obj2embed[obj] = obj2embed[obj]
    all_obj_embeds = []
    for obj in all_objs:
        all_obj_embeds.append(all_obj2embed[obj])
    return all_obj_embeds

# -*-coding:utf8-*-

import copy
import os
import pickle
import numpy as np

from dynamic_actions import summarize_steps


class StepAction(object):
    def __init__(self, action_id, instruction, obj_center, similarities, act_params):
        self.action_id = action_id
        self.instruction = instruction
        self.obj_center = obj_center / np.linalg.norm(obj_center, ord=2)  # normalized center
        # change similarity to distance.
        self.cos_dists = []
        for si in similarities:
            dist = 2.0 - 2.0 * si
            self.cos_dists.append(dist)
        self.act_params = act_params
        self.std_dist = np.sqrt(np.mean(self.cos_dists))
        self.new_apply = 0

    def update_similarity(self, similarity):
        dist = 2.0 - 2.0 * similarity
        self.cos_dists.append(dist)
        self.std_dist = np.sqrt(np.mean(self.cos_dists))
        self.new_apply += 1

    def update_center(self, new_center, new_similarities):
        """
        update center of action towards successful cases.
        :return:
        """
        momentum = self.act_params['center_mom']
        norm_obj_center = new_center / np.linalg.norm(new_center, ord=2)  # normalized center
        # use momentum update to control update speed.
        new_obj_center = (1.0 - momentum) * self.obj_center + momentum * norm_obj_center
        self.obj_center = new_obj_center / np.linalg.norm(new_obj_center, ord=2)
        self.cos_dists.clear()
        for si in new_similarities:
            dist = 2.0 - 2.0 * si
            self.cos_dists.append(dist)
        self.std_dist = np.sqrt(np.mean(self.cos_dists))
        self.new_apply = 0

    def apply_condition(self, sim):
        """
        determine whether to apply is action,
        the objective-embedding is normalized.
        :return:
        """
        # add probability for application, to ensure one action can be applied.
        dist = 2.0 - 2.0 * sim
        # add boost rate based on number of samples.
        std_boost = self.act_params['eff_range']
        # approximate application probability by Gaussian distribution.
        prob = gaussian_prob(dist=dist, std=self.std_dist * std_boost)
        rand = float(np.random.rand())
        if rand <= prob:
            flg_apply = True
        else:
            flg_apply = False
        return flg_apply

    def get_stat(self):
        return self.std_dist

    def get_conf(self, sim):
        """
        based on mean and std, we can compute the confidence of one action.
        :return:
        """
        dist = 2.0 - 2.0 * sim
        conf = gaussian_prob(dist=dist, std=self.std_dist)
        return conf


def evaluate_variance(similarities):
    """
    evaluate cluster variance with members within 1-sigma and proportion of span to std. (sigma)
    :return:
    """
    mean_sim = np.mean(similarities)
    std_sim = np.std(similarities)
    span = np.max(similarities) - np.min(similarities)
    center_num = 0
    for si in similarities:
        if np.abs(si - mean_sim) <= std_sim:
            center_num += 1
    center_prop = center_num / len(similarities)
    span_prop = span / std_sim
    return center_prop, span_prop


class ActionSpace(object):
    """
    manage dynamic actions, action split, action remove, adding new actions
    cluster actions for training condition models.
    """
    def __init__(self, local_path, act_params, prompt_path, min_act_sample):
        self.local_path = local_path
        if not os.path.exists(local_path):
            os.makedirs(self.local_path)
        self.act_params = act_params
        self.prompt_path = prompt_path
        self.min_act_sample = min_act_sample

        # action space members
        self.aid2instruct = {}
        self.max_aid = 0
        self.aid2action = {}

        # for computing similarity
        self.act_list = None
        self.obj_embed_matrix = None

    def get_action(self, action_id):
        if action_id == -1:
            return ''
        else:
            return self.aid2instruct[action_id]

    def get_action_conf(self, action_id, similarity):
        conf = self.aid2action[action_id].get_conf(sim=similarity)
        return conf

    def update_action_similarity(self, aid, similarity):
        if aid != -1:
            self.aid2action[aid].update_similarity(similarity=similarity)

    def add_action(self, instruction, obj_center, similarities, make_sim=True):
        cur_aid = self.max_aid
        self.aid2instruct[cur_aid] = instruction
        new_action = StepAction(
            action_id=cur_aid, instruction=instruction, obj_center=obj_center,
            similarities=similarities, act_params=self.act_params
        )
        self.aid2action[cur_aid] = new_action
        self.max_aid += 1
        if make_sim:
            self.make_sim_data()  # update data for similarity
        return cur_aid

    def remove_action(self, action_id, make_sim=True):
        del self.aid2instruct[int(action_id)]
        del self.aid2action[int(action_id)]
        if make_sim:
            self.make_sim_data()  # update data for similarity

    def make_sim_data(self):
        if len(self.aid2action) == 0:  # no actions
            self.act_list = None
            self.obj_embed_matrix = None
            return
        self.act_list = np.array(list(sorted(self.aid2action.keys())), dtype=np.int32)
        obj_embed_matrix = []
        for aid in self.act_list:
            obj_embed_matrix.append(self.aid2action[int(aid)].obj_center)
        obj_embed_matrix = np.stack(obj_embed_matrix, axis=0)
        self.obj_embed_matrix = obj_embed_matrix / np.expand_dims(
            np.linalg.norm(obj_embed_matrix, ord=2, axis=1), axis=1)

    def retrieve(self, obj_embed, min_num, application=True):
        """
        retrieve action with objective embeddings.
        :return:
        """
        # if there are not enough actions for selection.
        if len(self.aid2action) < min_num:
            return None, None
        sims = compute_cos_sim(embedding=obj_embed, matrix=self.obj_embed_matrix)
        sorted_ids = np.flip(np.argsort(sims), axis=0)
        sorted_aids = self.act_list[sorted_ids]
        sorted_sims = sims[sorted_ids]
        if application:
            for i in range(sorted_aids.shape[0]):  # compute application conditions.
                aid = int(sorted_aids[i])
                sim = sorted_sims[i]
                flg_app = self.aid2action[aid].apply_condition(sim=sim)
                if not flg_app:  # do not apply action if the similarity is far from center.
                    sorted_aids[i] = -1
        return sorted_aids, sorted_sims

    def split_actions(self, d_server, mcts_path, memory_path, obj2id, generator, gen_params):
        """
        split actions if the variance is too high
        :return:
        """
        sum_instruct_file = os.path.join(self.prompt_path, 'summarize_instruction.txt')
        sum_instruction = read_text(sum_instruct_file)
        removed_aid = []
        num_new_actions = 0
        ori_aid_list = []
        stds = []
        for aid in self.aid2action.keys():
            ori_aid_list.append(aid)
            std = self.aid2action[aid].get_stat()
            stds.append(std)
        if len(stds) == 0:
            return [], 0
        avg_std = np.mean(stds)
        action_list = copy.deepcopy(ori_aid_list)
        for aid in action_list:
            action = self.aid2action[aid]
            flg_split = detect_split(
                action_id=aid, action=action, d_server=d_server,
                min_cxt=self.act_params['min_act_size'] * self.act_params['min_reclu'],
                min_samples=self.min_act_sample * self.act_params['min_reclu'],
                max_std=avg_std * self.act_params['max_std_rate']
            )
            if not flg_split:
                continue
            # split action
            # load related data for re-cluster. load related index.
            all_steps, all_step_embeds, all_objs, all_obj_embeds, all_indexes = d_server.load_action_step_data(
                action_id=aid, mcts_path=mcts_path, memory_path=memory_path, obj2id=obj2id)
            emb_array = np.stack(all_step_embeds, axis=0)
            obj_emb_array = np.stack(all_obj_embeds, axis=0)
            # re-cluster based on current step data
            if len(all_steps) >= self.act_params['min_ood_act'] * self.min_act_sample:
                # if there is enough ood data, increase the cluster size, larger cluster have better generalizability.
                n_clusters = int(len(all_steps) // self.min_act_sample)
            else:
                n_clusters = int(len(all_steps) // self.act_params['min_act_size'])
            best_labels, final_centers, best_inertia = summarize_steps.kmeans(
                emb_array=emb_array, obj_emb_array=obj_emb_array, alpha=self.act_params['act_alpha'],
                n_clusters=n_clusters, n_init=10, max_iter=300, tol=1e-4, init="k-means++",
                random_state=None, use_cuda=True
            )
            new_actions = summarize_steps.summarize_action(
                centers=final_centers, labels=best_labels, step_list=all_steps, obj_embed_array=obj_emb_array,
                min_sample=self.act_params['min_act_size'], sum_num=self.act_params['act_sum_num'],
                llm_gen=generator, gen_params=gen_params, sum_instruct=sum_instruction, data_indexes=all_indexes,
                d_server=d_server, min_samples=self.min_act_sample
            )
            # update to data-server.
            d_server.remove_action(action_id=aid)  # remove original action.
            self.remove_action(action_id=aid, make_sim=False)
            removed_aid.append(aid)
            for i in new_actions.keys():  # add new actions.
                sumed_instruct, obj_center, obj_sims, slt_indexes = new_actions[i]
                new_aid = self.add_action(
                    instruction=sumed_instruct, obj_center=obj_center, similarities=obj_sims, make_sim=False)
                d_server.add_action(action_id=new_aid, indexes=slt_indexes)
            self.make_sim_data()
            num_new_actions += len(new_actions)
        print('remove actions:', removed_aid, 'new actions:', num_new_actions)
        return removed_aid, num_new_actions

    def summarize_new_actions(self, d_server, mcts_path, memory_path, obj2id, generator, gen_params):
        """
        summarize new actions from OOD step data, and do cluster to create new data.
        :return:
        """
        cxts, branches = d_server.get_ood_samples()
        print('OOD contexts:', cxts, 'OOD samples:', branches)
        if cxts < self.act_params['min_ood_act'] * self.act_params['min_act_size'] or \
                branches < self.act_params['min_ood_act'] * self.min_act_sample:
            # do not summarize actions if too few OOD data.
            print('\tnot enough data for summarizing new actions:', cxts, branches)
            return 0
        sum_instruct_file = os.path.join(self.prompt_path, 'summarize_instruction.txt')
        sum_instruction = read_text(sum_instruct_file)
        # load OOD data for cluster. load related index.
        all_steps, all_step_embeds, all_objs, all_obj_embeds, all_indexes = d_server.load_ood_step_data(
            mcts_path=mcts_path, memory_path=memory_path, obj2id=obj2id)
        emb_array = np.stack(all_step_embeds, axis=0)
        obj_emb_array = np.stack(all_obj_embeds, axis=0)
        # cluster based on current step data.
        if len(all_steps) >= self.act_params['min_ood_act'] * self.min_act_sample:
            # if there is enough ood data, increase the cluster size, larger cluster have better generalizability.
            n_clusters = int(len(all_steps) // self.min_act_sample)
        else:
            n_clusters = int(len(all_steps) // self.act_params['min_act_size'])
        best_labels, final_centers, best_inertia = summarize_steps.kmeans(
            emb_array=emb_array, obj_emb_array=obj_emb_array, alpha=self.act_params['act_alpha'],
            n_clusters=n_clusters, n_init=10, max_iter=300, tol=1e-4, init="k-means++",
            random_state=None, use_cuda=True
        )
        new_actions = summarize_steps.summarize_action(
            centers=final_centers, labels=best_labels, step_list=all_steps, obj_embed_array=obj_emb_array,
            min_sample=self.act_params['min_act_size'], sum_num=self.act_params['act_sum_num'],
            llm_gen=generator, gen_params=gen_params, sum_instruct=sum_instruction, data_indexes=all_indexes,
            d_server=d_server, min_samples=self.min_act_sample
        )
        # add new actions and update to data-server.
        for i in new_actions.keys():
            sumed_instruct, obj_center, obj_sims, slt_indexes = new_actions[i]
            new_aid = self.add_action(
                instruction=sumed_instruct, obj_center=obj_center, similarities=obj_sims, make_sim=False)
            d_server.add_action(action_id=new_aid, indexes=slt_indexes)
        self.make_sim_data()
        print('\tsummarize new actions:', len(new_actions))
        return len(new_actions)

    def update_action_centers(self, d_server, mcts_path, memory_path, obj2id):
        """
        update centers of actions to correct objectives.
        :return:
        """
        update_aids = []
        for aid in self.aid2action.keys():
            action = self.aid2action[aid]
            if action.new_apply == 0:
                continue
            # load objective to correctness and objective embeddings.
            all_objs, all_obj_embeds, all_obj2crt = d_server.load_action_obj2crt(
                action_id=aid, mcts_path=mcts_path, memory_path=memory_path, obj2id=obj2id)
            mean_embed = None
            cnt = 0
            for i, obj in enumerate(all_objs):
                adv = all_obj2crt[obj][0] - all_obj2crt[obj][1]
                if adv <= 0:
                    continue
                if mean_embed is None:
                    mean_embed = copy.deepcopy(all_obj_embeds[i])
                else:  # moving average
                    mean_embed = (cnt / (cnt + adv)) * mean_embed + (adv / (cnt + adv)) * all_obj_embeds[i]
                cnt += adv
            if mean_embed is None:
                continue
            # re-compute similarity.
            obj_emb_array = np.stack(all_obj_embeds, axis=0)
            obj_emb_array = obj_emb_array / np.expand_dims(np.linalg.norm(obj_emb_array, ord=2, axis=1), axis=1)
            sims = compute_cos_sim(embedding=mean_embed, matrix=obj_emb_array).tolist()
            # update matching centers for retrieval.
            self.aid2action[aid].update_center(new_center=mean_embed, new_similarities=sims)
            update_aids.append(aid)
        if len(update_aids) > 0:
            # update action embeddings for retrieval.
            self.make_sim_data()
        return update_aids

    def get_action_cluster(self):
        """
        get clusters for each action as a central action.
        the application conditions for nearby actions should have overlap.
        :return:
        """
        if len(self.aid2action) == 0:
            return {}
        effective_rate = self.act_params['act_clu_rate']  # similar criterion with n-sigma.
        max_action = self.act_params['max_clu_size']  # maximum cluster size.
        aid2cand = {}
        for center_aid in self.aid2action.keys():
            action = self.aid2action[center_aid]
            a_embed = action.obj_center
            sorted_aids, sorted_sims = self.retrieve(obj_embed=a_embed, min_num=-1, application=False)
            std_dist = action.get_stat()
            cand_actions = []
            for i in range(min(max_action, len(sorted_aids))):
                aid = int(sorted_aids[i])
                if aid == int(center_aid):
                    continue
                sim = sorted_sims[i]
                dist = np.sqrt(2.0 - 2.0 * sim)
                rate = dist / (std_dist + 1e-8)
                if rate < effective_rate:
                    cand_actions.append(aid)
            aid2cand[center_aid] = cand_actions
        return aid2cand

    def get_aid2stat(self):
        aid2stat = {}
        for aid in self.aid2action.keys():
            stat = self.aid2action[aid].get_stat()
            aid2stat[aid] = stat
        return aid2stat

    def get_aid2center(self):
        aid2center = {}
        for aid in self.aid2action.keys():
            center = self.aid2action[aid].obj_center
            aid2center[aid] = center
        return aid2center

    def dump_actions(self):
        save_file = os.path.join(self.local_path, 'action_space.pkl')
        with open(save_file, 'wb') as fw:
            pickle.dump(self.aid2instruct, fw)
            pickle.dump(self.aid2action, fw)
            pickle.dump(self.max_aid, fw)

    def load_actions(self):
        save_file = os.path.join(self.local_path, 'action_space.pkl')
        if os.path.exists(save_file):
            with open(save_file, 'rb') as fr:
                aid2instruct = pickle.load(fr)
                aid2action = pickle.load(fr)
                max_aid = pickle.load(fr)
            self.aid2instruct = aid2instruct
            self.aid2action = aid2action
            self.max_aid = max_aid
            self.make_sim_data()


def compute_cos_sim(embedding, matrix):
    # l2 normalize
    normed_emb = embedding / np.linalg.norm(embedding, ord=2)
    # compute inner product
    sim = np.sum(np.expand_dims(normed_emb, axis=0) * matrix, axis=1)
    return sim


def read_text(text_file):
    with open(text_file, 'r', encoding='utf8') as fr:
        content = fr.read().strip()
    return content


def detect_split(action_id, action, d_server, min_cxt, min_samples, max_std):
    samples = d_server.get_action_samples(action_id=action_id)
    cxts = len(action.cos_dists)
    std = action.get_stat()
    flg_split = False
    if std > max_std:
        if cxts >= min_cxt or samples >= min_samples:
            flg_split = True
    return flg_split


def gaussian_cdf(x):
    prob = 1.0 / (1.0 + np.exp(-1.702 * x))
    return float(prob)


def gaussian_prob(dist, std):
    prob = np.exp(-1 / (2 * (std ** 2) + 1e-8) * dist)
    return float(prob)

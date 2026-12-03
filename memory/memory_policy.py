# -*-coding:utf8-*-
import copy
import os
import pickle
import random
import numpy as np

from generator import embedding
from mcts import action_space_new
from generator import llm_generator
from memory import memory_functions
from memory import matching_condition
from memory import data_utils
from dynamic_actions import action_space


def read_text(text_file):
    with open(text_file, 'r', encoding='utf8') as fr:
        content = fr.read().strip()
    return content


class MemoryPolicy(object):
    def __init__(self, local_path, search_params, api_key, model_name, prompt_path, evaluator,
                 match_params, act_params, verbose=False):
        self.local_path = local_path
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        self.search_params = search_params
        self.api_key = api_key
        self.model_name = model_name
        self.prompt_path = prompt_path
        self.evaluator = evaluator
        self.match_params = match_params
        self.act_params = act_params
        self.verbose = verbose

        # build generator.
        self.llm_gen = llm_generator.Generator(
            args=None,
            model_name=self.model_name,
            api_type='openai',
            api_key=self.api_key,
            evaluator=None,
            max_try=self.search_params['max_try'],
            backup_model=self.search_params['backup_model']
        )

        self.act_space = action_space.ActionSpace(
            local_path=os.path.join(self.local_path, 'action_space'), act_params=self.act_params,
            prompt_path=self.prompt_path, min_act_sample=self.match_params['min_samples']
        )
        self.conditions = {}  # action to conditions
        self.obj2embed = {}  # maintain objective to embedding.
        self.obj2id = {}
        self.new_actions = 0  # used for determining whether to train new conditions.

    def extract_next_objective(self, question, cur_response, temperature):
        obj_instruct_file = os.path.join(self.prompt_path, 'extract_related_objective_full.txt')
        obj_instruct = read_text(text_file=obj_instruct_file)
        gen_params = {
            'max_tokens': self.search_params['max_tokens'],
            'temp': temperature,  # use higher temperature to generate diverse next objective.
            'num_return': 1
        }
        next_obj = action_space_new.extract_related_parts(
            generator=self.llm_gen, question=question, response=cur_response, next_step='(empty)',
            instruction=obj_instruct, gen_params=gen_params, include_next_step=False
        )
        return next_obj

    def update_application_similarity(self, action_id, similarity):
        self.act_space.update_action_similarity(aid=action_id, similarity=similarity)

    def compute_action_reward(self, action_ids, chunk_embeddings):
        """
        try match on given action, and predict the accuracy of current matching condition.
        :return:
        """
        rewards = []
        for aid in action_ids:
            if aid != -1:
                success_rate = self.conditions[int(aid)].get_reward(chunk_embeddings=chunk_embeddings)
                if success_rate is None:
                    success_rate = 0.0
            else:
                success_rate = 0.0
            rewards.append(success_rate)
        return action_ids, rewards

    def rerank_by_reward(self, action_ids, chunk_embeddings, sims, n_slt=-1):
        id2sim = {}
        for i, aid in enumerate(action_ids):
            id2sim[i] = sims[i]
        ori_aids, rewards = self.compute_action_reward(action_ids=action_ids, chunk_embeddings=chunk_embeddings)
        # sort by reward after checking.
        id2rwd = {}
        for i in range(len(rewards)):
            id2rwd[i] = rewards[i]
        sorted_reward = sorted(id2rwd.items(), key=lambda x: x[1], reverse=True)
        new_aids = []
        actions = []
        new_sims = []
        new_rewards = []
        for si in sorted_reward:
            idx, rwd = si
            aid = int(ori_aids[idx])
            new_aids.append(aid)
            new_rewards.append(rwd)
            actions.append(self.act_space.get_action(action_id=aid))
            new_sims.append(id2sim[idx])
            if len(new_aids) == n_slt:
                break
        new_sims = np.array(new_sims)
        return new_aids, actions, new_sims, new_rewards

    def get_action_confidence(self, action_id, similarity=None):
        if action_id == -1 or similarity is None:  # not for zero-shot actions.
            return None
        prior_conf = self.act_space.get_action_conf(action_id=action_id, similarity=similarity)
        return prior_conf

    def get_action_reward_confidence(self, action_id, reward):
        conf = self.conditions[action_id].reward_confidence(reward=reward)
        return conf

    def search_instruction(self, next_obj, selected, num_select=-1, chunk_embeddings=None, cond_prob=0.0):
        """
        search sub-instructions by similarity between the step-goal embedding and the stored sub-goals.
        :param next_obj:
        :param selected: set of selected action-ids on the same node, aims to prevent duplicated selection.
        :param num_select:
        :param chunk_embeddings: chunk embeddings for reasoning state.
        :param cond_prob: cond_prob probability of condition selection.
        :return:
        """
        if num_select < 0:
            num_select = self.search_params['num_select']
        # extract objective embedding.
        obj_emb = embedding.llm_embedding(texts=next_obj, model=self.search_params['embed_model'], api_key=self.api_key)
        self.obj2embed[next_obj] = obj_emb
        # match embeddings.
        sorted_ids, sorted_sims = self.act_space.retrieve(obj_embed=obj_emb, min_num=num_select, application=True)
        if sorted_ids is None:  # if there is not enough actions.
            top_ids = [-1] * num_select
            top_sims = np.zeros([num_select], dtype=np.float32)
            top_actions = [''] * num_select
            return top_ids, top_sims, top_actions
        cand_top_ids = []
        cand_top_sims = []
        for i, aid in enumerate(sorted_ids):
            if int(aid) != -1 and int(aid) in selected:  # avoid duplicated actions on the same reasoning state.
                continue
            cand_top_ids.append(int(aid))
            cand_top_sims.append(sorted_sims[i])
            if len(cand_top_ids) == int(num_select * self.search_params['boost_factor']):
                break
        cand_top_sims = np.array(cand_top_sims)
        # select top ids and similarities.
        top_ids = []
        top_sims = []
        for idx in range(num_select):
            if idx >= len(cand_top_ids):
                top_ids.append(-1)
                top_sims.append(0.0)
            else:
                top_ids.append(cand_top_ids[idx])
                if cand_top_ids[idx] == -1:
                    top_sims.append(0.0)
                else:
                    top_sims.append(cand_top_sims[idx])
        top_sims = np.array(top_sims)
        # condition selection.
        zs_num = 0
        selected_aids = copy.deepcopy(selected)
        for aid in top_ids:
            if aid == -1:
                zs_num += 1
            else:
                selected_aids.add(aid)
        new_top_ids = top_ids
        if chunk_embeddings is not None and zs_num > 0 and cond_prob > 0 and 'min_cond_conf' in self.search_params:
            cond_aids = self.condition_selection(
                chunk_embeddings=chunk_embeddings, cond_prob=cond_prob, zs_num=zs_num, selected=selected_aids)
            if len(cond_aids) > 0:
                pos = 0
                for j, aid in enumerate(new_top_ids):
                    if aid == -1:
                        new_top_ids[j] = cond_aids[pos]
                        pos += 1
                    if pos == len(cond_aids):
                        break
        top_actions = []
        for idx in new_top_ids:
            top_actions.append(self.act_space.get_action(action_id=idx))
        return new_top_ids, top_sims, top_actions

    def condition_selection(self, chunk_embeddings, cond_prob, zs_num, selected):
        """
        Select action based on condition models.
        :return:
        """
        # determine selection number with condition probability.
        cand_list = []
        for aid in self.conditions.keys():
            if len(self.conditions[aid].match_condition.predictors) > 0 and int(aid) not in selected:
                cand_list.append(aid)
        if len(cand_list) == 0:
            return []
        slt_num = int(np.sum(np.random.rand(zs_num) <= cond_prob))
        if slt_num == 0:
            return []
        # select random subset of actions.
        sub_aid = random.sample(cand_list, min(zs_num * self.search_params['boost_factor'], len(cand_list)))
        valid_aids = {}
        for aid in sub_aid:
            rwd = self.conditions[aid].get_reward(chunk_embeddings=chunk_embeddings)  # compute reward for each action.
            conf = self.conditions[aid].reward_confidence(reward=rwd)  # compute confidence for each action.
            if conf >= self.search_params['min_cond_conf']:
                valid_aids[aid] = rwd
        # select top-k actions.
        sorted_aids = sorted(valid_aids.items(), key=lambda x: x[1], reverse=True)
        slt_aids = []
        for si in sorted_aids:
            slt_aids.append(si[0])
            if len(slt_aids) == slt_num:
                break
        return slt_aids

    def update_action_conditions(self, mcts_path, d_server):
        """
        train matching condition for each action.
        :return:
        """
        # get all positions for loading:
        aid2cluster = self.act_space.get_action_cluster()  # get action clusters.
        if len(aid2cluster) == 0:
            return
        # get boost data for all actions.
        all_cxt2obj, all_cxt2data = data_utils.load_all_cxt2obj(
            mcts_path=mcts_path, min_crt=self.search_params['min_crt'])
        aid2center = self.act_space.get_aid2center()
        neg_aid2data, neg_aid2cxt = data_utils.get_negative_samples(
            aid2embed=aid2center, cxt2obj=all_cxt2obj, cxt2data=all_cxt2data, proportion=self.match_params['neg_prop'],
            obj2id=self.obj2id, memory_path=self.local_path, aid2cluster=aid2cluster
        )
        pos_aid2data = {}
        pos_aid2cxt = {}
        all_positions = set()
        update_aids = []
        # update conditions if the update condition is met.
        for action_id in aid2cluster.keys():
            actions = aid2cluster[action_id]
            actions.append(action_id)
            if action_id not in self.conditions:
                cond_path = os.path.join(self.local_path, 'condition_' + str(action_id))
                self.conditions[action_id] = ActionConditions(
                    local_path=cond_path, target_aid=action_id, action_ids=actions,
                    match_params=self.match_params, verbose=self.verbose
                )
            aid2pos = {}
            aid2neg = {}
            for aid in actions:
                # number of samples need to consider the branches of one node, not just positions.
                ori_data = d_server.get_action_samples(action_id=aid)
                if aid in pos_aid2data:
                    aid2pos[aid] = len(pos_aid2data[aid]) + ori_data
                else:
                    aid2pos[aid] = ori_data
                if aid in neg_aid2data:
                    aid2neg[aid] = len(neg_aid2data[aid])
                else:
                    aid2neg[aid] = 0
            flg_train = self.conditions[action_id].need_training(num_sample=aid2pos, neg_samples=aid2neg)
            if flg_train:
                for aid in actions:
                    a_poses = d_server.get_action_positions(action_id=aid)
                    all_positions = all_positions.union(set(a_poses))
                    if aid in pos_aid2data:
                        all_positions = all_positions.union(set(pos_aid2data[aid]))
                    if aid in neg_aid2data:
                        all_positions = all_positions.union(set(neg_aid2data[aid]))
                update_aids.append(action_id)
        # load all data from positions.
        all_aid2cxt, all_aid2input, all_cxt2embed, all_input2embed, all_cxt2obj = d_server.load_data_by_position(
            positions=all_positions, mcts_path=mcts_path)
        # check chunk length with embedding length:
        bad_context = matching_condition.check_chunk_embedding(cxt2embed=all_cxt2embed, match_params=self.match_params)
        if len(bad_context) > 0 and self.verbose:
            for bi in bad_context:
                print('bad context:', bi[1], bi[2])
            print('total bad context:', len(bad_context), 'total context:', len(all_cxt2embed))
        # train condition models.
        for action_id in sorted(update_aids):
            # prepare data for each action.
            actions = aid2cluster[action_id]
            actions.append(action_id)
            all_train_data = {}
            aid2embed = {}
            input2embed = {}
            aid2pos_num = {}  # prepare sample count for each action.
            for aid in actions:
                pos_samples = 0  # positive samples
                neg_samples = 0
                train_data = memory_functions.convert_to_training_data(cxt_crt_list=all_aid2cxt[aid])
                # count samples in the training data.
                for ci in train_data:
                    for crt in train_data[ci]:
                        if not crt:
                            neg_samples += 1
                        else:
                            pos_samples += 1
                # merge positive data in to training data.
                if aid in pos_aid2cxt:
                    for cxt in pos_aid2cxt[aid]:
                        if cxt not in train_data:
                            train_data[cxt] = pos_aid2cxt[aid][cxt]
                            pos_samples += len(pos_aid2cxt[aid][cxt])
                        # if context in train data, this mean the action is already applied in MCTS.
                        # do not need to add duplicated training data.
                # merge negative data in to training data.
                if aid in neg_aid2cxt:
                    for cxt in neg_aid2cxt[aid]:
                        if cxt not in train_data:
                            train_data[cxt] = neg_aid2cxt[aid][cxt]
                        else:
                            train_data[cxt] = train_data[cxt] + neg_aid2cxt[aid][cxt]
                        neg_samples += len(neg_aid2cxt[aid][cxt])
                        # constrain maximum negative samples to reduce computation cost.
                        if neg_samples >= self.match_params['neg_num_rate'] * pos_samples:
                            break
                all_train_data[aid] = train_data
                aid2embed[aid] = aid2center[aid]
                for a_in in all_aid2input[aid]:
                    input2embed[a_in] = all_input2embed[a_in]
                aid2pos_num[aid] = pos_samples
            # train matching condition for target action.
            self.conditions[action_id].train_match_condition(
                data=all_train_data, memory_path=self.local_path, aid2embed=aid2embed,
                all_cxt2embed=all_cxt2embed, input2embed=input2embed, cxt2obj=all_cxt2obj,
                obj2id=self.obj2id, aid2pos_num=aid2pos_num
            )

    def check_split_action(self, d_server, mcts_path, generator, gen_params):
        print('--- split actions ---')
        removed_aid, new_actions = self.act_space.split_actions(
            d_server=d_server, mcts_path=mcts_path, memory_path=self.local_path, obj2id=self.obj2id,
            generator=generator, gen_params=gen_params
        )
        if self.verbose:
            print('split actions:', len(removed_aid))
        # remove conditions
        for aid in removed_aid:
            if aid in self.conditions:
                self.conditions[aid].remove_condition()
                del self.conditions[aid]
        self.new_actions += new_actions

    def summarize_new_instruction(self, d_server, mcts_path, generator, gen_params):
        new_actions = self.act_space.summarize_new_actions(
            d_server=d_server, mcts_path=mcts_path, memory_path=self.local_path, obj2id=self.obj2id,
            generator=generator, gen_params=gen_params
        )
        self.new_actions += new_actions

    def update_action_embedding(self, d_server, mcts_path):
        update_aids = self.act_space.update_action_centers(
            d_server=d_server, mcts_path=mcts_path, memory_path=self.local_path, obj2id=self.obj2id)
        if self.verbose:
            print('update centers:', update_aids)

    def update_obj2embed(self, sample_id):
        out_file = os.path.join(self.local_path, 'obj2embed_' + str(sample_id) + '.pkl')
        with open(out_file, 'wb') as fw:
            pickle.dump(self.obj2embed, fw)
        for obj in self.obj2embed.keys():
            self.obj2id[obj] = int(sample_id)
        self.obj2embed.clear()

    def dump_memory(self):
        dump_file = os.path.join(self.local_path, 'memory.pkl')
        all_cond_ids = list(self.conditions.keys())
        with open(dump_file, 'wb') as fw:
            pickle.dump(self.obj2id, fw)
            pickle.dump(all_cond_ids, fw)
        self.act_space.dump_actions()
        # save conditions.
        for aid in self.conditions.keys():
            self.conditions[aid].save_cond_info()

    def load_memory(self):
        dump_file = os.path.join(self.local_path, 'memory.pkl')
        if os.path.exists(dump_file):
            with open(dump_file, 'rb') as fr:
                obj2id = pickle.load(fr)
                all_cond_ids = pickle.load(fr)
            # read from local path to prevent missing objectives.
            all_ids = set()
            for obj in obj2id.keys():
                sid = obj2id[obj]
                all_ids.add(sid)
            obj_files = [
                os.path.join(self.local_path, fi) for fi in os.listdir(self.local_path) if fi.startswith('obj2embed_')
            ]
            for fi in obj_files:
                base_name = os.path.basename(fi)
                sid = int(base_name.split('.')[0].split('_')[-1])
                if sid not in all_ids:
                    with open(fi, 'rb') as fr:
                        obj2embed = pickle.load(fr)
                    for obj in obj2embed.keys():
                        obj2id[obj] = sid
            self.obj2id = obj2id
            self.act_space.load_actions()
            # load conditions.
            for aid in all_cond_ids:
                if aid not in self.conditions:
                    cond_path = os.path.join(self.local_path, 'condition_' + str(aid))
                    if not os.path.exists(cond_path):  # skip condition if there is no files.
                        continue
                    condition = ActionConditions(
                        local_path=cond_path, target_aid=aid, action_ids=[],
                        match_params=self.match_params, verbose=self.verbose
                    )
                    condition.load_cond_info()
                    condition.load_matching_condition()
                    self.conditions[aid] = condition


class ActionConditions(object):
    """
    matching condition for a cluster of actions.
    """
    def __init__(self, local_path, target_aid, action_ids, match_params, verbose=False):
        self.local_path = local_path
        self.target_aid = target_aid
        self.action_ids = action_ids
        self.match_params = match_params
        self.verbose = verbose

        # matching conditions for better reward.
        self.match_condition = matching_condition.MatchingCondition(
            action=self.action_ids, target_aid=target_aid, data={}, match_params=self.match_params,
            local_path=self.local_path, verbose=self.verbose
        )
        self.aid2samples = {}
        for aid in self.action_ids:
            self.aid2samples[aid] = 0
        self.temp_sp_cnt = 0

    def need_training(self, num_sample, neg_samples):
        """
        determine whether to train matching condition by number of new samples.
        :return:
        """
        # minimum negative data.
        flg_neg = True
        for aid in neg_samples.keys():
            if neg_samples[aid] < self.match_params['min_samples']:
                flg_neg = False
                break
        if not flg_neg:
            print('\tnot enough negative data for action:', self.target_aid)
            return False
        # cluster member change:
        flg_clu = False
        if len(num_sample) != len(self.action_ids):
            flg_clu = True
        else:
            for aid in self.action_ids:
                if aid not in num_sample:
                    flg_clu = True
                    break
        if flg_clu:
            # print('\taction cluster change for action:', self.target_aid)
            return flg_clu
        # minimum samples changes for training conditions.
        flg_target = False
        target_num = max(
            self.aid2samples[self.target_aid] + self.match_params['min_samples'],
            int(self.aid2samples[self.target_aid] * 1.1)
        )
        if num_sample[self.target_aid] >= target_num \
                and neg_samples[self.target_aid] >= self.match_params['min_samples']:
            flg_target = True  # enough data for training one member action.
            self.temp_sp_cnt = num_sample[self.target_aid]
        # if not flg_target:
        #     print('\tnot enough data for action:', self.target_aid, target_num, num_sample[self.target_aid])
        return flg_target

    def train_match_condition(self, data, memory_path, aid2embed, all_cxt2embed, input2embed, cxt2obj, obj2id,
                              aid2pos_num):
        """
        train matching conditions for action, matching condition extracts key chunk embeddings from reasoning path,
        and predicts success rate for given chunk embeddings of reasoning state.
        :param data: dict: {action_id: {context: [correctness]}}
        :param memory_path:
        :param all_cxt2embed: dict: {context: embedding-list}
        :param aid2embed: dict {action-id, objective-center}
        :param input2embed: dict: {input: embedding}
        :param cxt2obj:  dict: {context: objective}
        :param obj2id:
        :param aid2pos_num: positive samples for each action.
        :return:
        """
        if aid2pos_num[self.target_aid] < 10:
            print('\tnot enough positive data for training')
            return
        # update actions
        self.action_ids = list(data.keys())
        self.match_condition.action = list(data.keys())
        rm_aids = []
        for aid in aid2pos_num.keys():
            if aid2pos_num[aid] < 10:
                rm_aids.append(aid)
        if len(rm_aids) > 0:
            data, aid2pos_num = remove_aids(rm_aids=rm_aids, data=data, aid2pos_num=aid2pos_num)
        if self.verbose:
            print('--- update action:', self.target_aid, '---')
            print('number of actions:', len(data.keys()))
        # retrain matching conditions with new data.
        self.match_condition.reset()
        self.match_condition.update_data(data=data)
        # load objective embeddings.
        all_objs = []
        for aid in data.keys():
            for ci in data[aid].keys():
                if ci in cxt2obj:
                    all_objs = all_objs + cxt2obj[ci]
        obj2embed = load_embeddings(memory_path=memory_path, all_txt=all_objs, txt2id=obj2id, prefix='obj2embed_')
        # covert to embeddings.
        self.match_condition.add_cxt2embed(cxt2embed=all_cxt2embed)
        self.match_condition.convert_to_embeddings()
        # compute key chunks
        self.match_condition.gradual_identify_key_embeddings(
            obj_data=obj2embed, input2embed=input2embed, aid2embed=aid2embed)
        # train models
        self.match_condition.train_predictors()
        # dump match data
        self.match_condition.dump_matching_data()
        # dump models
        self.match_condition.dump_models()
        # clear training data to free up memory
        self.match_condition.clear_data()
        # update total number of samples, only count positive sample.
        for aid in aid2pos_num.keys():
            self.aid2samples[aid] = aid2pos_num[aid]
        self.aid2samples[self.target_aid] = self.temp_sp_cnt

    def get_reward(self, chunk_embeddings):
        if len(self.match_condition.predictors) == 0:
            return None
        success_rate = self.match_condition.estimate_success_rate(reasoning_chunks=chunk_embeddings)
        return success_rate

    def reward_confidence(self, reward):
        conf = self.match_condition.get_reward_confidence(reward=reward)
        return conf

    def reset(self):
        for aid in self.aid2samples:
            self.aid2samples[aid] = 0

    def save_cond_info(self):
        dump_file = os.path.join(self.local_path, 'base_info.pkl')
        with open(dump_file, 'wb') as fw:
            pickle.dump(self.target_aid, fw)
            pickle.dump(self.action_ids, fw)
            pickle.dump(self.aid2samples, fw)

    def load_cond_info(self):
        dump_file = os.path.join(self.local_path, 'base_info.pkl')
        with open(dump_file, 'rb') as fr:
            self.target_aid = pickle.load(fr)
            self.action_ids = pickle.load(fr)
            self.aid2samples = pickle.load(fr)

    def load_matching_condition(self):
        if os.path.exists(self.local_path):
            self.match_condition = matching_condition.MatchingCondition(
                action=self.action_ids, target_aid=self.target_aid, data={}, match_params=self.match_params,
                local_path=self.local_path, verbose=self.verbose
            )
            self.match_condition.load_matching_data()
            self.match_condition.load_models()

    def remove_condition(self):
        if os.path.exists(self.local_path):
            f_list = [os.path.join(self.local_path, fi) for fi in os.listdir(self.local_path)]
            for fi in f_list:
                os.remove(fi)
            os.rmdir(self.local_path)


def get_balance_bias(sample_counts):
    min_value = np.max([np.min(sample_counts), 1])
    bias_count = (sample_counts - np.mean(sample_counts)) / min_value
    # use sigmoid to compute the bias score
    bias_score = []
    for bi in bias_count:  # prevent overflow on exp computation.
        if bi > 0:
            bias = np.exp(-bi) / (np.exp(-bi) + 1.0)
        else:
            bias = 1.0 / (1.0 + np.exp(bi))
        bias_score.append(bias)
    bias_score = np.array(bias_score, dtype=np.float32)
    return bias_score


def compute_action_confidence(reward, num, mean, mean_sqr):
    if num == 1:
        return 0.0
    var = max(mean_sqr - mean ** 2, 0)
    std = np.sqrt(var)
    if std == 0:
        return 0.0
    sigma_ratio = (reward - mean) / std
    return sigma_ratio


def softmax(x):
    max_x = np.max(x)
    y = x - max_x
    dnorm = np.sum(np.exp(y))
    out = np.exp(y) / dnorm
    return out


def sigmoid(x):
    y = 1.0 / (1.0 + np.exp(-x))
    return float(y)


def load_embeddings(memory_path, all_txt, txt2id, prefix):
    id2txt = {}
    for ci in all_txt:
        tree_id = txt2id[ci]
        if tree_id not in id2txt:
            id2txt[tree_id] = [ci]
        else:
            id2txt[tree_id].append(ci)
    all_txt2embed = {}
    for tree_id in id2txt.keys():
        embed_file = os.path.join(memory_path, prefix + str(tree_id) + '.pkl')
        with open(embed_file, 'rb') as fr:
            cxt2embed = pickle.load(fr)
        for ci in id2txt[tree_id]:
            if ci not in all_txt2embed:
                all_txt2embed[ci] = np.stack(cxt2embed[ci], axis=0)
    return all_txt2embed


def remove_aids(rm_aids, data, aid2pos_num):
    new_data = copy.deepcopy(data)
    new_aid2pos_num = copy.deepcopy(aid2pos_num)
    for aid in rm_aids:
        del new_data[aid]
        del new_aid2pos_num[aid]
    return new_data, new_aid2pos_num

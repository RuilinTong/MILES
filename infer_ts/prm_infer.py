# -*-coding:utf8-*-

"""
Tree search in test phase, for samples which do not have consistent answers.
"""

import copy
import pickle
import os
import random
import numpy as np
import gc
import re

from infer_ts import prm_tree_node


class PRMInferTree(object):
    """
    Navive tree search using condition models to compute success rate.
    """
    def __init__(self, local_path, exploration_weight, num_rollouts, generator, evaluator,
                 user_question, tree_param, prompt_path, gen_params, verbose=False, memory=None):
        self.local_path = local_path
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        self.exploration_weight = exploration_weight
        self.num_rollouts = num_rollouts
        self.generator = generator  # LLM model generation class object.
        self.evaluator = evaluator  # extract answer and compare answer.
        self.tree_param = tree_param
        self.prompt_path = prompt_path
        self.verbose = verbose
        self.memory = memory
        self.gen_params = gen_params

        self.all_nodes = {}  # id to node object
        self.node_cnt = 0
        self.finish_nodes = []  # node ids of last steps in searching paths.
        self.all_rollouts = 0
        # add options for using correct answer.
        self.answers = {}
        self.answer_num = 0

        # create root node.
        self.root_node = prm_tree_node.PRMInferTreeNode(
            node_id=self.node_cnt,
            parent_id=None,
            rollout_id=0,
            solution_trace={1: user_question},
            depth=1,
            tree_param=self.tree_param,
            prompt_path=prompt_path,
            gen_params=gen_params,
            action_id=None,
            objective=None,
            prior_reward=0.0
        )
        self.all_nodes[self.node_cnt] = self.root_node
        self.node_cnt += 1
        self.extra_quota = 0
        self.zs_cnt = 0  # number zero-shot actions.
        self.act_cnt = 0  # number selected actions.

    def init_from_mcts(self, mcts_path):
        """
        initialize from MCTS tree, to reuse existing reasoning chains.
        :return:
        """
        if self.verbose:
            print('\tinitialize from existing tree data')
        max_nid = 0
        node_files = [os.path.join(mcts_path, fi) for fi in os.listdir(mcts_path) if fi.startswith('node_data_')]
        for fi in node_files:
            nid = int(os.path.basename(fi).split('.')[0].split('_')[-1])
            if nid == 0:  # skip root node
                continue
            if nid > max_nid:
                max_nid = nid
            new_node = prm_tree_node.PRMInferTreeNode(
                node_id=nid,
                parent_id=None,
                rollout_id=0,
                solution_trace=None,
                depth=-1,
                tree_param=self.tree_param,
                prompt_path=self.prompt_path,
                gen_params=self.gen_params,
                action_id=None,
                objective=None,
                prior_reward=0.0
            )
            new_node.initialize_from_file(node_file=fi)
            self.all_nodes[nid] = new_node
            if new_node.parent_id == 0:
                self.root_node.add_child(nid)
        self.node_cnt = max_nid + 1
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            if len(node.get_children()) == 0:  # leaf node has no child.
                self.finish_nodes.append(nid)

    def search_for_result(self):
        """
        search for result with exploration and exploitation phase.
        exploration phase build initial answers based on prior knowledge.
        exploitation phase guide further search by answer popularity.
        :return:
        """
        self.exploration_phase()  # exploration phase
        all_answers = self.get_answer_with_reward()
        return all_answers

    def exploration_phase(self):
        """
        Using tree search based on prior success rate, to build initial answers.
        :return:
        """
        # explore by steps
        for i in range(1, self.tree_param['max_depth'] + 1):
            print('\tsearch from depth:', i)
            # select node and position for expansion.
            nid2data = self._select(depth=i, slt_num=self.tree_param['depth_exp'])
            if len(nid2data) == 0:
                if self.verbose:
                    print('no node to explore in depth:', nid2data)
                continue
            # expand and simulate based current node.
            for nid in nid2data.keys():
                node = self.all_nodes[nid]
                for di in nid2data[nid]:
                    position, aid, action, objective, score = di
                    action_data = [[action], [aid], [objective], [score]]
                    self._expand_and_simulate(node=node, position=position, num_path=1, action_data=action_data)
                if 'update_prior' not in self.tree_param or self.tree_param['update_prior']:
                    # update node reward if reward is lower.
                    self.update_prior_reward(node=node)

    def _select(self, depth, slt_num):
        """
        select reasoning state for expansion.
        :return:
        """
        # get all candidate rollouts
        cand_rollouts = self.get_candidate_rollouts(expand_depth=depth)
        if len(cand_rollouts) == 0:
            return {}
        # get all positions and rank positions by reward
        pos2rwd = {}
        for ci in cand_rollouts:
            nid = ci.node_id
            all_pos = ci.get_all_positions()
            rwd = ci.path_reward
            for pi in all_pos:
                key = str(nid) + '_' + str(pi)
                pos2rwd[key] = rwd
        if self.tree_param['balance_expand'] == 'random':  # add options for random selecting positions
            slt_pos = random.sample(list(pos2rwd.keys()), min(self.tree_param['eval_cand'], len(pos2rwd)))
        else:  # reserve proportion of zero-shot paths.
            slt_pos = self.select_expansion_pos(pos2rwd=pos2rwd, depth=depth)
        # compute estimated reward on different positions.
        slt_index = SelectionIndex()
        for pi in slt_pos:
            nid, pos = pi.split('_')
            nid = int(nid)
            pos = int(pos)
            next_acts, aids, rewards, objs, ori_slt_data = self.multi_objectives_search(
                num_actions=max(self.tree_param['explore_width'], int(slt_num // len(slt_pos)) + 1),
                node_id=nid, position=pos
            )
            slt_index.add_data(node_id=nid, position=pos, actions=next_acts, aids=aids, rewards=rewards, objs=objs)
            # dump original selection data for later analysis
            dump_file = os.path.join(self.local_path, 'selection_data_' + pi + '.pkl')
            with open(dump_file, 'wb') as fw:
                pickle.dump(ori_slt_data, fw)
        # select node and position for expansion.
        nid2data = slt_index.select_actions(
            select_num=slt_num, rand=False if 'rand_slt' not in self.tree_param else self.tree_param['rand_slt'])
        return nid2data

    def select_expansion_pos(self, pos2rwd, depth):
        if self.tree_param['balance_expand'] == 'balance' and (self.act_cnt > 0 or self.zs_cnt > 0):
            zs_prop = self.zs_cnt / (self.zs_cnt + self.act_cnt)
            if self.verbose:
                print('zero shot step proportion:', zs_prop)
            zs_pos = []
            act_pos = {}
            for pi in pos2rwd.keys():
                if pos2rwd[pi] == 0.0:
                    zs_pos.append(pi)
                else:
                    act_pos[pi] = pos2rwd[pi]
            # possible proportion which are not covered by action space.
            reserve_prop = zs_prop ** (depth - 1)
            zs_num = int(self.tree_param['eval_cand'] * reserve_prop)
            slt_pos = []
            if zs_num > 0 and len(zs_pos) > 0:
                zs_cand = random.sample(zs_pos, min(zs_num, len(zs_pos)))
                slt_pos = slt_pos + zs_cand
            rest_num = self.tree_param['eval_cand'] - len(slt_pos)
            if rest_num > 0 and len(act_pos) > 0:
                cand_pos = []
                cand_reward = []
                for pi in act_pos.keys():
                    cand_pos.append(pi)
                    cand_reward.append(act_pos[pi])
                cand_reward = np.array(cand_reward, dtype=np.float32)
                p = prm_tree_node.softmax(x=cand_reward)
                act_cand = np.random.choice(cand_pos, size=min(rest_num, len(cand_pos)), p=p).tolist()
                slt_pos = slt_pos + act_cand
        else:
            # sort position by minimum reward
            sorted_pos = sorted(pos2rwd.items(), key=lambda x: x[1], reverse=True)
            cand_pos = []
            min_rwd = 0
            for si in sorted_pos:
                if len(cand_pos) < self.tree_param['exp_cand']:
                    cand_pos.append(si[0])
                    min_rwd = si[1]
                elif si[1] == min_rwd:
                    cand_pos.append(si[0])
            slt_pos = random.sample(cand_pos, min(self.tree_param['eval_cand'], len(cand_pos)))
        return slt_pos

    def multi_objectives_search(self, num_actions, node_id, position):
        # add function of search instruction from memory
        next_actions = []
        action_ids = []
        all_rewards = []
        # search for actions
        aid2sim = {}
        aid2instruct = {}
        next_objs = []
        aid2obj = {}
        question, reasoning_chain = self.all_nodes[node_id].get_reasoning_state(position=position)
        chunk_embeddings = self.merge_chunk_embeddings(node=self.all_nodes[node_id], position=position)
        for i in range(self.tree_param['num_objs']):  # select actions from multiple objectives.
            next_obj = self.memory.extract_next_objective(
                question=question, cur_response=reasoning_chain, temperature=self.tree_param['obj_temp'])
            # avoid selecting duplicated actions.
            top_ids, top_sims, top_actions = self.memory.search_instruction(
                next_obj=next_obj, num_select=self.tree_param['obj_act_num'], selected=set(),
                chunk_embeddings=chunk_embeddings, cond_prob=self.tree_param['cond_prob']
            )
            for j, aid in enumerate(top_ids):
                if aid not in aid2sim:
                    aid2sim[aid] = []
                    aid2instruct[aid] = top_actions[j]
                aid2sim[aid].append(top_sims[j])
                if aid != -1:  # record objective only for actions.
                    if aid not in aid2obj:
                        aid2obj[aid] = [next_obj, top_sims[j]]
                    elif top_sims[j] > aid2obj[aid][1]:
                        aid2obj[aid] = [next_obj, top_sims[j]]
            next_objs.append(next_obj)
        cand_aids = []
        cand_sims = []
        for aid in aid2sim.keys():
            cand_aids.append(aid)
            cand_sims.append(np.max(aid2sim[aid]))
        # add support for computing rewards for candidates.
        rerank_res = self.memory.rerank_by_reward(
            action_ids=cand_aids, chunk_embeddings=chunk_embeddings, sims=cand_sims)
        top_ids, top_actions, top_sims, rewards = rerank_res
        # filter actions with lower confidence.
        top_ids, top_sims, rewards, top_actions = prm_tree_node.filter_with_confidence(
            top_aids=top_ids, top_sims=top_sims, rewards=rewards, actions=top_actions,
            num_action=num_actions, memory=self.memory, min_conf=self.tree_param['min_conf']
        )
        slt_data = [top_ids, top_sims, rewards, top_actions, next_objs]  # used for recording stats.
        aid2data = prm_tree_node.normalize_scores(
            top_aids=top_ids, top_sims=top_sims, rewards=rewards, alpha_v=self.tree_param['alpha_v']
        )
        sorted_aid2data = sorted(aid2data, key=lambda x: x[1], reverse=True)
        # balance similarity and reward estimation.
        slt_objs = []
        for si in sorted_aid2data:
            aid, rwd = si
            if aid == -1:  # for zero-shot action, different objectives are treated equally.
                next_actions.append('')
                slt_objs.append(random.choice(next_objs))
                self.zs_cnt += 1  # used for count action application proportion.
            else:
                next_actions.append(aid2instruct[aid])
                slt_objs.append(aid2obj[aid][0])  # when using action, objective is not applied.
                self.act_cnt += 1
            action_ids.append(aid)
            all_rewards.append(rwd)
            if len(action_ids) == num_actions:
                break
        return next_actions, action_ids, all_rewards, slt_objs, slt_data

    def _expand_and_simulate(self, node, position, action_data, num_path=1):
        """Update the `children` dict with the children of `node`"""
        # set number of actions by child nodes.
        reasoning_paths = node.find_children(
            generator=self.generator, evaluator=self.evaluator,
            position=position, num_path=num_path, action_data=action_data
        )
        self.all_rollouts += len(reasoning_paths)
        depths = []
        paths = []
        answers = []
        for j, pi in enumerate(reasoning_paths):
            # we should count paths without answer as reward 0, so that no further rollouts on this node.
            # split reasoning path.
            steps = pi.split_steps(
                split_num=self.tree_param['max_depth'] - node.depth + 1, evaluator=self.evaluator)
            solution_trace = copy.deepcopy(node.solution_trace)
            cur_step = node.get_current_step()
            new_step = cur_step[:position]
            solution_trace[len(solution_trace)] = new_step  # consider position for expanding new steps.
            # create new node.
            parent_id = node.id
            new_path = []
            flg_end = False
            for i, si in enumerate(steps):
                solution_trace[node.depth + 1 + i] = si['step'].strip()
                new_node = prm_tree_node.PRMInferTreeNode(
                    node_id=self.node_cnt,
                    parent_id=parent_id,
                    rollout_id=node.rollout_id + 1 + j,
                    solution_trace=solution_trace,
                    depth=node.depth + 1 + i,
                    tree_param=self.tree_param,
                    prompt_path=self.prompt_path,
                    gen_params=self.gen_params,
                    action_id=si['action_id'],
                    objective=si['next_obj'],
                    prior_reward=si['reward']
                )
                if new_node.id in self.all_nodes:
                    print('Overwrite existing node')
                self.all_nodes[new_node.id] = new_node
                if new_node.is_valid_leaf_node(evaluator=self.evaluator) or i == len(steps) - 1:
                    if hasattr(self.evaluator, 'choices') and i < len(steps) - 1:
                        flg_end = False
                    else:
                        # only leaf node is finish node.
                        self.finish_nodes.append(new_node.id)
                        ans = self.evaluator.extract_answer(new_node.get_current_step())
                        answers.append(ans)
                        # clip steps when dump finish path.
                        flg_end = True
                self.all_nodes[parent_id].add_child(child_id=new_node.id)
                parent_id = new_node.id
                new_path.append(new_node)
                self.node_cnt += 1
                if flg_end:
                    # if there are multiple terminal nodes in one path, we only select the first terminal node.
                    break
            depths.append(len(solution_trace))
            paths.append(new_path)
        if self.verbose:  # print answers.
            print('numer of rollouts:', self.all_rollouts, '\t', 'depth:', depths, '\t', 'answer:', answers)
        return paths

    def get_path_from_node(self, node_id):
        path = [self.all_nodes[node_id]]
        cur_node = self.all_nodes[node_id]
        while cur_node.parent_id is not None:
            parent_id = cur_node.parent_id
            cur_node = self.all_nodes[parent_id]
            path = [cur_node] + path
        assert path[0].depth == 1
        assert path[0].parent_id is None
        return path

    def get_all_children(self, node_id):
        """
        get all children nodes from one node.
        :return:
        """
        all_child = set()
        all_child.add(node_id)
        inc = 1
        while inc > 0:
            prv_len = len(all_child)
            new_child = set()
            for nid in all_child:
                node = self.all_nodes[nid]
                for c_id in node.get_children():
                    new_child.add(c_id)
            all_child = all_child.union(new_child)
            inc = len(all_child) - prv_len
            if inc == 0:
                break
        return all_child

    def get_answer_with_reward(self):
        """
        get different answers considering both prior and posterior reward.
        prior is the minimum estimated success rate along the path.
        posterior reward is proportion of answer.
        :return:
        """
        prior_answers = {}
        post_answers = {}
        ans_num = 0  # used for computing proportion of answer.
        for nid in self.finish_nodes:
            step = self.all_nodes[nid].get_current_step()
            answer = self.evaluator.extract_answer(step)
            if answer is None:
                continue
            ans_num += 1
            reward = 1.0
            prior_reward = -1
            path = self.get_path_from_node(node_id=nid)
            for node in path:
                if node.action_id is not None:
                    rwd = node.prior_reward
                    if rwd > 0 and (prior_reward < 0 or prior_reward > rwd):
                        prior_reward = rwd  # do not consider reward of zero-shot actions.
            flg_new = True
            for ki in post_answers.keys():
                if self.evaluator.check_answers_equiv(ki, answer):
                    post_answers[ki] += reward  # vote by total reward.
                    if prior_reward >= 0:  # do not vote reward on full zero-shot path.
                        prior_answers[ki].append(prior_reward)
                    flg_new = False
                    break
            if flg_new:
                post_answers[answer] = reward
                prior_answers[answer] = []
                if prior_reward >= 0:
                    prior_answers[answer].append(prior_reward)
        if ans_num == 0:
            return None
        all_answers = {}
        for ki in post_answers.keys():
            post_answers[ki] = post_answers[ki] / ans_num
            if len(prior_answers[ki]) > 0:
                prior_answers[ki] = np.mean(prior_answers[ki])
            else:
                prior_answers[ki] = 0.0
            all_answers[ki] = [
                self.tree_param['alpha_acc'] * post_answers[ki] +
                (1.0 - self.tree_param['alpha_acc']) * prior_answers[ki],
                prior_answers[ki],
                post_answers[ki],
            ]
        return all_answers

    def merge_chunk_embeddings(self, node, position=None):
        path = self.get_path_from_node(node_id=node.id)
        chunk_embeddings = []
        for i, node in enumerate(path):
            if i == len(path) - 1:  # adjust chunk embeddings by position.
                embed, remove = node.get_state_chunks(position=position)
            else:
                embed, remove = node.get_state_chunks()
            if remove > 0:
                chunk_embeddings = chunk_embeddings[:-remove]
            chunk_embeddings = chunk_embeddings + embed
        return chunk_embeddings

    def update_prior_reward(self, node):
        """
        update prior rewar according to rewards of children nodes.
        :return:
        """
        children = node.get_children()
        child_rewards = []
        for nid in children:
            reward = self.all_nodes[nid].prior_reward
            if reward > 0:
                child_rewards.append(reward)
        if len(child_rewards) > 0:
            mean_reward = float(np.mean(child_rewards))
            if mean_reward < node.prior_reward:
                node.prior_reward = mean_reward

    def get_node_expansions(self, node_id):
        all_children = self.get_all_children(node_id=node_id)
        exp_cnt = 0
        for nid in all_children:
            node = self.all_nodes[nid]
            if node.action_id is not None:
                exp_cnt += 1
        return exp_cnt

    def get_candidate_rollouts(self, expand_depth):
        """
        find all the possible positions for expansion.
        :return:
        """
        cand_rollouts = []
        for nid in self.all_nodes.keys():
            depth = self.all_nodes[nid].depth
            if depth != expand_depth:
                continue
            node = self.all_nodes[nid]
            # get minimum reward.
            min_prior = None
            path = self.get_path_from_node(node_id=node.id)
            exp_cnt = 0
            for i in range(len(path) - 1, -1, -1):  # only count nodes since last expansion.
                node = path[i]
                exp_cnt += self.get_node_expansions(node_id=node.id)
                if node.action_id is not None:
                    break
            if exp_cnt >= self.tree_param['max_path_exp']:
                continue
            for pi in path:
                rwd = pi.prior_reward
                if rwd == 0:
                    continue
                if min_prior is None or rwd < min_prior:
                    min_prior = rwd
            if min_prior is None:
                min_prior = 0.0
            # constrain number of rollout of each path.
            cand = Rollout(
                node_id=nid, solution_trace=node.solution_trace, path_reward=min_prior,
                max_size=self.tree_param['max_path_exp'] - exp_cnt,
                min_size=self.tree_param['depth_exp']
            )
            cand_rollouts.append(cand)
        return cand_rollouts

    def evaluate_and_prune(self):
        """
        evaluate nodes from MCTS and prune branches which will not be selected.
        :return:
        """
        remove_nids = self.evaluate_selection()
        self.prune_branches(remove_nids=remove_nids)

    def evaluate_selection(self):
        """
        reselect actions based on condition models, and set prior reward for each selected node.
        :return:
        """
        if self.verbose:
            print('\tevaluate existing selection')
        cur_node = [self.root_node]
        remove_nids = set()
        while len(cur_node) > 0:
            next_nids = []
            for node in cur_node:
                children_nodes = node.get_children()
                if len(children_nodes) == 0:  # leaf nodes
                    continue
                chunk_embeddings = self.merge_chunk_embeddings(node=node)
                aid2nid = {}
                objectives = []
                for nid in children_nodes:
                    action_id = self.all_nodes[nid].action_id
                    if action_id is None:
                        continue
                    aid = action_id[0][0]
                    if aid == -1:  # do not prune zero-shot branches.
                        next_nids.append(nid)
                        continue
                    aid2nid[aid] = nid
                    objectives.append(self.all_nodes[nid].objective[0][1])
                aid2reward = node.reselect_actions(
                    memory=self.memory, chunk_embeddings=chunk_embeddings, objectives=objectives)
                for aid in aid2nid.keys():
                    node_id = aid2nid[aid]
                    if aid not in aid2reward:
                        remove_nids.add(node_id)
                    else:
                        self.all_nodes[node_id].set_prior_reward(reward=aid2reward[aid])
                        next_nids.append(node_id)
            cur_node.clear()
            for nid in next_nids:
                cur_node.append(self.all_nodes[nid])
        return remove_nids

    def prune_branches(self, remove_nids):
        """
        prune branches of one node.
        :return:
        """
        all_remove_ids = copy.deepcopy(remove_nids)
        for nid in remove_nids:
            all_child = self.get_all_children(node_id=nid)
            all_remove_ids = all_remove_ids.union(all_child)
        if self.verbose:
            print('\tprune branches:', len(remove_nids), 'remove nodes:', len(all_remove_ids))
        for nid in all_remove_ids:
            del self.all_nodes[nid]
        gc.collect()
        # remove child node
        for nid in self.all_nodes.keys():
            children = self.all_nodes[nid].get_children()
            for cid in children:
                if cid in all_remove_ids:
                    self.all_nodes[nid].remove_child(child_id=cid)
        # remove node from finish nodes
        new_finish_nodes = []
        for nid in self.finish_nodes:
            if nid in self.all_nodes:
                new_finish_nodes.append(nid)
        self.finish_nodes = new_finish_nodes

    def dump_tree(self):
        out_file = os.path.join(self.local_path, 'tree_data.pkl')
        with open(out_file, 'wb') as fw:
            pickle.dump([self.answers, self.answer_num], fw)
        # dump all nodes
        for nid in self.all_nodes.keys():
            self.all_nodes[nid].dump_node(out_path=self.local_path)
        # dump paths
        all_paths = []
        for i, nid in enumerate(self.finish_nodes):
            path = self.get_path_from_node(node_id=nid)
            id_path = []
            for node in path:
                id_path.append(node.id)
            ans = self.evaluator.extract_answer(path[-1].get_current_step())
            all_paths.append([copy.deepcopy(id_path), ans])
        dump_file = os.path.join(self.local_path, 'paths.pkl')
        with open(dump_file, 'wb') as fw:
            pickle.dump(all_paths, fw)


class Rollout(object):
    def __init__(self, node_id, solution_trace, path_reward, max_size, min_size):
        self.node_id = node_id
        self.solution_trace = solution_trace
        self.path_reward = path_reward
        self.max_size = max_size  # maximum number of positions.
        self.min_size = min_size
        self.question = solution_trace[1]

    def get_all_positions(self):
        cur_step = self.solution_trace[len(self.solution_trace)]
        if self.node_id == 0:
            return [len(cur_step)] * self.min_size
        if '\nstep ' in cur_step.lower():
            pattern = '\nstep '
            all_pos = [mi.start() for mi in re.finditer(pattern, cur_step.lower())]
        elif 'step ' in cur_step.lower():
            pattern = 'step '
            all_pos = [mi.start() for mi in re.finditer(pattern, cur_step.lower())]
        else:
            all_pos = [len(cur_step)]
        if len(all_pos) > self.max_size:
            all_pos = random.sample(all_pos, self.max_size)
        return all_pos


class SelectionIndex(object):
    """
    Aims to [index node-id], position, action with reward.
    """
    def __init__(self):
        # for action
        self.act_scores = {}
        self.aid2instruct = {}
        # for zero-shot case
        self.zs_keys = []
        self.zs_objs = {}
        self.total_cnt = 0

    def add_data(self, node_id, position, actions, aids, rewards, objs):
        for i, aid in enumerate(aids):
            key = '_'.join([str(node_id), str(position), str(aid)])
            if aid == -1:
                self.zs_keys.append(key)
                self.zs_objs[key] = objs[i]
            else:
                self.act_scores[key] = rewards[i]
                self.aid2instruct[aid] = actions[i]
            self.total_cnt += 1

    def select_actions(self, select_num, rand=False):
        select_num = min(select_num, self.total_cnt)
        zs_num = int(select_num * len(self.zs_keys) / self.total_cnt)
        act_num = select_num - zs_num
        nid2data = {}  # {node-id, [position, action_id, action, objective, score]}
        if not rand:
            sorted_scores = sorted(self.act_scores.items(), key=lambda x: x[1], reverse=True)
        else:
            sorted_scores = random.sample(list(self.act_scores.items()), min(len(self.act_scores), act_num))
        for i, si in enumerate(sorted_scores):
            if i == act_num:
                break
            key, score = si
            node_id, position, aid = key.split('_')
            node_id = int(node_id)
            position = int(position)
            aid = int(aid)
            action = self.aid2instruct[aid]
            if node_id not in nid2data:
                nid2data[node_id] = []
            objective = ''
            nid2data[node_id].append([position, aid, action, objective, score])
        if zs_num > 0:
            slt_keys = random.sample(self.zs_keys, zs_num)
            for key in slt_keys:
                node_id, position, aid = key.split('_')
                node_id = int(node_id)
                position = int(position)
                objective = self.zs_objs[key]
                if node_id not in nid2data:
                    nid2data[node_id] = []
                nid2data[node_id].append([position, aid, '', objective, 0.0])
        return nid2data

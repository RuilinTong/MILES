# -*-coding:utf8-*-

"""
A minimal implementation of Monte Carlo tree search (MCTS) in Python 3
Luke Harold Miles, July 2019, Public Domain Dedication
See also https://en.wikipedia.org/wiki/Monte_Carlo_tree_search
https://gist.github.com/qpwo/c538c6f73727e254fdc7fab81024f6e1
"""

import copy
import math
import pickle
import random
import os

from mcts import tree_node


class MCTSSearcher(object):
    """Monte Carlo tree searcher. First rollout the tree then choose a move."""
    def __init__(self, local_path, sample_id, exploration_weight, num_rollouts, generator,
                 evaluator, user_question, tree_param, check_interval, prompt_path, gen_params, verbose=False,
                 memory=None, d_server=None):
        self.local_path = local_path
        if not os.path.exists(self.local_path):
            os.makedirs(self.local_path)
        self.sample_id = sample_id
        self.exploration_weight = exploration_weight
        self.num_rollouts = num_rollouts
        self.generator = generator  # LLM model generation class object.
        self.evaluator = evaluator  # extract answer and compare answer.
        self.tree_param = copy.deepcopy(tree_param)
        self.check_interval = check_interval
        self.prompt_path = prompt_path
        self.verbose = verbose
        self.memory = memory
        self.gen_params = gen_params
        self.d_server = d_server
        self.ori_obj_temp = self.tree_param['obj_temp']

        self.all_nodes = {}  # id to node object.
        self.node_cnt = 0
        self.finish_nodes = []  # node ids of last steps in searching paths.
        self.all_rollouts = 0
        # add options for using correct answer.
        self.correct_answer = self.tree_param['answer'] if 'answer' in self.tree_param else None
        self.answer_prop = 0.0
        self.exclude_select_ids = set()

        # create root node.
        self.root_node = self.create_new_node(
            parent_id=None, solution_trace={1: user_question}, depth=1, action_id=None, objective=None,
            prior_reward=[0.0], similarity=[0.0]
        )
        self.root_node.max_children = self.tree_param['root_children']

    def create_new_node(self, parent_id, solution_trace, depth, action_id, objective, prior_reward,
                        similarity, txt2embed_file=None):
        """
        integrate all the function related to creating new nodes.
        add function of adding new nodes and update action usage in data-server.
        :return:
        """
        new_node = tree_node.MCTSNode(
            node_id=self.node_cnt,
            parent_id=parent_id,
            solution_trace=solution_trace,
            depth=depth,
            tree_param=self.tree_param,
            prompt_path=self.prompt_path,
            gen_params=self.gen_params,
            action_id=action_id,
            objective=objective,
            prior_reward=prior_reward,
            similarity=similarity,
            txt2embed_file=txt2embed_file
        )
        if new_node.id in self.all_nodes:
            print('Overwrite existing node')
        self.all_nodes[new_node.id] = new_node
        if parent_id is not None:
            self.all_nodes[parent_id].add_child(child_id=new_node.id)
        self.node_cnt += 1
        return new_node

    def search_for_result(self):
        interval_id = 0
        next_check = self.check_interval[interval_id]
        # limit iterations, if model cannot provide correct answer for one question.
        while self.all_rollouts < self.num_rollouts:
            # tree search.
            self.do_rollout()
            if (self.tree_param['check_rollouts'] <= self.all_rollouts <=
                    self.tree_param['check_rollouts'] + self.tree_param['max_children']):
                # we only hope to obtain a high-confidence voted answer in the initial stage of MCTS.
                self.update_answer_prop()  # update answer proportion.
                if self.answer_prop < self.tree_param['min_ans_prop']:  # not consistent.
                    return None
            if self.all_rollouts >= next_check:
                ans_change = self.update_correct_answer()  # update correct answer and recompute rewards.
                if self.verbose:
                    print('check answer after rollouts:', self.all_rollouts, 'answer:', self.correct_answer,
                          'answer proportion:', self.answer_prop)
                if interval_id < len(self.check_interval) - 1:
                    interval_id += 1
                    next_check = self.check_interval[interval_id]
                else:
                    next_check = self.num_rollouts + 1
                if self.tree_param['check_rollouts'] <= self.all_rollouts and ans_change:
                    # if the correct answer changes, we need to re-compute answer confidence.
                    self.update_answer_prop()  # update answer proportion.
                    if self.answer_prop < self.tree_param['min_ans_prop']:  # not consistent.
                        return None
        self.update_correct_answer()  # used for check correctness after MCTS.
        if self.verbose:
            print('check correct answer after rollouts:', self.correct_answer)
        return self.correct_answer

    def do_rollout(self):
        """
        Make the tree one layer better. (Train for one iteration.)
        apply mixed search strategy, MCTS for the beginning rollouts, uncertainty based for later.
        """
        if self.all_rollouts < self.tree_param['num_mcts']:
            path_1, terminate = self._select(self.root_node)  # select with MCTS.
        else:
            if self.answer_prop >= 0.9:  # increase objective temperature if answers are consistent.
                self.tree_param['obj_temp'] = self.ori_obj_temp + 0.1
            path_1, terminate = self._uncertainty_select()  # select with uncertainty.
        if terminate:
            # if select by UCT can reach the end, there will not be new exploration.
            # so we stop MCTS in this stage.
            if self.verbose:
                print('no node to explore, tree search ended')
            self.all_rollouts = self.num_rollouts + 1
            return
        need_select = False
        if len(self.finish_nodes) == 0:
            need_select = True
        leaf = path_1[-1]
        paths = self._expand_and_simulate(leaf, num_path=-1 if self.all_rollouts < self.tree_param['num_mcts'] else 1)
        if len(paths) == 0:
            if self.verbose:
                print('No valid path in current rollout')
            return
        if need_select:  # select reasoning paths to exclude from expansion.
            self.select_exclude_nodes()
        if self.correct_answer is None:  # compute correct answer before back-propagate.
            self.compute_correct_answer()
        for path in paths:
            self._backpropagate(path_1 + path)

    def _select(self, node):
        """
        Find an unexplored descendent of `node`
        """
        path = []
        while True:
            path.append(node)
            # case 1: current select reaches maximum depth or terminated.
            if len(path) == self.tree_param['max_depth'] or node.is_terminal(evaluator=self.evaluator):
                return path, True
            # case 2: a node has children but not meet maximum number of children,
            # then select this node as leaf and return
            children = node.get_children()
            if len(children) < node.max_children:
                return path, False
            # case 3: a node has children and all children have been explored,
            # then select one child and go to the next layer
            node_id = self._uct_select(node)
            node = self.all_nodes[node_id]

    def _uncertainty_select(self):
        """
        select node for rollout with uncertainty or accuracy
        """
        nid2child = {}  # collect all nodes which can be expanded.
        finish_set = set(self.finish_nodes)
        for nid in self.all_nodes.keys():
            if nid in finish_set:  # do not expand on finish nodes.
                continue
            node = self.all_nodes[nid]
            n_child = len(node.get_children())
            if n_child < node.max_children:
                nid2child[nid] = node.max_children - n_child
        # select node based on current accuracy.
        overall_acc = self.overall_success_rate()
        if overall_acc <= 0.5:  # select nodes with high success rate and confident.
            sorted_score = self.sort_node_with_score(reverse=True)
        else:  # select nodes with low success rate and confident.
            sorted_score = self.sort_node_with_score(reverse=False)
        # exploration weight.
        slt_nids = []
        for si in sorted_score:
            nid, score = si
            if nid not in nid2child:
                continue
            quota = nid2child[nid]
            if quota > 0:
                slt_nids.append(nid)
                break
        if len(slt_nids) > 0:
            path = self.get_path_from_node(node_id=slt_nids[0])
            terminate = False
        else:
            path = []
            terminate = True
        return path, terminate

    def _expand_and_simulate(self, node, num_path=-1):
        """Update the `children` dict with the children of `node`"""
        chunk_embeddings = self.merge_chunk_embeddings(node=node)
        txt2embed_file = os.path.join(self.local_path, 'txt2embed_' + str(node.id) + '.pkl')
        # set number of actions by child nodes.
        max_step = 1  # one reasoning step per expansion.
        selected_aids = self.get_children_actions(node=node)
        reasoning_paths = node.find_children(
            generator=self.generator, memory=self.memory, evaluator=self.evaluator,
            chunk_embeddings=chunk_embeddings, num_path=num_path, apply_steps=max_step,
            txt2embed_file=txt2embed_file, selected_aids=selected_aids
        )
        self.all_rollouts += len(reasoning_paths)
        depths = []
        answers = []
        paths = []
        for j, pi in enumerate(reasoning_paths):
            # we should count paths without answer as reward 0, so that no further rollouts on this node.
            # split reasoning path.
            steps = pi.split_steps(
                split_num=max(self.tree_param['max_depth'] - node.depth, 1), evaluator=self.evaluator)
            if not self.check_path(reasoning_path=steps, cur_depth=node.depth):
                if self.verbose:
                    print('Path not terminated', node.id, node.depth)
                continue
            solution_trace = copy.deepcopy(node.solution_trace)
            # create new node.
            parent_id = node.id
            new_path = []
            flg_end = False
            for i, si in enumerate(steps):
                solution_trace[node.depth + 1 + i] = si['step'].strip()
                new_node = self.create_new_node(
                    parent_id=parent_id, solution_trace=solution_trace, depth=node.depth + 1 + i,
                    action_id=si['action_id'], objective=si['next_obj'], prior_reward=si['reward'],
                    similarity=si['similarity'], txt2embed_file=txt2embed_file
                )
                if new_node.is_valid_leaf_node(evaluator=self.evaluator) or i == len(steps) - 1:
                    # only leaf node is finish node. clip steps when dump finish path.
                    if hasattr(self.evaluator, 'choices') and i < len(steps) - 1:
                        flg_end = False
                    else:
                        self.finish_nodes.append(new_node.id)
                        flg_end = True
                parent_id = new_node.id
                new_path.append(new_node)
                if flg_end:
                    # if there are multiple terminal nodes in one path, we only select the first terminal node.
                    break
            depths.append(len(solution_trace))
            ans = self.evaluator.extract_answer(new_path[-1].get_current_step())
            if ans is not None:
                ans = ans.strip().split('\n')[0]
            answers.append(ans)
            paths.append(new_path)
        os.remove(txt2embed_file)
        if self.verbose:
            print('numer of rollouts:', self.all_rollouts, '\t', 'depth:', depths, '\t', 'answers:', answers)
        return paths

    def check_path(self, reasoning_path, cur_depth):
        flg_depth = False
        if cur_depth + len(reasoning_path) >= self.tree_param['max_depth']:
            flg_depth = True
        flg_ans = False
        for pi in reasoning_path:
            ans = self.evaluator.extract_answer(pi['step'])
            if ans is not None:
                flg_ans = True
                break
        return flg_depth or flg_ans

    def _backpropagate(self, path):
        """Send the reward back up to the ancestors of the leaf"""
        leaf = path[-1]
        reward = leaf.calculate_reward(correct_answer=self.correct_answer, evaluator=self.evaluator)
        # if there are not enough steps and there is no answer, do not update reward across path.
        for node in reversed(path):
            self.all_nodes[node.id].update_reward(reward=reward)

    def _get_weight(self):
        # start with exploration weight, end with 0.1 * exploration weight (exponential decay).
        cur_rollout = self.all_rollouts
        return self.exploration_weight * (0.1 ** (cur_rollout / self.num_rollouts))

    def _uct_select(self, node):
        """Select a child of node, balancing exploration & exploitation"""
        max_uct = None
        selected_nid = []
        for n_id in node.get_children():
            if n_id in self.exclude_select_ids:
                continue
            child_node = self.all_nodes[n_id]
            uct = self._compute_uct(parent_node=node, node=child_node, use_prior=True)
            if max_uct is None or max_uct < uct:
                selected_nid.clear()
                max_uct = uct
                selected_nid.append(n_id)
            if max_uct is not None and max_uct == uct:
                # random select if there are multiple max uct nodes
                selected_nid.append(n_id)
        if len(selected_nid) > 1:
            target_nid = random.choice(selected_nid)
        else:
            target_nid = selected_nid[0]
        return target_nid

    def _compute_uct(self, parent_node, node, use_prior):
        """Upper confidence bound for trees"""
        if parent_node is None:  # invalid UCT: the node is the root.
            uct = 10000
        else:
            # use prior reward as value estimation UCT computation.
            # using prior reward aims to bias on more action paths to strengthen related data distribution.
            weight = self._get_weight()
            explore = weight * math.sqrt(math.log(parent_node.visit) / node.visit)
            if 'alpha_v' in self.tree_param and self.tree_param['alpha_v'] < 1.0 and use_prior:
                reward = self.tree_param['alpha_acc'] * (node.reward / node.visit)
                uct = reward + explore
            else:
                uct = node.reward / node.visit + explore
        return uct

    def sort_node_with_score(self, reverse):
        nid2score = {}
        alpha_v = self.tree_param['alpha_v']
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            if node.depth >= self.tree_param['max_depth']:  # only search node within the depth.
                continue
            if node.visit == 0:
                acc = 0.0
            else:
                acc = node.reward / node.visit  # accuracy
            # compute confidence of both LLM's default policy and matching condition.
            if node.action_id is not None:
                sim_conf = self.memory.get_action_confidence(
                    action_id=node.act_list[0], similarity=node.similarity[0])
                if sim_conf is None:
                    sim_conf = 0.0
                conf = (1.0 - alpha_v) * node.prior_reward[0] + alpha_v * sim_conf
            else:
                conf = None
            if conf is not None:  # only consider steps start with actions.
                nid2score[nid] = self.tree_param['alpha_acc'] * acc + (1.0 - self.tree_param['alpha_acc']) * conf
        if len(nid2score) > 0:
            sorted_score = sorted(nid2score.items(), key=lambda x: x[1], reverse=reverse)
        else:
            sorted_score = []
        return sorted_score

    def overall_success_rate(self):
        total = len(self.finish_nodes)
        if total == 0:
            return 0.0
        correct = 0
        for nid in self.finish_nodes:
            node = self.all_nodes[nid]
            ans = self.evaluator.extract_answer(node.get_current_step())
            if self.evaluator.check_answers_equiv(ans, self.correct_answer):
                correct += 1
        acc = correct / total
        return acc

    def get_children_actions(self, node):
        action_ids = set()
        child_nids = node.get_children()
        if len(child_nids) == 0:
            return action_ids
        for nid in child_nids:
            child_node = self.all_nodes[nid]
            min_pos = None
            start_aid = None
            if child_node.action_id is not None:
                for di in child_node.action_id:
                    aid, a_pos = di
                    start, end = a_pos
                    if min_pos is None or start < min_pos:
                        min_pos = start
                        start_aid = aid
                action_ids.add(start_aid)
        return action_ids

    def update_correct_answer(self):
        """
        with more rollouts, update correct answer with majority voting
        :return:
        """
        ori_answer = copy.deepcopy(self.correct_answer)
        correct_answer = self.compute_correct_answer()
        # with more rollouts, update correct answer with majority voting
        if self.correct_answer is None or self.correct_answer != correct_answer:
            self.correct_answer = correct_answer
            # recompute rewards for all nodes if correct answer is updated.
            self.recompute_rewards()
        flg_ans = self.evaluator.check_answers_equiv(ori_answer, self.correct_answer)
        return not flg_ans

    def update_answer_prop(self):
        if self.correct_answer is not None:
            cnt = 0
            total = 0
            for nid in self.finish_nodes:
                step = self.all_nodes[nid].get_current_step()
                answer = self.evaluator.extract_answer(step)
                if answer is None and 'skip_none' in self.tree_param and self.tree_param['skip_none']:
                    continue
                if self.evaluator.check_answers_equiv(answer, self.correct_answer):
                    cnt += 1
                total += 1
            self.answer_prop = cnt / total
        else:
            self.answer_prop = 0.0

    def compute_correct_answer(self):
        """
        compute correct answer with majority voting.
        :return:
        """
        answers = {}
        for nid in self.finish_nodes:
            step = self.all_nodes[nid].get_current_step()
            answer = self.evaluator.extract_answer(step)
            if answer is None:
                continue
            reward = 1.0
            flg_new = True
            for ki in answers.keys():
                if self.evaluator.check_answers_equiv(ki, answer):
                    answers[ki] += reward  # vote by total reward.
                    flg_new = False
                    break
            if flg_new:
                answers[answer] = reward
        # majority voting
        if len(answers) == 0:
            correct_answer = None
        else:
            sorted_answer = sorted(answers.items(), key=lambda x: x[1], reverse=True)
            correct_answer = sorted_answer[0][0]
        self.correct_answer = correct_answer
        return correct_answer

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

    def recompute_rewards(self):
        """
        if the correct answer changes, we need to update reward for each node.
        :return:
        """
        # reset all the reward.
        for nid in self.all_nodes.keys():
            self.all_nodes[nid].reset_reward()
        # compute reward for leaf node.
        for nid in self.finish_nodes:
            path = self.get_path_from_node(node_id=nid)
            # back-propagate to parent nodes.
            self._backpropagate(path=path)

    def select_exclude_nodes(self):
        """
        Too many paths to expand may lead to less efficient exploration for MCTS,
        we select a subset of pathes from root for later MCTS.
        :return:
        """
        if self.tree_param['root_children'] == self.tree_param['expand_root']:
            return
        exclude_nodes = random.sample(
            self.finish_nodes, self.tree_param['root_children'] - self.tree_param['expand_root'])
        for nid in exclude_nodes:  # add all the nodes in the exclude set, later expand will skip these nodes.
            path = self.get_path_from_node(node_id=nid)
            for node in path:
                idx = node.id
                if idx != 0:
                    self.exclude_select_ids.add(idx)

    def merge_chunk_embeddings(self, node):
        path = self.get_path_from_node(node_id=node.id)
        chunk_embeddings = []
        for node in path:
            embed, remove = node.get_state_chunks()
            if remove > 0:
                chunk_embeddings = chunk_embeddings[:-remove]
            chunk_embeddings = chunk_embeddings + embed
        return chunk_embeddings

    def check_nodes(self):
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            # depth should be consistent with length of solution trace
            if len(node.solution_trace) != node.depth:
                print('solution, depth inconsistent:', node.id, node.solution_trace, node.depth)
            # action ids are None or dict type
            if not (node.action_id is None or isinstance(node.action_id, list)):
                print('wrong action-id type:', node.id, node.action_id)
        ori_weight = self.exploration_weight
        self.exploration_weight = 0.0
        # check zero-shot nodes with high reward.
        zs_node = 0
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            children = node.get_children()
            if len(children) == 0:
                continue
            # compute UCT for all the child node.
            max_uct = None
            max_ids = []
            for ci in children:
                child_node = self.all_nodes[ci]
                uct = self._compute_uct(parent_node=node, node=child_node, use_prior=False)
                if max_uct is None or uct >= max_uct:
                    max_uct = uct
                    max_ids.append(ci)
            if len(max_ids) == 1 and self.all_nodes[max_ids[0]] is None:
                zs_node += 1
        self.exploration_weight = ori_weight
        print('Number of high-reward zero-shot nodes:', zs_node)

    def generate_action_input(self):
        if self.verbose:
            print('\tstart generating action input and conditions')
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            if node.action_id is not None:
                node.get_action_input(generator=self.generator)

    def generate_action_step_embedding(self):
        if self.verbose:
            print('\tstart generating action step embeddings')
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            if node.action_id is not None:
                node.get_step_embeddings()

    def boost_pseudo_action(self):
        cand_nids = []
        for nid in self.all_nodes.keys():
            node = self.all_nodes[nid]
            if node.action_id is None and nid != 0:
                cand_nids.append(nid)
        if 'max_boost' in self.tree_param and self.tree_param['max_boost'] > 0:
            slt_num = int(len(cand_nids) * self.tree_param['max_boost'])
        else:
            slt_num = len(cand_nids)
        if slt_num == 0:
            return
        print('boost pseudo action:', slt_num)
        slt_nids = random.sample(cand_nids, slt_num)
        for nid in slt_nids:
            self.all_nodes[nid].get_pseudo_action(memory=self.memory, generator=self.generator)

    def dump_tree(self):
        out_file = os.path.join(self.local_path, 'tree_data.pkl')
        with open(out_file, 'wb') as fw:
            pickle.dump(self.correct_answer, fw)
        for nid in self.all_nodes.keys():  # dump all nodes
            # update data index for training.
            self.all_nodes[nid].update_index(d_server=self.d_server, sample_id=self.sample_id, memory=self.memory)
            self.all_nodes[nid].dump_node(out_path=self.local_path)
        # dump paths
        nid2branch = {}  # update position to branches
        aid2app = {}
        all_paths = []
        for i, nid in enumerate(self.finish_nodes):
            path = self.get_path_from_node(node_id=nid)
            id_path = []
            for node in path:
                id_path.append(node.id)
                p_nid = node.id
                if p_nid not in nid2branch:
                    nid2branch[p_nid] = 1
                else:
                    nid2branch[p_nid] += 1
                if node.action_id is not None:
                    for di in node.action_id:
                        aid, pos = di
                        if aid not in aid2app:
                            aid2app[aid] = 1
                        else:
                            aid2app[aid] += 1
            ans = self.evaluator.extract_answer(path[-1].get_current_step())
            crt = self.evaluator.check_answers_equiv(ans, self.correct_answer)
            all_paths.append([copy.deepcopy(id_path), crt])
        self.d_server.update_pos2branch(sample_id=self.sample_id, nid2branch=nid2branch)
        if self.verbose:
            print('action application count:')
            for aid in aid2app.keys():
                print(aid, '\t\t', aid2app[aid])
        dump_file = os.path.join(self.local_path, 'paths.pkl')
        with open(dump_file, 'wb') as fw:
            pickle.dump(all_paths, fw)

# -*-coding:utf8-*-

import copy
import os
import numpy as np
import pickle

from mcts import action_space_new
from mcts import mcts_functions
from mcts import state_chunk_embedding
from infer_ts import infer_path
from infer_ts import infer_chunk_embeddings


class PRMInferTreeNode(object):
    """
    A representation of a single board state.
    """
    def __init__(self, node_id, parent_id, rollout_id, solution_trace, depth, tree_param, prompt_path,
                 gen_params, action_id=None, objective=None, prior_reward=None):
        super().__init__()

        self.id = node_id
        self.parent_id = parent_id
        self.solution_trace = copy.deepcopy(solution_trace)
        self.depth = depth
        self.rollout_id = rollout_id
        # maximum depth, maximum number of child nodes.
        self.tree_param = tree_param
        self.prompt_path = prompt_path
        self.gen_params = gen_params
        self.action_id = action_id  # [action_id, [start_pos, end_pos]] for last step.
        self.objective = objective  # [action_id,: objective].
        self.prior_reward = prior_reward  # real value or None.
        self.ori_reward = prior_reward

        self.children = []  # store node ids of child nodes.
        self.visit = 0
        self.reward = 0

        # chunk embeddings of current step.
        self.chunk_embeddings = None
        self.remove_prv_chunks = None

    def initialize_from_file(self, node_file):
        """
        initialize from node data of MCTS.
        :return:
        """
        with open(node_file, 'rb') as fr:
            save_dic = pickle.load(fr)
            solution_trace = save_dic['solution_trace']
            chunk_embeddings = save_dic['chunk_embeddings']
            remove_prv_chunks = save_dic['remove_prv_chunks']
            parent_id = save_dic['parent_id']
            children = save_dic['children']
            action_id = save_dic['action_id']
            objective = save_dic['objective']
        self.solution_trace = solution_trace
        self.chunk_embeddings = chunk_embeddings
        self.remove_prv_chunks = remove_prv_chunks
        self.parent_id = parent_id
        self.children = children
        if action_id is not None:
            self.action_id = [action_id[0]]  # only keep the first action.
        else:
            self.action_id = None
        self.objective = objective
        self.depth = len(self.solution_trace)

    def compute_chunk_embeddings(self, txt2embed_file=None):
        """
        only compute embeddings if expansion is required.
        :return:
        """
        all_embeds, all_rms, start2chunk = state_chunk_embedding.get_state_chunks(
            solution_trace=self.solution_trace, embedding_model=self.gen_params['embedding_model'],
            token_model=self.gen_params['token_model'], embed_params=self.gen_params['embed_params'],
            api_key=self.gen_params['api_key'], action_id=None, txt2embed_file=txt2embed_file
        )
        self.chunk_embeddings = all_embeds
        self.remove_prv_chunks = all_rms

    def find_children(self, generator, evaluator, action_data, position, num_path=1):
        """All possible successors of this board state"""
        # complete current reasoning chain.
        reasoning_chain = ''
        question = ''
        for i in sorted(self.solution_trace.keys()):
            if i == 1:  # skip question
                question = self.solution_trace[i]
            elif i == len(self.solution_trace):
                reasoning_chain = reasoning_chain + '\n\n' + self.solution_trace[i][:position]
            else:
                reasoning_chain = reasoning_chain + '\n\n' + self.solution_trace[i]
        if len(reasoning_chain) == 0:
            reasoning_chain = '(empty)'
        num_actions = num_path
        # expand new steps and simulate to end.
        paths, reasoning_chains = self.apply_action_steps(
            generator=generator, question=question, reasoning_chain=reasoning_chain,
            num_actions=num_actions, selected_action=action_data
        )
        # complete reasoning paths
        finish_instruction_file = os.path.join(self.prompt_path, 'complete_reasoning.txt')
        finish_instruction = read_text(finish_instruction_file)
        for i in range(len(paths)):
            if hasattr(evaluator, 'choices'):
                ans = None
            else:
                ans = evaluator.extract_answer(reasoning_chains[i])
            if ans is not None:  # if next step contains answer, do not need to complete reasoning.
                continue
            rest_chain = action_space_new.complete_reasoning_chain(
                generator=generator, instruction=finish_instruction, question=question,
                current_response=reasoning_chains[i], gen_params=self.gen_params, evaluator=evaluator
            )
            rest_chain = rest_chain.strip()
            paths[i].append(step=rest_chain, action_id=None)
        return paths

    def apply_action_steps(self, generator, question, reasoning_chain, num_actions, selected_action):
        # apply steps.
        next_actions, action_ids, next_objs, next_rewards = selected_action
        next_steps = self.generate_next_step(
            generator=generator, question=question, reasoning_chain=reasoning_chain,
            next_actions=next_actions, next_objs=next_objs
        )
        paths = []
        reasoning_chains = []
        for i in range(num_actions):
            reasoning_chains.append(reasoning_chain)
            path = infer_path.SparseInferReasoningPath(node_id=self.id)
            paths.append(path)
        for j in range(len(next_steps)):
            if next_steps[j] is None:  # already has answer in this reasoning path.
                continue
            action_data = {
                'action_id': action_ids[j],
                'next_obj': '',
                'reward': next_rewards[j]
            }
            # if one generate step contains multiple tiny-steps, only take the first step.
            real_steps = mcts_functions.split_by_step_mark(reasoning_path=next_steps[j])
            if len(real_steps) > 1:
                step_to_add = real_steps[0]
            else:
                step_to_add = next_steps[j]
            paths[j].append(step=step_to_add, action_id=action_ids[j], action_data=action_data)
            if reasoning_chains[j] == '(empty)':  # update reasoning state
                reasoning_chains[j] = step_to_add
            else:
                reasoning_chains[j] = reasoning_chains[j] + '\n\n' + step_to_add
        return paths, reasoning_chains

    def generate_next_step(self, generator, question, reasoning_chain, next_actions, next_objs):
        """
        search next actions based on current reasoning state.
        :return:
        """
        # generate next steps
        apply_instruct_param = copy.deepcopy(self.gen_params)
        step_tokens = self.get_step_tokens(generator=generator)
        max_tokens = int(np.max(step_tokens))
        apply_instruct_param['max_tokens'] = min(self.gen_params['max_tokens'], step_tokens[0] + max_tokens)
        next_steps = []
        apply_instruct_file = os.path.join(self.prompt_path, 'apply_instruction_full.txt')
        apply_instruct = read_text(text_file=apply_instruct_file)
        zero_shot_instruct_file = os.path.join(self.prompt_path, 'zero_shot_step.txt')
        zero_shot_instruct = read_text(zero_shot_instruct_file)
        for i, ai in enumerate(next_actions):
            if len(ai) == 0:  # add option for zero-shot step.
                next_step = action_space_new.zero_shot_step(
                    generator=generator, question=question, response=reasoning_chain, objective=next_objs[i],
                    instruction=zero_shot_instruct, gen_params=apply_instruct_param
                )
            else:
                next_step = action_space_new.apply_instruction(
                    generator=generator, question=question, response=reasoning_chain, next_step=ai,
                    instruction=apply_instruct, gen_params=apply_instruct_param, objective=next_objs[i]
                )
            next_step = next_step.strip()
            if self.depth == 1:  # add step mark if there is not a 'Step ' in the start.
                next_step = mcts_functions.add_step_pattern(new_step=next_step)
            else:
                next_step = mcts_functions.add_step_mark(step=next_step, response=reasoning_chain)
            next_steps.append(next_step)
        return next_steps

    def is_valid_leaf_node(self, evaluator):
        """
        determine if answer in current step
        :return:
        """
        is_leaf = False
        cur_step = self.get_current_step()
        # check answer
        if hasattr(evaluator, 'choices'):
            ans = evaluator.extract_answer(cur_step, extract_line=False)
        else:
            ans = evaluator.extract_answer(cur_step)
        if ans is not None:
            is_leaf = True
        return is_leaf

    def reselect_actions(self, memory, chunk_embeddings, objectives):
        """
        used for pruning branches which cannot be selected by success rate.
        select actions based on existing context embeddings and condition models.
        :return:
        """
        aid2sim = {}
        for next_obj in objectives:
            top_ids, top_sims, top_actions = memory.search_instruction(
                next_obj=next_obj, num_select=self.tree_param['obj_act_num'], selected=set())
            for j, aid in enumerate(top_ids):
                if aid not in aid2sim:
                    aid2sim[aid] = []
                aid2sim[aid].append(top_sims[j])
        cand_aids = []
        cand_sims = []
        for aid in aid2sim.keys():
            cand_aids.append(aid)
            cand_sims.append(np.max(aid2sim[aid]))
        # add support for computing rewards for candidates.
        rerank_res = memory.rerank_by_reward(
            action_ids=cand_aids, chunk_embeddings=chunk_embeddings, sims=cand_sims)
        top_ids, top_actions, top_sims, rewards = rerank_res
        # filter actions with lower confidence.
        top_ids, top_sims, rewards, top_actions = filter_with_confidence(
            top_aids=top_ids, top_sims=top_sims, rewards=rewards, actions=top_actions,
            num_action=len(self.children), memory=memory, min_conf=self.tree_param['min_conf']
        )
        aid2data = normalize_scores(
            top_aids=top_ids, top_sims=top_sims, rewards=rewards, alpha_v=self.tree_param['alpha_v']
        )
        sorted_aid2data = sorted(aid2data, key=lambda x: x[1], reverse=True)
        # balance similarity and reward estimation.
        aid2reward = {}
        for si in sorted_aid2data:
            aid, rwd = si
            if aid == -1:
                continue
            aid2reward[aid] = rwd
            if len(aid2reward) == len(self.children):
                break
        return aid2reward

    def set_prior_reward(self, reward):
        self.prior_reward = reward

    def update_reward(self, reward):
        self.reward += reward
        self.visit += 1

    def get_children(self):
        return self.children

    def remove_child(self, child_id):
        new_children = []
        for nid in self.children:
            if nid != child_id:
                new_children.append(nid)
        self.children = new_children

    def add_child(self, child_id):
        self.children.append(child_id)

    def get_current_step(self):
        last_step = sorted(self.solution_trace)[-1]
        cur_step = self.solution_trace[last_step]
        return cur_step

    def get_reasoning_state(self, position):
        reasoning_chain = ''
        question = ''
        for i in sorted(self.solution_trace.keys()):
            if i == 1:  # skip question
                question = self.solution_trace[i]
            elif i == len(self.solution_trace):
                reasoning_chain = reasoning_chain + '\n\n' + self.solution_trace[i][:position]
            else:
                reasoning_chain = reasoning_chain + '\n\n' + self.solution_trace[i]
        if len(reasoning_chain) == 0:
            reasoning_chain = '(empty)'
        return question, reasoning_chain

    def get_step_tokens(self, generator):
        # set different max-tokens for different actions
        num_tokens = []
        for si in sorted(self.solution_trace.keys()):
            text = self.solution_trace[si]
            tokens = generator.io.get_tokens(text_in=text)
            num_tokens.append(len(tokens))
        return num_tokens

    def get_state_chunks(self, position=None):
        if self.chunk_embeddings is None:
            self.compute_chunk_embeddings()
        if position is not None:
            chunk_embeddings = infer_chunk_embeddings.split_step_embeddings(
                ori_step=self.get_current_step(), split_pos=position, ori_embeddings=self.chunk_embeddings,
                embedding_model=self.gen_params['embedding_model'],
                token_model=self.gen_params['token_model'], embed_params=self.gen_params['embed_params'],
                api_key=self.gen_params['api_key'],
            )
            if len(chunk_embeddings) == 0:
                return chunk_embeddings, 0
            else:
                return chunk_embeddings, self.remove_prv_chunks
        else:
            return self.chunk_embeddings, self.remove_prv_chunks

    def dump_node(self, out_path):
        # make chunk embeddings for each start position
        out_file = os.path.join(out_path, 'node_data_' + str(self.id) + '.pkl')
        with open(out_file, 'wb') as fw:
            pickle.dump(self.solution_trace, fw)
            pickle.dump(self.action_id, fw)
            pickle.dump(self.objective, fw)
            pickle.dump(self.parent_id, fw)
            pickle.dump(self.children, fw)
            pickle.dump([self.reward, self.visit], fw)
            pickle.dump([self.prior_reward, self.ori_reward], fw)


def read_text(text_file):
    with open(text_file, 'r', encoding='utf8') as fr:
        content = fr.read().strip()
    return content


def normalize_scores(top_aids, top_sims, rewards, alpha_v):
    # combined score: alpha_v * similarity + (1 - alpha_v) * selection-head reward, with alpha_v = 1 - beta_c2f.
    new_aid2reward = []
    for i, aid in enumerate(top_aids):
        sum_rwd = float(alpha_v * top_sims[i] + (1 - alpha_v) * rewards[i])
        new_aid2reward.append([aid, sum_rwd])
    return new_aid2reward


def filter_with_confidence(top_aids, top_sims, rewards, actions, num_action, memory, min_conf=-0.5):
    """
    filter actions with reward confidence.
    if the confidence of one action is too low, do not apply this action.
    if there is not enough actions, we fill rest of slots by zero-shot actions.
    :return:
    """
    act_pos = []
    for i, aid in enumerate(top_aids):
        if aid == -1:
            continue
        rwd = rewards[i]
        conf = memory.get_action_reward_confidence(action_id=aid, reward=rwd)
        if rwd > 0.5 and conf >= min_conf:  # select action which has higher confidence.
            act_pos.append(i)
    new_aids = []
    new_sims = []
    new_rewards = []
    new_actions = []
    if len(act_pos) > 0:  # there are enough actions, do not apply zero-shot action
        for i in act_pos:
            new_aids.append(top_aids[i])
            new_sims.append(top_sims[i])
            new_rewards.append(rewards[i])
            new_actions.append(actions[i])
    if len(new_aids) < num_action:
        for i in range(num_action - len(new_aids)):
            new_aids.append(-1)
            new_sims.append(0.0)
            new_rewards.append(0.0)
            new_actions.append('')
    new_sims = np.array(new_sims)
    return new_aids, new_sims, new_rewards, new_actions


def softmax(x):
    max_x = np.max(x)
    y = x - max_x
    dnorm = np.sum(np.exp(y))
    out = np.exp(y) / dnorm
    return out

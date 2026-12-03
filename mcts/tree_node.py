# -*-coding:utf8-*-

import copy
import os
import numpy as np
import pickle
import random

from mcts import action_space_new
from mcts import mcts_functions
from mcts import reasoning_path
from mcts import state_chunk_embedding
from memory import memory_functions


class MCTSNode(object):
    """
    A representation of a single board state.
    MCTS works by constructing a tree of these Nodes.
    Could be e.g. a chess or checkers board state.
    """
    def __init__(self, node_id, parent_id, solution_trace, depth, tree_param, prompt_path, gen_params, action_id=None,
                 objective=None, txt2embed_file=None, prior_reward=None, similarity=None):
        super().__init__()
        self.id = node_id
        self.parent_id = parent_id
        self.solution_trace = copy.deepcopy(solution_trace)
        self.depth = depth
        # maximum depth, maximum number of child nodes.
        self.tree_param = tree_param
        self.prompt_path = prompt_path
        self.gen_params = gen_params
        self.action_id = action_id  # [action_id,: [start_pos, end_pos]] for last step.
        self.objective = objective  # [action_id,: objective].
        self.prior_reward = prior_reward  # real value estimated success rate.
        self.similarity = similarity  # real value similarity

        self.act_list = []
        if self.action_id is not None:
            for di in self.action_id:
                self.act_list.append(di[0])

        self.children = []  # store node ids of child nodes.
        self.visit = 0
        self.reward = 0
        # adjustable children nodes, aims to constrain the exploration.
        self.max_children = self.tree_param['max_children']

        # chunk embeddings of current step.
        all_embeds, all_rms, start2chunk = state_chunk_embedding.get_state_chunks(
            solution_trace=self.solution_trace, embedding_model=self.gen_params['embedding_model'],
            token_model=self.gen_params['token_model'], embed_params=self.gen_params['embed_params'],
            api_key=self.gen_params['api_key'], action_id=self.action_id, txt2embed_file=txt2embed_file
        )
        self.chunk_embeddings = all_embeds
        self.remove_prv_chunks = all_rms
        self.start2chunk = start2chunk
        self.aid2inputs = []
        self.step_embeds = []

    def update_index(self, d_server, sample_id, memory):
        if self.action_id is None or len(self.action_id) == 0:
            return
        for i, di in enumerate(self.action_id):
            # update data index
            aid, pos = di
            d_server.update_data_index(action_id=aid, sample_id=sample_id, node_id=self.id, sub_step=i)
            # update similarity
            sim = self.similarity[i]
            memory.update_application_similarity(action_id=aid, similarity=sim)

    def find_children(self, generator, memory, evaluator, chunk_embeddings, num_path=-1, apply_steps=1,
                      txt2embed_file=None, selected_aids=None):
        """All possible successors of this board state"""
        # complete current reasoning chain.
        reasoning_chain = ''
        question = ''
        for i in sorted(self.solution_trace.keys()):
            if i == 1:  # skip question
                question = self.solution_trace[i]
            else:
                reasoning_chain = reasoning_chain + '\n\n' + self.solution_trace[i]
        if len(reasoning_chain) == 0:
            reasoning_chain = '(empty)'
        num_new_path = self.max_children - len(self.children)
        if num_path > 0:
            num_new_path = min(num_path, num_new_path)
        if len(self.children) == 0:  # keep at least one zero-shot path
            num_zero_shot = 1
            if 'num_zero_shot' in self.tree_param:
                num_zero_shot = self.tree_param['num_zero_shot']
            num_actions = num_new_path - num_zero_shot
        else:
            num_actions = max(num_new_path, 0)
        # expand new steps and simulate to end.
        paths, reasoning_chains = self.apply_action_steps(
            generator=generator, evaluator=evaluator, question=question, reasoning_chain=reasoning_chain,
            num_actions=num_actions, apply_steps=apply_steps, chunk_embeddings=chunk_embeddings,
            memory=memory, txt2embed_file=txt2embed_file, selected_aids=selected_aids
        )
        # complete reasoning paths.
        finish_instruction_file = os.path.join(self.prompt_path, 'complete_reasoning.txt')
        finish_instruction = read_text(finish_instruction_file)
        if 'direct_answer' in self.tree_param and self.tree_param['direct_answer']:
            answer_instruction_file = os.path.join(self.prompt_path, os.environ['ZS_PROMPT'])
            answer_instruction = read_text(answer_instruction_file)
        else:
            answer_instruction = None
        for i in range(len(reasoning_chains)):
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
            paths[i].append(step=rest_chain, action_id=None, need_explore=True)
        rest_paths = num_new_path - len(self.children) - len(paths)
        for i in range(rest_paths):
            # only the new part of reasoning chain is required
            path = reasoning_path.ReasoningPath(node_id=self.id)
            rest_chain = action_space_new.complete_reasoning_chain(
                generator=generator, instruction=finish_instruction, question=question,
                current_response=reasoning_chain, gen_params=self.gen_params,
                evaluator=evaluator, answer_instruct=answer_instruction
            )
            rest_chain = rest_chain.strip()
            path.append(step=rest_chain)
            paths.append(path)
        return paths

    def apply_action_steps(self, generator, evaluator, question, reasoning_chain, num_actions, apply_steps,
                           chunk_embeddings, memory, txt2embed_file, selected_aids):
        paths = []
        reasoning_chains = []
        for i in range(num_actions):
            reasoning_chains.append(reasoning_chain)
            path = reasoning_path.ReasoningPath(node_id=self.id)
            paths.append(path)
        # apply steps.
        new_chunk_embeddings = []
        for i in range(num_actions):
            new_chunk_embeddings.append(copy.deepcopy(chunk_embeddings))
        all_txt2embed = {}
        for i in range(apply_steps):  # try to apply more steps, not just one step.
            if i == 0:  # explore in the first step.
                next_steps, action_ids, next_objs, next_sims, next_rewards = self.search_next_step_by_memory(
                    generator=generator, question=question, reasoning_chain=reasoning_chain,
                    memory=memory, num_actions=num_actions, chunk_embeddings=chunk_embeddings,
                    selected_aids=selected_aids
                )
            else:
                next_steps, action_ids, next_objs, next_sims, next_rewards = self.extend_next_step_by_memory(
                    generator=generator, question=question, reasoning_chains=reasoning_chains,
                    memory=memory, evaluator=evaluator, chunk_embeddings=new_chunk_embeddings
                )
            updated = 0
            for j in range(len(next_steps)):
                if next_steps[j] is None:  # already has answer in this reasoning path.
                    continue
                action_data = {
                    'action_id': action_ids[j],
                    'next_obj': next_objs[j],
                    'top_sims': next_sims[j],
                    'reward': next_rewards[j]
                }
                # if one generate step contains multiple tiny-steps, only take the first step.
                real_steps = mcts_functions.split_by_step_mark(reasoning_path=next_steps[j])
                if len(real_steps) > 1:
                    step_to_add = real_steps[0]
                else:
                    step_to_add = next_steps[j]
                paths[j].append(step=step_to_add, action_id=action_ids[j], need_explore=True, action_data=action_data)
                # update chunk embeddings
                if reasoning_chains[j] == '(empty)':
                    prv_response = question
                else:
                    prv_response = question + '\n\n' + reasoning_chain
                new_embeddings, remove_prv_chunk, txt2embed = state_chunk_embedding.update_chunks(
                    prv_response=prv_response, new_step=step_to_add,
                    embedding_model=self.gen_params['embedding_model'],
                    token_model=self.gen_params['token_model'],
                    embed_params=self.gen_params['embed_params'],
                    api_key=self.gen_params['api_key']
                )
                new_chunk_embeddings[j] = new_chunk_embeddings[j][:-remove_prv_chunk] + new_embeddings
                # update text to embedding.
                for ti in txt2embed:
                    all_txt2embed[ti] = txt2embed[ti]
                if reasoning_chains[j] == '(empty)':  # update reasoning state
                    reasoning_chains[j] = step_to_add
                else:
                    reasoning_chains[j] = reasoning_chains[j] + '\n\n' + step_to_add
                updated += 1
            if updated == 0:
                break
        # dump text to embeddings.
        with open(txt2embed_file, 'wb') as fw:
            pickle.dump(all_txt2embed, fw)
        return paths, reasoning_chains

    def search_next_step_by_memory(self, generator, question, reasoning_chain, memory, num_actions,
                                   chunk_embeddings, selected_aids):
        """
        search next actions based on current reasoning state.
        :return:
        """
        # add function of search instruction from memory
        next_actions = []
        action_ids = []
        next_objs = []  # save next objective and top similarities.
        next_sims = []
        all_rewards = []
        flg_stop = False
        # search for actions
        for i in range(num_actions):
            next_obj = memory.extract_next_objective(
                question=question, cur_response=reasoning_chain, temperature=self.tree_param['obj_temp'])
            # avoid selecting duplicated actions.
            # add option of random select.
            slt_aids = copy.deepcopy(action_ids)
            top_ids, top_sims, top_actions = memory.search_instruction(
                next_obj=next_obj,
                selected=set(slt_aids).union(selected_aids) if selected_aids is not None else set(slt_aids)
            )
            _, rewards = memory.compute_action_reward(action_ids=top_ids, chunk_embeddings=chunk_embeddings)
            for j, ai in enumerate(top_actions):
                next_actions.append(ai)
                action_ids.append(int(top_ids[j]))
                next_objs.append(next_obj)
                next_sims.append(top_sims[j])
                if rewards is not None:
                    all_rewards.append(rewards[j])
                else:
                    all_rewards.append(None)
                if len(next_actions) == num_actions:
                    flg_stop = True
                    break
                break  # one sub-instruction per step-goal.
            if flg_stop:
                break
        # generate next steps
        apply_instruct_param = copy.deepcopy(self.gen_params)
        step_tokens = self.get_step_tokens(generator=generator)
        max_tokens = int(np.max(step_tokens))
        apply_instruct_param['max_tokens'] = min(self.gen_params['max_tokens'], step_tokens[0] + max_tokens)
        apply_instruct_param['temp'] = self.tree_param['step_temp']
        next_steps = []
        apply_instruct_file = os.path.join(self.prompt_path, 'apply_instruction_full.txt')
        apply_instruct = read_text(text_file=apply_instruct_file)
        zero_shot_instruct_file = os.path.join(self.prompt_path, 'zero_shot_step.txt')
        zero_shot_instruct = read_text(zero_shot_instruct_file)
        for i, ai in enumerate(next_actions):
            if len(ai) == 0:  # add support for zero-shot next-step generation.
                next_step = action_space_new.zero_shot_step(
                    generator=generator, question=question, response=reasoning_chain, objective=next_objs[i],
                    instruction=zero_shot_instruct, gen_params=apply_instruct_param
                )
            else:
                next_step = action_space_new.apply_instruction(
                    generator=generator, question=question, response=reasoning_chain, next_step=ai,
                    instruction=apply_instruct, gen_params=apply_instruct_param
                )
            next_step = next_step.strip()
            if self.depth == 1:  # add step mark if there is not a 'Step ' in the start.
                next_step = mcts_functions.add_step_pattern(new_step=next_step)
            else:
                next_step = mcts_functions.add_step_mark(step=next_step, response=reasoning_chain)
            next_steps.append(next_step)
        return next_steps, action_ids, next_objs, next_sims, all_rewards

    def extend_next_step_by_memory(self, generator, question, reasoning_chains, memory, evaluator, chunk_embeddings):
        """
        search next actions based on current reasoning state.
        :return:
        """
        # add function of search instruction from memory.
        next_actions = []
        action_ids = []
        next_objs = []  # save next objective and top similarities.
        next_sims = []
        all_rewards = []
        # generate next steps
        apply_instruct_param = copy.deepcopy(self.gen_params)
        step_tokens = self.get_step_tokens(generator=generator)
        max_tokens = int(np.max(step_tokens))
        apply_instruct_param['max_tokens'] = min(self.gen_params['max_tokens'], step_tokens[0] + max_tokens)
        apply_instruct_param['temp'] = self.tree_param['step_temp']
        next_steps = []
        apply_instruct_file = os.path.join(self.prompt_path, 'apply_instruction_full.txt')
        apply_instruct = read_text(text_file=apply_instruct_file)
        zero_shot_instruct_file = os.path.join(self.prompt_path, 'zero_shot_step.txt')
        zero_shot_instruct = read_text(zero_shot_instruct_file)
        # search for actions
        for i in range(len(reasoning_chains)):
            if hasattr(evaluator, 'choices'):
                ans = None
            else:
                ans = evaluator.extract_answer(reasoning_chains[i])
            if ans is not None:
                next_actions.append(None)
                action_ids.append(None)
                next_objs.append(None)
                next_sims.append(None)
                continue
            next_obj = memory.extract_next_objective(
                question=question, cur_response=reasoning_chains[i], temperature=self.tree_param['obj_temp'])
            # avoid selecting duplicated actions.
            # add option of random select.
            top_ids, top_sims, top_actions = memory.search_instruction(next_obj=next_obj, selected=set())
            _, rewards = memory.compute_action_reward(action_ids=top_ids, chunk_embeddings=chunk_embeddings)
            for j, ai in enumerate(top_actions):
                next_actions.append(ai)
                action_ids.append(int(top_ids[j]))
                next_objs.append(next_obj)
                next_sims.append(top_sims[j])
                if rewards is not None:
                    all_rewards.append(rewards[j])
                else:
                    all_rewards.append(None)
                break
            if len(top_actions[0]) == 0:  # add support for zero-shot next-step generation.
                next_step = action_space_new.zero_shot_step(
                    generator=generator, question=question, response=reasoning_chains[i], objective=next_objs[0],
                    instruction=zero_shot_instruct, gen_params=apply_instruct_param
                )
            else:
                next_step = action_space_new.apply_instruction(
                    generator=generator, question=question, response=reasoning_chains[i], next_step=top_actions[0],
                    instruction=apply_instruct, gen_params=apply_instruct_param
                )
            next_step = next_step.strip()
            # add step mark if there is not a 'Step ' in the start.
            next_step = mcts_functions.add_step_mark(step=next_step, response=reasoning_chains[i])
            next_steps.append(next_step)
        return next_steps, action_ids, next_objs, next_sims, all_rewards

    def get_action_input(self, generator):
        """
         extract related input and conditions from solution trace for each action.
        """
        reasoning_chain = ''
        question = ''
        cur_step = ''
        for i in sorted(self.solution_trace.keys()):
            if i == 1:  # skip question
                question = self.solution_trace[i]
            if i == len(self.solution_trace):
                cur_step = self.solution_trace[i]
            else:
                reasoning_chain = reasoning_chain + '\n\n' + self.solution_trace[i]
        if len(reasoning_chain) == 0:
            reasoning_chain = '(empty)'
        instruction_file = os.path.join(self.prompt_path, 'extract_related_parts.txt')
        instruction = read_text(instruction_file)
        aid2inputs = []
        all_inputs = []
        input_gen_params = copy.deepcopy(self.gen_params)
        input_gen_params['max_tokens'] = self.tree_param['max_input_tokens']
        for di in self.action_id:
            aid, pos = di
            start, end = pos
            res = copy.deepcopy(reasoning_chain)
            context = res + '\t\t' + cur_step[:start]
            next_step = cur_step[start:end]
            aid_inputs = action_space_new.extract_related_parts(
                generator=generator, question=question, response=context, next_step=next_step, instruction=instruction,
                gen_params=input_gen_params, include_next_step=True, use_backup=True
            )
            aid_inputs = aid_inputs.strip()
            processed_inputs = mcts_functions.process_input_condition(input_condition=aid_inputs)
            aid2inputs.append([aid, processed_inputs])
            all_inputs.append(processed_inputs)
        input2embed = state_chunk_embedding.compute_batch_embed(
            texts=all_inputs, embedding_model=self.gen_params['embedding_model'],
            token_model=self.gen_params['token_model'], embed_params=self.gen_params['embed_params'],
            api_key=self.gen_params['api_key']
        )
        self.aid2inputs = [aid2inputs, input2embed]

    def get_step_embeddings(self):
        """
        compute step embeddings for zero-shot or actions.
        :return:
        """
        if self.action_id is None or len(self.action_id) == 0:
            return
        # get action list and position.
        act_list = []
        for di in self.action_id:
            aid, pos = di
            act_list.append([aid, pos])
        # compute embeddings.
        step_embeds = state_chunk_embedding.compute_step_embeddings(
            act_list=act_list, cur_step=self.get_current_step(),
            embedding_model=self.gen_params['embedding_model'],
            token_model=self.gen_params['token_model'], api_key=self.gen_params['api_key']
        )
        self.step_embeds = step_embeds

    def get_pseudo_action(self, generator, memory=None):
        """
        generate objective and action-id for current tree node.
        compute objective for zero-shot step and make pseudo action-id for boosting data.
        :return:
        """
        if self.action_id is not None or self.parent_id is None or memory is None:
            return
        ori_reasoning_chain = ''
        question = ''
        for i in sorted(self.solution_trace.keys()):
            if i == self.depth:
                break
            if i == 1:  # skip question
                question = self.solution_trace[i]
            else:
                ori_reasoning_chain = ori_reasoning_chain + '\n\n' + self.solution_trace[i]
        ori_step = self.get_current_step()
        cur_step = ori_step.strip().lower()
        positions = get_positions(input_text=cur_step)
        if 'boost_step' in self.tree_param and self.tree_param['boost_step'] > 0 and len(positions) > 1:
            boost_step = min(len(positions) - 1, self.tree_param['boost_step'])
            boost_pos = random.sample(positions[1:], boost_step)
        else:
            boost_pos = []
        boost_pos = [positions[0]] + boost_pos
        self.action_id = []
        self.objective = []
        self.similarity = []
        for pos in boost_pos:  # consider multiple pseudo actions
            start, end = pos
            reasoning_chain = ori_reasoning_chain + '\n\n' + ori_step[:start]
            if len(reasoning_chain) == 0:
                reasoning_chain = '(empty)'
            step = ori_step[start:end]
            # compute pseudo objective.
            instruction_file = os.path.join(self.prompt_path, 'identify_objective.txt')
            instruction = read_text(instruction_file)
            gen_params = {
                'max_tokens': memory.search_params['max_tokens'],
                'temp': self.tree_param['obj_temp'],  # use higher temperature to generate diverse next objective.
                'num_return': 1
            }
            objective = action_space_new.identify_objective(
                generator=generator, question=question, response=reasoning_chain, next_step=step,
                instruction=instruction, gen_params=gen_params
            )
            # select action based on pseudo objective.
            top_ids, top_sims, top_actions = memory.search_instruction(next_obj=objective, selected=set())
            action_id = top_ids[0]
            if action_id != -1:  # only boost zero-shot actions.
                continue
            self.action_id.append([action_id, [start, end]])
            self.objective.append([action_id, objective])
            self.similarity.append(top_sims[0])
        # make start2chunk
        reasoning_state = []
        for i in sorted(self.solution_trace.keys()):
            reasoning_state.append(self.solution_trace[i])
        # previous state.
        previous_state = '\n\n'.join(reasoning_state[:-1])
        embed_params = self.gen_params['embed_params']
        cur_state = '\n\n'.join(reasoning_state)
        full_cur_chunks = memory_functions.split_chunk_by_punctuation(
            text=cur_state, chunk_len=embed_params['chunk_len'], min_tokens=embed_params['min_tokens'],
            overlap=embed_params['overlap'], model_name=self.gen_params['token_model']
        )
        start2chunk = state_chunk_embedding.get_action_chunks(
            previous_state=previous_state, cur_step=reasoning_state[-1], action_id=self.action_id,
            embed_params=self.gen_params['embed_params'], token_model=self.gen_params['token_model'],
            full_cur_chunks=full_cur_chunks, embedding_model=self.gen_params['embedding_model'],
            api_key=self.gen_params['api_key'], txt2embed={}
        )
        self.start2chunk = start2chunk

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

    def is_terminal(self, evaluator):
        """Returns True if the node has no children"""
        return self.depth >= self.tree_param['max_depth'] or self.is_valid_leaf_node(evaluator=evaluator)

    def calculate_reward(self, correct_answer, evaluator):
        """Only leaf node can compute reward"""
        if not self.is_terminal(evaluator=evaluator):
            return 0.0
        step = self.get_current_step()
        answer = evaluator.extract_answer(step)
        if answer is None:
            return 0.0
        reward = 0.0
        if evaluator.check_answers_equiv(correct_answer, answer):
            reward = 1.0
        return reward

    def reset_reward(self):
        self.reward = 0
        self.visit = 0

    def update_reward(self, reward):
        self.reward += reward
        self.visit += 1

    def get_children(self):
        return self.children

    def add_child(self, child_id):
        self.children.append(child_id)

    def get_current_step(self):
        last_step = sorted(self.solution_trace.keys())[-1]
        cur_step = self.solution_trace[last_step]
        return cur_step

    def get_step_tokens(self, generator):
        # set different max-tokens for different actions
        num_tokens = []
        for si in sorted(self.solution_trace.keys()):
            text = self.solution_trace[si]
            tokens = generator.io.get_tokens(text_in=text)
            num_tokens.append(len(tokens))
        return num_tokens

    def get_state_chunks(self):
        return self.chunk_embeddings, self.remove_prv_chunks

    def dump_node(self, out_path):
        # make chunk embeddings for each start position. dump dictionary for simple load mode.
        out_file = os.path.join(out_path, 'node_data_' + str(self.id) + '.pkl')
        save_dict = {
            'solution_trace': self.solution_trace,
            'action_id': self.action_id,
            'objective': self.objective,
            'chunk_embeddings': self.chunk_embeddings,
            'remove_prv_chunks': self.remove_prv_chunks,
            'start2chunk': self.start2chunk,
            'parent_id': self.parent_id,
            'children': self.children,
            'reward': [self.reward, self.visit],
            'aid2inputs': self.aid2inputs,
            'prior': [self.prior_reward, self.similarity],
            'step_embeds': self.step_embeds
        }
        with open(out_file, 'wb') as fw:
            pickle.dump(save_dict, fw)


def read_text(text_file):
    with open(text_file, 'r', encoding='utf8') as fr:
        content = fr.read().strip()
    return content


def reduce_actions(id2conf, next_actions, next_objs, action_ids, next_sims, all_rewards, min_explore):
    if min_explore + 1 >= len(next_actions):
        return None
    new_actions = []
    new_objs = []
    new_ids = []
    new_sims = []
    new_rewards = []
    if len(id2conf) > 1:
        sorted_conf = sorted(id2conf.items(), key=lambda x: x[1], reverse=True)
        max_pos = sorted_conf[0][0]
    else:
        max_pos = id2conf.items()[0][0]
    new_actions.append(next_actions[max_pos])
    new_objs.append(next_objs[max_pos])
    new_ids.append(action_ids[max_pos])
    new_sims.append(next_sims[max_pos])
    new_rewards.append(all_rewards[max_pos])
    other_pos = []
    for i in range(len(next_actions)):
        if i == max_pos:
            continue
        other_pos.append(i)
    selected_pos = random.sample(other_pos, min_explore)  # random select a subset for exploration
    for i in selected_pos:
        new_actions.append(next_actions[i])
        new_objs.append(next_objs[i])
        new_ids.append(action_ids[i])
        new_sims.append(next_sims[i])
        new_rewards.append(all_rewards[i])
    return new_actions, new_objs, new_ids, new_sims, new_rewards


def get_positions(input_text):
    lower_path = input_text.lower()
    if '\nstep ' in lower_path:
        pattern = '\nstep '
        start_pos = mcts_functions.find_positions(sub_string=pattern, full_string=lower_path)
        start_pos = reasoning_path.check_step_split(reasoning_path=input_text, positions=start_pos)
    elif 'step ' in lower_path:
        pattern = 'step '
        start_pos = mcts_functions.find_positions(sub_string=pattern, full_string=lower_path)
        start_pos = reasoning_path.check_step_split(reasoning_path=input_text, positions=start_pos)
    else:
        start_pos = []
    if len(start_pos) == 0:
        pattern = '\n\n'
        start_pos = mcts_functions.find_positions(sub_string=pattern, full_string=lower_path)
    start_pos = sorted(start_pos)
    if len(start_pos) == 0 or start_pos[0] != 0:
        start_pos = [0] + start_pos
    pos_pairs = []
    for i, pi in enumerate(start_pos):
        start = pi
        if i < len(start_pos) - 1:
            end = start_pos[i + 1]
        else:
            end = len(input_text)
        pos_pairs.append([start, end])
    return pos_pairs

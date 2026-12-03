# -*-coding:utf8-*-

import copy
import pickle
import os

from mcts import mcts_functions


class ReasoningPath(object):
    """
    separate reasoning path operation in this class.
    """
    def __init__(self, node_id):
        self.node_id = node_id
        self.steps = []
        # next objective and similarities.
        # used for learning application condition.
        self.action_data = {}

    def append(self, step, action_id=None, need_explore=True, action_data=None):
        single_step = {
            'step': step,
            'action_id': action_id,
            'explore': need_explore
        }
        step_id = len(self.steps)
        self.steps.append(single_step)
        self.action_data[step_id] = action_data

    def set_last_step_exploration(self, explore):
        self.steps[-1]['explore'] = explore

    def split_steps(self, split_num, evaluator):
        """
        split steps in to given number.
        steps which do not require exploration need to be merged with later step.
        :return:
        """
        # split into chunks,
        chunks = []
        new_chunk = []
        # split into minimum steps as chunk.
        for i, si in enumerate(self.steps):
            if si['action_id'] is not None:  # for action-application step.
                temp_step = {
                    'step': si['step'],
                    'action_id': si['action_id'],
                    'explore': si['explore'],
                    'next_obj': self.action_data[i]['next_obj'],  # add objective for step.
                    'reward': self.action_data[i]['reward'],  # consider rewards
                    'similarity': self.action_data[i]['top_sims']  # consider similarity as prior confidence
                }
                new_chunk.append(temp_step)
                if si['explore']:  # need to ba a single step when requires exploration.
                    chunks.append(copy.deepcopy(new_chunk))
                    new_chunk.clear()
                ans = None
                if evaluator is not None:
                    if hasattr(evaluator, 'choices'):
                        ans = evaluator.extract_answer(si['step'], extract_line=False)
                    else:
                        ans = evaluator.extract_answer(si['step'])
                if ans is not None:  # if answer can be detected from single step, stop accumulating.
                    break
            else:  # for zero-shot completion.
                # split into detailed steps.
                step_ans = None
                naive_steps = naive_split(reasoning_path=si['step'])
                for ni in naive_steps:
                    temp_step = {
                        'step': ni,
                        'action_id': None,
                        'explore': True,
                        'next_obj': None,
                        'reward': None,
                        'similarity': None
                    }
                    new_chunk.append(temp_step)
                    chunks.append(copy.deepcopy(new_chunk))
                    new_chunk.clear()
                    ans = None
                    if evaluator is not None:
                        if hasattr(evaluator, 'choices'):
                            ans = evaluator.extract_answer(ni, extract_line=False)
                        else:
                            ans = evaluator.extract_answer(ni)
                    if ans is not None:  # if answer can be detected from single step, stop accumulating.
                        step_ans = ans
                        break
                if step_ans is not None:
                    break
        if len(new_chunk) > 0:
            chunks.append(copy.deepcopy(new_chunk))
            new_chunk.clear()
        # if chunks are less than split num
        if len(chunks) <= split_num:
            all_steps = []
            for ci in chunks:
                all_steps.append(merge_chunks(chunks=[ci], junction='\n\n'))
            return all_steps
        # merge chunks to steps
        merged_steps = []
        rest_chunks = chunks
        merge_num = split_num
        # encourage exploration on more context.
        if self.steps[0]['action_id'] is not None:
            if split_num <= 2:  # consider apply multiple actions.
                start_chunks = []
                for ci in chunks:
                    if ci[0]['action_id'] is not None:
                        start_chunks.append(ci)
                    else:
                        break
                start_step = merge_chunks(chunks=start_chunks, junction='\n\n')
                if len(start_chunks) < len(chunks):
                    merged_steps = [start_step, merge_chunks(chunks=chunks[len(start_chunks):], junction='\n\n')]
                else:
                    merged_steps = [start_step]
                return merged_steps
        else:
            if split_num == 1:
                merged_steps = [merge_chunks(chunks=chunks, junction='\n\n')]
                return merged_steps
        # merge chunks into steps.
        merge_cnt = int(len(rest_chunks) // merge_num)
        res = len(rest_chunks) - merge_cnt * merge_num
        pos = 0
        for i in range(merge_num):
            chunks_to_merge = copy.deepcopy(rest_chunks[pos:pos + merge_cnt])
            pos += merge_cnt
            if i < res:
                chunks_to_merge.append(rest_chunks[pos])
                pos += 1
            merged_step = merge_chunks(chunks=chunks_to_merge, junction='\n\n')
            merged_steps.append(merged_step)
        if pos < len(rest_chunks):
            merged_steps.append(merge_chunks(chunks=rest_chunks[pos:len(rest_chunks)], junction='\n\n'))
        return merged_steps

    def check_step_consistency(self, new_steps):
        ori_text = ''
        for si in self.steps:
            ori_text = ori_text + '\n\n' + si['step']
        new_text = ''
        for ni in new_steps:
            new_text = new_text + '\n\n' + ni['step']
        if ori_text != new_text:
            return False
        else:
            return True

    def get_original_text(self, evaluator=None):
        all_steps = []
        for si in self.steps:
            if evaluator is not None and (not hasattr(evaluator, 'choices')):
                ans = evaluator.extract_answer(si['step'])
                if ans is not None:  # stop if finished.
                    all_steps.append(si['step'])
                    break
            all_steps.append(si['step'])
        full_text = '\n\n'.join(all_steps)
        return full_text

    def dump_steps_with_ids(self, out_path, rollouts, previous_steps, question, evaluator):
        """
        save full reasoning path with each action's start and end position.
        the reasoning path is used for training matching conditions.
        store previous steps with related actions ids.
        :return:
        """
        full_path = ''
        finish_path = ''
        flg_finish = False
        id2pos = {}
        id2obj = {}  # action to objective.
        for i, si in enumerate(self.steps):
            start_pos = len(full_path)
            full_path = full_path + si['step']
            if i < len(self.steps) - 1:
                full_path = full_path + '\n\n'
            if not flg_finish:
                finish_path = finish_path + si['step']
                finish_path = finish_path + '\n\n'
            end_pos = start_pos + len(si['step'])
            if si['action_id'] is not None:
                aid = si['action_id']
                if aid not in id2pos:
                    id2pos[aid] = [[start_pos, end_pos]]
                else:
                    id2pos[aid].append([start_pos, end_pos])
                action_data = self.action_data[i]
                if aid not in id2obj:
                    id2obj[aid] = [action_data['next_obj']]
                else:
                    id2obj[aid].append(action_data['next_obj'])
            # stop finish path if there is answer
            ans = evaluator.extract_answer(si['step'])
            if ans is not None:
                flg_finish = True
        finish_path = finish_path.strip()
        out_file = os.path.join(
            out_path, 'reasoning_path_with_ids_' + str(self.node_id) + '_' + str(rollouts) + '.pkl')
        previous_res, previous_actions = previous_steps
        # add action ids with parent nodes.
        # use dict to make load order flexible.
        dump_dict = {
            'full_path': full_path,
            'id2pos': id2pos,
            'previous_res': previous_res,
            'previous_actions': previous_actions,
            'id2obj': id2obj,
            'action_data': self.action_data,
            'steps': self.steps,
            'finish_path': finish_path,
            'question': question
        }
        with open(out_file, 'wb') as fw:
            pickle.dump(dump_dict, fw)


def naive_split(reasoning_path):
    """
    split one reasoning path into multiple steps.
    can split with rules or with instruction.
    :param reasoning_path:
    :return:
    """
    # we can have less steps, if split reasoning steps are more than step_num, we need to merge steps.
    steps = []
    lower_path = reasoning_path.lower()
    if '\nstep ' in lower_path:
        pattern = '\nstep '
        start_pos = mcts_functions.find_positions(sub_string=pattern, full_string=lower_path)
        start_pos = check_step_split(reasoning_path=reasoning_path, positions=start_pos)
    elif 'step ' in lower_path:
        pattern = 'step '
        start_pos = mcts_functions.find_positions(sub_string=pattern, full_string=lower_path)
        start_pos = check_step_split(reasoning_path=reasoning_path, positions=start_pos)
    else:
        start_pos = []
    if len(start_pos) == 0:
        pattern = '\n\n'
        start_pos = mcts_functions.find_positions(sub_string=pattern, full_string=lower_path)
    start_pos = [0] + start_pos
    start_pos.append(len(reasoning_path))
    for i in range(len(start_pos)):
        if i == len(start_pos) - 1:
            break
        span = start_pos[i + 1] - start_pos[i]
        if span == 0:
            continue
        step = reasoning_path[start_pos[i]:start_pos[i + 1]]
        steps.append(step.strip())
    steps = mcts_functions.merge_short_chunks(steps=steps, min_char=5)
    return steps


def merge_chunks(chunks, junction):
    all_text = ''
    id2pos = []  # [action-id, [start, end]]
    id2obj = []  # [action-id, objective]
    reward = []  # real reward value of all actions.
    similarity = []  # real similarity value of all action.
    for i, chunk in enumerate(chunks):
        for j, si in enumerate(chunk):
            start_pos = len(all_text)
            if i == len(chunks) - 1 and j == len(chunk) - 1:
                all_text = all_text + si['step']
            else:
                all_text = all_text + si['step'] + junction
            end_pos = len(all_text)
            action_id = si['action_id']
            if action_id is not None:
                next_obj = si['next_obj']  # add objective for actions.
                id2pos.append([action_id, [start_pos, end_pos]])
                id2obj.append([action_id, next_obj])
            if si['reward'] is not None:
                reward.append(si['reward'])
            if si['similarity'] is not None:
                similarity.append(si['similarity'])
    if len(id2pos) == 0:
        id2pos = None
    if len(reward) == 0:
        reward = [0.0]
    if len(similarity) == 0:
        similarity = [0.0]
    merged_step = {
        'step': all_text,
        'action_id': id2pos,
        'explore': True,
        'next_obj': id2obj,
        'reward': reward,
        'similarity': similarity
    }
    return merged_step


def check_step_split(reasoning_path, positions):
    numbers = '0123456789'
    new_pos = []
    for pos in positions:
        rest = reasoning_path[pos:].lower().split('step')[1]
        rest = rest.strip()
        tokens = rest.split(' ')
        num_str = ''
        for ci in tokens[0]:
            if ci in numbers:
                num_str += ci
        if len(num_str) > 0:
            new_pos.append(pos)
    return new_pos

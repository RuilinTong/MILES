# -*-coding:utf8-*-

import copy
import pickle
import os

from mcts import mcts_functions


class InferReasoningPath(object):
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

    def get_steps(self):
        all_steps = []
        for i, si in enumerate(self.steps):
            if si['action_id'] is None:
                id2pos = None
                id2obj = None
                reward = 0.0
            else:
                id2pos = [[si['action_id'], [0, len(si['step'])]]]
                id2obj = [[si['action_id'], self.action_data[i]['next_obj']]]
                reward = [[si['action_id'], self.action_data[i]['reward']]]
            temp_step = {
                'step': si['step'],
                'action_id': id2pos,
                'next_obj': id2obj,
                'reward': reward
            }
            all_steps.append(temp_step)
        return all_steps


class SparseInferReasoningPath(object):
    """
    separate reasoning path operation in this class.
    """
    def __init__(self, node_id):
        self.node_id = node_id
        self.steps = []
        # next objective and similarities.
        # used for learning application condition.
        self.action_data = {}

    def append(self, step, action_id=None, action_data=None):
        if action_id is not None:
            single_step = {
                'step': step,
                'action_id': action_id
            }
            step_id = len(self.steps)
            self.action_data[step_id] = action_data
            self.steps.append(single_step)
        else:
            steps = naive_split(reasoning_path=step)
            for si in steps:
                single_step = {
                    'step': si,
                    'action_id': None
                }
                self.steps.append(single_step)

    def split_steps(self, split_num, evaluator):
        all_steps = []
        for i, si in enumerate(self.steps):  # only consider steps before the first answer.
            new_step = copy.deepcopy(si)
            if si['action_id'] is not None:
                action_data = self.action_data[i]
                new_step['next_obj'] = action_data['next_obj']
                new_step['reward'] = action_data['reward']
            else:
                new_step['next_obj'] = None
                new_step['reward'] = 0.0
            all_steps.append(new_step)
            if hasattr(evaluator, 'choices'):
                ans = evaluator.extract_answer(si['step'], extract_line=False)
            else:
                ans = evaluator.extract_answer(si['step'])
            if ans is not None:
                break
        merged_steps = []
        split_num = min(len(all_steps), split_num)
        merge_cnt = int(len(all_steps) // split_num)
        res = len(all_steps) - merge_cnt * split_num
        pos = 0
        for i in range(split_num):
            chunks_to_merge = copy.deepcopy(all_steps[pos:pos + merge_cnt])
            pos += merge_cnt
            if i < res:
                chunks_to_merge.append(all_steps[pos])
                pos += 1
            merged_step = merge_chunks(chunks=chunks_to_merge, junction='\n\n')
            merged_steps.append(merged_step)
        if pos < len(all_steps):
            merged_steps.append(merge_chunks(chunks=all_steps[pos:len(all_steps)], junction='\n\n'))
        return merged_steps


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
    elif 'step ' in lower_path:
        pattern = 'step '
    else:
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
    reward = chunks[0]['reward']  # real reward value of all actions.
    for i, si in enumerate(chunks):
        start_pos = len(all_text)
        if i == len(chunks) - 1:
            all_text = all_text + si['step']
        else:
            all_text = all_text + si['step'] + junction
        end_pos = len(all_text)
        action_id = si['action_id']
        if action_id is not None:
            next_obj = si['next_obj']  # add objective for actions.
            id2pos.append([action_id, [start_pos, end_pos]])
            id2obj.append([action_id, next_obj])
    if len(id2pos) == 0:
        id2pos = None
    merged_step = {
        'step': all_text,
        'action_id': id2pos,
        'explore': True,
        'next_obj': id2obj,
        'reward': reward
    }
    return merged_step

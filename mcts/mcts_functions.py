# -*-coding:utf8-*-

import re
import copy


def get_step_id(step_text):
    nums = [str(i) for i in range(10)]
    step_id = ''
    if 'step' in step_text.lower():
        id_text = step_text.lower().split('step')[1]
        for ci in id_text:
            if ci in nums:
                step_id = step_id + ci
            else:
                if len(step_id) > 0:
                    break
    else:
        step_id = None
    return int(step_id)


def find_positions(sub_string, full_string):
    pos = [mi.start() for mi in re.finditer(sub_string, full_string)]
    return pos


def add_step_pattern(new_step):
    """
    Add step marks only for the first step.
    :return:
    """
    if 'step 1' in new_step.lower():
        return new_step
    step_pattern = 'Step 1: '
    step_with_pattern = step_pattern + new_step
    return step_with_pattern


def merge_short_chunks(steps, min_char=5):
    """
    merge steps which is too short
    :return:
    """
    all_chunks = []
    cur_chunk = ''
    for si in steps:
        cur_chunk = cur_chunk + si
        if len(cur_chunk) > min_char:
            all_chunks.append(cur_chunk)
            cur_chunk = ''
    if len(cur_chunk) > 0:
        if len(cur_chunk) > min_char:
            all_chunks.append(cur_chunk)
        else:
            all_chunks[-1] += cur_chunk
    return all_chunks


def find_end_positions(sub_string, full_string):
    pos = [mi.end() for mi in re.finditer(sub_string, full_string)]
    return pos


def get_last_step_id(response):
    if 'step ' not in response.lower():
        return 0
    end_pos = find_end_positions('step ', response.lower())
    num = [str(i) for i in range(10)]
    step_ids = []
    for pi in end_pos:
        id_str = ''
        for j in range(pi, len(response)):
            if response[j] in num:
                id_str += response[j]
            elif len(id_str) > 0:
                break
        if len(id_str) > 0:
            step_ids.append(int(id_str))
    last_id = None
    for si in step_ids:
        if last_id is None or si > last_id:
            last_id = si
    return last_id


def add_step_mark(step, response):
    if step.lower().startswith('step'):
        return step
    last_id = get_last_step_id(response=response)
    step_mark = 'Step ' + str(last_id + 1) + ': '
    new_step = step_mark + step
    return new_step


def split_by_step_mark(reasoning_path):
    # we can have less steps, if split reasoning steps are more than step_num, we need to merge steps.
    steps = []
    lower_path = reasoning_path.lower()
    if '\nstep ' in lower_path:
        pattern = '\nstep '
    else:
        pattern = 'step '
    start_pos = find_positions(sub_string=pattern, full_string=lower_path)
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
    steps = merge_short_chunks(steps=steps, min_char=5)
    return steps


def process_input_condition(input_condition):
    parts = input_condition.split('\n\n')
    new_parts = []
    for pi in parts:
        sts = pi.split('\n')
        new_sts = []
        for si in sts:
            if si.endswith(',') or si.endswith('.'):
                new_sts.append(si)
            else:
                new_sts.append(si + '.')
        new_sts = '\n'.join(new_sts)
        new_parts.append(copy.deepcopy(new_sts))
    new_input_condition = '\n\n'.join(new_parts)
    return new_input_condition


def extract_by_markers(markers, text):
    new_markers = copy.deepcopy(markers)
    all_pos = [mi.start() for mi in re.finditer(new_markers[0], text.lower())]
    if len(all_pos) == 0:
        new_markers[0] = 'assistantfinal'
        all_pos = [mi.start() for mi in re.finditer(new_markers[0], text.lower())]
        if len(all_pos) == 0:
            return None
    pos = all_pos[-1]
    rest_text = text[pos + len(new_markers[0]):]
    if markers[1] in rest_text:
        target_text = rest_text.split(new_markers[1])[0]
    else:
        target_text = rest_text
    if len(target_text) < 10:
        return None
    return target_text

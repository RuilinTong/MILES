# -*-coding:utf8-*-

import copy


def direct_answer_with_instruction(generator, instruction, question, gen_params):
    """
    generate direct answer with instruction.
    for the last step of tree search to complete response with fixed search depth.
    instructions are from Dynamic Cheat-Sheet.
    :return:
    """
    # make input.
    text_input = instruction.replace("[[QUESTION]]", question)
    # generate response
    output = generator.io.generate(
        text_input=text_input, max_tokens=gen_params['max_tokens'],
        n=gen_params['num_return'], temperature=gen_params['temp'],
    )
    return output


def complete_reasoning_chain(generator, question, current_response, instruction, gen_params, evaluator=None,
                             answer_instruct=None):
    """
    complete reasoning chain based on previous steps.
    :return:
    """
    # constrain the tokens for completion
    new_response = copy.deepcopy(current_response) + '\n\n'
    all_output = ''
    for i in range(3):
        if new_response == '(empty)' and answer_instruct is not None:
            text_in = answer_instruct.replace("[[QUESTION]]", question).replace("[[RESPONSE]]", new_response)
        else:
            text_in = instruction.replace("[[QUESTION]]", question).replace("[[RESPONSE]]", new_response)
        output = generator.io.generate(
            text_input=text_in, max_tokens=gen_params['max_tokens'],
            n=gen_params['num_return'], temperature=gen_params['temp'],
        )
        all_output = all_output + output
        if evaluator is None:
            break
        if hasattr(evaluator, 'choices'):
            ans = evaluator.extract_answer(output, extract_line=False)
        else:
            ans = evaluator.extract_answer(output)
        if ans is not None:
            break
        new_response = new_response + output
    return all_output


def new_answer_with_history(generator, question, instruction, history, gen_params):
    """
    generate direct answer with instruction.
    to finish one simulation based on previous reasoning paths.
    using history to encourage diversity.
    :return:
    """
    text_in = instruction.replace("[[QUESTION]]", question).replace("[[RESPONSE]]", history)
    output = generator.io.generate(
        text_input=text_in, max_tokens=gen_params['max_tokens'],
        n=gen_params['num_return'], temperature=gen_params['temp'],
    )
    return output


def extract_related_parts(generator, question, response, next_step, instruction, gen_params, include_next_step=True,
                          use_backup=False):
    """
    extract most related parts from question and reasoning chain.
    """
    # TODO: constrain objective tokens.
    text_in = instruction.replace("[[QUESTION]]", question).replace("[[RESPONSE]]", response)
    if include_next_step:
        text_in = text_in.replace('[[NEXT-STEP]]', next_step)
    else:
        text_in = text_in.replace('[[NEXT-STEP]]', '(empty)')
    output = generator.io.generate(
        text_input=text_in, max_tokens=gen_params['max_tokens'], n=gen_params['num_return'],
        temperature=gen_params['temp'], use_backup=use_backup
    )
    return output


def apply_instruction(generator, question, response, next_step, instruction, gen_params, objective=None):
    """
    apply instructions for next step.
    :return:
    """
    cur_instruct = copy.deepcopy(instruction)
    text_in = cur_instruct.replace('[[QUESTION]]', question).replace('[[RESPONSE]]', response)
    text_in = text_in.replace('[[INSTRUCTION]]', next_step)
    if objective is not None and len(objective) > 0:
        text_in = text_in.replace('[[OBJECTIVE]]', objective)
    output = generator.io.generate(
        text_input=text_in, max_tokens=gen_params['max_tokens'],
        n=gen_params['num_return'], temperature=gen_params['temp'],
    )
    return output


def zero_shot_step(generator, question, response, objective, instruction, gen_params):
    """
    zero-shot method for generating next step based on given objective.
    :return:
    """
    cur_instruct = copy.deepcopy(instruction)
    text_in = cur_instruct.replace('[[QUESTION]]', question).replace('[[RESPONSE]]', response)
    text_in = text_in.replace('[[OBJECTIVE]]', objective)
    output = generator.io.generate(
        text_input=text_in, max_tokens=gen_params['max_tokens'],
        n=gen_params['num_return'], temperature=gen_params['temp'],
    )
    return output


def identify_objective(generator, question, response, next_step, instruction, gen_params):
    """
    extract most related parts from question and reasoning chain.
    """
    new_instruction = instruction
    text_in = new_instruction.replace("[[QUESTION]]", question).replace("[[RESPONSE]]", response)
    text_in = text_in.replace('[[NEXT-STEP]]', next_step)
    output = generator.io.generate(
        text_input=text_in, max_tokens=gen_params['max_tokens'],
        n=gen_params['num_return'], temperature=gen_params['temp']
    )
    return output


def generate_verbal_feedback(generator, instruction, reasoning_path):
    """
    generate verbal feedback with Reflexion method.
    the verbal feedback can be used for generating new reasoning path.
    :param generator:
    :param instruction:
    :param reasoning_path:
    :return:
    """

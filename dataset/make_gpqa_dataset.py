# -*-coding:utf8-*-

import os
import argparse
import sys
import random
import pickle

root = os.path.dirname(os.getcwd())
sys.path.append(root)

from dataset import gpqa

SEED = 0  # fixed seed, so every build gives the same answer-option order
RNG = random.Random(SEED)


def base_prompt(question, choices) -> str:
    """Creates a zero-shot prompt given a single example. Uses the prompt format from this paper on Scalable Oversight:
    https://arxiv.org/abs/2211.03540"""
    prompt = f"What is the correct answer to this question: {question}"
    prompt += f"\n\nChoices:\n(A) {choices[0]}\n(B) {choices[1]}\n(C) {choices[2]}\n(D) {choices[3]}"
    return prompt


def make_choice_question(sample):
    """
    follow the prompt for making multi-choice question.
    :return:
    """
    choice_labels = ['A', 'B', 'C', 'D']
    question = sample['Pre-Revision Question']
    list_choices = [
        sample['Pre-Revision Incorrect Answer 1'], sample['Pre-Revision Incorrect Answer 2'],
        sample['Pre-Revision Incorrect Answer 3'], sample['Pre-Revision Correct Answer']
    ]
    RNG.shuffle(list_choices)
    correct_choice = ''
    for i, ci in enumerate(list_choices):
        if ci == sample['Pre-Revision Correct Answer']:
            correct_choice = choice_labels[i]
            break
    question_prompt = base_prompt(question=question, choices=list_choices)
    return question_prompt, correct_choice


def main(opts):
    if not os.path.exists(opts.out_path):
        os.makedirs(opts.out_path)
    # make diamond dataset
    gpqa_diamond = gpqa.load_gpqa(split='gpqa_diamond')
    diamond_set = set()
    diamond_data = []
    for di in gpqa_diamond['train']:
        check_question = di['Pre-Revision Question'].strip().lower()
        diamond_set.add(check_question)
        mc_question, mc_answer = make_choice_question(sample=di)
        sample = {
            'input': mc_question,
            'target': mc_answer
        }
        diamond_data.append(sample)
    out_file = os.path.join(opts.out_path, 'GPQA-diamond.pkl')
    with open(out_file, 'wb') as fw:
        pickle.dump(diamond_data, fw)
    print('make GPQA-diamond data:', len(diamond_data))
    # load full dataset, make dataset for training.
    gpqa_extended = gpqa.load_gpqa(split='gpqa_extended')
    rest_gpqa_data = []
    for di in gpqa_extended['train']:
        question = di['Pre-Revision Question'].strip().lower()
        if question in diamond_set:
            continue
        mc_question, mc_answer = make_choice_question(sample=di)
        sample = {
            'input': mc_question,
            'target': mc_answer
        }
        rest_gpqa_data.append(sample)
    out_file = os.path.join(opts.out_path, 'GPQA-rest.pkl')
    with open(out_file, 'wb') as fw:
        pickle.dump(rest_gpqa_data, fw)
    print('make GPQA data excluding diamond data:', len(rest_gpqa_data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Make GPQA dataset')
    parser.add_argument('--out_path', type=str)
    args = parser.parse_args()

    main(opts=args)

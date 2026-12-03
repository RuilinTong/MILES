# -*-coding:utf8-*-

import os
import argparse
import pickle

from datasets import load_dataset


def make_multi_choice_question(sample):
    category = sample['category']
    category_prompt = 'The following are multiple choice questions about {}\t\t'.format(category)
    question = sample['question']
    options = sample['options']
    example = "Question: {}\nOptions: \n".format(question)
    choice_map = "ABCDEFGHIJ"
    for i, opt in enumerate(options):
        example += "{}. {}\n".format(choice_map[i], opt)
    example += "Answer: "
    example = category_prompt + example
    return example


def main(opts):
    if not os.path.exists(opts.out_path):
        os.makedirs(opts.out_path)
    # load dataset
    dataset = load_dataset("TIGER-Lab/MMLU-Pro")
    cot_cnt = 0
    for di in dataset['test']:
        if len(di['cot_content']) > 0:
            cot_cnt += 1
    print('number of cot content:', cot_cnt)
    # collect data from different categories.
    sub2item = {}
    for di in dataset['test']:
        subject = di['category']
        if subject not in sub2item:
            sub2item[subject] = [di]
        else:
            sub2item[subject].append(di)
    for sub in sub2item.keys():
        print('subject:', sub, '\t', 'samples:', len(sub2item[sub]))
    for sub in sub2item.keys():
        out_file = os.path.join(opts.out_path, sub + '.pkl')
        samples = []
        for i in range(len(sub2item[sub])):
            question = make_multi_choice_question(sample=sub2item[sub][i])
            target = sub2item[sub][i]['answer']
            sample = {'input': question, 'target': target}
            samples.append(sample)
        with open(out_file, 'wb') as fw:
            pickle.dump(samples, fw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Make MMLU-pro dataset')
    parser.add_argument('--out_path', type=str)
    args = parser.parse_args()

    main(opts=args)

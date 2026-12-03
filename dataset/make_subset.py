# -*-coding:utf8-*-

import os
import argparse
import pickle
import random

SEED = 0  # fixed seed, so every build draws the same subset


def main(opts):
    with open(opts.target_file, 'rb') as fr:
        data = pickle.load(fr)
    sub_data = random.Random(SEED).sample(data, opts.num)
    base_name = os.path.basename(opts.target_file)
    dir_name = os.path.dirname(opts.target_file)
    sub_set_file = os.path.join(dir_name, 'subset_' + base_name)
    with open(sub_set_file, 'wb') as fw:
        pickle.dump(sub_data, fw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Make subset')
    parser.add_argument('--target_file', type=str)
    parser.add_argument('--num', type=int)
    args = parser.parse_args()

    main(opts=args)

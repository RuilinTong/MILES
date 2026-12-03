# -*-coding:utf8-*-
import copy
import os
from datasets import load_dataset, load_from_disk
import pickle
import re

from dataset.base_evaluator import Evaluator


def load_gpqa_for_memory(data_path, data_name):
    if data_name == 'GPQA-diamond':
        data_file = os.path.join(data_path, 'GPQA-diamond.pkl')
    elif data_name == 'GPQA-rest':
        data_file = os.path.join(data_path, 'GPQA-rest.pkl')
    else:
        raise ValueError('Invalid dataset name:', data_name)
    with open(data_file, 'rb') as fr:
        dataset = pickle.load(fr)
    return dataset


def load_gpqa(split='gpqa_extended'):
    dataset = load_dataset("Idavidrein/gpqa", split)
    return dataset


def clean_text(text, lower=True):
    if not text:
        return ""
    if lower:
        text1 = text.lower()
    else:
        text1 = copy.deepcopy(text)
    text1 = text1.strip().replace('`', '').replace('(', '').replace(')', '')
    text2 = text1.replace('*', '').replace('#', '').replace('.', '')
    text3 = text2.replace('\\text', '').replace('$', '').replace('\\', '')
    return text3


def extract_option_text_dc(input_text, option_letter):
    try:
        # Try different formats of options sections
        options_section = ""
        if 'options:' in input_text.lower():
            options_section = input_text.lower().split('options:')[1].strip()
        elif 'choices:' in input_text.lower():
            options_section = input_text.lower().split('choices:')[1].strip()

        if not options_section:
            # Try to find options in the format (A) text, (B) text
            lines = input_text.lower().split('\n')
            for i, line in enumerate(lines):
                if line.strip().startswith(f'({option_letter})') or line.strip().startswith(f'{option_letter})'):
                    return line.split(')', 1)[1].strip()

        # Process the options section if found
        for line in options_section.split('\n'):
            line = line.strip()
            if line.startswith(f'({option_letter})') or line.startswith(f'{option_letter})'):
                return line.split(')', 1)[1].strip()
            # Handle options like "A. text" format
            if line.startswith(f'{option_letter}.'):
                return line.split('.', 1)[1].strip()
    except:
        return ''
    return ''


def extract_option_text(input_text, extract_line=True):
    option_letters = ['a', 'b', 'c', 'd']
    try:
        target = ''
        for option_letter in option_letters:
            # Try different formats of options sections
            options_section = ""
            if 'answer is' in input_text.lower():
                options_section = input_text.lower().split('answer is')[1].strip()
            elif 'answer' in input_text.lower():
                options_section = input_text.lower().split('answer')[1].strip()
            if len(options_section) > 0:
                options_section = options_section.replace(':', '').strip()

            if len(options_section) == 0 and extract_line:
                # Try to find options in the format (A) text, (B) text
                lines = input_text.lower().split('\n')
                for i, line in enumerate(lines):
                    if line.strip().startswith(f'({option_letter})') or line.strip().startswith(f'{option_letter})'):
                        target = line.split(')', 1)[0].replace('(', '').strip()

            # Process the options section if found
            for line in options_section.split('\n'):
                line = line.strip()
                if line.startswith(f'({option_letter})') or line.startswith(f'{option_letter})'):
                    target = line.split(')', 1)[0].replace('(', '').strip()
                # Handle options like "A. text" format
                if line.startswith(f'{option_letter}.'):
                    target = line.split('.', 1)[0].strip()
            if len(target) > 0:
                break
        return target
    except:
        return ''


def eval_for_multiple_choice(final_answer: str, target: str) -> bool:
    """
    Evaluates if the final answer matches the target using pattern matching.

    Args:
        final_answer (str): The model's answer
        target (str): The correct answer

    Returns:
        bool: True if answer is correct, False otherwise
    """
    # Handle empty or None inputs
    if not final_answer or not target:
        return False

    # Full option match (A), (B), etc. (e.g., (A) == (A))
    if final_answer == target:
        return True

    # Clean and normalize inputs
    clean_answer = clean_text(final_answer)
    clean_target = clean_text(target)

    # Handle target formats: (A), A), A, etc.
    target_letter = ""
    if len(clean_target) == 1:
        target_letter = clean_target
    elif clean_target.endswith(')'):
        target_letter = clean_target[-2]
    else:
        # Extract the last character if it's a letter a-d or A-D
        last_char = clean_target[-1]
        if last_char in 'abcd':
            target_letter = last_char
    answer_letter = ""
    if len(clean_answer) == 1:
        answer_letter = clean_answer
    elif clean_answer.endswith(')'):
        answer_letter = clean_answer[-2]
    else:
        # Extract the last character if it's a letter a-d or A-D
        last_char = clean_answer[-1]
        if last_char in 'abcd':
            answer_letter = last_char

    # Direct letter match (a, b, c, d)
    if len(answer_letter) == 1 and answer_letter in 'abcd' and answer_letter == target_letter:
        return True

    # Handle answer formats like "A" or "A."
    if answer_letter.startswith(target_letter) and (len(answer_letter) == 1 or
                                                    (len(answer_letter) == 2 and answer_letter[1] == '.')):
        return True

    # Handle answer formats like "Option A" or "Answer is A"
    if answer_letter.endswith(target_letter) and (answer_letter[-2:] == f" {target_letter}" or
                                                  answer_letter[-3:] == f" {target_letter}."):
        return True

    # Handle numerical answers (if target is a number and answer contains that number)
    if target_letter.isdigit() and target_letter in answer_letter:
        return True

    return False


def remove_punctuation(output: str) -> str:
    """
    Remove punctuation from the output.
    """
    markers = [",", ";", ":", ".", '"']
    for marker in markers:
        output = output.replace(marker, "")
    return output


def convert_newline_to_space(output: str) -> str:
    """
    Convert newline to space.
    """
    output = output.replace("\n", " ")
    return output


class GPQAEvaluator(Evaluator):
    def __init__(self, answer_markers, extract_line=True) -> None:
        super().__init__(answer_markers=answer_markers)
        self.extract_line = extract_line
        self.choices = ['a', 'b', 'c', 'd']
        self.upper_choices = ['A', 'B', 'C', 'D']
        self.detailed_choices = {}  # content to choice

    def update_question(self, question):
        # function of updating questions and corresponding choice contents.
        # parse choices.
        lines = question.strip().split('\n')
        for line in lines:
            if line.startswith('(A)'):
                content = ' '.join(line.split(' ')[1:])
                content = content.lower()
                self.detailed_choices[content] = 'a'
            elif line.startswith('(B)'):
                content = ' '.join(line.split(' ')[1:])
                content = content.lower()
                self.detailed_choices[content] = 'b'
            elif line.startswith('(C)'):
                content = ' '.join(line.split(' ')[1:])
                content = content.lower()
                self.detailed_choices[content] = 'c'
            elif line.startswith('(D)'):
                content = ' '.join(line.split(' ')[1:])
                content = content.lower()
                self.detailed_choices[content] = 'd'

    def check_answers_equiv(self, answer_a: str, answer_b: str):
        res = eval_for_multiple_choice(answer_a, answer_b)
        return res

    def extract_answer_from_gold_solution(self, data_item):
        return data_item['target']

    def extract_answer_by_pattern(self, completion):
        # consider cases where multiple answer mark appears.
        pattern = 'boxed{'
        pos = [mi.start() for mi in re.finditer(pattern, completion)]
        if len(pos) > 0:
            answers = []
            for i, pi in enumerate(pos):
                if i < len(pos) - 1:
                    end_pos = pos[i + 1]
                else:
                    end_pos = len(completion)
                ans_1 = completion[pi:end_pos].split('boxed{')[1]
                ans_1 = ans_1.split('\n')[0]  # correct answer is only in one line.
                if '}' in ans_1:
                    ans = ans_1.rsplit('}', 1)[0]
                else:
                    ans = ans_1
                ans = clean_text(ans)
                ans = ans.replace('.', '').replace(',', '')
                ans = ans.replace('{', '').replace('}', '')
                ans = ans.strip()
                answers.append(ans)
            final_answer = ''
            for ai in answers:
                tokens = ai.split(' ')  # for condition 'A. {text}'
                for ti in tokens:
                    if len(ti) == 1 and ti in self.choices:
                        final_answer = ti
                        break
            if len(final_answer) == 0:
                for ai in answers:
                    if ai.lower() in self.detailed_choices:
                        final_answer = self.detailed_choices[ai]
                        break
            if len(final_answer) == 0:
                return None
            return final_answer
        else:
            return None

    def extract_answer_by_line(self, completion):
        lines = completion.strip().split('\n')
        final_answer = ''
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i]
            # split into sentences
            sents = line.split('. ')
            for si in sents:
                if 'choice' in si.lower() or 'answer:' in si.lower() or 'answer is' in si.lower():
                    clean_line = clean_text(si, lower=False)
                    clean_line = clean_line.replace('.', '').replace(',', '')
                    clean_line = clean_line.replace('{', '').replace('}', '')
                    tokens = clean_line.split(' ')[1:]  # consider special case of A as article.
                    for ti in tokens:
                        if len(ti) == 1 and ti in self.upper_choices:
                            final_answer = ti
                            break
                if len(final_answer) > 0:
                    break
            if len(final_answer) > 0:
                break
        if len(final_answer) == 0:
            final_answer = None
        return final_answer

    def extract_answer(self, completion, extract_line=True):
        ans = self.extract_answer_by_pattern(completion=completion)
        if ans is None and extract_line:
            ans = self.extract_answer_by_line(completion=completion)
        return ans

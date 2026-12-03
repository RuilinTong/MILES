# -*-coding:utf8-*-

import json

from models import open_ai_api


def read_json(file_path):
    assert str(file_path).endswith(".json")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def read_txt(file_path):
    assert str(file_path).endswith(".txt")
    with open(file_path, "r", encoding="utf-8") as f:
        data = f.read()
    return data


class Generator(object):
    """Generator generates children nodes"""

    def __init__(self, args, model_name, api_type, api_key, evaluator, backup_model='', max_try=1) -> None:
        self.api_type = api_type
        self.api_key = api_key
        self.model_name = model_name
        if self.api_type == 'openai':
            self.io = open_ai_api.OpenAIModel(
                model_name=self.model_name, api_key=api_key, backup_model=backup_model, max_try=max_try)
        else:
            raise ValueError('Invalid API type', self.api_type)

        self.evaluator = evaluator

    def get_tokens(self):
        return self.io.in_tokens, self.io.out_tokens

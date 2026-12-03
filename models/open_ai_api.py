# -*-coding:utf8-*-

import os
import tiktoken
from litellm import completion
from functools import partial


class OpenAIModel(object):
    def __init__(self, model_name, api_key, backup_model='', max_try=3):
        """
        LanguageModel class to interact with different language models.

        Arguments:
            model_name : str : The name of the language model to use.
            api_key : str : The API key for the model.

        Raises:
            ValueError : If the model name is not found.
        """

        self.model_name = model_name
        self.backup_model = backup_model
        self.max_try = max_try

        self.model_names = ["openai/gpt-4.1-mini-2025-04-14", "openai/gpt-4.1-mini"]

        # Load the client for the model based on the model name
        if self.model_name in self.model_names:
            self.client = partial(completion, model=self.model_name)
        else:
            raise ValueError(f"Model '{model_name}' not found.")
        if len(self.backup_model) > 0 and self.backup_model in self.model_names:
            self.backup_client = partial(completion, model=self.backup_model)
        else:
            self.backup_client = None

        # set api key
        os.environ["OPENAI_API_KEY"] = api_key

        # build tokenizer (GPT-4.1 family)
        self.tokenizer = tiktoken.get_encoding('o200k_base')
        self.finger_print = None

        # tokens
        self.in_tokens = 0
        self.out_tokens = 0
        self.temp_tokens = [0, 0]

    def generate(self, text_input, temperature=0.1, max_tokens=2048, n=1, top_p=0.1, presence_penalty=0.0,
                 frequency_penalty=0.0, strip=True, use_backup=False):
        if use_backup:
            text_out = self.model_generate(
                client=self.client, model_name=self.backup_model, text_input=text_input, temperature=temperature,
                max_tokens=max_tokens, n=n, top_p=top_p, presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty, strip=strip
            )
        else:
            text_out = self.model_generate(
                client=self.client, model_name=self.model_name, text_input=text_input, temperature=temperature,
                max_tokens=max_tokens, n=n, top_p=top_p, presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty, strip=strip
            )
        if len(text_out) == 0:  # add backup method to handle empty response.
            print('WARNING: using backup model for query')
            self.temp_tokens = [0, 0]
            text_out = self.model_generate(
                client=self.backup_client, model_name=self.backup_model, text_input=text_input,
                temperature=temperature, max_tokens=max_tokens, n=n, top_p=top_p, presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty, strip=strip
            )
        if len(text_out) == 0:
            self.temp_tokens = [0, 0]
            print('WARNING: no valid output for query')
            text_out = 'empty response'
        self.update_tokens()
        return text_out

    def model_generate(
            self,
            client,
            model_name,
            text_input,
            temperature=0.1,
            max_tokens=2048,
            n=1,
            top_p=0.1,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            strip=True
    ):
        """
        Generate a response from the language model.

        Arguments:
            client: generation function of LLMs.
            model_name: model name for generation.
            text_input: input prompt to LLMs.
            temperature : float : The sampling temperature for the model.
            max_tokens : int : The maximum number of tokens to generate.
            n: number of generation.
            top_p: probability of top tokens.
            presence_penalty: [-2.0, 2.0], positive values discourage reusing tokens.
            frequency_penalty: [-2.0, 2.0], positive values discourage reusing tokens.
            strip: strip response
        Returns:
            str : The final output of the conversation.

        Raises:
            ValueError : If the history is empty.
        """
        # add prompt template to prepare generation
        input_prompt = [{"role": "user", "content": text_input}]
        # Generate the response from the language model
        output = ''
        for i in range(self.max_try):
            try:
                response = client(
                    messages=input_prompt,
                    model=model_name,
                    temperature=temperature,
                    max_completion_tokens=max_tokens,
                    n=n,
                    top_p=top_p,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty
                )
                if self.finger_print is None:
                    self.finger_print = response.system_fingerprint
                text_out = response.choices[0].message["content"]
                if len(text_out) > 5:
                    output = text_out
                    # add token count
                    usage = getattr(response, "usage", None)
                    pt = getattr(usage, "prompt_tokens", None) if usage else None
                    ct = getattr(usage, "completion_tokens", None) if usage else None
                    if pt is not None:
                        self.temp_tokens[0] += pt
                    if ct is not None:
                        self.temp_tokens[1] += ct
                    break
            except Exception as e:
                print('error occurs in generation, error type:', e)
        # check more generation parameters. (done)
        if strip:
            output = output.strip()
        return output

    def update_tokens(self):
        self.in_tokens += self.temp_tokens[0]
        self.out_tokens += self.temp_tokens[1]
        self.temp_tokens = [0, 0]

    def get_tokens(self, text_in):
        tokens = self.tokenizer.encode(text_in)
        return tokens

    def get_finger_print(self):
        return self.finger_print


class Tokenizer:
    def __init__(self, token_list):
        self.token_list = token_list
        self.vocab_list = list(set(token_list))
        self.vocab_size = len(self.vocab_list)

    def __repr__(self):
        cls = self.__class__.__name__
        return f'{cls}(vocab_list={self.vocab_list})'

    def encode(self, character):
        return ''.join(list(self.vocab_list)).find(character)

    def decode(self, token):
        return self.vocab_list[token]

    def tokenize(self, sentence=None):
        if sentence:
            return [self.encode(c) for c in sentence]
        return [self.encode(c) for c in self.token_list]

    def detokenize(self, token_list):
        return ''.join([self.decode(t) for t in token_list])
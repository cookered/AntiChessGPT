from tokenizers import AddedToken, Tokenizer
tokenizer = Tokenizer.from_file("tokenizer.json")
tokenizer.add_special_tokens([AddedToken("[PAD]", special=True)])
bos_id = tokenizer.token_to_id("[PAD]")
vocab_size = tokenizer.get_vocab_size()
tokenizer.save("tokenizer.json")
print(vocab_size)
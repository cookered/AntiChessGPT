import colors
print("loading...")
import os
import numpy as np
os.environ["KERAS_BACKEND"] = "jax"
import keras
from tokenizers import Tokenizer
MAX_LEN = 256
tokenizer = Tokenizer.from_file("tokenizer.json")
model = keras.models.load_model("model.keras")
bos_ids = tokenizer.encode("[BOS]").ids
pad_id = tokenizer.token_to_id("[PAD]") or 0
token_ids = list(bos_ids)
print(colors.clear + colors.cursor(), end="")
while True:
    user_input = input(">>> ")
    if user_input == "EXIT":
        break
    if user_input != "":
        token_ids.extend(tokenizer.encode(user_input).ids)
    window = token_ids[-MAX_LEN:]
    padded = window + [pad_id] * (MAX_LEN - len(window))
    x = np.array([padded], dtype="int32")
    predictions = model.predict(x, verbose=0) #type:ignore
    next_token_idx = min(len(window) - 1, MAX_LEN - 1)
    next_token_id = int(np.argmax(predictions[0, next_token_idx]))
    token_ids.append(next_token_id)
    print(tokenizer.decode([next_token_id]))
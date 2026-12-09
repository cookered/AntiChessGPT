import os
os.environ["KERAS_BACKEND"] = "jax"
import keras
model = keras.models.load_model("model")

"""
Yes! Once you've loaded it, you can use:

```
predictions = model.predict(input_data)
```

For your AntiChessGPT model, `predictions` should contain probability scores for each possible next move (assuming your model ends with a softmax layer).

For example, if your vocabulary has 2,000 possible moves, the output for one position might have shape:

```
(1, 2000)
```

To get the most likely move:

```
best_move = predictions[0].argmax()
```

To get the top 5 moves:

```
import numpy as nptop_5 = np.argsort(predictions[0])[-5:][::-1]
```

**Important:** `model.predict()` expects input in exactly the same format you used during training (same token IDs, sequence length, and dimensions). Also, if your model predicts one move per input position, make sure you're extracting the output for the correct position.
"""
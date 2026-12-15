import os
os.environ["KERAS_BACKEND"] = "torch"
import torch
import keras

model = keras.models.load_model("stuff/model.keras", compile=False)
model.eval()

dummy_input = torch.zeros((1, 256), dtype=torch.int32)

os.makedirs("public", exist_ok=True)
torch.onnx.export(
    model,
    (dummy_input,),
    "public/model.onnx",
    dynamo=True,
    input_names=["input_ids"],
    output_names=["logits"],
)
print("Exported successfully with Dynamo!")

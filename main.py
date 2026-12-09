import os
os.environ["KERAS_BACKEND"] = "jax"
print("loading...")
import numpy as np
import keras, chess, chess.variant
from flask import Flask, request, jsonify, render_template
from tokenizers import Tokenizer
app = Flask(__name__)
MAX_LEN = 256
tokenizer = Tokenizer.from_file("tokenizer.json")
model = keras.models.load_model("model.keras")
bos_ids = tokenizer.encode("[BOS]").ids
pad_id = tokenizer.token_to_id("[PAD]") or 0
def build_board(uci_moves: list[str] | str) -> chess.variant.AntichessBoard:
    board = chess.variant.AntichessBoard()
    moves = uci_moves.split() if isinstance(uci_moves, str) else uci_moves
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal antichess move in history: {uci}")
        board.push(move)
    return board
@app.route("/")
def main():
    return render_template("index.html")
@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    history = data.get("history", "")
    try:
        board = build_board(history)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    legal_uci = [move.uci() for move in board.legal_moves]
    if not legal_uci:
        return jsonify({"error": "Game is over", "result": board.result()}), 400
    history_str = " ".join(history) if isinstance(history, list) else history
    token_ids = list(bos_ids)
    if history_str:
        token_ids.extend(tokenizer.encode(history_str).ids)
    window = token_ids[-MAX_LEN:]
    padded = window + [pad_id] * (MAX_LEN - len(window))
    x = np.array([padded], dtype="int32")
    predictions = model.predict(x, verbose=0)  # type: ignore
    next_token_idx = min(len(window) - 1, MAX_LEN - 1)
    logits = predictions[0, next_token_idx]
    legal_token_ids = [
        tid for uci in legal_uci
        if (tid := tokenizer.token_to_id(uci)) is not None
    ]
    if legal_token_ids:
        best_id = max(legal_token_ids, key=lambda tid: logits[tid])
        next_token = tokenizer.decode([best_id]).strip()
    else:
        best_id = int(np.argmax(logits))
        next_token = tokenizer.decode([best_id]).strip()
    return jsonify({
        "next_token": next_token,
        "next_token_id": best_id,
        "legal_moves": legal_uci,
    })
@app.post("/legal")
def get_legal_moves():
    data = request.get_json(silent=True) or {}
    uci_moves = data.get("history", "")
    try:
        board = build_board(uci_moves)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({
        "legal_moves": [move.uci() for move in board.legal_moves],
        "is_game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else None,
    })
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=True)
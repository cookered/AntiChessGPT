import os
os.environ["KERAS_BACKEND"] = "torch"
import numpy as np
import keras, chess, chess.variant
from flask import Flask, request, jsonify, render_template
from tokenizers import Tokenizer
import not_needed.colors as colors
app = Flask(__name__)
MAX_LEN = 256
tokenizer = Tokenizer.from_file("stuff/tokenizer")
if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
    print("Loading model...")
    model = keras.models.load_model("stuff/model.keras", compile=False)
    print("Model loaded!")
else:
    model = None
bos_ids = tokenizer.encode("[BOS]").ids
pad_id = tokenizer.token_to_id("[PAD]") or 0
def sample_token(legal_token_ids, logits, temperature=0):
    if temperature == 0:
        return max(legal_token_ids, key=lambda tid: logits[tid])
    legal_logits = np.array([logits[tid] for tid in legal_token_ids], dtype=np.float64)
    scaled_logits = legal_logits / temperature
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
    probs = exp_logits / np.sum(exp_logits)
    return int(np.random.choice(legal_token_ids, p=probs))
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
@app.route("/log-client-error", methods=["POST"])
def log_client_error():
    data = request.get_json(silent=True) or {}
    try:
        print(colors.red, end="")
        print("\n=== BROWSER ERROR RECEIVED ===")
        print(f"Type:    {data.get('type')}")
        print(f"Message: {data.get('message')}")
        print(f"Source:  {data.get('source')} (Line: {data.get('line')})")
        if data.get('stack'):
            print(f"Stack:\n{data.get('stack')}")
        print("==============================\n")
    finally:
        print(getattr(colors, "reset", "\033[0m"), end="", flush=True)
    return jsonify({"status": "logged"}), 200
@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    history = data.get("history", "")
    temperature = data.get("temperature", 0)
    try:
        board = build_board(history)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    legal_uci = [move.uci() for move in board.legal_moves]
    if not legal_uci:
        return jsonify({"next_token": "GAME OVER", "result": board.result()})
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
        best_id = sample_token(legal_token_ids, logits, temperature or 0)
        next_token = tokenizer.decode([best_id]).strip()
    else:
        return jsonify({"error": "No legal moves found in tokenizer vocabulary"}), 500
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
    if os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        a = input("HOST NAME (CLICK ENTER FOR 0.0.0.0): ") or "0.0.0.0"
        b = input("PORT NAME (CLICK ENTER FOR 5001): ") or "5001"
        os.environ["FLASK_HOST"] = a
        os.environ["FLASK_PORT"] = b
    else:
        a = os.environ["FLASK_HOST"]
        b = os.environ["FLASK_PORT"]
    app.run(host=a, port=int(b), debug=True, use_reloader=True)
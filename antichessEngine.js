import { Antichess } from 'https://esm.sh/chessops@0.12.2/variant';
import { parseUci, makeUci } from 'https://esm.sh/chessops@0.12.2/util';
const MAX_LEN = 256;

let session = null;
let initPromise = null;
let vocab = {};
let idToToken = {};
let bosId = null;
let padId = 0;

/**
 * Loads tokenizer.json and model.onnx once.
 * Safe to call multiple times—concurrent calls share the same loading promise.
 */
export async function initEngine(modelPath = './public/model.onnx', tokenizerPath = './public/tokenizer.json') {
  if (session) return;
  if (initPromise) return initPromise;

  let stage = 'starting';

  initPromise = (async () => {
    stage = 'checking ONNX Runtime';
    if (!window.ort) {
      throw new Error('ONNX Runtime Web not found');
    }

    stage = 'setting WASM paths';
    window.ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

    stage = 'fetching tokenizer';
    const tokRes = await fetch(tokenizerPath);
    if (!tokRes.ok) throw new Error(`Tokenizer fetch failed: ${tokRes.status}`);

    stage = 'parsing tokenizer';
    const tokJson = await tokRes.json();

    stage = 'loading vocabulary';
    vocab = tokJson.model?.vocab || {};
    if (Array.isArray(tokJson.added_tokens)) {
      for (const t of tokJson.added_tokens) vocab[t.content] = t.id;
    }

    for (const [token, id] of Object.entries(vocab)) {
      idToToken[id] = token;
    }

    bosId = vocab['[BOS]'];
    padId = vocab['[PAD]'] ?? 0;

    stage = 'creating ONNX session';
    session = await window.ort.InferenceSession.create(modelPath, {
      executionProviders: ['wasm']
    });

    console.log('ENGINE INITIALIZED');
  })();

  try {
    await initPromise;
  } catch (err) {
    console.error('FAILED AT:', stage);
    console.error('ERROR VALUE:', err);
    console.error('ERROR STRING:', String(err));
    console.error('ERROR TYPE:', typeof err);
    console.error('ERROR JSON:', JSON.stringify(err));
    initPromise = null;
    throw err;
  }
}

/**
 * Replays a list or space-separated string of UCI moves on an Antichess board.
 */
export function buildBoard(uciMoves = []) {
  const board = Antichess.default();
  const moves = typeof uciMoves === 'string'
    ? uciMoves.trim().split(/\s+/).filter(Boolean)
    : uciMoves;

  for (const uci of moves) {
    const move = parseUci(uci);
    if (!move || !board.isLegal(move)) {
      throw new Error(`Illegal antichess move in history: ${uci}`);
    }
    board.play(move);
  }
  return board;
}

/**
 * Extracts all legal UCI move strings from a chessops Antichess board.
 */
function getLegalUciList(board) {
  const ucis = [];
  for (const [from, piece] of board.board) {
    if (piece.color !== board.turn) continue;
    for (const to of board.dests(from)) {
      const isPromo = piece.role === 'pawn' && (to < 8 || to >= 56);
      if (isPromo) {
        for (const promotion of ['q', 'r', 'b', 'n', 'k']) {
          ucis.push(makeUci({ from, to, promotion }));
        }
      } else {
        ucis.push(makeUci({ from, to }));
      }
    }
  }
  return ucis;
}

/**
 * Samples a legal token ID using greedy argmax (temperature === 0) or temperature-scaled softmax.
 */
function sampleToken(legalTokenIds, logits, temperature = 0) {
  if (temperature === 0) {
    let bestId = legalTokenIds[0];
    let bestScore = -Infinity;
    for (const tid of legalTokenIds) {
      if (logits[tid] > bestScore) {
        bestScore = logits[tid];
        bestId = tid;
      }
    }
    return bestId;
  }

  const legalLogits = legalTokenIds.map(tid => logits[tid] / temperature);
  const maxLogit = Math.max(...legalLogits);
  const expLogits = legalLogits.map(l => Math.exp(l - maxLogit));
  const sumExp = expLogits.reduce((a, b) => a + b, 0);
  const probs = expLogits.map(e => e / sumExp);

  const r = Math.random();
  let cumulative = 0;
  for (let i = 0; i < legalTokenIds.length; i++) {
    cumulative += probs[i];
    if (r <= cumulative) return legalTokenIds[i];
  }
  return legalTokenIds[legalTokenIds.length - 1];
}

/**
 * Returns legal moves and game-over status for the current move history.
 */
export function getLegalMoves(history = []) {
  const board = buildBoard(history);
  const legalMoves = getLegalUciList(board);
  const isGameOver = board.isEnd() || legalMoves.length === 0;

  let result = null;
  if (isGameOver) {
    const outcome = board.outcome();
    if (outcome?.winner) {
      result = outcome.winner === 'white' ? '1-0' : '0-1';
    } else if (legalMoves.length === 0) {
      result = board.turn === 'white' ? '1-0' : '0-1';
    } else {
      result = '1/2-1/2';
    }
  }

  return {
    legal_moves: legalMoves,
    is_game_over: isGameOver,
    result
  };
}

/**
 * Runs ONNX inference to predict the next legal Antichess move.
 */
export async function predict(history = [], temperature = 0) {
  if (!session) await initEngine();

  const board = buildBoard(history);
  const legalUci = getLegalUciList(board);

  if (legalUci.length === 0) {
    const { result } = getLegalMoves(history);
    return { next_token: 'GAME OVER', result };
  }

  const moves = typeof history === 'string'
    ? history.trim().split(/\s+/).filter(Boolean)
    : history;

  const tokenIds = bosId !== undefined ? [bosId] : [];
  for (const uci of moves) {
    if (vocab[uci] !== undefined) {
      tokenIds.push(vocab[uci]);
    }
  }

  const windowArr = tokenIds.slice(-MAX_LEN);
  const padded = new Int32Array(MAX_LEN);
  padded.fill(padId);
  padded.set(windowArr);

  const inputTensor = new window.ort.Tensor('int32', padded, [1, MAX_LEN]);
  const inputName = session.inputNames[0];
  const outputs = await session.run({ [inputName]: inputTensor });

  const outputTensor = outputs[session.outputNames[0]];
  const vocabSize = outputTensor.dims[2];
  const nextTokenIdx = Math.min(windowArr.length - 1, MAX_LEN - 1);

  const startOffset = nextTokenIdx * vocabSize;
  const logits = outputTensor.data.subarray(startOffset, startOffset + vocabSize);

  const legalTokenIds = legalUci
    .map(uci => vocab[uci])
    .filter(tid => tid !== undefined);

  if (legalTokenIds.length === 0) {
    throw new Error('No legal moves found in tokenizer vocabulary');
  }

  const bestId = sampleToken(legalTokenIds, logits, temperature || 0);
  const nextToken = (idToToken[bestId] || '').trim();

  return {
    next_token: nextToken,
    next_token_id: bestId,
    legal_moves: legalUci
  };
}
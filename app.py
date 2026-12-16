"""Local web application. python app.py then visit http://127.0.0.1:8001"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
import chess, chess.engine
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from engine import ROOT, players, outcome, NAMES
from tournament import schedule, notation
from export import render

lock = Lock()
sf_lock = Lock()


@asynccontextmanager
async def lifespan(app):
    app.state.bots = players(os.getenv("CHESS_WEIGHTS", ROOT / "weights"))
    exe = Path(os.getenv("STOCKFISH_PATH", ROOT.parent / "stockfish" / "stockfish.exe"))
    sf = None
    if exe.is_file():
        try:
            sf = chess.engine.SimpleEngine.popen_uci(str(exe))
        except (OSError, chess.engine.EngineError, TimeoutError) as exc:
            print("Analysis unavailable", exc)
    app.state.sf = sf
    try:
        yield
    finally:
        if sf:
            sf.quit()


app = FastAPI(lifespan=lifespan)


class Position(BaseModel):
    fen: str = Field(default=chess.STARTING_FEN, max_length=160)
    moves: list[str] = Field(default_factory=list, max_length=1000)
    bot: str | None = None
    difficulty: int = Field(default=10, ge=1, le=10)
    ms: int = Field(default=200, ge=10, le=10000)
    seed: int = 42
    white: str = "Human"
    black: str = "Human"
    wl: int = Field(default=10, ge=1, le=10)
    bl: int = Field(default=10, ge=1, le=10)
    cap: int = Field(default=0, ge=0, le=1000)


def replay(req):
    try:
        b = chess.Board(req.fen or chess.STARTING_FEN)
        if not b.is_valid():
            raise ValueError
        san = []
        for token in req.moves:
            m = b.parse_uci(token)
            if not m or outcome(b)[0]:
                raise ValueError
            san.append(b.san(m))
            b.push(m)
        return b, san
    except (ValueError, IndexError):
        raise HTTPException(400, "Invalid FEN or move sequence")


# The original FourKnights page draws a fresh set of squares on every move.
# Extend that renderer here so installing the update requires only this file.
MOTION = r"""
<style>
#gameSurface{position:relative;isolation:isolate}
#board .square.kingDanger{background:radial-gradient(circle,#ffd0ad 5%,#fa6552 55%,#af283d 95%);box-shadow:inset 0 0 0 3px #912334}
#board .kingDanger.picked{outline:3px solid #ffd569;outline-offset:-5px}
#status.inCheck{color:#ff9988}
#gameResult{position:absolute;inset:0;display:grid;place-items:center;z-index:9;background:#0e141944;border-radius:8px;pointer-events:none}
#gameResult article{width:min(88%,370px);padding:22px 16px 18px;text-align:center;color:var(--ink);background:#171e22fa;border:1px solid #68797c;border-radius:16px;box-shadow:0 12px 42px #0007;pointer-events:auto}
#gameResult h2{font-size:clamp(19px,2vw,26px);line-height:1.2;margin:9px 0}
#resultSubtitle{margin:0 0 16px;color:#c1ccd1}
#resultScore{letter-spacing:2px;font-weight:700;color:var(--lime);font-size:13px}
#gameResult button{min-width:130px}
@media(prefers-reduced-motion:no-preference){
 #gameResult article{animation:resultIn .22s ease-out both}
 @keyframes resultIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
}
</style>
<script>
(() => {
  const board = $('board');
  const surface = document.createElement('div');
  surface.id = 'gameSurface';
  board.before(surface);
  surface.append(board);
  surface.insertAdjacentHTML('beforeend',
    '<div id="gameResult" hidden><article role="region" aria-labelledby="resultHeadline">'+
    '<div id="resultScore"></div><h2 id="resultHeadline"></h2><p id="resultSubtitle"></p>'+
    '<button type="button" class="primary" id="dismissResult">View board</button></article></div>');
  const popup = $('gameResult');
  $('status').setAttribute('role','status');
  $('status').setAttribute('aria-live','polite');
  const closeResult = () => { popup.hidden = true; };
  $('dismissResult').onclick = closeResult;
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeResult(); });

  let previous = null, announced = null;
  const reset = () => {
    previous = null;
    announced = null;
    closeResult();
    $('status').classList.remove('inCheck');
    board.querySelector('.kingDanger')?.classList.remove('kingDanger');
  };
  const renderBoard = draw;
  function originalDraw(...args) {
    renderBoard(...args);
    const g = current;
    const n = replay() ? ply : g.moves.length;
    const turn = replay() ? (n % 2 ? 'black' : 'white') : g.turn;
    const checked = replay() ? /[+#]$/.test(g.san[n-1] || '') : g.check;
    const over = n === g.moves.length && g.result;
    const side = turn === 'white' ? 'White' : 'Black';
    $('status').classList.toggle('inCheck',Boolean(checked && !over));
    if (checked) {
      const cell = board.querySelector('#'+turn+'-king')?.closest('.square');
      if (cell) {
        cell.classList.add('kingDanger');
        cell.setAttribute('aria-label',side+' king in check on '+cell.dataset.sq);
      }
      if (!over) label('status',side+' is in check');
    }
    if (!over) {
      announced = null;
      closeResult();
      return;
    }
    const drawGame = g.result === '1/2-1/2';
    const winner = g.result === '1-0' ? 'white' : 'black';
    const color = winner === 'white' ? 'White' : 'Black';
    const player = g[winner];
    const bot = short[player] || names[player] || player;
    const reason = g.reason || (checked ? 'Checkmate' : 'Game over');
    const reasonText = reason.toLowerCase();
    const headline = drawGame ? 'Draw' : mode !== 'human' ? bot+' wins as '+color :
        player === 'Human' ? 'You won by '+reasonText : 'You lost by '+reasonText;
    const detail = drawGame || mode !== 'human' ? reason :
        player === 'Human' ? 'You played as '+color : bot+' won as '+color;
    label('status',headline+' · '+detail);
    if (announced === g) return;
    announced = g;
    label('resultScore',drawGame ? '½ – ½' : (winner === 'white' ? '1 – 0' : '0 – 1'));
    label('resultHeadline',headline);
    label('resultSubtitle',detail);
    popup.hidden = false;
  }
  const originalBegin = begin, originalSwitch = switchMode;
  begin = function(...args) { reset(); return originalBegin(...args); };
  switchMode = function(...args) { reset(); return originalSwitch(...args); };

  function squares() {
    return new Map(Array.from($('board').children, el => [el.dataset.sq, el]));
  }

  draw = function(...args) {
    const n = replay() ? ply : current.moves.length;
    const before = previous;
    previous = {mode, idx, n, flipped, moves: current.moves};
    const single = before && before.mode === mode && before.idx === idx &&
      before.flipped === flipped && Math.abs(before.n - n) === 1;
    if (!single || !Element.prototype.animate ||
        matchMedia('(prefers-reduced-motion: reduce)').matches) {
      return originalDraw(...args);
    }

    const backwards = n < before.n;
    const uci = backwards ? before.moves[n] : current.moves[n-1];
    const old = squares();
    originalDraw(...args);
    if (!uci) return;
    const now = squares();
    const from = uci.slice(0,2), to = uci.slice(2,4);
    const source = backwards ? to : from;
    const target = backwards ? from : to;
    const moving = old.get(source)?.querySelector('svg:not([data-ghost])');
    if (!moving) return;

    // Shorten the transition during fast playback without changing chess clocks.
    const ms = !running || mode === 'human' ? 200 :
      Math.min(210, Math.max(replay() ? 18 : 65, sleepTime() * 0.88));
    const timing = {duration: ms, easing: 'cubic-bezier(.25,.72,.32,1)'};
    function glide(a, b, promotion = false) {
      const start = now.get(a), finish = now.get(b);
      const piece = finish?.querySelector('svg');
      if (!start || !piece) return;
      const r = start.getBoundingClientRect(), s = finish.getBoundingClientRect();
      const delta = 'translate('+(r.left-s.left)+'px,'+(r.top-s.top)+'px)';
      let sprite = piece;
      if (promotion) {
        sprite = old.get(a).querySelector('svg').cloneNode(true);
        sprite.dataset.ghost = 'true';
        finish.append(sprite);
        piece.animate([{opacity:0},{opacity:0,offset:.82},{opacity:1}], timing);
      }
      sprite.style.zIndex = '5';
      const motion = sprite.animate([{transform:delta},{transform:'translate(0,0)'}], timing);
      motion.onfinish = motion.oncancel = () => {
        if (promotion) sprite.remove();
        else sprite.style.zIndex = '';
      };
    }
    glide(source, target, uci.length === 5);
    let rookSource = null;
    const king = moving.querySelector('.king');
    if (king && from[0] === 'e' && 'cg'.includes(to[0]) && from[1] === to[1]) {
      const right = to[0] === 'g';
      const a = (right ? 'h' : 'a') + from[1], b = (right ? 'f' : 'd') + from[1];
      rookSource = backwards ? b : a;
      glide(rookSource, backwards ? a : b);
    }
    // Keep a captured piece visible until the moving piece reaches it.
    // Comparing the squares also handles en passant and reverse replay.
    for (const [sq, cell] of now) {
      if (sq === rookSource || (sq === source && !backwards)) continue;
      const prior = old.get(sq)?.querySelector('svg:not([data-ghost])');
      const next = cell.querySelector('svg:not([data-ghost])');
      if (!backwards && prior && (sq === target || !next)) {
        const ghost = prior.cloneNode(true);
        ghost.dataset.ghost = 'true';
        ghost.style.zIndex = '1';
        cell.append(ghost);
        const fade = ghost.animate([{opacity:1},{opacity:1,offset:.53},{opacity:0}], timing);
        fade.onfinish = fade.oncancel = () => ghost.remove();
      } else if (backwards && next && (sq === source || !prior) && sq !== target &&
                 !next.style.zIndex) {
        next.animate([{opacity:0},{opacity:1}],timing);
      }
    }
  };
  // The initial server view has already been drawn when this script runs.
  if (current) draw();
})();
</script>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    page = render(ROOT / "results", True, schedule())
    return page.replace("</body>", MOTION + "</body>", 1)


@app.post("/api/position")
def position(req: Position):
    b, san = replay(req)
    stats = None
    result, reason = outcome(b)
    if req.bot:
        if req.bot not in NAMES:
            raise HTTPException(404, "Unknown model")
        if result or (req.cap and len(san) >= req.cap):
            raise HTTPException(400, "Game over")
        with lock:
            stats = app.state.bots[req.bot].choose(b, req.difficulty, req.ms, req.seed)
        m = stats.pop("move")
        san.append(b.san(m))
        b.push(m)
        result, reason = outcome(b)
    if not result and req.cap and len(san) >= req.cap:
        result, reason = "1/2-1/2", "Exhibition move limit"
    game = dict(
        white=req.white,
        black=req.black,
        wl=req.wl,
        bl=req.bl,
        ms=req.ms,
        fen=b.root().fen(),
        moves=[m.uci() for m in b.move_stack],
        result=result,
        reason=reason,
    )
    return dict(
        **game,
        board=b.board_fen(),
        turn="white" if b.turn else "black",
        san=san,
        legal=[] if result else [m.uci() for m in b.legal_moves],
        stats=stats,
        pgn=notation(game),
        check=b.is_check(),
        analysis=app.state.sf is not None,
    )


@app.post("/api/eval")
def evaluate(req: Position):
    b, _ = replay(req)
    if not app.state.sf:
        raise HTTPException(503, "Set STOCKFISH_PATH for optional analysis")
    with sf_lock:
        try:
            score = app.state.sf.analyse(b, chess.engine.Limit(depth=12))[
                "score"
            ].white()
        except (chess.engine.EngineError, TimeoutError):
            raise HTTPException(503, "Engine unavailable")
    return dict(score=str(score) if score.is_mate() else f"{score.score()/100:+.2f}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("CHESS_PORT", "8001")))

"""Satranç AI: alpha-beta arama + sonuçlardan öğrenen değerlendirme.  Gerekli: pip install chess"""
import json, math, os, queue, random, threading, time
import tkinter as tk
from tkinter import ttk
import chess

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ogrenilen.json")
MATE = 100000
P, N, B, R, Q, K = chess.PIECE_TYPES

# ---------------- Değerlendirme (doğrusal: skor = ağırlıklar . özellikler) ----------------
NAMES = ["Piyon", "At", "Fil", "Kale", "Vezir", "Konum", "Hareket", "Fil çifti",
         "Çift piyon", "Yalnız piyon", "Geçer piyon", "Şah kalkanı", "Açık hat"]
BASE = [100, 320, 335, 500, 950, 1.0, 3, 30, -15, -15, 12, 12, 20]


def _pst(pt, sq, endgame):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    c = 3.5 - max(abs(f - 3.5), abs(r - 3.5))          # 0 = kenar, 3 = merkez
    if pt == P:
        v = (r - 1) * (14 if endgame else 5)
        if f in (3, 4) and r in (2, 3):
            v += 18
        return v
    if pt == N:
        return c * 16 - 28 - (12 if r == 0 else 0)
    if pt == B:
        return c * 9 - 12 - (14 if r == 0 else 0)
    if pt == R:
        return (22 if r == 6 else 0) + (6 if f in (3, 4) else 0)
    if pt == Q:
        return c * 5 - 8
    if endgame:
        return c * 18 - 30
    return -r * 22 + (28 if f in (1, 2, 6) else 0) - (10 if f in (3, 4) else 0)


PST = [[[_pst(pt, s, eg) for s in range(64)] if pt else None for pt in range(7)] for eg in (0, 1)]


def features(b):
    """Beyaz eksi siyah özellik vektörü."""
    x = [0.0] * len(BASE)
    phase = min(24, chess.popcount(b.knights | b.bishops) + 2 * chess.popcount(b.rooks)
                + 4 * chess.popcount(b.queens)) / 24
    for color, s in ((chess.WHITE, 1), (chess.BLACK, -1)):
        own = b.occupied_co[color]
        pawns, enemy = b.pawns & own, b.pawns & ~own
        for pt in chess.PIECE_TYPES:
            for sq in chess.scan_forward(b.pieces_mask(pt, color)):
                rel = sq if color else sq ^ 56
                x[5] += s * (PST[0][pt][rel] * phase + PST[1][pt][rel] * (1 - phase))
                f, r = chess.square_file(sq), chess.square_rank(sq)
                if pt < K:
                    x[pt - 1] += s
                if pt in (N, B, R, Q):
                    x[6] += s * chess.popcount(b.attacks_mask(sq) & ~own)
                if pt == R and not chess.BB_FILES[f] & pawns:
                    x[12] += s
                if pt == P:
                    near = (chess.BB_FILES[f - 1] if f else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
                    if not near & pawns:
                        x[9] += s
                    ahead = 0
                    for rr in (range(r + 1, 8) if color else range(r)):
                        ahead |= chess.BB_RANKS[rr]
                    if not (near | chess.BB_FILES[f]) & ahead & enemy:
                        adv = r if color else 7 - r
                        x[10] += s * adv * adv / 4 * (1.5 - phase)
                if pt == K:
                    x[11] += s * phase * chess.popcount(chess.BB_KING_ATTACKS[sq] & pawns)
        if chess.popcount(b.bishops & own) >= 2:
            x[7] += s
        for file_bb in chess.BB_FILES:
            x[8] += s * max(0, chess.popcount(pawns & file_bb) - 1)
    return x


# Arama için hızlı yol: features() ile aynı sonucu parça parça hesaplar.
def _files(f):
    return (chess.BB_FILES[f - 1] if f else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)


NEAR = [_files(f) for f in range(8)]
FRONT = [[0] * 64, [0] * 64]          # geçer piyon maskeleri [siyah, beyaz]
for _c in (0, 1):
    for _s in range(64):
        for _r in (range((_s >> 3) + 1, 8) if _c else range(_s >> 3)):
            FRONT[_c][_s] |= chess.BB_RANKS[_r] & (NEAR[_s & 7] | chess.BB_FILES[_s & 7])


def pawn_terms(white, black):
    """(piyon sayısı, çift, yalnız, geçer) farkları."""
    count = double = alone = passed = 0
    for color, s, own, enemy in ((1, 1, white, black), (0, -1, black, white)):
        for sq in chess.scan_forward(own):
            count += s
            if not NEAR[sq & 7] & own:
                alone += s
            if not FRONT[color][sq] & enemy:
                adv = sq >> 3 if color else 7 - (sq >> 3)
                passed += s * adv * adv / 4
        for file_bb in chess.BB_FILES:
            double += s * max(0, chess.popcount(own & file_bb) - 1)
    return count, double, alone, passed


class Brain:
    """Ağırlıklar ve maçlardan öğrenme. Her ağırlık başlangıcın 0.7-1.3 katında kalır."""

    def __init__(self, path=FILE):
        self.path, self.w, self.games = path, BASE[:], 0
        self.lock = threading.Lock()
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if len(d["w"]) == len(BASE):
                self.w, self.games = d["w"], d["games"]
        except (OSError, ValueError, KeyError):
            pass

    def learn(self, history, result):
        """TD öğrenme: her konumun tahmini, sonraki tahmine ve maç sonucuna yaklaştırılır."""
        target = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
        with self.lock:
            for x in reversed(history):
                z = sum(a * b for a, b in zip(self.w, x))
                p = 1 / (1 + math.exp(-max(-2000, min(2000, z)) / 250))
                err = target - p
                for i, v in enumerate(x):
                    step = 0.004 * err * abs(BASE[i]) * max(-3, min(3, v / (20 if i in (5, 6) else 1)))
                    lo, hi = sorted((BASE[i] * 0.7, BASE[i] * 1.3))
                    self.w[i] = max(lo, min(hi, self.w[i] + step))
                target = 0.7 * target + 0.3 * p
            self.games += 1
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"w": self.w, "games": self.games}, f)
            os.replace(tmp, self.path)


# ---------------- Arama ----------------
class Timeout(Exception):
    pass


class Engine:
    def __init__(self, weights):
        self.w = weights[:]
        self.tt, self.killers, self.hist = {}, {}, {}
        self.nodes, self.deadline, self.stop = 0, 0, None
        self.cache, self.pawn_cache = {}, {}
        self.mg = self.eg = 0
        self.stack = []

    def reset(self, b):
        """Konum puanını bir kez baştan hesapla; sonrası push/pop ile güncellenir."""
        self.mg = self.eg = 0
        self.stack = []
        for color, s in ((chess.WHITE, 1), (chess.BLACK, -1)):
            for pt in chess.PIECE_TYPES:
                for sq in chess.scan_forward(b.pieces_mask(pt, color)):
                    rel = sq if color else sq ^ 56
                    self.mg += s * PST[0][pt][rel]
                    self.eg += s * PST[1][pt][rel]

    def push(self, b, m):
        self.stack.append((self.mg, self.eg))
        if m:  # boş hamlede değişiklik yok
            color = b.turn
            s, flip = (1, 0) if color else (-1, 56)
            f, t = m.from_square, m.to_square
            pt = b.piece_type_at(f)
            changes = [(s, pt, f ^ flip, -1), (s, m.promotion or pt, t ^ flip, 1)]
            victim = b.piece_type_at(t)
            if victim:
                changes.append((-s, victim, t ^ flip ^ 56, -1))
            elif pt == P and b.is_en_passant(m):
                changes.append((-s, P, (t - 8 * s) ^ flip ^ 56, -1))
            elif pt == K and b.is_castling(m):
                old, new = (7, 5) if t & 7 == 6 else (0, 3)
                changes += [(s, R, old, -1), (s, R, new, 1)]
            for side, piece, sq, sign in changes:
                self.mg += side * sign * PST[0][piece][sq]
                self.eg += side * sign * PST[1][piece][sq]
        b.push(m)

    def pop(self, b):
        b.pop()
        self.mg, self.eg = self.stack.pop()

    def evaluate(self, b, alpha=-MATE, beta=MATE):
        key = b._transposition_key()
        turn = 1 if b.turn else -1
        v = self.cache.get(key)
        if v is None:
            w, count = self.w, chess.popcount
            white, black = b.occupied_co[chess.WHITE], b.occupied_co[chess.BLACK]
            pawn_key = (b.pawns & white, b.pawns & black)
            terms = self.pawn_cache.get(pawn_key)
            if terms is None:
                terms = self.pawn_cache[pawn_key] = pawn_terms(*pawn_key)
            n, double, alone, passed = terms
            phase = min(24, count(b.knights | b.bishops) + 2 * count(b.rooks) + 4 * count(b.queens)) / 24
            v = (w[0] * n + w[8] * double + w[9] * alone + w[10] * passed * (1.5 - phase)
                 + w[5] * (self.mg * phase + self.eg * (1 - phase)))
            for i, mask in ((1, b.knights), (2, b.bishops), (3, b.rooks), (4, b.queens)):
                v += w[i] * (count(mask & white) - count(mask & black))
            v += w[7] * ((count(b.bishops & white) >= 2) - (count(b.bishops & black) >= 2))
            # tembel değerlendirme: sonuç zaten pencerenin çok dışındaysa pahalı kısmı atla
            quick = int(v) * turn
            if quick - 250 >= beta or quick + 250 <= alpha:
                return quick + 10
            for own, s, pawns in ((white, 1, pawn_key[0]), (black, -1, pawn_key[1])):
                for sq in chess.scan_forward(own & (b.knights | b.bishops | b.rooks | b.queens)):
                    v += s * w[6] * count(b.attacks_mask(sq) & ~own)
                    if b.rooks >> sq & 1 and not chess.BB_FILES[sq & 7] & pawns:
                        v += s * w[12]
                for sq in chess.scan_forward(own & b.kings):
                    v += s * w[11] * phase * count(chess.BB_KING_ATTACKS[sq] & pawns)
            self.cache[key] = v
        return int(v) * turn + 10

    def tick(self):
        self.nodes += 1
        if not self.nodes & 511 and (time.time() > self.deadline or (self.stop and self.stop.is_set())):
            raise Timeout

    def order(self, b, moves, best, ply):
        def key(m):
            if m == best:
                return 10 ** 9
            if b.is_capture(m):
                victim = b.piece_type_at(m.to_square) or P
                return 10 ** 7 + victim * 10 - b.piece_type_at(m.from_square)
            if m.promotion:
                return 10 ** 7 + m.promotion
            if m in self.killers.get(ply, ()):
                return 10 ** 6
            return self.hist.get((b.turn, m.from_square, m.to_square), 0)
        return sorted(moves, key=key, reverse=True)

    def quiesce(self, b, alpha, beta, ply):
        """Taş alışları bitene kadar bak: taş asma hatalarını önler."""
        self.tick()
        check = b.is_check()
        if check:
            moves = list(b.legal_moves)
            if not moves:
                return -MATE + ply
        else:
            stand = self.evaluate(b, alpha, beta)
            if stand >= beta or ply > 30:
                return stand
            alpha = max(alpha, stand)
            moves = list(b.generate_legal_captures())
        for m in self.order(b, moves, None, ply):
            if not check and not m.promotion:
                victim = b.piece_type_at(m.to_square) or P
                if stand + BASE[victim - 1] + 200 < alpha:
                    continue
            self.push(b, m)
            score = -self.quiesce(b, -beta, -alpha, ply + 1)
            self.pop(b)
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def search(self, b, depth, alpha, beta, ply):
        self.tick()
        if ply and (b.is_repetition(2) or b.halfmove_clock >= 100 and not b.is_checkmate()
                    or b.is_insufficient_material()):
            return 0
        check = b.is_check()
        if check and ply < 20:
            depth += 1
        if depth <= 0:
            return self.quiesce(b, alpha, beta, ply)
        key = b._transposition_key()
        entry, best = self.tt.get(key), None
        if entry:
            d, score, flag, best = entry
            if ply and d >= depth and abs(score) < MATE - 1000:
                if flag == 0 or (flag > 0 and score >= beta) or (flag < 0 and score <= alpha):
                    return score
        # boş hamle budaması
        if (ply and not check and depth >= 3 and beta < MATE - 1000
                and b.occupied_co[b.turn] & ~(b.pawns | b.kings)):
            self.push(b, chess.Move.null())
            score = -self.search(b, depth - 3, -beta, -beta + 1, ply + 1)
            self.pop(b)
            if score >= beta:
                return beta
        moves = list(b.legal_moves)
        if not moves:
            return -MATE + ply if check else 0
        start, best_score = alpha, -MATE * 2
        for i, m in enumerate(self.order(b, moves, best, ply)):
            quiet = not b.is_capture(m) and not m.promotion
            self.push(b, m)
            if i == 0:
                score = -self.search(b, depth - 1, -beta, -alpha, ply + 1)
            else:
                cut = 1 if i >= 4 and depth >= 3 and quiet and not check and not b.is_check() else 0
                score = -self.search(b, depth - 1 - cut, -alpha - 1, -alpha, ply + 1)
                if score > alpha:
                    score = -self.search(b, depth - 1, -beta, -alpha, ply + 1)
            self.pop(b)
            if score > best_score:
                best_score, best = score, m
            alpha = max(alpha, score)
            if alpha >= beta:
                if quiet:
                    self.killers[ply] = (m,) + self.killers.get(ply, ())[:1]
                    k = (b.turn, m.from_square, m.to_square)
                    self.hist[k] = self.hist.get(k, 0) + depth * depth
                break
        flag = 1 if best_score >= beta else -1 if best_score <= start else 0
        self.tt[key] = (depth, best_score, flag, best)
        return best_score

    def think(self, board, seconds=2.0, max_depth=30, stop=None, info=None):
        """Yinelemeli derinleşme. (hamle, skor, derinlik, beklenen hamleler) döndürür."""
        b = board.copy()
        moves = list(b.legal_moves)
        if not moves:
            return None, 0, 0, []
        self.stop, self.nodes = stop, 0
        self.deadline = time.time() + seconds
        result = (self.order(b, moves, None, 0)[0], 0, 0, [])
        root = len(b.move_stack)
        self.reset(b)
        for depth in range(1, max_depth + 1):
            try:
                score = self.search(b, depth, -MATE * 2, MATE * 2, 0)
            except Timeout:
                while len(b.move_stack) > root:
                    b.pop()
                break
            line, c = [], b.copy()
            while len(line) < depth:
                e = self.tt.get(c._transposition_key())
                if not e or e[3] not in c.legal_moves:
                    break
                line.append(e[3])
                c.push(e[3])
            result = (line[0], score, depth, line)
            if info:
                info(result)
            if abs(score) > MATE - 1000:
                break
        return result


# ---------------- Açılış kitabı ----------------
BOOK = """e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6
e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6
e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6
e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6
e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6
e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7
e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5
d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7
d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4
d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6
d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 c7c5
c2c4 e7e5 b1c3 g8f6 g1f3 b8c6
g1f3 d7d5 g2g3 g8f6 f1g2 e7e6"""
LINES = [line.split() for line in BOOK.splitlines()]


def book_move(board):
    """Oynanan hamleler bir kitap hattıyla başlıyorsa sıradaki hamleyi seç."""
    played = [m.uci() for m in board.move_stack]
    n = len(played)
    options = [line[n] for line in LINES if len(line) > n and line[:n] == played]
    if options:
        move = chess.Move.from_uci(random.choice(options))
        if move in board.legal_moves:
            return move
    return None


# ---------------- Arayüz ----------------
GLYPH = {P: "♟", N: "♞", B: "♝", R: "♜", Q: "♛", K: "♚"}
LEVELS = {"Kolay": (0.5, 2), "Orta": (1.5, 4), "Güçlü": (8.0, 30)}
BG, PANEL, FG = "#161a22", "#222834", "#e8eaf0"


class App:
    S = 72

    def __init__(self, root):
        self.root, self.brain, self.q = root, Brain(), queue.Queue()
        self.stop = threading.Event()
        self.mode, self.human, self.gen = "play", chess.WHITE, 0
        root.title("Satranç AI")
        root.configure(bg=BG)
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=10, pady=8)
        for text, cmd in (("Beyazla oyna", lambda: self.new("play", chess.WHITE)),
                          ("Siyahla oyna", lambda: self.new("play", chess.BLACK)),
                          ("AI vs AI", lambda: self.new("watch")),
                          ("Eğit (durmadan)", lambda: self.new("train")),
                          ("Geri al", self.undo)):
            tk.Button(bar, text=text, command=cmd).pack(side="left", padx=3)
        self.level = tk.StringVar(value="Güçlü")
        ttk.Combobox(bar, textvariable=self.level, values=list(LEVELS), width=7,
                     state="readonly").pack(side="right")
        body = tk.Frame(root, bg=BG)
        body.pack(padx=10, pady=(0, 10))
        self.bar = tk.Canvas(body, width=18, height=8 * self.S, highlightthickness=0, bg="#111")
        self.bar.pack(side="left", padx=(0, 8))
        self.cv = tk.Canvas(body, width=8 * self.S, height=8 * self.S, highlightthickness=0)
        self.cv.pack(side="left")
        self.cv.bind("<Button-1>", self.click)
        side = tk.Frame(body, bg=PANEL, padx=12, pady=12)
        side.pack(side="left", fill="y", padx=(10, 0))

        def label(**kw):
            w = tk.Label(side, bg=PANEL, fg=FG, justify="left", anchor="nw", width=30, wraplength=240, **kw)
            w.pack(fill="x", pady=4)
            return w

        self.status = label(font=("Segoe UI", 13, "bold"))
        self.think_lbl = label(font=("Consolas", 10), height=6)
        self.moves_lbl = label(font=("Consolas", 10), height=12)
        self.learn_lbl = label(font=("Consolas", 9))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.new("play", chess.WHITE)
        self.poll()

    def close(self):
        self.stop.set()
        self.root.destroy()

    def new(self, mode, human=chess.WHITE):
        self.mode, self.human = mode, human
        self.board, self.history = chess.Board(), []
        self.sel, self.score, self.learned = None, 0, False
        self.think_lbl.config(text="")
        self.restart()

    def restart(self):
        """Eski aramayı iptal et, gerekiyorsa yenisini başlat."""
        self.stop.set()
        self.stop = threading.Event()
        self.gen += 1
        self.draw()
        if not self.over() and (self.mode != "play" or self.board.turn != self.human):
            secs, depth = LEVELS[self.level.get()]
            if self.mode == "train":
                secs, depth = 0.15, 3
            threading.Thread(target=self.worker, daemon=True,
                             args=(self.gen, self.board.copy(), secs, depth, self.stop, self.mode)).start()

    def worker(self, gen, board, secs, depth, stop, mode):
        engine = Engine(self.brain.w)
        report = lambda r: self.q.put((gen, "info", board, r))
        move = book_move(board)
        if move:
            stop.wait(0.4)
            result = (move, 0, 0, [])
        else:
            result = engine.think(board, secs, depth, stop, report)
        if mode == "watch":
            stop.wait(0.4)
        if not stop.is_set():
            self.q.put((gen, "move", board, result))

    def poll(self):
        try:
            while True:
                gen, kind, board, (move, score, depth, line) = self.q.get_nowait()
                if gen != self.gen:
                    continue
                if depth:
                    self.score = score if board.turn else -score
                    text = f"Derinlik: {depth}\nDeğerlendirme: {self.score / 100:+.2f}"
                    if abs(score) > MATE - 1000:
                        text = f"Derinlik: {depth}\nMat görüldü!"
                    self.think_lbl.config(text=text + "\nBeklenen: " + board.variation_san(line[:8]))
                if kind == "move":
                    if not depth:
                        self.think_lbl.config(text="Açılış kitabı")
                    self.play(move)
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def over(self):
        return self.board.is_game_over(claim_draw=True) or len(self.board.move_stack) >= 300

    def play(self, move):
        self.board.push(move)
        self.sel = None
        # yalnızca sakin konumlardan öğren
        if not self.board.is_check() and not any(self.board.generate_legal_captures()):
            self.history.append(features(self.board))
        if self.over() and not self.learned:
            self.learned = True
            self.brain.learn(self.history, self.board.result(claim_draw=True))
            if self.mode != "play":
                gen = self.gen
                self.root.after(1500, lambda: gen == self.gen and self.new(self.mode))
        self.restart()

    def undo(self):
        if self.mode != "play" or self.learned or not self.board.move_stack:
            return
        self.board.pop()
        while self.board.move_stack and self.board.turn != self.human:
            self.board.pop()
        del self.history[max(0, len(self.board.move_stack) - 1):]
        self.sel = None
        self.restart()

    def xy(self, sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if self.human:
            return f * self.S, (7 - r) * self.S
        return (7 - f) * self.S, r * self.S

    def click(self, e):
        if self.mode != "play" or self.board.turn != self.human or self.over():
            return
        sq = next((s for s in chess.SQUARES
                   if 0 <= e.x - self.xy(s)[0] < self.S and 0 <= e.y - self.xy(s)[1] < self.S), None)
        if sq is None:
            return
        found = [m for m in self.board.legal_moves if m.from_square == self.sel and m.to_square == sq]
        if found:
            move = found[0]
            if move.promotion:
                move.promotion = self.ask_promotion()
            self.play(move)
            return
        self.sel = sq if self.board.color_at(sq) == self.human else None
        self.draw()

    def ask_promotion(self):
        win = tk.Toplevel(self.root)
        win.title("Terfi")
        choice = tk.IntVar(value=Q)
        for pt in (Q, R, B, N):
            tk.Button(win, text=GLYPH[pt], font=("Segoe UI Symbol", 28),
                      command=lambda p=pt: (choice.set(p), win.destroy())).pack(side="left")
        win.grab_set()
        self.root.wait_window(win)
        return choice.get()

    def draw(self):
        c, S, b = self.cv, self.S, self.board
        c.delete("all")
        last = b.peek() if b.move_stack else None
        targets = {m.to_square for m in b.legal_moves if m.from_square == self.sel}
        for sq in chess.SQUARES:
            x, y = self.xy(sq)
            light = (chess.square_file(sq) + chess.square_rank(sq)) % 2
            color = "#ebecd0" if light else "#739552"
            if last and sq in (last.from_square, last.to_square):
                color = "#f5f682" if light else "#b9ca43"
            if sq == self.sel:
                color = "#7fc7ff"
            if b.is_check() and sq == b.king(b.turn):
                color = "#ef6461"
            c.create_rectangle(x, y, x + S, y + S, fill=color, width=0)
            ink = "#739552" if light else "#ebecd0"
            if x == 0:
                c.create_text(8, y + 10, text=chess.square_rank(sq) + 1, fill=ink)
            if y == 7 * S:
                c.create_text(x + S - 8, y + S - 10, text=chess.FILE_NAMES[chess.square_file(sq)], fill=ink)
            piece = b.piece_at(sq)
            if piece:
                g, font = GLYPH[piece.piece_type], ("Segoe UI Symbol", 40)
                fill, edge = ("#ffffff", "#222222") if piece.color else ("#222222", "#dddddd")
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    c.create_text(x + S / 2 + dx, y + S / 2 + dy, text=g, font=font, fill=edge)
                c.create_text(x + S / 2, y + S / 2, text=g, font=font, fill=fill)
            if sq in targets:
                m = 4 if piece else S * 0.38
                c.create_oval(x + m, y + m, x + S - m, y + S - m, width=4 if piece else 0,
                              outline="#444", fill="" if piece else "#444")
        white = 1 / (1 + math.exp(-max(-2000, min(2000, self.score)) / 250))
        self.bar.delete("all")
        h = 8 * S * (1 - white)
        self.bar.create_rectangle(0, h, 18, 8 * S, fill="#f0f0f0", width=0)
        if self.over():
            self.status.config(text=f"Oyun bitti: {b.result(claim_draw=True)}")
        else:
            side = "Beyaz" if b.turn else "Siyah"
            who = "Sıra sende" if self.mode == "play" and b.turn == self.human else "AI düşünüyor..."
            self.status.config(text=f"{side} • {who}")
        temp, sans = chess.Board(), []
        for m in b.move_stack:
            sans.append(temp.san(m))
            temp.push(m)
        rows = [f"{i // 2 + 1:>3}. {' '.join(sans[i:i + 2])}" for i in range(0, len(sans), 2)]
        self.moves_lbl.config(text="\n".join(rows[-12:]))
        w = self.brain.w
        self.learn_lbl.config(text=f"Öğrenilen maç: {self.brain.games}\n" + "\n".join(
            f"{NAMES[i]}: {w[i]:.1f}" for i in (1, 2, 3, 4, 6, 10)))


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
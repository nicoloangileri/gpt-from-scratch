"""Play on Lichess with the trained model.

    export LICHESS_TOKEN="..."          # or put it in ~/.config/lichess/token, chmod 600
    python -m src.lichess_bot --check   # verify the token and the account
    python -m src.lichess_bot --ckpt checkpoints/chess_best.pt --depth 2
    python -m src.lichess_bot --ckpt ROOT.pt --leaf_ckpt LEAVES.pt   # two networks
    python -m src.lichess_bot --ckpt ROOT.pt --leaf_ckpt LEAVES.pt --sims 32  # tree search

Listens on the event stream, accepts challenges that fit the time control, and
plays each game with alpha-beta on top of the network, or with `--sims`, the
network-guided tree search of src/mcts.py (+115 Elo over depth 2, results/39). The token comes from the
LICHESS_TOKEN environment variable or from ~/.config/lichess/token, which must be
readable by its owner only (the bot refuses it otherwise). It is never a command-line
argument, never logged, never written by the bot, and never included in an error
message.

Search depth adapts to the clock. Depth 2 costs 1.5-3s per move on CPU, which is
fine at 3+2 and suicide in bullet, so the bot declines what it cannot play and
drops to the bare network when short on time; the tree search first halves its
simulations under 90 s. `--clocks "5+3,3+2"` makes a session of one speed (blitz here):
it offers only those clocks and declines challenges of any other speed.
"""

from __future__ import annotations

import argparse
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

import chess
import requests

from .puzzles_eval import best_move, load_model
from .mcts import MCTS
from .search import Searcher

API = "https://lichess.org"
MIN_INITIAL_SECONDS = 180          # below this, depth-2 search loses on time
HALF_SIMS_BELOW_MS = 90_000        # the tree search halves its simulations below this
FULL_SIMS_FROM_MS = 180_000        # above 64 simulations only with this much clock left
CAPPED_SIMS = 64                   # below it, the search of results/43-44

# A bot cannot enter the lobby or a tournament -- "pools and tournaments are off-limits"
# says the API spec -- so every game is a challenge it sends or one somebody sends it.
# When the bot pool has spent its daily quota of 100 games, asking one bot per cycle for
# one time control buys nothing but refusals: eleven hours of 10+3 requests once produced
# 88 refusals and no game. Hence several clocks, tried slowest first.
SEEK_CLOCKS = [(600, 3), (300, 3), (180, 2)]   # 10+3, 5+3, 3+2
MAX_ASKS_PER_CYCLE = 10            # Lichess rate-limits challenges; do not burst
COOLDOWN_S = 30 * 60               # a bot that refuses is not asked again for a while
CAPPED_COOLDOWN_S = 6 * 3600       # ...and one that hit its daily cap, for much longer


def perf_of(limit: int, increment: int) -> str:
    """Lichess' speed category for a clock, from its own estimated-duration rule.

    Hardcoding "rapid" once sent a challenge to an opponent rated 1700 blitz and 2793
    rapid, because the rating compared was not the rating of the game being offered.
    Deriving the category from the clock makes that class of mistake impossible.
    """
    total = limit + 40 * increment
    if total < 30:
        return "ultraBullet"
    if total < 180:
        return "bullet"
    if total < 480:
        return "blitz"
    if total < 1500:
        return "rapid"
    return "classical"


def is_incoming(challenge: dict, me: str) -> bool:
    """True if someone else challenged us.

    The event stream reports our OWN outgoing challenges as `challenge` events too.
    Trying to accept one gets refused by Lichess and no game ever starts -- which is
    exactly how three games were "accepted" while the bot sat idle.
    """
    return (challenge.get("challenger") or {}).get("id") != me


def parse_clocks(text: str) -> list[tuple[int, int]]:
    """"5+3,3+2" -> [(300, 3), (180, 2)]: minutes plus seconds of increment."""
    clocks = []
    for part in text.split(","):
        minutes, increment = part.strip().split("+")
        clocks.append((round(float(minutes) * 60), int(increment)))
    return clocks


def should_accept(challenge: dict, speeds: set[str] | None = None) -> tuple[bool, str]:
    """Accept standard games slow enough for the search. Returns (ok, decline reason).

    With `speeds`, only clocks of those Lichess speed categories: a blitz-only session
    must not let one rapid challenge into the sample it is measuring.
    Lichess wants one of its own decline reasons, so the strings are its vocabulary.
    """
    if challenge.get("variant", {}).get("key", "standard") != "standard":
        return False, "variant"
    clock = challenge.get("timeControl", {})
    if clock.get("type") != "clock" or clock.get("limit") is None:
        return False, "timeControl"                 # correspondence or unlimited
    if clock["limit"] < MIN_INITIAL_SECONDS:
        return False, "tooFast"
    if speeds is not None:
        perf = perf_of(clock["limit"], clock.get("increment", 0))
        if perf not in speeds:
            order = ["ultraBullet", "bullet", "blitz", "rapid", "classical"]
            slower = order.index(perf) > max(order.index(p) for p in speeds)
            return False, "tooSlow" if slower else "tooFast"
    return True, ""


def wait_after(exc: requests.RequestException, seconds: float) -> float:
    """How long to wait before asking again: a full minute after a 429, as Lichess wants."""
    return 60 if getattr(exc.response, "status_code", None) == 429 else seconds


TOKEN_FILE = Path.home() / ".config" / "lichess" / "token"


def _token() -> str:
    """The token, from the environment or from a file -- never from an argument.

    Exporting it in the right shell is easy to get wrong (an empty read leaves the
    variable set to nothing and the bot exits), so a file is the durable option:
    written once, readable only by its owner, never in the repo or in shell history.
    """
    token = (os.environ.get("LICHESS_TOKEN") or "").strip()
    if not token and TOKEN_FILE.exists():
        mode = TOKEN_FILE.stat().st_mode & 0o077
        if mode:
            sys.exit(f"{TOKEN_FILE} is readable by others: chmod 600 it first")
        token = TOKEN_FILE.read_text().strip()
        if token:
            print(f"[bot] token read from {TOKEN_FILE}", flush=True)
    if not token:
        sys.exit(f"No token. Either export LICHESS_TOKEN, or put it in {TOKEN_FILE} "
                 f"(chmod 600). Note that an empty export counts as missing.")
    return token


class LichessBot:
    sims: int | None = None           # None: alpha-beta at `depth`; else MCTS simulations
    c_puct: float = 0.3               # the c results/39 chose on puzzles
    tau: float = 0.05

    def __init__(self, ckpt: str, device: str = "cpu", depth: int = 2,
                 leaf_ckpt: str | None = None, sims: int | None = None,
                 c_puct: float = 0.3, tau: float = 0.05,
                 clocks: list[tuple[int, int]] | None = None) -> None:
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {_token()}"
        self.model, self.centres, _ = load_model(ckpt, device)
        self.leaf_model, self.leaf_centres = None, None     # None: `ckpt` scores the leaves too
        if leaf_ckpt:
            self.leaf_model, self.leaf_centres, _ = load_model(leaf_ckpt, device)
        self.device, self.depth = device, depth
        self.sims, self.c_puct, self.tau = sims, c_puct, tau
        self.clocks = clocks or SEEK_CLOCKS    # what the bot offers, slowest first
        # Given clocks also restrict what it accepts, to their speed categories.
        self.speeds = {perf_of(*c) for c in clocks} if clocks else None
        self.busy = threading.Event()          # set while a game is being played
        self.ratings: dict[str, tuple[int, bool]] = {}      # perf -> (rating, provisional)
        self.cooldown: dict[str, float] = {}               # bot id -> don't ask before
        self.wake = threading.Event()          # set to make the seek loop try again now
        self.stopping = threading.Event()      # a stop was asked: no new games, then leave

    # --- helpers ---------------------------------------------------------
    def _get(self, path: str, **kw):
        return self.session.get(f"{API}{path}", **kw)

    def _post(self, path: str, **kw):
        return self.session.post(f"{API}{path}", **kw)

    def account(self) -> dict:
        r = self._get("/api/account", timeout=10)
        r.raise_for_status()
        return r.json()

    def pick(self, board: chess.Board, time_left_ms: int | None) -> str:
        """The search normally (MCTS with `sims`, else alpha-beta at `depth`), the bare
        network when the clock gets short."""
        depth = self.depth
        if time_left_ms is not None and time_left_ms < 30_000:
            depth = 1
        # shared: the position's prefix runs once per node (src/fast_eval.py), the same
        # moves to float rounding at a sixth of the CPU time.
        if depth <= 1:
            return best_move(self.model, self.centres, board, self.device, shared=True)
        if self.sims:
            # Half the simulations under 90 s: on the Kaggle CPU 32 cost about the 2 s
            # increment of a 3+2 game. Replaying the 3,238 moves of results/43 on a 3+2
            # clock, this keeps every game above a minute and never reaches the bare
            # network; without it 16 of the 43 games would have.
            # More than 64 (results/46: 128 is 35 Elo above 64) only with three minutes
            # or more left: 128 cost twice 64 on a T4, about 7.7 s a move on the Kaggle
            # CPU against the 3.85 of results/42. Below that the bot is the one of
            # results/43-44, whose clocks never ran out.
            sims = self.sims
            if time_left_ms is not None and time_left_ms < FULL_SIMS_FROM_MS:
                sims = min(sims, CAPPED_SIMS)
            if time_left_ms is not None and time_left_ms < HALF_SIMS_BELOW_MS:
                sims = max(1, sims // 2)
            return MCTS(self.model, self.centres, self.device, sims, self.c_puct,
                        self.tau, leaf_model=self.leaf_model,
                        leaf_centres=self.leaf_centres).best_move(board)
        return Searcher(self.model, self.centres, self.device, shared=True,
                        leaf_model=self.leaf_model,
                        leaf_centres=self.leaf_centres).best_move(board, depth)

    # --- challenges ------------------------------------------------------
    def handle_challenge(self, challenge: dict) -> None:
        cid = challenge["id"]
        if not is_incoming(challenge, self.me):
            return                                   # our own challenge coming back
        clock = challenge.get("timeControl", {})
        initial = clock.get("limit")
        ok, reason = should_accept(challenge, getattr(self, "speeds", None))
        if self.stopping.is_set():
            ok, reason = False, "later"              # one of Lichess's decline reasons

        # The reply is checked: printing "accepted" on a refusal hides the failure and
        # leaves the bot waiting for a game that will never start.
        if ok:
            r = self._post(f"/api/challenge/{cid}/accept", timeout=10)
            print(f"[bot] accepted {cid} ({initial}s + {clock.get('increment', 0)}s)"
                  if r.ok else f"[bot] accept of {cid} refused: {r.status_code} {r.text[:90]}",
                  flush=True)
        else:
            r = self._post(f"/api/challenge/{cid}/decline", data={"reason": reason}, timeout=10)
            print(f"[bot] declined {cid}: {reason}"
                  if r.ok else f"[bot] decline of {cid} failed: {r.status_code}", flush=True)

    # --- seeking opponents ------------------------------------------------
    def online_bots(self, limit: int = 300) -> list[dict]:
        """Bots currently online, as ndjson. The API allows up to 512."""
        import json

        r = self._get("/api/bot/online", params={"nb": limit}, stream=True, timeout=20)
        bots = []
        for line in r.iter_lines():
            if line:
                bots.append(json.loads(line))
        return bots

    def _in_range(self, bots: list[dict], perf: str,
                  rating_window: int, ceiling: int) -> list[tuple[str, int]]:
        """Opponents worth asking, by the rating for the clock actually being offered."""
        (mine, provisional), now = self.ratings.get(perf, (1500, True)), time.time()
        if provisional:
            # No measurement at this speed yet, but maybe one at another: the same
            # bot, the same search. Centring the window on it finds opponents of the
            # right strength from the first game, instead of only those under the
            # ceiling (the first blitz session would otherwise open against bots far
            # weaker than its 1855 rapid).
            measured = [r for p, (r, prov) in self.ratings.items() if p != perf and not prov
                        and p in ("bullet", "blitz", "rapid", "classical")]
            if measured:
                mine, provisional = max(measured), False
        candidates = []
        for bot in bots:
            if bot.get("id") == self.me or now < self.cooldown.get(bot.get("id"), 0):
                continue                             # ourselves, or one that just refused
            rating = bot.get("perfs", {}).get(perf, {}).get("rating")
            if not rating:
                continue                             # never played this speed
            if provisional:
                # A provisional rating is not a measurement and must not steer the
                # search. One loss to a 2793 opponent put this account at 2513 after
                # a single game; centring a window on that finds no opponents at all
                # under the cap, and the bot stops playing exactly when it most
                # needs games. While provisional: anyone at or below the ceiling.
                if rating <= ceiling:
                    candidates.append((bot["id"], rating))
            elif abs(rating - mine) <= rating_window:
                candidates.append((bot["id"], rating))
        random.shuffle(candidates)
        return candidates

    def challenge_someone(self, clock: tuple[int, int] | None = None,
                          rating_window: int = 400, ceiling: int = 1800) -> bool:
        """Offer one clock to online bots of comparable strength. True if one was sent.

        Opponents far stronger are skipped: losing 50 games to a 2700 bot says nothing
        that one game would not.
        """
        clock = clock or SEEK_CLOCKS[0]
        perf = perf_of(*clock)
        try:
            bots = self.online_bots()
        except requests.RequestException as exc:
            print(f"[bot] could not list bots: {type(exc).__name__}", flush=True)
            return False

        candidates = self._in_range(bots, perf, rating_window, ceiling)
        if not candidates:
            return False
        mine, provisional = self.ratings.get(perf, (1500, True))

        # Lichess caps bot-vs-bot games at 100 per bot per day and by evening most of the
        # pool has spent it. Asking the same few every 90 seconds is how eleven hours
        # produced 88 refusals, so a bot that says no is remembered and skipped, and each
        # cycle reaches further down the list. Bursting is not an option either: the
        # challenge endpoint is rate-limited, and a 429 stops everything.
        refused = 0
        for target, rating in candidates[:MAX_ASKS_PER_CYCLE]:
            r = self._post(f"/api/challenge/{target}", timeout=10, data={
                "rated": "true", "clock.limit": clock[0], "clock.increment": clock[1],
                "color": "random", "variant": "standard",
            })
            if r.ok:
                print(f"[bot] challenged {target} ({perf} {rating}, mine "
                      f"{mine}{' provisional' if provisional else ''}) "
                      f"at {clock[0]//60}+{clock[1]}"
                      f"{f' (after {refused} unavailable)' if refused else ''}", flush=True)
                return True
            if r.status_code == 429:
                print("[bot] rate-limited by Lichess; pausing this cycle", flush=True)
                time.sleep(60)
                return False
            capped = "100 games" in r.text
            self.cooldown[target] = time.time() + (CAPPED_COOLDOWN_S if capped
                                                   else COOLDOWN_S)
            refused += 1
        print(f"[bot] {perf} {clock[0]//60}+{clock[1]}: {refused} refused, "
              f"{len(candidates)} in range", flush=True)
        return False

    def seek_any_clock(self) -> bool:
        """Try each clock, slowest first: more bots accept blitz than rapid."""
        for clock in getattr(self, "clocks", None) or SEEK_CLOCKS:
            if self.challenge_someone(clock):
                return True
        return False

    def _refresh_ratings(self) -> None:
        """Re-read our own ratings, one per speed, before picking opponents.

        They were read once at startup and move fast while provisional: thirteen hours
        into a run the log still said "mine 1270 provisional" while the account was at
        1461, so the opponent window was centred on a number hours out of date. One
        entry per speed, because the bot now offers rapid and blitz.
        """
        try:
            perfs = self.account().get("perfs", {})
        except requests.RequestException:
            return                                   # keep the previous values
        for perf, v in perfs.items():
            if v.get("rating"):
                self.ratings[perf] = (v["rating"], bool(v.get("prov", False)))

    def _seek_loop(self, every: int = 90) -> None:
        # Nothing restarts this thread, so it must never raise. One RemoteDisconnected
        # from Lichess killed it mid-run and the bot then sat for four hours challenging
        # no one -- with the process still up and the log still open, which looks exactly
        # like a bot that simply cannot find opponents.
        while True:
            try:
                if not self.busy.is_set() and not self.stopping.is_set():
                    self._refresh_ratings()
                    self.seek_any_clock()
            except Exception as exc:                 # noqa: BLE001 - staying alive wins
                print(f"[bot] seek failed: {type(exc).__name__}: {exc}", flush=True)
            # A decline arrives seconds after the challenge goes out, and sleeping the
            # full cycle on top of it wastes 90 seconds per refusal. `wake` cuts the
            # wait short; the timeout is what paces the loop when nothing happens.
            self.wake.wait(timeout=every)
            self.wake.clear()

    def request_stop(self, signum=None, frame=None) -> None:
        """SIGTERM / Ctrl+C: leave without forfeiting a game.

        Killing the process mid-game loses that game on time -- Lichess keeps the clock
        running for a bot that has gone. So with a game on the board a stop request only
        stops new games: no more challenges go out, incoming ones are declined, and the
        bot leaves when the game is over. With no game on, or on a second request, it
        leaves at once."""
        if self.stopping.is_set() or not self.busy.is_set():
            print("[bot] stopped", flush=True)
            raise SystemExit(0)
        self.stopping.set()
        print("[bot] stop requested: finishing the game in progress, then leaving "
              "(ask again to leave now and lose it)", flush=True)

    # --- playing ---------------------------------------------------------
    def play_game(self, game_id: str, attempts: int = 6) -> None:
        """Play one game, reconnecting to its stream if the network drops.

        Catching the error and returning is not enough: the game stays on the board at
        Lichess and the clock keeps running, so walking away loses it. Two games went
        exactly that way, both with more than 630 seconds left. Reconnecting is cheap and
        safe -- the stream re-sends `gameFull`, and the position is rebuilt from the move
        list every time anyway, so nothing is carried across the gap. The waits double
        (2, 4, 8... seconds), because a restart on Lichess's side can take a minute, and
        start again from 2 once a stream has lasted.
        """
        self.busy.set()
        print(f"[bot] game {game_id} started", flush=True)
        attempt = 0
        while attempt < attempts:
            opened = time.time()
            try:
                self._play_stream(game_id)
                return
            except requests.RequestException as exc:
                attempt = 1 if time.time() - opened > 60 else attempt + 1
                print(f"[bot] game {game_id}: {type(exc).__name__}, reconnecting "
                      f"({attempt}/{attempts})", flush=True)
                time.sleep(wait_after(exc, min(60, 2 ** attempt)))
        print(f"[bot] game {game_id} given up after {attempts} reconnects", flush=True)

    def _play_stream(self, game_id: str) -> None:
        import json

        stream = self._get(f"/api/bot/game/stream/{game_id}", stream=True, timeout=None)
        stream.raise_for_status()                         # an error page is not a game
        my_colour = None
        for line in stream.iter_lines():
            if not line:
                continue                                  # keep-alive newline
            event = json.loads(line)

            if event["type"] == "gameFull":
                my_colour = chess.WHITE if event["white"].get("id") == self.me else chess.BLACK
                state = event["state"]
            elif event["type"] == "gameState":
                state = event
            else:
                continue

            if state.get("status") != "started":
                print(f"[bot] game {game_id} finished: {state.get('status')}", flush=True)
                self.busy.clear()
                return

            board = chess.Board()
            for uci in state["moves"].split():
                board.push(chess.Move.from_uci(uci))
            if board.turn != my_colour or board.is_game_over():
                continue

            clock_ms = state.get("wtime" if my_colour == chess.WHITE else "btime")
            t = time.time()
            move = self.pick(board, clock_ms)
            reply = self._post(f"/api/bot/game/{game_id}/move/{move}", timeout=10)
            print(f"[bot] {game_id} move {board.fullmove_number}: {move} "
                  f"({time.time()-t:.1f}s, clock {clock_ms/1000:.0f}s)"
                  f"{'' if reply.ok else ' REJECTED: ' + reply.text[:80]}", flush=True)
            if reply.status_code == 429 or reply.status_code >= 500:
                # The move did not land and no event will say so: waiting for one loses
                # the game on time. Reconnecting rebuilds the position and moves again.
                reply.raise_for_status()

        # A game that ended has returned above, so this one is still on the board.
        raise requests.ConnectionError("the stream closed before the game ended")

    # --- main loop -------------------------------------------------------
    def run(self, seek: bool = False) -> None:
        import json

        account = self.account()
        self.me = account["id"]
        for perf, v in account.get("perfs", {}).items():
            if v.get("rating"):
                self.ratings[perf] = (v["rating"],
                                      bool(v.get("prov", True)) or not v.get("games"))
        title = account.get("title", "")
        print(f"[bot] logged in as {account['username']} (title: {title or 'none'})", flush=True)
        if title != "BOT":
            sys.exit("This account is not a BOT account. Upgrade it first:\n"
                     "  curl -d '' https://lichess.org/api/bot/account/upgrade "
                     '-H "Authorization: Bearer $LICHESS_TOKEN"')

        print(f"[bot] waiting for challenges at {API}/@/{account['username']}", flush=True)
        # Restarting mid-game is safe -- the event stream re-sends gameStart and the game
        # resumes on its own clock -- but the seek thread runs its first cycle before that
        # event arrives, and challenged somebody while a game was on the board. Since
        # play_game blocks this loop, that second game would have sat unplayed until the
        # first ended, and lost on time. So ask Lichess what is already in progress.
        try:
            playing = self._get("/api/account/playing", timeout=10).json().get("nowPlaying")
        except (requests.RequestException, ValueError):
            playing = None
        if playing:
            self.busy.set()                      # play_game clears it when the game ends
            print(f"[bot] {len(playing)} game(s) already in progress", flush=True)
        if seek:
            clocks = ", ".join(f"{c[0]//60}+{c[1]}" for c in self.clocks)
            print(f"[bot] also challenging online bots every 90s (rated, {clocks})",
                  flush=True)
            threading.Thread(target=self._seek_loop, daemon=True).start()
        # The event stream is a long-lived HTTP connection and Lichess (or the local
        # network, or a sleeping laptop) will drop it eventually. Exiting on that would
        # end an overnight run at the first hiccup, so it reconnects instead.
        while True:
            wait = 5
            try:
                stream = self._get("/api/stream/event", stream=True, timeout=None)
                stream.raise_for_status()            # an error page has no events in it
                for line in stream.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    kind = event["type"]
                    if kind == "challenge":
                        self.handle_challenge(event["challenge"])
                    elif kind == "gameStart":
                        try:
                            self.play_game(event["game"]["id"])
                        except requests.RequestException as exc:
                            print(f"[bot] game {event['game']['id']} dropped: "
                                  f"{type(exc).__name__}", flush=True)
                        finally:
                            self.busy.clear()        # or the bot never seeks again
                        if self.stopping.is_set():
                            print("[bot] game over, stopping as asked", flush=True)
                            return
                    elif kind in ("challengeDeclined", "challengeCanceled"):
                        # Without this the log shows a challenge going out and then
                        # nothing, which looks identical to the bot being broken.
                        c = event.get("challenge", {})
                        who = (c.get("destUser") or {}).get("id", "?")
                        why = (c.get("declineReason")
                               or kind.replace("challenge", "").lower())
                        print(f"[bot] {who} did not play: {why}", flush=True)
                        # The POST succeeded, so the seek loop believes it found a game
                        # and would sleep out the cycle. Mark the refusal and go again.
                        self.cooldown[who] = time.time() + COOLDOWN_S
                        self.wake.set()
                print("[bot] event stream closed by Lichess; reconnecting", flush=True)
            except requests.RequestException as exc:
                wait = wait_after(exc, wait)
                print(f"[bot] event stream dropped ({type(exc).__name__}); "
                      f"reconnecting in {wait}s", flush=True)
            time.sleep(wait)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/chess_best.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--leaf_ckpt", default=None,
                    help="score the nodes below the root with this network; --ckpt keeps the root")
    ap.add_argument("--sims", type=int, default=None,
                    help="play src/mcts.py with this many simulations instead of alpha-beta")
    ap.add_argument("--c_puct", type=float, default=0.3, help="MCTS exploration")
    ap.add_argument("--tau", type=float, default=0.05, help="MCTS prior temperature")
    ap.add_argument("--clocks", default=None,
                    help='clocks to offer, slowest first, e.g. "5+3,3+2"; also limits what '
                         "is accepted to their speed categories (default: 10+3, 5+3, 3+2, "
                         "and any clock of 3 minutes or more)")
    ap.add_argument("--seek", action="store_true",
                    help="also challenge online bots, instead of only waiting")
    ap.add_argument("--check", action="store_true",
                    help="verify the token and account, then exit without playing")
    args = ap.parse_args()

    if args.check:                                   # no checkpoint needed for this
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {_token()}"
        r = session.get(f"{API}/api/account", timeout=10)
        if not r.ok:
            sys.exit(f"Lichess rejected the token: HTTP {r.status_code} {r.text[:120]}")
        me = r.json()
        print(f"username : {me['username']}")
        print(f"title    : {me.get('title') or 'none (not a BOT account yet)'}")
        print(f"games     : {sum(v.get('games', 0) for v in me.get('perfs', {}).values())}")
        scopes = r.headers.get("X-OAuth-Scopes", "unknown")
        print(f"scopes   : {scopes}")
        return

    bot = LichessBot(args.ckpt, args.device, args.depth, args.leaf_ckpt, args.sims,
                     args.c_puct, args.tau,
                     parse_clocks(args.clocks) if args.clocks else None)
    signal.signal(signal.SIGTERM, bot.request_stop)     # what `pkill` sends
    signal.signal(signal.SIGINT, bot.request_stop)      # Ctrl+C
    bot.run(seek=args.seek)


if __name__ == "__main__":
    main()

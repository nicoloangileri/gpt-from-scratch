"""Challenge filtering, tested without touching the network or a token."""

import chess
import pytest

from src.lichess_bot import MIN_INITIAL_SECONDS, should_accept


def challenge(variant="standard", kind="clock", limit=300, increment=2):
    c = {"id": "abc123", "variant": {"key": variant}}
    c["timeControl"] = {"type": kind} if limit is None else {
        "type": kind, "limit": limit, "increment": increment}
    return c


def test_accepts_a_sensible_rapid_game():
    assert should_accept(challenge(limit=300)) == (True, "")


def test_declines_bullet_because_search_cannot_move_that_fast():
    ok, reason = should_accept(challenge(limit=60))
    assert (ok, reason) == (False, "tooFast")


def test_accepts_exactly_at_the_boundary():
    assert should_accept(challenge(limit=MIN_INITIAL_SECONDS))[0] is True
    assert should_accept(challenge(limit=MIN_INITIAL_SECONDS - 1))[0] is False


@pytest.mark.parametrize("variant", ["chess960", "atomic", "horde", "crazyhouse"])
def test_declines_variants_the_model_never_saw(variant):
    assert should_accept(challenge(variant=variant)) == (False, "variant")


def test_declines_correspondence_and_unlimited():
    assert should_accept(challenge(kind="correspondence", limit=None))[1] == "timeControl"
    assert should_accept(challenge(kind="unlimited", limit=None))[1] == "timeControl"


def test_variant_is_checked_before_the_clock():
    """A fast Chess960 challenge is declined as a variant, not as too fast."""
    assert should_accept(challenge(variant="chess960", limit=30)) == (False, "variant")


def test_token_comes_from_the_environment(monkeypatch):
    from src import lichess_bot
    monkeypatch.setenv("LICHESS_TOKEN", "  abc123  ")
    assert lichess_bot._token() == "abc123"


def test_empty_export_is_treated_as_missing(monkeypatch, tmp_path):
    from src import lichess_bot
    monkeypatch.setenv("LICHESS_TOKEN", "   ")
    monkeypatch.setattr(lichess_bot, "TOKEN_FILE", tmp_path / "absent")
    with pytest.raises(SystemExit) as e:
        lichess_bot._token()
    assert "No token" in str(e.value)


def test_token_file_is_used_and_must_be_private(monkeypatch, tmp_path):
    from src import lichess_bot
    monkeypatch.delenv("LICHESS_TOKEN", raising=False)
    f = tmp_path / "token"
    f.write_text("lip_secret\n")
    monkeypatch.setattr(lichess_bot, "TOKEN_FILE", f)

    f.chmod(0o644)
    with pytest.raises(SystemExit) as e:
        lichess_bot._token()
    assert "readable by others" in str(e.value)

    f.chmod(0o600)
    assert lichess_bot._token() == "lip_secret"


def test_our_own_outgoing_challenge_is_ignored():
    from src.lichess_bot import is_incoming
    mine = {"id": "abc", "challenger": {"id": "imbotterthanyou"}}
    theirs = {"id": "abc", "challenger": {"id": "maia5"}}
    assert not is_incoming(mine, "imbotterthanyou")
    assert is_incoming(theirs, "imbotterthanyou")
    assert is_incoming({"id": "abc"}, "imbotterthanyou")      # no challenger field: treat as incoming

def _bare_bot():
    """A bot with no network, no model and no token: only the fields the loops use."""
    import threading
    from src.lichess_bot import LichessBot
    bot = LichessBot.__new__(LichessBot)
    bot.busy = threading.Event()
    bot.wake = threading.Event()
    bot.me = "imbotterthanyou"
    bot.ratings = {"rapid": (1461, True)}
    bot.cooldown = {}
    bot.stopping = threading.Event()
    return bot


def test_seek_loop_survives_a_dropped_connection(monkeypatch):
    """One RemoteDisconnected used to kill the thread and stop the bot for hours.

    The process stayed up and the log stayed open, so nothing looked wrong: the bot
    simply never challenged anyone again. The loop must swallow anything Lichess
    throws at it and come back on the next cycle.
    """
    import requests
    from src import lichess_bot

    bot = _bare_bot()
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise requests.ConnectionError("Remote end closed connection")
        if len(calls) == 3:
            raise KeyboardInterrupt              # ends the otherwise infinite loop

    bot.seek_any_clock = flaky
    bot._refresh_ratings = lambda: None
    monkeypatch.setattr(lichess_bot.time, "sleep", lambda _: None)

    with pytest.raises(KeyboardInterrupt):       # not an Exception, so it gets through
        bot._seek_loop(every=0)
    assert len(calls) == 3                       # it kept going after the failure


def test_ratings_are_refreshed_before_choosing_an_opponent():
    bot = _bare_bot()
    bot.account = lambda: {"perfs": {
        "rapid": {"rating": 1520, "games": 30},           # no "prov" key: settled
        "blitz": {"rating": 1400, "prov": True, "games": 2},
        "puzzle": {"rating": 1600},
    }}
    bot._refresh_ratings()
    assert bot.ratings["rapid"] == (1520, False)
    assert bot.ratings["blitz"] == (1400, True)


def test_a_failed_refresh_keeps_the_last_known_ratings():
    import requests
    bot = _bare_bot()
    bot.ratings = {"rapid": (1461, False)}

    def down():
        raise requests.ConnectionError("down")

    bot.account = down
    bot._refresh_ratings()
    assert bot.ratings == {"rapid": (1461, False)}


@pytest.mark.parametrize("clock,expected", [
    ((600, 3), "rapid"),        # 10+3, what the bot played its first games at
    ((300, 3), "blitz"),        # 5+3  -- 300 + 120 = 420 < 480
    ((180, 2), "blitz"),
    ((60, 0), "bullet"),
    ((1800, 20), "classical"),
])
def test_perf_of_matches_lichess_speed_categories(clock, expected):
    """The rating compared must belong to the clock being offered.

    Comparing a blitz rating while offering a rapid game is how a 1270 provisional
    account challenged an opponent rated 2793 at the speed it was actually offering.
    """
    from src.lichess_bot import perf_of
    assert perf_of(*clock) == expected


def _bots(*pairs, perf="rapid"):
    return [{"id": i, "perfs": {perf: {"rating": r}}} for i, r in pairs]


def test_a_bot_that_refuses_is_not_asked_again_this_cycle():
    """Eleven hours of asking the same few bots produced 88 refusals and no game."""
    from src.lichess_bot import COOLDOWN_S
    bot = _bare_bot()
    asked = []

    class Reply:
        ok, status_code = False, 400

        def __init__(self, text):
            self.text = text

    def post(path, **kw):
        who = path.rsplit("/", 1)[-1]
        asked.append(who)
        # Lichess says why: one has spent its 100 bot games today, the other is simply
        # not accepting. Only the first deserves a cooldown measured in hours.
        return Reply(f'{{"error":"{who} played 100 games today"}}' if who == "pawnrobot"
                     else '{"error":"challenge declined"}')

    bot._post = post
    bot.online_bots = lambda: _bots(("pawnrobot", 1300), ("anti-bot", 1500))
    assert bot.challenge_someone((600, 3)) is False
    assert sorted(asked) == ["anti-bot", "pawnrobot"]

    # Both are now on cooldown, the capped one for much longer than the other.
    assert bot.challenge_someone((600, 3)) is False
    assert len(asked) == 2                            # no second round of refusals
    assert bot.cooldown["pawnrobot"] > bot.cooldown["anti-bot"] + COOLDOWN_S


def test_seek_falls_back_to_a_faster_clock():
    """Nobody takes 10+3 at 3am; more of the pool will take 5+3."""
    bot = _bare_bot()
    bot.ratings = {"rapid": (1461, True), "blitz": (1461, True)}
    offered = []

    class Reply:
        ok, status_code, text = True, 200, "{}"

    def post(path, **kw):
        offered.append(int(kw["data"]["clock.limit"]))
        return Reply()

    # Only blitz-rated bots are online, so the rapid pass finds nobody to ask.
    bot._post = post
    bot.online_bots = lambda: _bots(("worstfish", 1500), perf="blitz")
    assert bot.seek_any_clock() is True
    assert offered == [300]                            # rapid skipped, 5+3 sent


def test_the_seek_loop_stops_waiting_when_a_challenge_is_refused(monkeypatch):
    """A decline arrives seconds after the challenge, not 90 seconds later.

    The POST that sent the challenge succeeded, so the loop thinks it found a game
    and settles in for the full cycle; meanwhile the opponent has already said no.
    """
    bot = _bare_bot()
    waited = []

    def wait(timeout=None):
        waited.append(timeout)
        return True

    bot.wake.wait = wait
    bot.seek_any_clock = lambda: True
    bot._refresh_ratings = lambda: None
    monkeypatch.setattr(bot.wake, "clear", lambda: (_ for _ in ()).throw(KeyboardInterrupt))

    with pytest.raises(KeyboardInterrupt):
        bot._seek_loop(every=90)
    assert waited == [90]          # the wait is interruptible, not a bare time.sleep


def test_no_challenge_goes_out_while_a_game_is_being_played(monkeypatch):
    """play_game blocks the event loop, so a second game would sit idle and flag."""
    from src import lichess_bot
    bot = _bare_bot()
    bot.busy.set()
    bot._refresh_ratings = lambda: None
    bot.seek_any_clock = lambda: pytest.fail("challenged somebody mid-game")
    monkeypatch.setattr(bot.wake, "clear", lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    monkeypatch.setattr(lichess_bot.time, "sleep", lambda _: None)

    with pytest.raises(KeyboardInterrupt):
        bot._seek_loop(every=0)


def test_a_dropped_game_is_reconnected_not_abandoned(monkeypatch):
    """Two rated games were lost on time this way, each with 630+ seconds left.

    Returning on a network error leaves the game running at Lichess with our clock
    ticking. The only correct move is to reconnect to the stream.
    """
    import requests
    from src import lichess_bot

    bot = _bare_bot()
    tries = []

    def stream(game_id):
        tries.append(game_id)
        if len(tries) < 3:
            raise requests.ConnectTimeout("connection timed out")
        # third attempt: the stream comes back and the game plays out

    bot._play_stream = stream
    monkeypatch.setattr(lichess_bot.time, "sleep", lambda _: None)
    bot.play_game("uVc5lAFA")
    assert tries == ["uVc5lAFA"] * 3


def test_reconnecting_gives_up_eventually(monkeypatch):
    """Not forever, though: a game that cannot be reached is lost anyway."""
    import requests
    from src import lichess_bot

    bot = _bare_bot()
    tries = []

    def always_down(game_id):
        tries.append(game_id)
        raise requests.ConnectionError("down")

    bot._play_stream = always_down
    monkeypatch.setattr(lichess_bot.time, "sleep", lambda _: None)
    bot.play_game("uVc5lAFA", attempts=4)
    assert len(tries) == 4


class _FakeStream:
    """What /api/bot/game/stream returns: one JSON event per line, or an error page."""

    def __init__(self, events, status_code=200):
        self.events, self.status_code = events, status_code

    def raise_for_status(self):
        import requests
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def iter_lines(self):
        import json
        for event in self.events:
            yield json.dumps(event).encode()


def test_the_bot_moves_only_on_its_own_turn():
    """The game loop itself had no test: the suite stayed green with the turn check
    inverted, i.e. a bot that tries to move for its opponent and never for itself.

    Here the bot is black. The stream echoes every move, its own included, so it sees
    a position after each ply and must answer only when white has just moved.
    """
    bot = _bare_bot()
    clock = {"wtime": 600_000, "btime": 600_000}
    events = [
        {"type": "gameFull", "white": {"id": "someone"}, "black": {"id": "imbotterthanyou"},
         "state": {"type": "gameState", "moves": "", "status": "started", **clock}},
        {"type": "gameState", "moves": "e2e4", "status": "started", **clock},
        {"type": "gameState", "moves": "e2e4 e7e5", "status": "started", **clock},
        {"type": "gameState", "moves": "e2e4 e7e5 g1f3", "status": "started", **clock},
        {"type": "gameState", "moves": "e2e4 e7e5 g1f3 b8c6", "status": "resign", **clock},
    ]
    bot._get = lambda path, **kw: _FakeStream(events)

    asked, posted = [], []

    class Reply:
        ok, text, status_code = True, "", 200

    def pick(board, clock_ms):
        asked.append(board.turn)
        return {1: "e7e5", 3: "b8c6"}[len(board.move_stack)]

    bot.pick = pick
    bot._post = lambda path, **kw: posted.append(path.rsplit("/", 1)[-1]) or Reply()

    bot._play_stream("g1")
    assert asked == [chess.BLACK, chess.BLACK]        # asked twice, both times as black
    assert posted == ["e7e5", "b8c6"]


def _one_move_game(monkeypatch, streams, statuses=()):
    """The bot is white and plays 1.e4 on `streams`, opened one after the other; the move
    is answered with `statuses`, then 200. -> streams opened, moves sent, waits."""
    import requests
    from src import lichess_bot
    bot = _bare_bot()
    streams, statuses = list(streams), list(statuses)
    opened, sent, waits = [], [], []

    class Reply:
        text = "Bad Gateway"

        def __init__(self, status_code):
            self.status_code, self.ok = status_code, status_code < 400

        def raise_for_status(self):
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    monkeypatch.setattr(lichess_bot.time, "sleep", waits.append)
    bot._get = lambda path, **kw: opened.append(path) or streams.pop(0)
    bot._post = lambda path, **kw: (sent.append(path.rsplit("/", 1)[-1])
                                    or Reply(statuses.pop(0) if statuses else 200))
    bot.pick = lambda board, clock_ms: "e2e4"
    bot.play_game("g1")
    return len(opened), sent, waits


_CLOCK = {"wtime": 600_000, "btime": 600_000}
_OUR_TURN = {"type": "gameFull", "white": {"id": "imbotterthanyou"}, "black": {"id": "someone"},
             "state": {"type": "gameState", "moves": "", "status": "started", **_CLOCK}}
_RESIGNED = {"type": "gameState", "moves": "e2e4", "status": "resign", **_CLOCK}


def test_an_error_page_instead_of_the_game_is_retried(monkeypatch):
    """A 502 page is not JSON: parsing it raised out of the main loop and ended the bot,
    with the game still on the board."""
    streams = [_FakeStream([], 502), _FakeStream([], 502), _FakeStream([_OUR_TURN, _RESIGNED])]
    opened, sent, waits = _one_move_game(monkeypatch, streams)
    assert opened == 3 and sent == ["e2e4"]
    assert waits == [2, 4]                               # each wait twice the one before


def test_a_stream_that_closes_in_mid_game_is_reopened(monkeypatch):
    """A clean close raises nothing, so it used to look like the end of the game."""
    streams = [_FakeStream([_OUR_TURN]), _FakeStream([_OUR_TURN, _RESIGNED])]
    opened, sent, _ = _one_move_game(monkeypatch, streams)
    assert opened == 2 and sent == ["e2e4", "e2e4"]


def test_a_move_the_server_did_not_take_is_sent_again(monkeypatch):
    """No event follows a move that never landed: the bot waited for one until its clock
    ran out. After a 429 it waits the minute Lichess asks for."""
    def two_streams():
        return [_FakeStream([_OUR_TURN]), _FakeStream([_OUR_TURN, _RESIGNED])]
    opened, sent, waits = _one_move_game(monkeypatch, two_streams(), statuses=[502])
    assert opened == 2 and sent == ["e2e4", "e2e4"] and waits == [2]
    assert _one_move_game(monkeypatch, two_streams(), statuses=[429])[2] == [60]


def test_the_waits_start_again_once_a_stream_has_lasted(monkeypatch):
    """A drop twenty minutes into a game is a new one: a long wait would only burn clock."""
    import requests
    from src import lichess_bot
    bot = _bare_bot()
    now, waits = [0.0], []
    lasted = [0, 0, 1200, 0]                  # seconds each stream stays up before it drops

    def stream(game_id):
        if lasted:
            now[0] += lasted.pop(0)
            raise requests.ConnectionError("dropped")

    bot._play_stream = stream
    monkeypatch.setattr(lichess_bot.time, "time", lambda: now[0])
    monkeypatch.setattr(lichess_bot.time, "sleep", waits.append)
    bot.play_game("g1")
    assert waits == [2, 4, 2, 4]


def test_a_refused_move_does_not_reopen_the_stream(monkeypatch):
    """400 is Lichess saying no (not our turn, game over): asking again changes nothing."""
    opened, sent, waits = _one_move_game(
        monkeypatch, [_FakeStream([_OUR_TURN, _RESIGNED])], statuses=[400])
    assert opened == 1 and sent == ["e2e4"] and waits == []


def test_an_error_on_the_event_stream_does_not_end_the_bot(monkeypatch):
    """{"error": "Too many requests"} has no "type": reading it as an event was a KeyError."""
    from src import lichess_bot
    bot = _bare_bot()
    bot.account = lambda: {"id": bot.me, "username": "imbotterthanyou", "title": "BOT"}
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            raise KeyboardInterrupt

    class Playing:
        def json(self):
            return {"nowPlaying": []}

    streams = [_FakeStream([{"error": "Too many requests"}], 429), _FakeStream([], 502)]
    monkeypatch.setattr(lichess_bot.time, "sleep", sleep)
    bot._get = lambda path, **kw: Playing() if path.endswith("playing") else streams.pop(0)
    with pytest.raises(KeyboardInterrupt):
        bot.run(seek=False)
    assert waits == [60, 5]


def test_a_stop_with_no_game_on_leaves_at_once():
    bot = _bare_bot()
    with pytest.raises(SystemExit):
        bot.request_stop()


def test_a_stop_during_a_game_lets_it_finish_and_takes_no_new_one(monkeypatch):
    """`pkill` used to kill the bot mid-game, and Lichess kept the clock running: a
    lost game. A stop with a game on now only stops new games."""
    from src import lichess_bot
    bot = _bare_bot()
    bot.busy.set()
    bot.request_stop()                                   # no exit: a game is on
    assert bot.stopping.is_set()

    posted = []

    class Reply:
        ok, text, status_code = True, "", 200

    bot._post = lambda path, **kw: posted.append((path, kw.get("data"))) or Reply()
    bot.handle_challenge(challenge() | {"id": "c1", "challenger": {"id": "someone"},
                                        "destUser": {"id": bot.me}})
    assert posted == [("/api/challenge/c1/decline", {"reason": "later"})]

    bot.busy.clear()                                     # even between games: no seeking
    bot._refresh_ratings = lambda: None
    bot.seek_any_clock = lambda: pytest.fail("challenged somebody while stopping")
    monkeypatch.setattr(bot.wake, "clear", lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        bot._seek_loop(every=0)

    bot.busy.set()
    with pytest.raises(SystemExit):                      # asked twice: leave now
        bot.request_stop()


def test_after_a_stop_the_bot_leaves_when_the_game_ends(monkeypatch):
    from src import lichess_bot
    # if it kept going, it would reconnect to the stream forever: fail instead of hang
    monkeypatch.setattr(lichess_bot.time, "sleep", lambda _: pytest.fail("kept running"))
    bot = _bare_bot()
    bot.account = lambda: {"id": bot.me, "username": "imbotterthanyou", "title": "BOT"}
    played, handled = [], []
    events = [{"type": "gameStart", "game": {"id": "g1"}},
              {"type": "challenge", "challenge": {"id": "later-one"}}]

    class Playing:
        def json(self):
            return {"nowPlaying": []}

    bot._get = lambda path, **kw: Playing() if path.endswith("playing") else _FakeStream(events)

    def play(game_id):
        played.append(game_id)
        bot.stopping.set()                               # the stop arrives mid-game

    bot.play_game = play
    bot.handle_challenge = handled.append
    bot.run(seek=False)                                  # returns instead of looping
    assert played == ["g1"] and handled == []


def _bot_with_two_networks(depth=2):
    from tests.test_fast_eval import CENTRES, tiny_model
    bot = _bare_bot()
    bot.model, bot.centres = tiny_model(10), CENTRES
    bot.leaf_model, bot.leaf_centres = tiny_model(11), CENTRES
    bot.device, bot.depth = "cpu", depth
    return bot


def test_pick_gives_the_leaf_network_to_the_search(monkeypatch):
    """--leaf_ckpt must reach the search: a bot that silently dropped it would play the
    root network's own leaves, the configuration results/33 replaced."""
    import chess
    from src import lichess_bot
    bot = _bot_with_two_networks()
    seen = {}
    real = lichess_bot.Searcher

    class Spy(real):
        def __init__(self, *a, **k):
            seen.update(k)
            super().__init__(*a, **k)

    monkeypatch.setattr(lichess_bot, "Searcher", Spy)
    move = bot.pick(chess.Board(), 300_000)
    assert seen["leaf_model"] is bot.leaf_model and seen["leaf_centres"] is bot.leaf_centres
    assert chess.Move.from_uci(move) in chess.Board().legal_moves
    assert move == real(bot.model, bot.centres, "cpu", shared=True, leaf_model=bot.leaf_model,
                        leaf_centres=bot.leaf_centres).best_move(chess.Board(), 2)


def test_short_clock_plays_the_root_network_alone(monkeypatch):
    """Below 30 seconds the bot plays the bare root network: no search to pay for."""
    import chess
    from src import lichess_bot
    from src.puzzles_eval import best_move
    bot = _bot_with_two_networks()

    def no_search(*a, **k):
        raise AssertionError("searched on a short clock")

    monkeypatch.setattr(lichess_bot, "Searcher", no_search)
    assert bot.pick(chess.Board(), 29_000) == best_move(
        bot.model, bot.centres, chess.Board(), "cpu", shared=True)


def test_sims_plays_the_tree_search_with_both_networks(monkeypatch):
    """--sims must reach the tree search, with the leaf network and the chosen c; a bot
    that fell back to alpha-beta would play the configuration results/39 replaced."""
    import chess
    from src import lichess_bot
    from src.mcts import MCTS
    bot = _bot_with_two_networks()
    bot.sims, bot.c_puct, bot.tau = 12, 0.3, 0.05
    seen = {}

    class Spy(MCTS):
        def __init__(self, *a, **k):
            seen.update(k, args=a)
            super().__init__(*a, **k)

    def no_alpha_beta(*a, **k):
        raise AssertionError("alpha-beta with --sims")

    monkeypatch.setattr(lichess_bot, "MCTS", Spy)
    monkeypatch.setattr(lichess_bot, "Searcher", no_alpha_beta)
    move = bot.pick(chess.Board(), 300_000)
    assert seen["leaf_model"] is bot.leaf_model and seen["leaf_centres"] is bot.leaf_centres
    assert seen["args"][3:] == (12, 0.3, 0.05)
    assert move == MCTS(bot.model, bot.centres, "cpu", 12, 0.3, 0.05, leaf_model=bot.leaf_model,
                        leaf_centres=bot.leaf_centres).best_move(chess.Board())


def test_sims_on_a_short_clock_is_still_the_bare_network(monkeypatch):
    import chess
    from src import lichess_bot
    from src.puzzles_eval import best_move
    bot = _bot_with_two_networks()
    bot.sims = 12

    def no_search(*a, **k):
        raise AssertionError("searched on a short clock")

    monkeypatch.setattr(lichess_bot, "MCTS", no_search)
    assert bot.pick(chess.Board(), 29_000) == best_move(
        bot.model, bot.centres, chess.Board(), "cpu", shared=True)


def test_sims_are_halved_when_the_clock_gets_short(monkeypatch):
    """Under 90 s the tree search runs half its simulations; under 30 s, none."""
    import chess
    from src import lichess_bot
    from src.mcts import MCTS
    bot = _bot_with_two_networks()
    bot.sims, bot.c_puct, bot.tau = 12, 0.3, 0.05
    used = []

    class Spy(MCTS):
        def __init__(self, *a, **k):
            used.append(a[3])
            super().__init__(*a, **k)

    monkeypatch.setattr(lichess_bot, "MCTS", Spy)
    bot.pick(chess.Board(), 90_000)
    bot.pick(chess.Board(), 89_999)
    bot.pick(chess.Board(), None)                     # no clock: the full search
    assert used == [12, 6, 12]


@pytest.mark.parametrize("full", [128, 512])
def test_the_large_searches_only_with_three_minutes_left(monkeypatch, full):
    """results/46 and 53: 128, or 512 on a GPU, when the clock allows; below 180 s the bot
    of results/43-44."""
    import chess
    from src import lichess_bot
    from src.mcts import MCTS
    bot = _bot_with_two_networks()
    bot.sims, bot.c_puct, bot.tau = full, 0.3, 0.05
    used = []

    class Spy(MCTS):
        def __init__(self, *a, **k):
            used.append(a[3])
            super().__init__(*a, **k)

    monkeypatch.setattr(lichess_bot, "MCTS", Spy)
    for ms in (180_000, 179_999, 90_000, 89_999, None):
        bot.pick(chess.Board(), ms)
    assert used == [full, 64, 64, 32, full]


def test_clocks_are_parsed_as_minutes_plus_increment():
    from src.lichess_bot import parse_clocks
    assert parse_clocks("5+3, 3+2") == [(300, 3), (180, 2)]
    assert parse_clocks("0.5+0") == [(30, 0)]


def test_a_blitz_session_declines_every_other_speed():
    """One rapid game would put a rapid result in the blitz sample."""
    speeds = {"blitz"}
    assert should_accept(challenge(limit=300, increment=3), speeds) == (True, "")
    assert should_accept(challenge(limit=180, increment=2), speeds) == (True, "")
    assert should_accept(challenge(limit=600, increment=3), speeds) == (False, "tooSlow")
    assert should_accept(challenge(limit=600), speeds) == (False, "tooSlow")
    assert should_accept(challenge(limit=600, increment=3)) == (True, "")   # no speeds: as before


def test_the_bot_offers_only_its_own_clocks():
    """With --clocks the rapid clock is never offered, even with rapid bots online."""
    bot = _bare_bot()
    bot.clocks, bot.speeds = [(300, 3), (180, 2)], {"blitz"}
    bot.ratings = {"rapid": (1855, False)}
    offered = []

    class Reply:
        ok, status_code, text = True, 200, "{}"

    def post(path, **kw):
        offered.append((int(kw["data"]["clock.limit"]), int(kw["data"]["clock.increment"])))
        return Reply()

    bot._post = post
    bot.online_bots = lambda: (_bots(("slowbot", 1850)) +
                               _bots(("fastbot", 1850), perf="blitz"))
    assert bot.seek_any_clock() is True
    assert offered == [(300, 3)]


def test_a_new_speed_is_centred_on_a_rating_measured_at_another():
    """No blitz games yet: the window centres on the measured rapid rating, so the
    first blitz opponents are of the bot's strength, not only those under the ceiling."""
    bot = _bare_bot()
    bot.ratings = {"rapid": (1855, False)}            # blitz: never played
    bots = _bots(("weak", 1300), ("near", 1900), ("strong", 2400), perf="blitz")
    assert [b for b, _ in bot._in_range(bots, "blitz", 400, 1800)] == ["near"]

    bot.ratings = {"rapid": (1855, True)}             # nothing measured anywhere
    assert sorted(b for b, _ in bot._in_range(bots, "blitz", 400, 1800)) == ["weak"]


def test_clocks_reach_the_bot_from_its_arguments(monkeypatch):
    from src import lichess_bot
    monkeypatch.setattr(lichess_bot, "_token", lambda: "x")
    monkeypatch.setattr(lichess_bot, "load_model", lambda *a: (None, None, None))
    bot = lichess_bot.LichessBot("a.pt", clocks=lichess_bot.parse_clocks("5+3,3+2"))
    assert bot.clocks == [(300, 3), (180, 2)] and bot.speeds == {"blitz"}
    bot = lichess_bot.LichessBot("a.pt")
    assert bot.clocks == lichess_bot.SEEK_CLOCKS and bot.speeds is None

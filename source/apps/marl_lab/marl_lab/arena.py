"""Animated Game Arena for MARL Lab.

Renders a self-contained SVG/HTML scene for the Live Training tab.  Every
displayed value — joint action, action names, rewards, exploration flags,
state transition and Q-cell updates — is taken verbatim from a real
``LiveRun`` record produced by ``env.step`` + ``agent.update``.  Nothing is
fabricated: the visual outcome key is derived from the recorded joint action
and cross-checked against the official payoff matrix.

The scene plays a fixed CSS timeline per round:

    0.0 – 1.4 s   DECIDE   — characters think, actions still hidden
    1.4 – 2.4 s   REVEAL   — both action badges pop simultaneously
    2.4 – 4.3 s   OUTCOME  — scene animation for the real joint action
    4.3 – 5.4 s   LEARN    — rewards, welfare, state transition, Q update

Because the whole document is re-rendered for every new record, each round's
animation restarts from the decision phase — a true replay of what the agents
actually did, never a prerecorded loop.
"""
from __future__ import annotations

from typing import Any

from src.game_theory.payoff_matrices import GAMES as PAYOFF_GAMES

from .config import GAMES, STATE_LABELS

TIMELINE_S = 5.4

# Phase windows as fractions of TIMELINE_S used for the HUD phase labels.
PHASE_WINDOWS = [("DECIDE", 0.00, 0.26), ("REVEAL", 0.26, 0.44),
                 ("OUTCOME", 0.44, 0.80), ("LEARN", 0.80, 1.0)]

SCENES = {
    "prisoners_dilemma": "_scene_pd",
    "hawk_dove": "_scene_hd",
    "stag_hunt": "_scene_sh",
}


# ---------------------------------------------------------------------------
# Ground-truth helpers (used by the UI and by tests)
# ---------------------------------------------------------------------------


def matrix_for(game: str) -> dict[str, Any]:
    """Official payoff matrix for a canonical game key."""
    return PAYOFF_GAMES[GAMES[game]["matrix_key"]]


def action_names(game: str) -> tuple[list[str], list[str]]:
    m = matrix_for(game)
    return list(m["player1_actions"]), list(m["player2_actions"])


def outcome_key(game: str, action_1: int, action_2: int) -> str:
    """Visual outcome key for a joint action, e.g. ``hawk_dove``.

    Derived from the *recorded* action indices and the official action names —
    ``(agent1 action)_(agent2 action)`` lower-cased.  For Prisoner's Dilemma
    this yields ``cooperate_cooperate``, ``cooperate_defect``,
    ``defect_cooperate`` or ``defect_defect``.
    """
    names1, names2 = action_names(game)
    return f"{names1[int(action_1)].lower()}_{names2[int(action_2)].lower()}"


def expected_payoffs(game: str, action_1: int, action_2: int) -> tuple[float, float]:
    """(r1, r2) the environment must return for this joint action."""
    p1, p2 = matrix_for(game)["payoffs"][int(action_1)][int(action_2)]
    return float(p1), float(p2)


def outcome_payoffs(game: str, key: str) -> tuple[float, float] | None:
    """Reverse lookup: payoffs for an outcome key, or None if unknown."""
    names1, names2 = action_names(game)
    for a1, n1 in enumerate(names1):
        for a2, n2 in enumerate(names2):
            if outcome_key(game, a1, a2) == key:
                return expected_payoffs(game, a1, a2)
    return None


# ---------------------------------------------------------------------------
# View model
# ---------------------------------------------------------------------------


def arena_view(engine: Any, *, tick: int = 0) -> dict[str, Any]:
    """Build the render model for the arena from a LiveRun.

    ``idle`` is True until the first real round record exists; the scene then
    shows the characters waiting rather than inventing an outcome.
    """
    rec = engine.last_record
    eps1, eps2 = engine.epsilon_now()
    view = {
        "game": engine.game,
        "idle": rec is None,
        "tick": int(tick),
        "progress": {
            "episode": min(engine.current_episode + 1, engine.n_episodes),
            "completed": engine.completed_episodes,
            "n_episodes": engine.n_episodes,
            "round": engine.round_in_episode,
            "n_rounds": engine.n_rounds,
            "finished": engine.finished,
        },
        "epsilon": (float(eps1), float(eps2)),
        "state": int(engine.state),
        "record": None,
        "outcome": None,
    }
    if rec is not None:
        view["record"] = rec
        view["outcome"] = outcome_key(engine.game, rec["action_1"], rec["action_2"])
        view["state"] = int(rec.get("next_state", engine.state))
    return view


def decision_explanation(view: dict[str, Any]) -> list[str]:
    """Factual, line-by-line explanation of the last recorded round.

    Uses only fields actually stored on the LiveRun record.  Exploration mode
    is reported only when the RNG wrapper verified it; otherwise 'not recorded'.
    """
    rec = view.get("record")
    if rec is None:
        return ["No round has been played yet — press Step round or Play."]
    names1, names2 = action_names(view["game"])
    lines = [
        f"State s{rec['state']} ({STATE_LABELS.get(rec['state'], '?')}) — both "
        "agents chose simultaneously (ε-greedy, independent Q-tables).",
    ]
    for num, akey, nkey, expl_key in (
        (1, "action_1", "action_name_1", "exploratory_1"),
        (2, "action_2", "action_name_2", "exploratory_2"),
    ):
        a = int(rec[akey])
        names = names1 if num == 1 else names2
        aname = rec.get(nkey) or names[a]
        expl = rec.get(expl_key)
        mode = {True: "EXPLORE (random draw < ε)",
                False: "GREEDY/EXPLOIT (argmax Q, tie-broken)"}.get(
            expl, "selection mode not recorded")
        lines.append(f"Agent {num} selected **{aname}** — {mode}.")
    lines.append(
        f"Environment returned r₁={rec['reward_1']:.0f}, "
        f"r₂={rec['reward_2']:.0f} "
        f"(welfare {rec['reward_1'] + rec['reward_2']:.0f}) for joint action "
        f"({rec['action_name_1']}, {rec['action_name_2']})."
    )
    lines.append(
        f"Q-update: s{rec['state']} → s{rec.get('next_state', '?')} · "
        f"Q₁(s,a) {_fmt(rec.get('q_before_1'))} → {_fmt(rec.get('q_after_1'))} · "
        f"Q₂(s,a) {_fmt(rec.get('q_before_2'))} → {_fmt(rec.get('q_after_2'))}."
    )
    return lines


# ---------------------------------------------------------------------------
# Shared CSS
# ---------------------------------------------------------------------------

_CSS = """
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:#0b0f1a}
body{font-family:'Segoe UI',Arial,sans-serif;color:#e8ecf4}
.wrap{max-width:1060px;margin:0 auto;padding:10px 12px 14px}
.hud{display:flex;align-items:center;gap:14px;flex-wrap:wrap;
     padding:8px 12px;background:#101728;border:1px solid #22304f;
     border-radius:10px 10px 0 0;font-size:12px}
.live{display:flex;align-items:center;gap:7px;font-weight:700;letter-spacing:.12em;
      color:#7fd1a8;font-size:11px}
.live i{width:9px;height:9px;border-radius:50%;background:#37d67a;
        animation:blink 1.1s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
.hud .sep{color:#3a4a6b}
.plabs{margin-left:auto;display:flex;gap:6px}
.plab{padding:2px 8px;border-radius:20px;border:1px solid #2a3a5f;color:#5f6f92;
      font-size:10px;letter-spacing:.08em;opacity:.15}
svg.scene{display:block;width:100%;height:auto;background:#0b0f1a}
.dock{display:flex;flex-direction:column;gap:8px;padding:10px 12px;
      background:#0d1322;border:1px solid #22304f;border-top:none;
      border-radius:0 0 10px 10px}
.chips{display:flex;gap:12px;flex-wrap:wrap}
.chip{display:flex;align-items:center;gap:9px;background:#141b2e;
      border:1px solid #2a3a5f;border-radius:10px;padding:6px 12px;
      opacity:0;transform:translateY(8px);
      animation:badgein .55s cubic-bezier(.2,1.5,.4,1) 1.55s forwards}
@keyframes badgein{to{opacity:1;transform:none}}
.chip .dot{width:10px;height:10px;border-radius:50%;flex:none}
.chip .who{font-size:10px;color:#8fa0c0;letter-spacing:.09em}
.chip .act{font-size:17px;font-weight:700;line-height:1.1}
.chip .mode{font-size:9.5px;color:#6f7f9f;letter-spacing:.06em}
.rbar{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
.rwd{padding:5px 14px;border-radius:9px;font-weight:700;font-size:15px;
     opacity:0;transform:scale(.6);
     animation:rwdin .5s cubic-bezier(.2,1.6,.4,1) 4.32s forwards}
@keyframes rwdin{to{opacity:1;transform:none}}
.rwd.a1{background:#123a63;color:#9fd0ff;border:1px solid #2f6ea8}
.rwd.a2{background:#4a2f10;color:#ffd9a0;border:1px solid #a8742f}
.rwd.welfare{background:#123a24;color:#9fe8bb;border:1px solid #2f8a55}
.learn{opacity:0;text-align:center;font-size:12px;color:#9fb0d0;
       animation:learnin .6s ease 4.55s forwards}
@keyframes learnin{to{opacity:1}}
.hint{opacity:1;text-align:center;font-size:12.5px;color:#8fa0c0;padding:6px 0}
.bob{animation:bob 2.6s ease-in-out infinite}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-4px)}}
.think{opacity:0;animation:think 5.4s linear forwards}
@keyframes think{0%{opacity:0;transform:translateY(8px) scale(.5)}
 7%{opacity:1;transform:none}32%{opacity:1}38%,100%{opacity:0}}
.prop{opacity:0}
.prop-in{opacity:0;animation:propin .5s ease 2.75s forwards}
@keyframes propin{to{opacity:1}}
"""


def _phase_keyframes() -> str:
    out = []
    for i, (_name, a, b) in enumerate(PHASE_WINDOWS):
        out.append(
            f"@keyframes phw{i}{{0%{{opacity:.14}}{a * 100 + 2:.0f}%{{opacity:1}}"
            f"{b * 100 - 2:.0f}%{{opacity:1}}{b * 100:.0f}%{{opacity:.14}}"
            f"100%{{opacity:.14}}}}"
        )
        out.append(f".plab{i}{{animation:phw{i} {TIMELINE_S}s linear forwards}}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Character builders (plain SVG groups, fully stylable by scene CSS)
# ---------------------------------------------------------------------------


def _prisoner(cls: str, num: str, side: int = 1) -> str:
    """Front-facing prisoner in orange jumpsuit; origin = feet centre.

    ``side`` flips the outcome props to the side facing the table centre.
    """
    px = 46 * side
    return f"""
    <g class="actor {cls}" transform="translate(0,0)">
      <ellipse cx="0" cy="2" rx="36" ry="8" fill="rgba(0,0,0,.35)"/>
      <g class="bob">
        <rect x="-17" y="-48" width="14" height="48" rx="6" fill="#b85f1f"/>
        <rect x="3"  y="-48" width="14" height="48" rx="6" fill="#b85f1f"/>
        <rect x="-28" y="-108" width="56" height="64" rx="15" fill="#e8862e"/>
        <rect x="-42" y="-102" width="13" height="46" rx="6" fill="#d97a2c"
              transform="rotate(10 -35 -100)"/>
        <rect x="29"  y="-102" width="13" height="46" rx="6" fill="#d97a2c"
              transform="rotate(-10 35 -100)"/>
        <circle cx="0" cy="-126" r="22" fill="#f2c89b"/>
        <path d="M-22 -132 a22 22 0 0 1 44 0 l0 -6 a22 16 0 0 0 -44 0 z"
              fill="#4a3423"/>
        <circle cx="-8" cy="-128" r="3" fill="#241a10"/>
        <circle cx="8"  cy="-128" r="3" fill="#241a10"/>
        <path class="mouth" d="M-7 -114 q7 5 14 0" stroke="#7a4a2a"
              stroke-width="2.5" fill="none" stroke-linecap="round"/>
        <rect x="-15" y="-94" width="30" height="17" rx="3" fill="#f4f6fa"/>
        <text x="0" y="-81" text-anchor="middle" font-size="11"
              font-weight="700" fill="#334">{num}</text>
      </g>
      <!-- hidden-until-outcome props -->
      <g class="prop prop-silent" transform="translate({px},-150)">
        <rect x="-30" y="-20" width="60" height="30" rx="12"
              fill="#e8ecf4" stroke="#9aa6bd"/>
        <text x="0" y="2" text-anchor="middle" font-size="15"
              fill="#334">…</text>
      </g>
      <g class="prop prop-confess" transform="translate({px},-150)">
        <rect x="-34" y="-22" width="68" height="34" rx="10"
              fill="#fff" stroke="#c33" stroke-width="2"/>
        <text x="0" y="3" text-anchor="middle" font-size="11"
              font-weight="700" fill="#a11">I DID IT!</text>
      </g>
    </g>"""


def _think_bubble() -> str:
    # Outer <g> owns the position attribute; inner .think owns the CSS
    # animation (a CSS transform would otherwise override the attribute).
    return """
      <g transform="translate(0,-168)">
      <g class="think">
        <ellipse rx="26" ry="20" fill="#e8ecf4"/>
        <circle cx="-8" cy="-4" r="3.4" fill="#334"/>
        <circle cx="0"  cy="-4" r="3.4" fill="#334"/>
        <circle cx="8"  cy="-4" r="3.4" fill="#334"/>
        <path d="M-6 8 q6 6 12 0" stroke="#334" stroke-width="2.4"
              fill="none" stroke-linecap="round"/>
      </g>
      </g>"""


def _hawk(flip: bool = False) -> str:
    # NOTE: CSS transform animations override the transform *attribute*, so the
    # mirroring lives on a dedicated inner <g class="mir">, never on .bird.
    f = ' transform="scale(-1,1)"' if flip else ""
    return f"""
    <g class="bird">
      <g class="mir"{f}>
      <ellipse class="shadow" cx="0" cy="0" rx="30" ry="6" fill="rgba(0,0,0,.3)"/>
      <g class="bob">
        <path d="M-30 -34 L-58 -44 L-52 -30 L-60 -24 L-34 -22 Z"
              fill="#4a3220"/>
        <ellipse cx="0" cy="-30" rx="34" ry="21" fill="#6b4a2f"
                 transform="rotate(-8 0 -30)"/>
        <path class="wing" d="M-6 -44 q-22 6 -26 26 q14 6 30 -4 z"
              fill="#7d5a3a"/>
        <path class="wingline" d="M-10 -38 q-14 8 -16 20"
              stroke="#54371f" stroke-width="2" fill="none"/>
        <circle cx="26" cy="-46" r="15" fill="#8a6238"/>
        <path d="M39 -50 l16 5 -16 6 z" fill="#f4b942"/>
        <path d="M40 -45 l10 2 -10 3 z" fill="#d98f22"/>
        <circle cx="30" cy="-49" r="3.4" fill="#14100c"/>
        <circle cx="31" cy="-50" r="1.1" fill="#fff"/>
        <path d="M-4 -12 v10 M8 -12 v10" stroke="#e8c33c" stroke-width="3"
              stroke-linecap="round"/>
        <path d="M-4 22 l-8 6 M-4 22 l0 8 M-4 22 l8 6 M8 22 l-8 6 M8 22 l0 8 M8 22 l8 6"
              stroke="#e8c33c" stroke-width="2.4" stroke-linecap="round"/>
      </g>
      </g>
    </g>"""


def _dove(flip: bool = False) -> str:
    f = ' transform="scale(-1,1)"' if flip else ""
    return f"""
    <g class="bird">
      <g class="mir"{f}>
      <ellipse class="shadow" cx="0" cy="0" rx="26" ry="6" fill="rgba(0,0,0,.3)"/>
      <g class="bob">
        <path d="M-24 -26 L-40 -32 L-36 -22 L-44 -18 L-26 -16 Z"
              fill="#8d97a8"/>
        <ellipse cx="0" cy="-26" rx="30" ry="23" fill="#b9c0cc"
                 transform="rotate(-6 0 -26)"/>
        <ellipse cx="-4" cy="-22" rx="16" ry="11" fill="#dfe4ec"
                 transform="rotate(-10 -4 -22)"/>
        <path class="wing" d="M-4 -40 q-20 4 -24 22 q12 8 26 -2 z"
              fill="#9aa3b2"/>
        <circle cx="22" cy="-42" r="13" fill="#cfd6e0"/>
        <path d="M33 -45 l10 3 -10 4 z" fill="#e8a04a"/>
        <circle cx="26" cy="-45" r="3" fill="#1c2430"/>
        <circle cx="27" cy="-46" r="1" fill="#fff"/>
        <path d="M-2 -8 v8 M7 -8 v8" stroke="#d8a24a" stroke-width="2.4"
              stroke-linecap="round"/>
      </g>
      </g>
    </g>"""


def _hunter(cls: str, flip: bool = False) -> str:
    # Mirroring goes on .mir (see _hawk note): .bob carries the idle animation.
    f = ' transform="scale(-1,1)"' if flip else ""
    return f"""
    <g class="actor {cls}">
      <ellipse cx="0" cy="2" rx="34" ry="8" fill="rgba(0,0,0,.35)"/>
      <g class="mir"{f}>
      <g class="bob">
        <rect x="-15" y="-52" width="13" height="52" rx="5" fill="#3a3f4a"/>
        <rect x="2"  y="-52" width="13" height="52" rx="5" fill="#3a3f4a"/>
        <rect x="-27" y="-116" width="54" height="68" rx="13" fill="#3f6b3a"/>
        <rect x="-26" y="-70" width="52" height="10" fill="#2e4f2b"/>
        <rect x="-41" y="-110" width="12" height="44" rx="6" fill="#356030"
              transform="rotate(9 -35 -108)"/>
        <rect x="29"  y="-110" width="12" height="44" rx="6" fill="#356030"
              transform="rotate(-9 35 -108)"/>
        <circle cx="0" cy="-134" r="20" fill="#e8b98a"/>
        <path d="M-20 -140 a20 20 0 0 1 40 0 l0 -5 a20 15 0 0 0 -40 0 z"
              fill="#5a3d22"/>
        <ellipse cx="0" cy="-152" rx="26" ry="7" fill="#6b4a2a"/>
        <path d="M-17 -152 a17 15 0 0 1 34 0 z" fill="#7d5a34"/>
        <circle cx="-7" cy="-136" r="2.8" fill="#241a10"/>
        <circle cx="7"  cy="-136" r="2.8" fill="#241a10"/>
        <path d="M-6 -124 q6 4 12 0" stroke="#7a4a2a" stroke-width="2.2"
              fill="none" stroke-linecap="round"/>
      </g>
      </g>
    </g>"""


def _stag() -> str:
    return """
    <g class="animal stag">
      <ellipse cx="0" cy="2" rx="58" ry="9" fill="rgba(0,0,0,.35)"/>
      <g class="stagbody">
        <rect x="-40" y="-58" width="11" height="58" rx="4" fill="#5f3d22"/>
        <rect x="-18" y="-58" width="11" height="58" rx="4" fill="#5f3d22"/>
        <rect x="14"  y="-58" width="11" height="58" rx="4" fill="#5f3d22"/>
        <rect x="34"  y="-58" width="11" height="58" rx="4" fill="#5f3d22"/>
        <ellipse cx="0" cy="-76" rx="52" ry="32" fill="#7a5230"/>
        <path d="M40 -92 q26 -18 34 -44" stroke="#7a5230"
              stroke-width="15" fill="none" stroke-linecap="round"/>
        <circle cx="76" cy="-140" r="15" fill="#7a5230"/>
        <path d="M70 -152 q-12 -18 -26 -20 M76 -154 q4 -20 14 -26 M78 -150 q16 -12 26 -12"
              stroke="#d8c49a" stroke-width="4" fill="none" stroke-linecap="round"/>
        <circle cx="80" cy="-143" r="2.8" fill="#14100c"/>
        <circle cx="70" cy="-134" r="4" fill="#3a2412"/>
        <path d="M88 -132 q8 2 10 -2" stroke="#3a2412" stroke-width="2"
              fill="none"/>
        <path d="M-50 -84 q-12 4 -14 14" stroke="#d8c49a" stroke-width="5"
              fill="none" stroke-linecap="round"/>
      </g>
    </g>"""


def _hare() -> str:
    return """
    <g class="animal hare">
      <ellipse cx="0" cy="2" rx="26" ry="6" fill="rgba(0,0,0,.35)"/>
      <g class="harebody">
        <rect x="-14" y="-22" width="7" height="22" rx="3" fill="#7d6c58"/>
        <rect x="8"  y="-22" width="7" height="22" rx="3" fill="#7d6c58"/>
        <ellipse cx="0" cy="-30" rx="26" ry="18" fill="#9a8a76"/>
        <circle cx="20" cy="-44" r="11" fill="#a89884"/>
        <ellipse cx="16" cy="-62" rx="4.5" ry="15" fill="#a89884"
                 transform="rotate(-8 16 -62)"/>
        <ellipse cx="24" cy="-62" rx="4.5" ry="15" fill="#9a8a76"
                 transform="rotate(8 24 -62)"/>
        <circle cx="23" cy="-46" r="2.4" fill="#14100c"/>
        <path d="M29 -42 q5 1 6 -2" stroke="#5a4a3a" stroke-width="1.8"
              fill="none"/>
        <circle cx="-16" cy="-34" r="4" fill="#8a7a66"/>
      </g>
    </g>"""


# ---------------------------------------------------------------------------
# Scene 1 — Prisoner's Dilemma
# ---------------------------------------------------------------------------


def _scene_pd(view: dict[str, Any]) -> str:
    rec = view.get("record") or {}
    out = view.get("outcome") or ""
    a1, a2 = rec.get("action_1"), rec.get("action_2")

    # Each prisoner's prop facing the table centre: side=+1 for Agent 1
    # (left cell), side=-1 for Agent 2 (right cell).
    will1 = "will-silent" if a1 == 0 else ("will-confess" if a1 == 1 else "")
    will2 = "will-silent" if a2 == 0 else ("will-confess" if a2 == 1 else "")

    outcls = f" out-{out}" if out else ""
    idle_cls = " idle" if view.get("idle") else ""

    return f"""
<svg class="scene pd{outcls}{idle_cls}" viewBox="0 0 960 540">
  <defs>
    <linearGradient id="pdwall" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#26314e"/><stop offset="1" stop-color="#131a2c"/>
    </linearGradient>
    <linearGradient id="pdcone" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#ffe9b0" stop-opacity=".5"/>
      <stop offset="1" stop-color="#ffe9b0" stop-opacity="0"/>
    </linearGradient>
    <radialGradient id="pdlamp" cx=".5" cy="0" r=".9">
      <stop offset="0" stop-color="#fff3cf" stop-opacity=".9"/>
      <stop offset="1" stop-color="#fff3cf" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="960" height="540" fill="url(#pdwall)"/>
  <rect y="430" width="960" height="110" fill="#0e1524"/>
  <rect y="424" width="960" height="8" fill="#1d2942"/>

  <!-- overhead lamp -->
  <line x1="480" y1="0" x2="480" y2="86" stroke="#0a0e18" stroke-width="5"/>
  <path d="M448 86 h64 l-10 26 h-44 z" fill="#2c3a5c"/>
  <ellipse cx="480" cy="114" rx="26" ry="8" fill="#ffe9b0" opacity=".95"/>
  <polygon points="430,116 530,116 620,430 340,430" fill="url(#pdcone)"/>
  <ellipse class="lampglow" cx="480" cy="400" rx="130" ry="46"
           fill="url(#pdlamp)" opacity=".35"/>

  <!-- cell 1 (Agent 1) -->
  <g>
    <rect x="60" y="120" width="310" height="330" rx="10"
          fill="#182038" stroke="#33456e" stroke-width="2"/>
    <rect x="86" y="146" width="258" height="250" rx="6" fill="#0d1424"/>
    <g stroke="#42557f" stroke-width="7">
      <line x1="120" y1="146" x2="120" y2="396"/>
      <line x1="160" y1="146" x2="160" y2="396"/>
      <line x1="200" y1="146" x2="200" y2="396"/>
      <line x1="240" y1="146" x2="240" y2="396"/>
      <line x1="280" y1="146" x2="280" y2="396"/>
      <line x1="320" y1="146" x2="320" y2="396"/>
    </g>
    <rect x="150" y="120" width="90" height="26" rx="5" fill="#0a0f1c"/>
    <text x="195" y="139" text-anchor="middle" font-size="13"
          font-weight="700" fill="#7fd1a8">CELL 01</text>
    <rect x="120" y="420" width="150" height="30" rx="6" fill="#232f4d"/>
    <g transform="translate(215,430)">{_prisoner("p1 " + will1, "01", side=1)}
      {_think_bubble()}
    </g>
  </g>

  <!-- cell 2 (Agent 2) -->
  <g>
    <rect x="590" y="120" width="310" height="330" rx="10"
          fill="#182038" stroke="#33456e" stroke-width="2"/>
    <rect x="616" y="146" width="258" height="250" rx="6" fill="#0d1424"/>
    <g stroke="#42557f" stroke-width="7">
      <line x1="650" y1="146" x2="650" y2="396"/>
      <line x1="690" y1="146" x2="690" y2="396"/>
      <line x1="730" y1="146" x2="730" y2="396"/>
      <line x1="770" y1="146" x2="770" y2="396"/>
      <line x1="810" y1="146" x2="810" y2="396"/>
      <line x1="850" y1="146" x2="850" y2="396"/>
    </g>
    <rect x="680" y="120" width="90" height="26" rx="5" fill="#0a0f1c"/>
    <text x="725" y="139" text-anchor="middle" font-size="13"
          font-weight="700" fill="#ffd9a0">CELL 02</text>
    <rect x="650" y="420" width="150" height="30" rx="6" fill="#232f4d"/>
    <g transform="translate(745,430)">
      {_prisoner("p2 " + will2, "02", side=-1)}{_think_bubble()}
    </g>
  </g>

  <!-- interrogation table between cells -->
  <g>
    <ellipse cx="480" cy="452" rx="120" ry="14" fill="rgba(0,0,0,.4)"/>
    <rect x="392" y="392" width="176" height="16" rx="6" fill="#4a3626"/>
    <rect x="404" y="408" width="14" height="44" fill="#33261a"/>
    <rect x="542" y="408" width="14" height="44" fill="#33261a"/>
    <!-- folder that slides to the middle when someone confesses -->
    <g class="folder">
      <rect x="-26" y="-10" width="52" height="12" rx="3" fill="#d8c49a"/>
      <rect x="-26" y="-10" width="12" height="12" fill="#b39a6d"/>
    </g>
  </g>

  <!-- outcome captions inside the scene -->
  <g class="scene-caption">
    <text x="480" y="500" text-anchor="middle" font-size="15"
          fill="#c8d2e8" opacity="0"></text>
  </g>
</svg>"""


_PD_CSS = """
/* Prisoner's Dilemma scene dynamics */
svg.pd .actor{transform-box:fill-box;transform-origin:50% 100%}
svg.pd .prop{opacity:0}
svg.pd .will-silent .prop-silent{opacity:0;animation:propin .5s ease 2.8s forwards}
svg.pd .will-confess .prop-confess{opacity:0;animation:propin .5s ease 2.8s forwards}
svg.pd .folder{opacity:0;transform:translate(0,-14px)}
svg.pd.out-cooperate_defect .folder,
svg.pd.out-defect_cooperate .folder,
svg.pd.out-defect_defect .folder{
  animation:folderin .6s ease 3.1s forwards}
@keyframes folderin{to{opacity:1;transform:none}}
svg.pd.out-cooperate_defect .p2{animation:leanR .8s ease 3.0s both}
svg.pd.out-defect_cooperate .p1{animation:leanL .8s ease 3.0s both}
@keyframes leanR{0%{transform:rotate(0)}35%{transform:rotate(-7deg) translateX(6px)}100%{transform:rotate(0)}}
@keyframes leanL{0%{transform:rotate(0)}35%{transform:rotate(7deg) translateX(-6px)}100%{transform:rotate(0)}}
svg.pd.out-cooperate_cooperate .lampglow{animation:lampwarm 1.2s ease 3s both}
@keyframes lampwarm{to{opacity:.6}}
svg.pd.out-defect_defect .lampglow{animation:lampswing 1.6s ease-in-out 3s 2}
@keyframes lampswing{0%,100%{opacity:.35}50%{opacity:.15}}
svg.pd.idle .think{display:none}
"""


# ---------------------------------------------------------------------------
# Scene 2 — Hawk-Dove
# ---------------------------------------------------------------------------


def _bird_slot(view: dict[str, Any], which: int, x: int, y: int,
               flip: bool) -> str:
    """Render both species overlaid; CSS reveals only the chosen one.

    Structure: .slot > (.mystery "?" blob) + .sp.sp-hawk/.sp.sp-dove > .bird.
    The .sp wrapper owns the reveal fade; .bird owns outcome motion, so the
    two never fight over the same CSS property.
    """
    rec = view.get("record") or {}
    a = rec.get(f"action_{which}")
    chosen = "hawk" if a == 0 else ("dove" if a == 1 else "")
    pick = f"pick-{chosen}" if chosen else "pick-none"
    species = ""
    if a is not None:
        species = (
            f'<g class="sp sp-hawk">{_hawk(flip=flip)}</g>'
            f'<g class="sp sp-dove">{_dove(flip=flip)}</g>'
        )
    return f"""
    <g class="slot s{which} {pick}" transform="translate({x},{y})">
      <g class="mystery">
        <ellipse rx="30" ry="20" fill="#e8ecf4"/>
        <text y="7" text-anchor="middle" font-size="18" font-weight="700"
              fill="#334">?</text>
      </g>
      {species}
    </g>"""


def _scene_hd(view: dict[str, Any]) -> str:
    rec = view.get("record") or {}
    out = view.get("outcome") or ""
    outcls = f" out-{out}" if out else ""
    idle_cls = " idle" if view.get("idle") else ""
    return f"""
<svg class="scene hd{outcls}{idle_cls}" viewBox="0 0 960 540">
  <defs>
    <linearGradient id="hdsky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#6ea6dd"/><stop offset=".7" stop-color="#cfe0ec"/>
      <stop offset="1" stop-color="#f2e3b3"/>
    </linearGradient>
    <linearGradient id="hdgnd" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#caa46a"/><stop offset="1" stop-color="#8f6a3e"/>
    </linearGradient>
  </defs>
  <rect width="960" height="360" fill="url(#hdsky)"/>
  <rect y="330" width="960" height="210" fill="url(#hdgnd)"/>
  <circle cx="810" cy="86" r="42" fill="#ffd873"/>
  <circle cx="810" cy="86" r="58" fill="#ffd873" opacity=".18"/>
  <!-- distant hills + acacia -->
  <path d="M0 330 q160 -60 320 -10 q140 40 300 0 q120 -30 340 10 v220 h-960 z"
        fill="#b39a63" opacity=".55"/>
  <g transform="translate(120,318)">
    <path d="M-8 0 q4 -60 8 -120 l16 0 q4 60 8 120 z" fill="#5a3d22"/>
    <ellipse cx="0" cy="-128" rx="86" ry="20" fill="#4a6b35"/>
    <ellipse cx="-40" cy="-142" rx="52" ry="15" fill="#557a3d"/>
    <ellipse cx="42" cy="-140" rx="48" ry="14" fill="#557a3d"/>
  </g>
  <!-- grass tufts -->
  <g stroke="#7d5c33" stroke-width="3" stroke-linecap="round">
    <path d="M60 500 l4 -18 M68 500 l-2 -16 M76 500 l6 -14"/>
    <path d="M880 512 l4 -18 M888 512 l-2 -16 M896 512 l6 -14"/>
    <path d="M300 522 l4 -16 M308 522 l-2 -14"/>
  </g>

  <!-- shared food resource: carcass -->
  <g class="food" transform="translate(480,392)">
    <ellipse rx="52" ry="24" fill="#7a4e2c"/>
    <ellipse rx="40" ry="17" fill="#96683c"/>
    <path d="M-30 -8 q15 -10 30 0 q15 10 30 0" stroke="#c99a63"
          stroke-width="4" fill="none"/>
    <g stroke="#e8dcc0" stroke-width="7" stroke-linecap="round">
      <line x1="-58" y1="-14" x2="-86" y2="-26"/>
      <line x1="-56" y1="0"   x2="-88" y2="0"/>
      <line x1="58"  y1="-14" x2="86"  y2="-26"/>
      <line x1="56"  y1="0"   x2="88"  y2="0"/>
    </g>
    <circle cx="-20" cy="-14" r="3" fill="#3a2412"/>
    <circle cx="12"  cy="-10" r="3" fill="#3a2412"/>
  </g>
  <!-- conflict burst (hawk vs hawk) -->
  <g class="clash" transform="translate(480,360)">
    <path d="M0 -34 L8 -8 L34 0 L8 8 L0 34 L-8 8 L-34 0 L-8 -8 Z"
          fill="#ffd24a" stroke="#e08a1e" stroke-width="3"/>
    <path d="M0 -18 L4 -4 L18 0 L4 4 L0 18 L-4 4 L-18 0 L-4 -4 Z"
          fill="#fff3cf"/>
  </g>
  <!-- sharing sparkle (dove vs dove) -->
  <g class="sharep" transform="translate(480,340)">
    <circle r="10" fill="none" stroke="#ffe9a8" stroke-width="3"/>
    <path d="M0 -22 v44 M-22 0 h44" stroke="#ffe9a8" stroke-width="3"/>
  </g>

  {_bird_slot(view, 1, 235, 400, flip=False)}
  {_bird_slot(view, 2, 725, 400, flip=True)}
</svg>"""


_HD_CSS = """
/* Hawk-Dove scene dynamics */
svg.hd .sp{opacity:0}
svg.hd .slot.pick-hawk .sp-hawk,
svg.hd .slot.pick-dove .sp-dove{
  opacity:0;animation:sp-in .5s ease 1.6s forwards}
@keyframes sp-in{to{opacity:1}}
svg.hd .slot.pick-hawk .sp-dove,
svg.hd .slot.pick-dove .sp-hawk{display:none}
svg.hd .mystery{opacity:1;animation:think 5.4s linear forwards}
svg.hd.idle .mystery{animation:none;opacity:1}
svg.hd.idle .sp{display:none}
svg.hd .wing{transform-box:fill-box;transform-origin:center;
             animation:flap .55s ease-in-out infinite}
@keyframes flap{0%,100%{transform:rotate(0)}50%{transform:rotate(-14deg)}}
svg.hd .clash{opacity:0}
svg.hd .sharep{opacity:0}

/* outcome: hawk vs hawk — both lunge, clash burst */
svg.hd.out-hawk_hawk .s1 .bird{animation:lungeR 1.3s ease-in 2.5s both}
svg.hd.out-hawk_hawk .s2 .bird{animation:lungeL 1.3s ease-in 2.5s both}
svg.hd.out-hawk_hawk .clash{opacity:0;animation:clashin .45s ease 3.6s forwards,clashfade .8s ease 4.1s forwards}
@keyframes lungeR{0%{transform:translateX(0)}40%{transform:translateX(190px) scale(1.08)}70%{transform:translateX(160px)}100%{transform:translateX(175px)}}
@keyframes lungeL{0%{transform:translateX(0)}40%{transform:translateX(-190px) scale(1.08)}70%{transform:translateX(-160px)}100%{transform:translateX(-175px)}}
@keyframes clashin{from{opacity:0;transform:translate(480px,360px) scale(.2) rotate(0)}to{opacity:1;transform:translate(480px,360px) scale(1) rotate(20deg)}}
@keyframes clashfade{to{opacity:.25}}

/* outcome: hawk takes from dove */
svg.hd.out-hawk_dove .s1 .bird{animation:diveFood 1.5s ease-in 2.5s both}
svg.hd.out-hawk_dove .s2 .bird{animation:fleeR 1.6s ease-in 2.5s both}
svg.hd.out-hawk_dove .s2 .wing{animation:flap .16s ease-in-out infinite}
svg.hd.out-dove_hawk .s2 .bird{animation:diveFoodM 1.5s ease-in 2.5s both}
svg.hd.out-dove_hawk .s1 .bird{animation:fleeL 1.6s ease-in 2.5s both}
svg.hd.out-dove_hawk .s1 .wing{animation:flap .16s ease-in-out infinite}
@keyframes diveFood{0%{transform:translate(0,0) rotate(0)}45%{transform:translate(150px,-60px) rotate(-25deg)}100%{transform:translate(215px,10px) rotate(-10deg)}}
@keyframes diveFoodM{0%{transform:translate(0,0) rotate(0)}45%{transform:translate(-150px,-60px) rotate(25deg)}100%{transform:translate(-215px,10px) rotate(10deg)}}
@keyframes fleeR{0%{transform:translate(0,0)}30%{transform:translate(60px,-30px)}100%{transform:translate(300px,-10px)}}
@keyframes fleeL{0%{transform:translate(0,0)}30%{transform:translate(-60px,-30px)}100%{transform:translate(-300px,-10px)}}
svg.hd.out-hawk_dove .food,
svg.hd.out-dove_hawk .food{animation:foodeat .8s ease 3.4s both}
@keyframes foodeat{
  from{transform:translate(480px,392px) scale(1);opacity:1}
  to{transform:translate(480px,392px) scale(.82);opacity:.85}}

/* outcome: dove vs dove — share peacefully */
svg.hd.out-dove_dove .s1 .bird{animation:hopL 1.4s ease-in-out 2.5s both}
svg.hd.out-dove_dove .s2 .bird{animation:hopR 1.4s ease-in-out 2.5s both}
svg.hd.out-dove_dove .sharep{opacity:0;animation:sharein .5s ease 3.7s forwards}
@keyframes hopL{to{transform:translate(120px,-14px)}}
@keyframes hopR{to{transform:translate(-120px,-14px)}}
@keyframes sharein{to{opacity:1}}
svg.hd.idle .mystery{display:none}
"""


# ---------------------------------------------------------------------------
# Scene 3 — Stag Hunt
# ---------------------------------------------------------------------------


def _scene_sh(view: dict[str, Any]) -> str:
    rec = view.get("record") or {}
    out = view.get("outcome") or ""
    outcls = f" out-{out}" if out else ""
    idle_cls = " idle" if view.get("idle") else ""
    return f"""
<svg class="scene sh{outcls}{idle_cls}" viewBox="0 0 960 540">
  <defs>
    <linearGradient id="shbg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#0e2417"/><stop offset="1" stop-color="#1d3a24"/>
    </linearGradient>
    <linearGradient id="shgnd" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#33502f"/><stop offset="1" stop-color="#22371f"/>
    </linearGradient>
  </defs>
  <rect width="960" height="540" fill="url(#shbg)"/>
  <rect y="370" width="960" height="170" fill="url(#shgnd)"/>
  <!-- light rays -->
  <g opacity=".07" fill="#d8e8b0">
    <polygon points="300,0 380,0 240,540 160,540"/>
    <polygon points="560,0 620,0 540,540 470,540"/>
  </g>
  <!-- trees -->
  <g fill="#152b18">
    <rect x="40" y="180" width="34" height="220" rx="8"/>
    <circle cx="57" cy="160" r="70"/>
    <rect x="880" y="200" width="30" height="200" rx="8"/>
    <circle cx="895" cy="185" r="62"/>
    <rect x="700" y="150" width="22" height="160" rx="6"/>
    <circle cx="711" cy="140" r="48"/>
  </g>
  <g stroke="#3f5c33" stroke-width="3" stroke-linecap="round">
    <path d="M120 520 l4 -20 M128 520 l-3 -18 M700 524 l4 -18 M708 524 l-3 -16"/>
    <path d="M840 516 l4 -20 M848 516 l-3 -18"/>
  </g>

  <!-- prey -->
  <g transform="translate(470,412)">{_stag()}</g>
  <g transform="translate(620,434)">{_hare()}</g>

  <!-- hunters: .move carries outcome locomotion, .bob keeps the idle sway -->
  <g transform="translate(185,428)">
    <g class="move h1">{_hunter("h1")}{_think_bubble()}</g>
  </g>
  <g transform="translate(775,428)">
    <g class="move h2">{_hunter("h2")}{_think_bubble()}</g>
  </g>
</svg>"""


_SH_CSS = """
/* Stag Hunt scene dynamics */
svg.sh .animal{transition:none}
svg.sh .think{opacity:0;animation:think 5.4s linear forwards}
svg.sh .harebody{transform-box:fill-box;transform-origin:50% 100%}
svg.sh .stagbody{transform-box:fill-box;transform-origin:50% 100%}
svg.sh.idle .think{display:none}

/* stag_stag — both hunters close in on the stag */
svg.sh.out-stag_stag .move.h1{animation:shwalkR 1.5s ease-in-out 2.5s both}
svg.sh.out-stag_stag .move.h2{animation:shwalkL 1.5s ease-in-out 2.5s both}
svg.sh.out-stag_stag .stagbody{animation:stagdown 1s ease 3.7s both}
@keyframes shwalkR{to{transform:translateX(190px)}}
@keyframes shwalkL{to{transform:translateX(-190px)}}
@keyframes stagdown{0%{transform:rotate(0)}60%{transform:rotate(0) translateY(-6px)}100%{transform:rotate(64deg) translateY(18px)}}
svg.sh.out-stag_stag .stagbody{transform-origin:20% 90%}

/* stag_hare — A1 chases stag (fails), A2 catches hare */
svg.sh.out-stag_hare .move.h1{animation:shwalkR2 1.6s ease-in-out 2.5s both}
svg.sh.out-stag_hare .move.h2{animation:shwalkL2 1.6s ease-in-out 2.5s both}
svg.sh.out-stag_hare .stagbody{animation:stagflee 1.6s ease-in-out 2.6s both}
svg.sh.out-stag_hare .harebody{animation:harecatch 1s ease 3.9s both}
@keyframes shwalkR2{0%{transform:translateX(0)}100%{transform:translateX(200px)}}
@keyframes shwalkL2{0%{transform:translateX(0)}100%{transform:translateX(-160px)}}
@keyframes stagflee{0%,25%{transform:translateX(0)}100%{transform:translateX(230px) translateY(-30px) rotate(-8deg)}}
@keyframes harecatch{0%{transform:translateY(0) scale(1)}60%{transform:translateY(-26px) scale(.9)}100%{transform:translateY(-18px) scale(.85);opacity:.55}}

/* hare_stag — mirrored */
svg.sh.out-hare_stag .move.h1{animation:shwalkR3 1.6s ease-in-out 2.5s both}
svg.sh.out-hare_stag .move.h2{animation:shwalkL3 1.6s ease-in-out 2.5s both}
svg.sh.out-hare_stag .harebody{animation:harecatch2 1s ease 3.9s both}
svg.sh.out-hare_stag .stagbody{animation:stagflee2 1.6s ease-in-out 2.6s both}
@keyframes shwalkR3{0%{transform:translateX(0)}100%{transform:translateX(330px)}}
@keyframes shwalkL3{0%{transform:translateX(0)}100%{transform:translateX(-200px)}}
@keyframes harecatch2{0%{transform:translateY(0) scale(1)}60%{transform:translateY(-26px) scale(.9)}100%{transform:translateY(-18px) scale(.85);opacity:.55}}
@keyframes stagflee2{0%,25%{transform:translateX(0)}100%{transform:translateX(-230px) translateY(-30px) rotate(8deg)}}

/* hare_hare — both converge on the hare */
svg.sh.out-hare_hare .move.h1{animation:shwalkR4 1.4s ease-in-out 2.5s both}
svg.sh.out-hare_hare .move.h2{animation:shwalkL4 1.4s ease-in-out 2.5s both}
svg.sh.out-hare_hare .harebody{animation:harecatch3 .9s ease 3.8s both}
@keyframes shwalkR4{to{transform:translateX(280px)}}
@keyframes shwalkL4{to{transform:translateX(-280px)}}
@keyframes harecatch3{0%{transform:translateY(0) scale(1)}60%{transform:translateY(-30px) scale(.85)}100%{transform:translateY(-20px) scale(.8);opacity:.5}}
"""


_SCENE_CSS = {"prisoners_dilemma": _PD_CSS, "hawk_dove": _HD_CSS,
              "stag_hunt": _SH_CSS}


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------


def _fmt(x: Any, digits: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if v != v:  # NaN
        return "—"
    return f"{v:.{digits}f}"


def _hud(view: dict[str, Any]) -> str:
    prog = view["progress"]
    e1, e2 = view["epsilon"]
    ep = prog["episode"] if not prog["finished"] else prog["n_episodes"]
    rd = prog["round"] if not prog["finished"] else prog["n_rounds"]
    labs = "".join(
        f'<span class="plab plab{i}">{name}</span>'
        for i, (name, _a, _b) in enumerate(PHASE_WINDOWS)
    )
    return f"""
  <div class="hud">
    <span class="live"><i></i>GAME ARENA — LIVE INTERACTION</span>
    <span class="sep">|</span>
    <span>EP {ep}/{prog['n_episodes']} · ROUND {rd}/{prog['n_rounds']}</span>
    <span class="sep">|</span>
    <span>ε = ({e1:.3f}, {e2:.3f})</span>
    <span class="plabs">{labs}</span>
  </div>"""


def _dock(view: dict[str, Any]) -> str:
    rec = view.get("record")
    if rec is None:
        return """
  <div class="dock"><div class="hint">
    Press <b>Step round</b> or <b>Play</b> — every action, reward, state
    transition and Q-value shown here comes from the live Q-learning agents.
  </div></div>"""

    names1, names2 = action_names(view["game"])
    chips = []
    for num, nkey, akey, ekey, color in (
        (1, "action_name_1", "action_1", "exploratory_1", "#4C9BE8"),
        (2, "action_name_2", "action_2", "exploratory_2", "#F2A65A"),
    ):
        a = int(rec[akey])
        aname = rec.get(nkey) or (names1 if num == 1 else names2)[a]
        expl = rec.get(ekey)
        mode = {True: "EXPLORE", False: "GREEDY", None: "—"}[expl]
        chips.append(f"""
    <div class="chip" style="animation-delay:{1.55 + num * 0.08:.2f}s">
      <span class="dot" style="background:{color}"></span>
      <span><span class="who">AGENT {num}</span><br>
      <span class="act">{aname}</span></span>
      <span class="mode">{mode}</span>
    </div>""")

    r1, r2 = float(rec["reward_1"]), float(rec["reward_2"])
    w = r1 + r2
    s_from = int(rec["state"])
    s_to = rec.get("next_state")
    transition = (
        f"s{s_from} → s{s_to}" if s_to is not None else f"s{s_from}"
    )
    qbits = []
    for num in (1, 2):
        qb = rec.get(f"q_before_{num}")
        qa = rec.get(f"q_after_{num}")
        if qb is not None and qa is not None:
            qbits.append(
                f"Q{num}(s{s_from}) {_fmt(qb)} → {_fmt(qa)}"
            )
    qstr = " · ".join(qbits)

    return f"""
  <div class="dock">
    <div class="chips">{"".join(chips)}</div>
    <div class="rbar">
      <div class="rwd a1">A1 {r1:+.0f}</div>
      <div class="rwd a2">A2 {r2:+.0f}</div>
      <div class="rwd welfare">WELFARE {w:+.0f}</div>
    </div>
    <div class="learn">
      {transition} · episode {rec['episode']} round {rec['round']}
      {(' · ' + qstr) if qstr else ''}
    </div>
  </div>"""


def render_arena(view: dict[str, Any]) -> str:
    """Full HTML document for st.components.v1.html."""
    game = view["game"]
    builder = globals()[SCENES[game]]
    scene = builder(view)
    css = _CSS + _SCENE_CSS[game] + _phase_keyframes()
    return f"""<!doctype html><html><head><meta charset="utf-8">
<style>{css}</style></head><body>
<div class="wrap" data-tick="{view['tick']}">
{_hud(view)}
{scene}
{_dock(view)}
</div></body></html>"""

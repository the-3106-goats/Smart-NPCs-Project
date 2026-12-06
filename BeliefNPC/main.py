"""Dual-pane interactive CLI for Belief-Driven NPCs."""
# Run: python -m BeliefNPC.main worlds/hollowPine.json --no-llm
from __future__ import annotations

import argparse
import os
import sys
import difflib
from pathlib import Path

from rich.console import Console, Group
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from BeliefNPC.gossip import propagateGossip
from BeliefNPC.llm import TemplateFormatter, create_default_formatter
from BeliefNPC.session import GameSession, TurnRecord


def _load_dotenv(dotenv_path: str | Path = ".env") -> None:
    """Populate os.environ from a local .env file without overriding existing vars."""
    path = Path(dotenv_path)
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _build_dialogue_panel(session: GameSession, last_record: TurnRecord | None) -> Panel:
    loc = session.current_location
    exits = ", ".join(
        f"{conn.locationID} ({conn.name})" for conn in session.connected_locations()
    ) or "None"
    npcs_here = session.npcs_here()
    npc_summary = ", ".join(
        f"{npc.npcId} [{npc.name}]" for npc in npcs_here
    ) or "Nobody here"

    lines: list[Text] = []
    header = Text()
    header.append("You are the investigator.\n", style="bold magenta")
    if not session.history:                    
        header.append(f"{session.world.premise}\n\n", style="dim")
    header.append(f"Location: {loc.name} ({loc.locationID})\n", style="bold cyan")
    header.append(f"{loc.description}\n", style="italic")
    header.append("Exits: ", style="bold")
    header.append(f"{exits}\n")
    header.append("NPCs Present: ", style="bold")
    header.append(f"{npc_summary}\n")
    active = session.active_npc
    header.append("Talking to: ", style="bold")
    if active is not None:
        trust_val = session.trust_by_npc[active.npcId]
        header.append(f"{active.name} ({active.npcId}) — trust {trust_val:.2f}", style="bold green")
    else:
        header.append("None (use 'talk <npc_id>')", style="dim")
    lines.append(header)

    if last_record and last_record.newly_unlocked:
        unlock_text = Text(
            f"\nUnlocked clues/beliefs for {last_record.npc_id}: {', '.join(last_record.newly_unlocked)}",
            style="bold yellow",
        )
        lines.append(unlock_text)

    lines.append(Text("\nRecent dialogue (newest first):", style="bold underline"))
    recent = list(reversed(session.history[-4:]))   # newest at the top, so it's never cut off
    if not recent:
        lines.append(Text("  No conversation turns yet.", style="dim"))
    else:
        for rec in recent:
            npc = session.world.NPCs[rec.npc_id]
            lines.append(Text(f"  You [{rec.speech_act}]: {rec.player_input}", style="white"))
            lines.append(Text(f"  {npc.name}: {rec.npc_response}\n", style="bright_green"))

    body = Text("\n").join(lines)
    return Panel(body, title=f"{session.world.title} — World & Dialogue", border_style="cyan")


def _build_telemetry_panel(session: GameSession, last_record: TurnRecord | None) -> Panel:
    active = session.active_npc
    if active is None:
        msg = Text(
            "Select an NPC in your current location using:\n"
            "  talk <npc_id>\n\n"
            "Other commands:\n"
            "  move <location_id>\n"
            "  beliefs [npc_id]\n"
            "  gossip [rounds]\n"
            "  clues\n"
            "  accuse <npc_id>\n"
            "  quit",
            style="dim",
        )
        return Panel(msg, title="Live AI Telemetry", border_style="magenta")

    trust_now = session.trust_by_npc[active.npcId]
    trust_line = f"Trust: {trust_now:.2f}"
    if last_record and last_record.npc_id == active.npcId:
        delta_t = last_record.trust_after - last_record.trust_before
        if abs(delta_t) > 1e-6:
            trust_line += f" ({delta_t:+.2f})"

    info_lines = [
        f"[bold]{active.name}[/bold] ({active.role})",
        trust_line,
    ]

    if last_record and last_record.npc_id == active.npcId:
        dec = last_record.decision
        prob_str = f"{dec.probability:.2f}" if dec.probability is not None else "N/A"
        info_lines.extend([
            f"Matched Fact: [cyan]{dec.matched_fact_id or 'None'}[/cyan] (sim={dec.similarity_score:.2f})",
            f"Belief: P(T)={prob_str} | stance={dec.stance} | source={dec.source or 'N/A'}",
            f"Flags: secret={dec.is_secret} | cover={dec.has_cover_story}",
            f"Chosen Action: [bold yellow]{dec.chosen_action.value}[/bold yellow]",
            f"Permitted Claim: {dec.permitted_claim or 'None'}",
        ])

        if last_record.belief_deltas:
            changed = ", ".join(
                f"{fid} ({diff:+.2f})" for fid, diff in last_record.belief_deltas.items()
            )
            info_lines.append(f"Belief Δ: {changed}")

        util_table = Table(title="Expected Utilities", expand=True, show_header=True)
        util_table.add_column("Action", style="bold")
        util_table.add_column("EU", justify="right")

        ranked = sorted(dec.action_utilities.items(), key=lambda item: item[1], reverse=True)
        for action, score in ranked:
            marker = " *" if action == dec.chosen_action else ""
            style = "bold green" if action == dec.chosen_action else ""
            util_table.add_row(f"{action.value}{marker}", f"{score:.3f}", style=style)

        top_block = Text.from_markup("\n".join(info_lines))
        return Panel(
            Group(top_block, util_table),
            title="Live AI Telemetry",
            border_style="magenta",
        )

    return Panel(
        Text.from_markup("\n".join(info_lines)),
        title="Live AI Telemetry",
        border_style="magenta",
    )


def _render_dual_pane(console: Console, session: GameSession, last_record: TurnRecord | None) -> None:
    layout = Layout()
    layout.split_row(
        Layout(name="left", ratio=3),
        Layout(name="right", ratio=2),
    )
    layout["left"].update(_build_dialogue_panel(session, last_record))
    layout["right"].update(_build_telemetry_panel(session, last_record))
    console.clear()
    console.print(layout)

def _show_beliefs(console: Console, session: GameSession, npc_id: str | None) -> None:
    npc_id = npc_id or session.active_npc_id
    if npc_id not in session.world.NPCs:
        console.print("[red]Usage: beliefs <npc_id> (or talk to someone first)[/red]")
        return
    npc = session.world.NPCs[npc_id]
    secrets = session.active_secrets_for(npc)
    table = Table(title=f"{npc.name}'s beliefs", expand=True)
    for column in ("fact", "P(true)", "stance", "source", "truth", "notes"):
        table.add_column(column)
    for fact_id in sorted(npc.beliefs.knownFacts(), key=lambda f: -npc.beliefs.probability(f)):
        p = npc.beliefs.probability(fact_id)
        truth = session.world.facts[fact_id].truth
        notes = []
        if fact_id in secrets:
            notes.append("SECRET")
        if fact_id in npc.coverStory:
            notes.append("LIES")
        if npc.beliefs.inNetwork(fact_id):
            notes.append("BN")
        if (p >= 0.75 and not truth) or (p <= 0.25 and truth):
            notes.append("WRONG")
        style = "red" if "WRONG" in notes else ("yellow" if "SECRET" in notes else "")
        table.add_row(fact_id, f"{p:.2f}", npc.beliefs.stance(fact_id), npc.beliefs.source(fact_id) or "",
                      "T" if truth else "F", " ".join(notes), style=style)
    console.print(table)


def _accuse(console: Console, session: GameSession, npc_id: str) -> bool:
    solution = session.world.solution
    if npc_id not in session.world.NPCs:
        console.print(f"[red]Unknown NPC '{npc_id}'.[/red]")
        return False
    evidence = [fid for fid in solution.get("keyEvidence", []) if fid in session.known_player_facts]
    needed = min(3, len(solution.get("keyEvidence", [])))
    name = session.world.NPCs[npc_id].name
    if npc_id != solution.get("culprit"):
        console.print(Panel(f"You accuse {name}... but the evidence doesn't hold up. The real killer is still free.",
                            title="Wrong accusation", border_style="red"))
        return False
    if len(evidence) < needed:
        console.print(Panel(f"You may be right about {name}, but you only have {len(evidence)} of the "
                            f"{needed} pieces of evidence you need. Keep investigating.",
                            title="Not enough evidence", border_style="yellow"))
        return False
    console.print(Panel(f"{name} is guilty. Evidence: " + ", ".join(evidence),
                        title="Case solved!", border_style="green"))
    return True


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive dual-pane CLI for BeliefNPC.")
    parser.add_argument("world", nargs="?", default="worlds/hollowPine.json", help="Path to world JSON")
    parser.add_argument("--no-llm", action="store_true", help="Use deterministic template responses instead of LLM")
    parser.add_argument("--model", default=None, help="Gemini model name override")
    parser.add_argument("--threshold", type=float, default=None, help="Fact retrieval similarity threshold")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for gossip, so demo runs repeat exactly")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    args = _parse_args(argv)
    console = Console()

    formatter = (
        TemplateFormatter()
        if args.no_llm
        else create_default_formatter(provider="gemini", model=args.model)
    )

    try:
        session = GameSession.from_world_file(
            args.world,
            formatter=formatter.as_session_formatter(),
            retrieval_threshold=args.threshold,
        )
    except Exception as exc:
        console.print(f"[bold red]Failed to load world:[/bold red] {exc}")
        sys.exit(1)

    last_record: TurnRecord | None = None
    gossip_rounds_run = 0         
    gossip_seen: set = set()      

    while True:
        _render_dual_pane(console, session, last_record)
        console.print(
            "[dim]Commands: move <loc_id> | talk <npc_id> | beliefs \\[npc_id] | gossip \\[rounds] | clues | accuse <npc_id> | quit — or type dialogue.[/dim]"
        )
        try:
            raw = console.input("[bold cyan]> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nExiting.")
            break

        if not raw:
            continue

        lower = raw.lower()
        if lower in ("quit", "exit", "q"):
            break

        if lower == "clues":
            known = sorted(session.known_player_facts)
            console.print(Panel("\n".join(known) or "No clues discovered yet.", title="Discovered Facts"))
            console.input("Press Enter to continue...")
            continue
        if lower == "beliefs" or lower.startswith("beliefs "):
            parts = raw.split()
            _show_beliefs(console, session, parts[1].lower() if len(parts) > 1 else None)
            console.input("Press Enter to continue...")
            continue

        if lower.startswith("accuse "):
            won = _accuse(console, session, raw.split(maxsplit=1)[1].strip())
            console.input("Press Enter to continue...")
            if won:
                break
            continue

        if lower.startswith("move "):
            target_loc = raw.split(maxsplit=1)[1].strip().lower()
            try:
                session.move(target_loc)
                last_record = None
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
                console.input("Press Enter to continue...")
            continue

        if lower.startswith("talk "):
            target_npc = raw.split(maxsplit=1)[1].strip().lower()
            try:
                session.talk_to(target_npc)
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
                console.input("Press Enter to continue...")
            continue

        if lower == "gossip" or lower.startswith("gossip "):
            parts = raw.split()
            rounds = 1
            if len(parts) > 1 and parts[1].isdigit():
                rounds = max(1, int(parts[1]))
            events = []
            for _ in range(rounds):
                events += propagateGossip(session.world, rounds=1, seed=args.seed + gossip_rounds_run,
                                          seenPairs=gossip_seen)
                gossip_rounds_run += 1
            lines_out = []
            for ev in events:
                before_str = f"{ev.probBefore:.2f}" if ev.probBefore is not None else "N/A"
                distorted_tag = " (distorted)" if ev.distorted else ""
                lines_out.append(
                    f"{ev.speakerId} -> {ev.listenerId} ({ev.factId}): "
                    f"{before_str} -> {ev.probAfter:.2f}{distorted_tag}"
                )
            summary = "\n".join(lines_out) or "No new gossip exchanges occurred this round."
            console.print(Panel(summary, title=f"Gossip Propagation ({rounds} round(s))"))
            console.input("Press Enter to continue...")
            continue

        if lower.startswith("accuse "):
            target_npc = raw.split(maxsplit=1)[1].strip().lower()
            try:
                outcome = session.accuse(target_npc)
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
                console.input("Press Enter to continue...")
                continue

            verdict = "[bold green]CASE SOLVED![/bold green]" if outcome["solved"] else "[bold red]CASE UNSOLVED[/bold red]"
            report = (
                f"{verdict}\n"
                f"Accused: {outcome['accused_id']} (Culprit: {outcome['expected_culprit']})\n"
                f"Key Evidence Recall: {outcome['evidence_recall']:.0%} "
                f"({len(outcome['matched_evidence'])}/{len(outcome['matched_evidence']) + len(outcome['missing_evidence'])})\n"
                f"Matched Key Evidence: {', '.join(outcome['matched_evidence']) or 'None'}\n"
                f"Turns Taken: {outcome['turns_taken']}"
            )
            console.print(Panel(report, title="Final Accusation"))
            console.input("Press Enter to continue...")
            continue

        first_word = lower.split()[0]
        commands = ["move", "talk", "beliefs", "gossip", "clues", "accuse", "quit"]
        guess = difflib.get_close_matches(first_word, commands, n=1, cutoff=0.8)
        if guess and first_word not in commands:
            console.print(f"[yellow]Did you mean '{guess[0]}'?[/yellow]")
            console.input("Press Enter to continue...")
            continue

        if session.active_npc is None:
            console.print("[yellow]No active NPC. Use 'talk <npc_id>' first.[/yellow]")
            console.input("Press Enter to continue...")
            continue

        last_record = session.step(raw)


if __name__ == "__main__":
    main()
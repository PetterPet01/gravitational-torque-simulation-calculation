"""
select_object.py
================
CLI application for browsing and selecting objects from the PhysX Mobility
dataset, then running the analysis + 3D viewer pipeline.

Usage examples:
  python select_object.py                          # interactive mode
  python select_object.py --id 100013             # direct ID selection
  python select_object.py --search "remote"       # search by name, then pick
  python select_object.py --id 100013 --view      # run + open 3D viewer
  python select_object.py --search "chair" --view
"""

import argparse
import os
import sys
from pathlib import Path

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import dataset_api as api

# ── config ───────────────────────────────────────────────────────────────────
DATASET_DIR = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility"
OUTPUT_DIR  = str(Path(__file__).parent)   # save PLY files next to the scripts

# ── ANSI colours (degrade gracefully on Windows) ─────────────────────────────
def _supports_color():
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

C = {
    "reset":  "\033[0m"  if _supports_color() else "",
    "bold":   "\033[1m"  if _supports_color() else "",
    "cyan":   "\033[96m" if _supports_color() else "",
    "green":  "\033[92m" if _supports_color() else "",
    "yellow": "\033[93m" if _supports_color() else "",
    "red":    "\033[91m" if _supports_color() else "",
    "dim":    "\033[2m"  if _supports_color() else "",
}

BANNER = f"""
{C['cyan']}{C['bold']}╔══════════════════════════════════════════════════════════╗
║      PhysX Mobility — Object Selection & Analysis CLI     ║
╚══════════════════════════════════════════════════════════╝{C['reset']}
"""


# ── display helpers ───────────────────────────────────────────────────────────

def print_table(records: list[dict], start_idx: int = 1):
    """Pretty-print a list of object records as a numbered table."""
    col_id   = 10
    col_name = 35
    col_cat  = 22
    col_dim  = 14
    col_pts  = 6

    header = (
        f"  {'#':<4}"
        f"{'ID':<{col_id}}"
        f"{'Object Name':<{col_name}}"
        f"{'Category':<{col_cat}}"
        f"{'Dimension':<{col_dim}}"
        f"{'Parts':>{col_pts}}"
    )
    sep = "  " + "─" * (4 + col_id + col_name + col_cat + col_dim + col_pts)

    print(f"\n{C['bold']}{header}{C['reset']}")
    print(C['dim'] + sep + C['reset'])

    for i, rec in enumerate(records, start=start_idx):
        name  = rec["name"][:col_name - 2]
        cat   = rec["category"][:col_cat - 2]
        dim   = rec["dimension"][:col_dim - 2]
        print(
            f"  {C['yellow']}{i:<4}{C['reset']}"
            f"{C['cyan']}{rec['id']:<{col_id}}{C['reset']}"
            f"{name:<{col_name}}"
            f"{C['dim']}{cat:<{col_cat}}{C['reset']}"
            f"{dim:<{col_dim}}"
            f"{rec['num_parts']:>{col_pts}}"
        )
    print()


def prompt_choice(results: list[dict]) -> dict | None:
    """Ask the user to pick an entry from a result list by number."""
    while True:
        raw = input(f"{C['bold']}Select number (or 'q' to quit): {C['reset']}").strip()
        if raw.lower() in ("q", "quit", "exit"):
            return None
        try:
            idx = int(raw)
            if 1 <= idx <= len(results):
                return results[idx - 1]
            print(f"  {C['red']}Please enter a number between 1 and {len(results)}.{C['reset']}")
        except ValueError:
            print(f"  {C['red']}Invalid input — enter a number or 'q'.{C['reset']}")


# ── interactive mode ──────────────────────────────────────────────────────────

def interactive_mode(index: list[dict]) -> dict | None:
    """Full interactive TUI: search, browse, select."""
    print(BANNER)
    print(f"  Dataset loaded — {C['green']}{len(index)}{C['reset']} objects found.\n")
    print(f"  Commands:")
    print(f"    {C['cyan']}search <query>{C['reset']}  — search by name or category")
    print(f"    {C['cyan']}id <object_id>{C['reset']}  — jump directly to an object ID")
    print(f"    {C['cyan']}list{C['reset']}             — show first 20 objects")
    print(f"    {C['cyan']}q{C['reset']}                — quit\n")

    while True:
        try:
            cmd = input(f"{C['bold']}> {C['reset']}").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return None

        if not cmd:
            continue

        parts = cmd.split(maxsplit=1)
        verb  = parts[0].lower()
        arg   = parts[1].strip() if len(parts) > 1 else ""

        if verb in ("q", "quit", "exit"):
            return None

        elif verb == "list":
            sample = index[:20]
            print_table(sample)
            print(f"  {C['dim']}Showing first {len(sample)} of {len(index)} objects.{C['reset']}")

        elif verb in ("search", "s") and arg:
            results = api.search_by_name(index, arg)
            if not results:
                print(f"  {C['yellow']}No objects matched '{arg}'.{C['reset']}")
                continue
            print(f"\n  {C['green']}{len(results)}{C['reset']} result(s) for {C['cyan']}'{arg}'{C['reset']}:")
            print_table(results)
            chosen = prompt_choice(results)
            if chosen:
                return chosen

        elif verb == "id" and arg:
            rec = api.get_by_id(index, arg)
            if rec is None:
                print(f"  {C['red']}Object ID '{arg}' not found in dataset.{C['reset']}")
            else:
                print_table([rec])
                confirm = input(f"  Run pipeline on this object? [Y/n]: ").strip().lower()
                if confirm in ("", "y", "yes"):
                    return rec

        else:
            print(f"  {C['red']}Unknown command.{C['reset']} Type 'search <name>', 'id <ID>', 'list', or 'q'.")


# ── pipeline runner ───────────────────────────────────────────────────────────

def run_and_view(rec: dict, launch_viewer: bool, view_mode: str):
    """Run the analysis pipeline, then optionally open the 3D viewer."""
    object_id = rec["id"]
    print(f"\n{C['bold']}  ► {rec['name']} (ID: {object_id}){C['reset']}")
    print(f"    Category : {rec['category']}")
    print(f"    Parts    : {rec['num_parts']}")

    success = api.run_pipeline(DATASET_DIR, object_id, OUTPUT_DIR)
    if not success:
        print(f"  {C['red']}Pipeline failed for object {object_id}.{C['reset']}")
        return

    if launch_viewer:
        obj_ply    = os.path.join(OUTPUT_DIR, f"{object_id}_raw.ply")
        torque_ply = os.path.join(OUTPUT_DIR, f"{object_id}_torque.ply")
        viewer     = str(Path(__file__).parent / "viewer3d.py")
        cmd = (
            f"{sys.executable} {viewer} "
            f"--object {obj_ply} --torque {torque_ply} --mode {view_mode}"
        )
        print(f"\n  Launching viewer: {C['dim']}{cmd}{C['reset']}\n")
        os.system(cmd)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PhysX Mobility — Object Selection & Analysis CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python select_object.py                         # fully interactive
  python select_object.py --search "remote"       # search, then choose
  python select_object.py --id 100013             # direct ID, run pipeline
  python select_object.py --id 100013 --view      # run + open 3D viewer
  python select_object.py --search "lamp" --view --view-mode torque
        """,
    )
    parser.add_argument("--id",        metavar="OBJECT_ID",
                        help="Directly select an object by its numeric ID")
    parser.add_argument("--search",    metavar="QUERY",
                        help="Search objects by name or category, then choose interactively")
    parser.add_argument("--view",      action="store_true",
                        help="Launch the 3D viewer after the pipeline completes")
    parser.add_argument("--view-mode", choices=["both", "object", "torque"],
                        default="both", dest="view_mode",
                        help="Viewer display mode (default: both)")
    args = parser.parse_args()

    # -- load index -----------------------------------------------------------
    print(f"  Indexing dataset... ", end="", flush=True)
    try:
        index = api.build_index(DATASET_DIR)
    except FileNotFoundError as e:
        print(f"\n  {C['red']}Error: {e}{C['reset']}")
        sys.exit(1)
    print(f"{C['green']}done{C['reset']} ({len(index)} objects)")

    # -- route based on flags -------------------------------------------------
    chosen = None

    if args.id:
        chosen = api.get_by_id(index, args.id)
        if chosen is None:
            print(f"  {C['red']}Object ID '{args.id}' not found.{C['reset']}")
            sys.exit(1)

    elif args.search:
        results = api.search_by_name(index, args.search)
        if not results:
            print(f"  {C['yellow']}No results for '{args.search}'.{C['reset']}")
            sys.exit(0)
        print(f"\n  {C['green']}{len(results)}{C['reset']} result(s) for '{args.search}':")
        print_table(results)
        chosen = prompt_choice(results)

    else:
        # Fully interactive
        chosen = interactive_mode(index)

    if chosen is None:
        print("  Aborted.")
        sys.exit(0)

    run_and_view(chosen, launch_viewer=args.view, view_mode=args.view_mode)


if __name__ == "__main__":
    main()
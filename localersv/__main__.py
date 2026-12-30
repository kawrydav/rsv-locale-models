"""python -m localersv update | forecast [--date YYYY-MM-DD] | weekly [--practice FOLDER] | submit [--metadata-only] [--check]
                   | score [YYYY-MM-DD]"""
import argparse
from datetime import datetime
from pathlib import Path

from . import data, hub_pr, record, weekly
from .submission import EASTERN, ROOT, build, correction, current_round, deadline_day, file_name, load_config


def main():
    p = argparse.ArgumentParser(prog="localersv")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update", help="download the latest data from the CDC hub")
    f = sub.add_parser("forecast", help="write this week's submission file")
    f.add_argument("--date", help="reference date, a Saturday (default: the one now being forecast)")
    f.add_argument("--allow-old-data", action="store_true", help="forecast even if last week's numbers are not out yet")
    w = sub.add_parser("weekly", help="unattended job: update, check, and save this week's forecast if the data is out")
    w.add_argument("--practice", metavar="FOLDER", help="rehearse with the latest available week, saving to this folder")
    s = sub.add_parser("submit", help="send this week's saved forecast to the CDC hub as a pull request (needs RSV_PR_TOKEN)")
    s.add_argument("--metadata-only", action="store_true", help="send only the model metadata file")
    s.add_argument("--check", action="store_true", help="only check that the token can write to the fork")
    c = sub.add_parser("score", help="provisional score of one round against all other teams (run update first)")
    c.add_argument("round", nargs="?", help="the round's Saturday (default: the newest week with published numbers)")
    a = p.parse_args()
    if a.cmd == "score":
        from . import score
        score.report(a.round)
        return
    config = load_config()
    if a.cmd == "submit":
        gh = hub_pr.from_env()
        if gh is None and a.check:
            print("RSV_PR_TOKEN is not set yet: forecasts can be made but not sent")
            return
        if gh is None:
            raise SystemExit("RSV_PR_TOKEN is not set")
        raise SystemExit(hub_pr.check_access(config, gh) if a.check else
                         hub_pr.submit(config, gh, datetime.now(EASTERN), metadata_only=a.metadata_only))
    if a.cmd in ("update", "weekly"):
        print("saved", data.update())
    if a.cmd == "weekly":
        folder = Path(a.practice) if a.practice else ROOT / "forecasts"
        with record.keep(folder, folder / "records", ROOT / "data", config):
            code = weekly.run(config, data.History.load(), folder=folder, practice=bool(a.practice))
        raise SystemExit(code)
    if a.cmd == "forecast":
        saturday = a.date or current_round(config, datetime.now(EASTERN))
        snap = data.History.load().snapshot(saturday, correction(config), deadline_day(config, saturday))
        reason = weekly.not_ready(snap)
        if reason and not a.allow_old_data:
            raise SystemExit(f"{reason}. Run 'update' again later, or use --allow-old-data.")
        path = ROOT / "forecasts" / file_name(config, snap.reference_date.date())
        path.parent.mkdir(exist_ok=True)
        with record.keep(path.parent, path.parent / "records", ROOT / "data", config):
            build(config, snap).to_csv(path, index=False)
        print("wrote", path)


if __name__ == "__main__":
    main()

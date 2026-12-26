"""Consecutive settled win/loss runs in chronological signal order."""


def summarize(results):
    best = worst = length = 0
    side = None
    for result in results:
        if result in ("WIN", "WIN1", "DOJI", "TIE", "LOSS_TIE"):
            outcome = "W"
        elif result == "LOSS":
            outcome = "L"
        elif result in (None, "PENDING", "MTG_WAIT"):
            continue
        else:
            # Unavailable results break a run.
            side, length = None, 0
            continue
        length = length + 1 if side == outcome else 1
        side = outcome
        if side == "W":
            best = max(best, length)
        else:
            worst = max(worst, length)
    return best, worst, f"{length}{side}" if side else "0"


def lines(results):
    best, worst, current = summarize(results)
    return [f"🔥 Best run: {best}W", f"📉 Worst run: {worst}L", f"🔄 Current run: {current}"]

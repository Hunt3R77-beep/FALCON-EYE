"""Split a formatted session report at signal boundaries."""


def split(text, prefix, limit=40):
    lines = text.splitlines()
    positions = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if not positions:
        return [text]
    header, footer = lines[:positions[0]], lines[positions[-1] + 1:]
    rows = [lines[i] for i in positions]
    groups, current = [], []
    for row in rows:
        if current and (len(current) >= limit or sum(map(len, current)) + len(row) > 3400):
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)
    if len(groups) == 1:
        return [text]
    return ["\n".join([*(header if i == 0 else []), f"📊 PART {i + 1}/{len(groups)}",
                       *group, *(footer if i == len(groups) - 1 else [])])
            for i, group in enumerate(groups)]

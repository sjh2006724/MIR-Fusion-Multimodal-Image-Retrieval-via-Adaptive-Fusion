"""Coverage summaries over cached experiment candidates."""
from collections import defaultdict
import numpy as np
from .protocol import output
from .responses import read_response

def load_base(settings, q, role, alt=None):
    return read_response(output(settings), q, alt)


def pool_stats(rows):
    records = defaultdict(list)
    for r in rows:
        for name, x in r["candidates"].items():
            records[name].append(x)
    return {name: {"size": float(np.mean([r["size"] for r in group])),
                   "coverage": float(np.mean([r["covered"] for r in group]))} for name, group in records.items()}

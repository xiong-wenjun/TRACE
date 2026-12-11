#!/usr/bin/env python3
"""Analyze completed TRACE benchmark outputs using their original contracts."""
from scripts.cli import dispatch

COMMANDS = {
    'manbench': 'report_manbench_return_statistics.py',
    'memora': 'report_memora_return_statistics.py',
}

if __name__ == '__main__':
    raise SystemExit(dispatch(__doc__, COMMANDS))

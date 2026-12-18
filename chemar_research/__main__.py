"""Small read-only command-line entry points for research assets."""

import argparse
import json

from .archive import table, verify_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('datasets', 'verify', 'replay-boundary'))
    command = parser.parse_args().command
    if command == 'datasets':
        print(table('datasets').drop(columns='sha256').to_string(index=False))
    elif command == 'verify':
        changed = verify_checkpoint()
        if changed:
            parser.exit(1, '\n'.join(changed) + '\n')
        print('All 111 checkpoint hashes match.')
    else:
        from .replay import worst_boundary

        print(json.dumps(worst_boundary(), indent=2))


if __name__ == '__main__':
    main()

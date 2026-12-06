"""Check JSONL syntax without importing basal or changing files."""
import json
import sys


def reject_constant(name):
    """NaN, Infinity and -Infinity are accepted by json.loads, not by strict JSON readers."""
    raise ValueError(f"{name} is not valid JSON")


def encoding(filename):
    """As basal-run reads a file: UTF-16 with its byte order mark, else UTF-8 with or without one."""
    with open(filename, "rb") as f:
        head = f.read(2)
    return "utf-16" if head in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"


def main(filenames):
    failed = False
    for filename in filenames:
        try:
            with open(filename, encoding=encoding(filename)) as source:
                for number, line in enumerate(source, 1):
                    if not line.strip():  # The batch runner also skips blank lines.
                        continue
                    try:
                        json.loads(line, parse_constant=reject_constant)
                    except ValueError as error:
                        print(f"{filename}:{number}: {error}")
                        failed = True
        except (OSError, UnicodeError) as error:
            print(f"{filename}: {error}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

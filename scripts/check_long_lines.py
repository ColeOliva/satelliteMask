import os

ROOT = os.path.dirname(os.path.dirname(__file__))
problems = []
for dirpath, dirs, files in os.walk(ROOT):
    for f in files:
        if not f.endswith('.py'):
            continue
        p = os.path.join(dirpath, f)
        with open(p, 'r', encoding='utf-8') as fh:
            for i, l in enumerate(fh, start=1):
                if len(l.rstrip('\n')) > 79:
                    problems.append((p, i, len(l.rstrip('\n')), l.rstrip('\n')))

if problems:
    for p, i, l, s in problems:
        print(f"{p}:{i}:{l}")
        print(s)
        print()
    print('TOTAL', len(problems))
else:
    print('No long lines found!')

"""Log emitted warnings and fail closed on unapproved nondeterminism."""
import json
from pathlib import Path
import time
import warnings



class WarningPolicy:
    def __init__(self, path):
        self.path = Path(path)
        self.counts = {}

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('a', buffering=1)
        self.context = warnings.catch_warnings()
        self.context.__enter__()
        self.original = warnings.showwarning
        warnings.simplefilter('always')
        warnings.showwarning = self.show
        return self

    def show(self, message, category, filename, lineno, file=None, line=None):
        text = str(message)
        deterministic = 'deterministic' in text.lower()
        event = dict(time_unix=time.time(), message=text, category=category.__name__,
                     filename=Path(filename).name, lineno=lineno, deterministic=deterministic)
        self.stream.write(json.dumps(event, ensure_ascii=False) + '\n')
        key = 'unapproved_determinism' if deterministic else 'other_warning'
        self.counts[key] = self.counts.get(key, 0) + 1
        self.original(message, category, filename, lineno, file=file, line=line)
        if deterministic:
            raise RuntimeError('UNAPPROVED_DETERMINISM_WARNING: ' + text)

    def __exit__(self, *exc):
        self.context.__exit__(*exc)
        self.stream.close()


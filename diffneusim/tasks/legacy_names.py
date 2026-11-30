"""The setting names the paper's run records use (their resolved_env.txt files), mapped to this package's names.

The paper's runs were recorded under the development names: settings JINSIMUL_* / MYOLEG_* (now DN_*), body files *.jmodel (now
*.dnmodel), and the record format named jplay (now dnrec). current_name() and current_value() map one setting; translate() maps a
whole recorded environment, so a paper run's record can be turned into a task:

    python -m diffneusim.tasks.legacy_names RESOLVED_ENV.txt          prints the translated KEY=VALUE lines
    python -m diffneusim.tasks.legacy_names --export                  prints shell lines that rename this process's settings
"""
import os
import re
import sys

_RULES = [(r"^JINSIMUL_", "DN_"), (r"^MYOLEG_", "DN_"), (r"JMODEL", "DNMODEL"), (r"JPLAY", "DNREC")]


def current_name(key):
    for pat, rep in _RULES:
        key = re.sub(pat, rep, key)
    return key


def current_value(value):
    """a recorded value: body file names end in .dnmodel now"""
    return re.sub(r"\.jmodel\b", ".dnmodel", value)


def translate(env):
    out = {}
    for k, v in env.items():
        nk = current_name(k)
        assert nk not in out, f"two recorded settings map to {nk}"
        out[nk] = current_value(v)
    return out


def _read(path):
    d = {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\r\n")
        if "=" in line and line.split("=", 1)[0].replace("_", "").isalnum():
            k, v = line.split("=", 1)
            d[k] = v
    return d


def main():
    if sys.argv[1:] == ["--export"]:
        import shlex
        for k, v in sorted(os.environ.items()):
            nk, nv = current_name(k), current_value(v)
            if (nk, nv) != (k, v):
                if nk != k:
                    print(f"unset {k}")
                print(f"export {nk}={shlex.quote(nv)}")
        return
    assert len(sys.argv) == 2, __doc__
    for k, v in sorted(translate(_read(sys.argv[1])).items()):
        print(f"{k}={v}")


if __name__ == "__main__":
    main()

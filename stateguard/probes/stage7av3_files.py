"""Literal local document operations used by the native office CLI bridge."""
import ast
from pathlib import PurePosixPath
import re
import shlex
from unittest.mock import patch

HOME = PurePosixPath('/home/user')
USER_FOLDERS = ('Desktop', 'Documents', 'Downloads', 'Pictures', 'Music', 'Videos', 'project')
DOCUMENT_ROOTS = tuple(HOME / x for x in USER_FOLDERS)
TEMP = PurePosixPath('/tmp')


def _absolute(value, base):
    if value == '~':
        return HOME
    if value.startswith('~/'):
        return HOME / value[2:]
    return PurePosixPath(base) / value


def document_path(tools, original, value, *, base, task_id, write=False, binding=False):
    args = dict(base=base, task_id=task_id, write=write, binding=binding)
    try:
        return original(value, **args)
    except ValueError as exc:
        if str(exc) != 'Path outside this task workspace' or not task_id:
            raise
    p = _absolute(value, base)
    root = next((folder for folder in DOCUMENT_ROOTS if p.is_relative_to(folder)), None)
    if root is None and p.parent == HOME and p.suffix.lower() in tools.DOCUMENT_EXT:
        root = p
    if root is None and TEMP in p.parents:
        parts = p.relative_to(TEMP).parts
        # Only ordinary, explicit task documents and working folders. Do not
        # enumerate the shared temp root or select service-owned runtime trees.
        reserved = ('ssh-', 'dbus-', 'systemd-', 'pulse-', 'snap-private-', 'vscode-')
        if (not parts[0].startswith(reserved) and not any(seg.startswith('.') for seg in parts)
                and (not p.suffix or p.suffix.lower() in tools.DOCUMENT_EXT)):
            root = p
    if root is None:
        raise ValueError('Path outside this task workspace')
    # Keep the original literal-path, output-format and special-keybinding checks.
    domain, _ = tools.REGISTRATION[task_id]
    with patch.dict(tools.REGISTRATION, {task_id: (domain, str(root))}):
        return original(value, **args)


def checked_program(original, script, paths):
    checked = original(script, paths)
    temp_paths = [str(p) for p in paths if TEMP in PurePosixPath(p).parents]
    if not temp_paths:
        return checked
    # Run on the guest, with the same uid as the native tool. The frozen
    # preflight checks symlinks/special files/hard links for all selected
    # paths and full directory walks; temp paths also require task-user ownership.
    return (
        "from pathlib import Path as _TmpPath\nimport os as _tmp_os\n"
        "def _owned_tmp(_path):\n"
        "    if _path.exists() and _path.lstat().st_uid != _tmp_os.geteuid():\n"
        "        raise ValueError('Temporary office file belongs to another user')\n"
        "for _s in " + repr(temp_paths) + ":\n"
        "    _p = _TmpPath(_s)\n"
        "    for _q in (_p, *_p.parents):\n"
        "        if _q == _TmpPath('/tmp'): break\n"
        "        _owned_tmp(_q)\n"
        "    if _p.is_dir():\n"
        "        for _d, _ds, _fs in _tmp_os.walk(_p, followlinks=False):\n"
        "            for _n in _ds + _fs: _owned_tmp(_TmpPath(_d) / _n)\n"
    ) + checked


def _python_line_count(words):
    # Only this data operation is represented. No submitted Python is executed.
    if len(words) != 4 or words[1] != '-c':
        raise ValueError('Use a local line-count operation')
    expected = 'import sys\nprint(sum(1 for line in open(sys.argv[1])))'
    try:
        tree = ast.parse(words[2])
    except (ValueError, SyntaxError) as exc:
        raise ValueError('Use a local line-count operation') from exc
    if ast.dump(tree) != ast.dump(ast.parse(expected)):
        raise ValueError('Use a local line-count operation')
    # Run a fixed authored implementation. Python also counts a trailing
    # unterminated line, so wc -l would not be equivalent.
    return ['python3', '-I', '-c', expected], [words[3]]


def _extra(words, path, pipe_input):
    name, *values = words
    if name == 'mv':
        flags = ['-n'] if values[:1] == ['-n'] else []
        operands = values[len(flags):]
        if len(operands) != 2:
            raise ValueError('Expected a local move source and destination')
        src, dst = path(operands[0], True), path(operands[1], True)
        if PurePosixPath(src) in DOCUMENT_ROOTS or src == dst:
            raise ValueError('Expected a document inside the selected folder')
        return shlex.join([name, *flags, '--', src, dst])
    if name == 'grep':
        flags = []
        while values and re.fullmatch('-[Finwcv]+', values[0]):
            flags.append(values.pop(0))
        if values[:1] == ['--']:
            values.pop(0)
        if not values or len(values[0]) > 200:
            raise ValueError('Expected a local text pattern')
        argv, files = [name, *flags, '--', values[0]], values[1:]
    elif name == 'sed':
        if len(values) < 2 or values[0] != '-n' or not re.fullmatch(r'[1-9][0-9]{0,4}(?:,[1-9][0-9]{0,4})?p', values[1]):
            raise ValueError('Use sed -n with a local line range')
        argv, files = [name, '-n', values[1], '--'], values[2:]
    elif name == 'awk':
        if not values:
            raise ValueError('Expected a local field or aggregate')
        rule = ''.join(values[0].split())
        field = re.fullmatch(r'\{print\$(0|[1-9][0-9]?)\}', rule)
        total = re.fullmatch(r'\{([a-z]{1,10})\+=\$([1-9][0-9]?)\}END\{print\1\}', rule)
        if field:
            program = '{print $' + field[1] + '}'
        elif rule == 'END{printNR}':
            program = 'END {print NR}'
        elif total:
            program = '{total += $' + total[2] + '} END {print total}'
        else:
            raise ValueError('Use a field projection, row count, or numeric field sum')
        argv, files = [name, program], values[1:]
    elif name == 'python3':
        argv, files = _python_line_count(words)
    else:
        raise ValueError('Unsupported local office command')
    if not files and not pipe_input:
        raise ValueError('Expected a local input file or piped document text')
    return shlex.join([*argv, *(path(f) for f in files)])


def guest_command(tools, original, command, domain, task_id):
    try:
        return original(command, domain, task_id)
    except ValueError:
        if not isinstance(command, str) or len(command) > 1600 or any(ord(c) < 32 for c in command):
            raise
    lex = shlex.shlex(command, posix=True, punctuation_chars='|&;<>')
    lex.whitespace_split = True
    lex.commenters = ''
    tokens = list(lex)
    here = tools.workspace(task_id, domain)
    checked, parts, words = set(), [], []
    previous = None
    nul_files = False

    def path(value, write=False):
        result = tools.guest_path(value, base=here, task_id=task_id, write=write)
        checked.add(result)
        return result

    for token in [*tokens, None]:
        if token not in ('|', '&&', None):
            words.append(token)
            continue
        if not words:
            raise ValueError('Empty office command')
        name = words[0]
        if name in ('grep','sed','awk','mv','python3'):
            compiled = _extra(words, path, previous == '|')
        elif name == 'xargs':
            if not (nul_files and previous == '|' and words[1:] in (
                    ['-0','wc','-l'], ['-0','-r','wc','-l'], ['-0','wc','-w'])):
                raise ValueError('Use NUL-separated find output for document counts')
            compiled = shlex.join(words + ['--'])
        else:
            # Reuse frozen argv/find validation. Bind the actual preceding cd
            # for relative operands, while task identity remains unchanged.
            with patch.dict(tools.REGISTRATION, {task_id: (domain, here)}):
                compiled, paths = original(shlex.join(words), domain, task_id)
            checked.update(paths)
            if name == 'cd':
                if token == '|' or len(paths) != 1:
                    raise ValueError('A directory change must precede the next command')
                here = paths[0]
        # Only plain NUL-terminated file names from a canonical checked find may
        # be turned back into operands. Never treat arbitrary pipeline data as argv.
        nul_files = name == 'find' and words[-1] == '-print0' and '-exec' not in words and '-print' not in words
        parts.append(compiled)
        if token:
            parts.append(token)
        previous, words = token, []
    return ' '.join(parts), sorted(checked)

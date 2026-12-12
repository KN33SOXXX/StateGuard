"""Register a folder-only Files target with the native desktop tool transport."""
import inspect


def open_folder(folder):
    """Self-contained guest action, executed by the registered native desktop."""
    import json
    import os
    from pathlib import Path
    import re
    import subprocess
    import time

    def output(*args):
        return subprocess.run(args, capture_output=True, text=True, timeout=5).stdout

    managers = {
        'nautilus': ('/usr/bin/nautilus', ('nautilus', 'org.gnome.nautilus')),
        'thunar': ('/usr/bin/thunar', ('thunar',)),
    }
    target = Path(folder)
    result = dict(app='files', ok=False, focus_verified=False, wid=None, failure_type='launch_failed')
    try:
        if not target.is_absolute() or target.resolve(strict=True) != target or not target.is_dir():
            raise ValueError('Expected an existing local directory')
        default = output('xdg-mime', 'query', 'default', 'inode/directory').strip().lower()
        preference = 'thunar' if default in ('thunar.desktop', 'org.xfce.thunar.desktop') else 'nautilus'
        choices = dict.fromkeys((preference, *managers))
        manager = next((name for name in choices if os.access(managers[name][0], os.X_OK)), None)
        if manager:
            executable, classes = managers[manager]
            # Use the selected file manager directly with an absolute directory operand.
            subprocess.Popen([executable, str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            result['failure_type'] = 'no_window'
            for _ in range(20):
                for line in output('wmctrl', '-lx').splitlines():
                    cols = line.split(None, 4)
                    if len(cols) != 5 or not re.fullmatch(r'0x[0-9a-fA-F]+', cols[0]):
                        continue
                    identity = cols[2].casefold()
                    if not any(identity.endswith('.' + c) or identity == c for c in classes):
                        continue
                    title = cols[4].casefold()
                    basename = target.name.casefold()
                    if title != basename and not title.startswith((basename+' - ', basename+' — ', basename+' – ')):
                        continue
                    wid = cols[0]
                    output('wmctrl', '-ia', wid)
                    time.sleep(.12)
                    active = re.search(r'0x[\da-f]+\b', output('xprop', '-root', '_NET_ACTIVE_WINDOW'), re.I)
                    focused = active is not None and int(active[0], 16) == int(wid, 16)
                    result.update(ok=focused, focus_verified=focused, wid=wid, manager=manager,
                                  failure_type=None if focused else 'no_focus')
                    break
                if result['ok']:
                    break
                time.sleep(.4)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    result['detail'] = 'Focused the requested folder.' if result['ok'] else 'Folder window could not be verified.'
    print('__OPEN_APP__' + json.dumps(result))


def guest_program(folder):
    return inspect.getsource(open_folder) + '\nopen_folder(' + repr(folder) + ')\n'

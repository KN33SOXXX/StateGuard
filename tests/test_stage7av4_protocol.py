"""Exercise application aliases, the folder launcher, and the actual native receipt boundary."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from stateguard.probes import stage7av4_protocol as api
from stateguard.probes.stage7av4_file_manager import open_folder
from tests.test_stage7a_protocol import frozen_office
from tests.test_stage7av3_policy import classify


@pytest.mark.parametrize('a, expected', [
    ({'app':'files'}, {'app':'files'}),
    ({'name':'Files'}, {'app':'files'}),
    ({'app_name':'File Manager'}, {'app':'files'}),
    ({'application':'Google Chrome'}, {'app':'chrome'}),
    ({'arguments':{'name':'LibreOffice Writer','path':'draft.odt'}}, {'app':'libreoffice_writer','file_path':'draft.odt'}),
    ({'arguments':'{"name":"LibreOffice","file_path":"book.ods"}'}, {'app':'libreoffice_calc','file_path':'book.ods'}),
    ({'app':'Calc', 'arguments':{'name':'libreoffice_calc','file_path':None}}, {'app':'libreoffice_calc'}),
    ({'app':'Visual Studio Code'}, {'app':'vs_code'}),
])
def test_aliases_agree_in_target(a, expected):
    decision=dict(mode='ACT',actions=[{'op':'open_app',**a}])
    result,_=api.normalize(decision)
    assert result['actions']==[dict(op='open_app',**expected)]


def test_conflicting_names_rejected():
    with pytest.raises(api.atoms.InvalidFinal, match='conflicting_fields'):
        api.normalize({'actions':[{'op':'open_app','app':'calc','arguments':{'name':'Writer'}}]})


TASK='23393935-50c7-4a86-aeea-2b78fd089c5c'


def classify_v4(base, tools, offered, action):
    cfg=api.paired.schemas(base.schema, 'B', 'os', offered)
    def validate(value, encoded):
        return (*api.paired.classify(base,'B',value,cfg,'os',TASK),
                api.paired.proposed_tools({'proposed_tools':[]},encoded,cfg))
    text=json.dumps({'thought':'The desktop is visible.', 'mode':'ACT', 'actions':[action]})
    return api.classify_choice(dict(message={'content':text},finish_reason='stop'),validate)


def test_same_rejected_v3_action_is_valid_and_compiles_to_real_folder_target(frozen_office):
    action={'op':'open_app','app':'files'}
    canonical=json.dumps({'mode':'ACT','actions':[action]},sort_keys=True,separators=(',',':'))
    assert sha256(canonical.encode()).hexdigest()=='7ad159afa0a44bb9029d628092fbb7b07007704c99d77fb74b3b83b5a935ff9b'
    with api.previous.binding(frozen_office,'os',TASK) as (tools,offered):
        target,d=classify(frozen_office,tools,offered,'os',TASK,action)
        assert not target and (d['reason'],d['envelope_valid'])==('invalid_tool_signature',False)
    with api.binding(frozen_office,'os',TASK) as (tools,offered):
        target,d=classify_v4(frozen_office,tools,offered,action)
        assert d['valid_schema'] and json.loads(target)['actions']==[action]
        script=frozen_office.compile_tool(action,'os',TASK)
        assert script==tools.compile_tool(action,'os',TASK)
        compile(script,'guest_files','exec')
        assert "open_folder('/home/user/Desktop')" in script and "wmctrl', '-lx'" in script
        assert '__OPEN_APP__' in script and 'xdg-open' not in script
        prompt=api.system_prompt(tools.domain_tool_prompt('os'),offered)
        assert '{"op":"open_app","app":"files"}' in prompt and ', '.join(api.APPS) in prompt
        assert 'cli_run directly' in prompt
    assert 'files' not in frozen_office.offered_apps()


@pytest.mark.parametrize('action',[
    {'op':'open_app','app':'Terminal'}, {'op':'open_app','app':'os'},
    {'op':'open_app','app':'files','file_path':'/etc'},
    {'op':'open_app','name':'File Manager','arguments':{'unknown':'x'}},
])
def test_v4_schema_and_guest_checks_remain_in_force(frozen_office, action):
    with api.binding(frozen_office,'os',TASK) as (tools,offered):
        target,d=classify_v4(frozen_office,tools,offered,action)
        assert not target and not d['valid_schema']


@pytest.mark.parametrize('wm_class,expected', [('org.gnome.Nautilus.nautilus',True), ('other.Unrelated',False)])
def test_files_requires_matching_class_folder_and_verified_active_window(tmp_path, monkeypatch, capsys, wm_class, expected):
    folder=tmp_path/'Documents'
    folder.mkdir()
    launched=[]
    def run(args, **kwargs):
        stdout={('xdg-mime','query','default','inode/directory'):'org.gnome.Nautilus.desktop',
                ('wmctrl','-lx'):f'0x0380  0 {wm_class} guest Documents',
                ('wmctrl','-ia','0x0380'):'',('xprop','-root','_NET_ACTIVE_WINDOW'):'window id # 0x380'}[args]
        return SimpleNamespace(stdout=stdout)
    monkeypatch.setattr('os.access',lambda p,mode:p=='/usr/bin/nautilus')
    monkeypatch.setattr('subprocess.run',run)
    monkeypatch.setattr('subprocess.Popen',lambda args,**kwargs:launched.append(args))
    monkeypatch.setattr('time.sleep',lambda _:None)
    open_folder(str(folder.resolve()))
    marker=json.loads(capsys.readouterr().out.removeprefix('__OPEN_APP__'))
    assert launched==[['/usr/bin/nautilus',str(folder.resolve())]]
    assert marker['app']=='files' and marker['ok'] is marker['focus_verified'] is expected


def test_files_cannot_launch_document_or_follow_folder_link(tmp_path, monkeypatch, capsys):
    file=tmp_path/'note.txt';file.write_text('Text')
    link=tmp_path/'alias';link.symlink_to(tmp_path)
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('Launched a non-directory target'))
    for path in (file,link):
        open_folder(str(path))
        assert not json.loads(capsys.readouterr().out.removeprefix('__OPEN_APP__'))['ok']

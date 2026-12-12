"""B-Struct-v2 wire, normalization and task scope without VM or HTTP access."""
import io
import json
from types import SimpleNamespace
from urllib.request import Request

import pytest
from stateguard.probes import stage6b_protocol as atoms
from stateguard.probes import stage6c_adapter as adapter
from stateguard.probes import stage6c_v2_protocol as legacy
from stateguard.probes import stage7a_protocol as new


def choice(ops, mode='ACT', finish='stop', **extra):
    return {'message': {'content': json.dumps(dict(thought='A document is visible.', mode=mode, actions=ops, **extra)),
                        'reasoning_content': 'PRIVATE CHANNEL'}, 'finish_reason': finish}


def validate(action, normalized):
    assert json.loads(normalized) == action
    for a in action['actions']:
        if a['op'] == 'cli_run' and a['command'] != 'ls .':
            return None, True, True, 'native_office_policy', []
    if bool(action['actions']) != (action['mode'] == 'ACT'):
        return None, True, False, 'mode_actions_mismatch', []
    return action, True, False, None, []


@pytest.mark.parametrize('op,want,reason', [
    ({'op':'cli_run','arguments':'{"cmd":"ls ."}'}, {'op':'cli_run','command':'ls .'}, 'encoded_parameter_object'),
    ({'op':'cli_run','cmd':'ls .','command':'ls .'}, {'op':'cli_run','command':'ls .'}, 'identical_parameter'),
    ({'op':'cli_run','command':'/usr/bin/ls .'}, {'op':'cli_run','command':'ls .'}, 'office_executable_spelling'),
    ({'op':'open_app','app_name':'LibreOffice','path':'book.ods'},
     {'op':'open_app','app':'libreoffice_calc','file_path':'book.ods'}, 'document_application'),
    ({'op':'open_app','app':'Visual Studio Code'}, {'op':'open_app','app':'vs_code'}, 'application_display_name'),
    ({'action':'calc_new_sheet','name':'Scratch'}, {'op':'office_tool','name':'calc_new_sheet',
     'arguments':'{"name":"Scratch"}'}, 'native_office_name'),
    ({'op':'office_tool','arguments':{'name':'calc_new_sheet','arguments':{'name':'Scratch'}}},
     {'op':'office_tool','name':'calc_new_sheet','arguments':'{"name":"Scratch"}'}, 'office_parameter_wrapper'),
])
def test_canonical_tool_shapes_go_through_the_validator(op,want,reason):
    seen = []
    def check(decision, normalized):
        seen.append(decision)
        return validate(decision, normalized)
    target, diag = new.classify_choice(choice([op]), check)
    assert json.loads(target)['actions'] == [want] == seen[0]['actions']
    assert diag['normalizations'] == [reason]


def test_tool_first_with_gui_suffix_only_executes_tool_and_reports_original_gui():
    tool = {'op':'cli_run','command':'ls .'}
    gui = {'op':'click','x':3,'y':4}
    text, diag = new.classify_choice(choice([tool,gui]), validate)
    assert json.loads(text)['actions'] == [tool]
    assert diag['normalizations'] == ['defer_gui_after_tool']
    assert diag['input_action_count'] == 2 and [r['kind'] for r in diag['proposed_ops']] == ['cli_run','gui']
    assert diag['valid_schema']
    assert not legacy.classify_choice(choice([tool,gui]), validate)[0]
    for ops in ([gui,tool], [tool,tool], [tool,{'op':'unknown'}], [gui] * 6):
        assert not new.classify_choice(choice(ops), validate)[0]


@pytest.mark.parametrize('ops',[None,{},[None],[{}],[{'op':'FINISH'}]])
def test_finish_only_discards_empty_placeholders(ops):
    target, diag = new.classify_choice(choice(ops, mode='FINISH'), validate)
    assert json.loads(target)['actions'] == [] and diag['normalizations'] == ['empty_finish_placeholder']
    assert not new.classify_choice(choice([{'op':'press','key':'enter'}],mode='FINISH'), validate)[0]


def test_conflicts_and_extra_args_cannot_silently_change_meaning():
    gui = {'op':'click','x':3,'y':4}
    txt, d = new.classify_choice(choice([gui],x=3), validate)
    assert json.loads(txt)['actions'] == [gui] and d['normalizations'] == ['identical_envelope_parameter']
    for incoming in (choice([gui],x=4), choice([gui],x=True), choice([gui],other=8),
                     choice([{'op':'cli_run','cmd':'ls .','command':'different'}])):
        assert not new.classify_choice(incoming,validate)[0]


def test_denied_leading_tool_cannot_fall_back_to_gui_or_retain_text():
    raw = choice([{'op':'cli_run','command':'PRIVATE COMMAND'}, {'op':'click','x':3,'y':4}])
    with new.validation_scope(validate):
        data = new.public_response(json.dumps({'choices':[raw]}).encode())
    ch = json.loads(data)['choices'][0]
    assert not ch['message']['content'] and b'PRIVATE' not in data
    assert ch['stage6c']['tool_semantic_rejected'] and ch['stage6c']['reason'] == 'native_office_policy'
    assert [r['kind'] for r in ch['stage6c']['semantic_rejected_ops']] == ['cli_run']


def test_length_never_inferred_or_executed():
    text, d = new.classify_choice(choice([{'op':'cli_run','command':'ls .'}],finish='length'),validate)
    assert not text and not d['valid_schema'] and d['reason'] == 'incomplete_generation'


def test_new_wire_budget_reaches_ledger(tmp_path):
    sample = new.sampling('json_object')
    assert sample == dict(enable_thinking=False,temperature=0.,top_p=1.,seed=0,max_tokens=1024)
    assert legacy.MAX_COMPLETION_TOKENS == 640 and new.MAX_PROMPT_TOKENS == 31744
    with pytest.raises(ValueError):
        new.sampling('prompt_only')
    snap = SimpleNamespace(id='f')
    client = SimpleNamespace(base_url='http://127.0.0.1:8110/v1', model_name='fixture',
                             max_prompt_length=31744, max_new_tokens=1024, timeout=1)
    def respond(req,timeout):
        body = json.loads(req.data)
        assert body['max_tokens']==1024 and not body['chat_template_kwargs']['enable_thinking']
        assert body['response_format']=={'type':'json_object'} and body['temperature']==body['seed']==0
        return io.BytesIO(new.public_response(json.dumps({'choices':[choice([{}],mode='FINISH')],
                                'usage':{'prompt_tokens':31744,'completion_tokens':10}}).encode()))
    base = SimpleNamespace(WIRE_BASE=client.base_url,WIRE_MODEL=client.model_name,
                           request=SimpleNamespace(Request=Request,urlopen=respond))
    with new.validation_scope(validate):
        out = adapter.generate(base,'B',client,snap,tmp_path,'json_object',lambda _: ([],{}),1,soft=True,protocol=new)
    assert out['valid_schema'] and out['decision']=={'mode':'FINISH','actions':[]}
    assert json.loads((tmp_path/'probe_policy.jsonl').read_text())['normalizations'] == ['empty_finish_placeholder']
    client.max_prompt_length = legacy.MAX_PROMPT_TOKENS
    with pytest.raises(adapter.paired.InputContextError):
        adapter.check_context(tmp_path,snap,'B',client,protocol=new)


def test_transcription_shares_prompt_geometry_and_task_identity():
    data={'task_id':'registered','domain':'os'}
    snapshot=SimpleNamespace(data=lambda: data)
    def prior(group,snap,mode):
        assert group=='B' and snap is snapshot and mode=='native'
        return [{'role':'system','content':'before'},{'role':'user','content':'same observation'}], {'sequence':2}
    msgs,geo = new.messages(SimpleNamespace(messages=prior), snapshot, 'os','registered',{'cli_run'},'')
    assert msgs[0]['content']==new.system_prompt('',{'cli_run'}) and 'cli_run(command' in msgs[0]['content']
    assert 'extract_info' not in msgs[0]['content']
    assert msgs[-1]['content']=='same observation' and geo=={'sequence':2}
    with pytest.raises(ValueError):
        new.messages(SimpleNamespace(messages=prior),snapshot,'other','registered',set(),'')


def test_registration_pins_both_manifest_hashes_and_excludes_other_tasks():
    domains=new._registered_domains()
    assert len(domains)==134 and domains['4127319a-8b79-4410-b58a-7a151e15f3d7']=='os'
    with pytest.raises(ValueError), new.binding(None,'os','not registered'):
        pass


@pytest.fixture
def frozen_office(monkeypatch):
    """Select the SHA-checked pre-existing Stage 6A policy for offline integration."""
    import importlib
    import os
    from pathlib import Path
    import sys
    from types import ModuleType

    directory = os.environ.get('STAGE7A_FROZEN_PROBE_TOOLS')
    if not directory and os.environ.get('SG_PAPER_ROOT'):
        directory = str(Path(os.environ['SG_PAPER_ROOT']) / 'stage6a_pivot_probe/tools')
    if not directory:
        pytest.skip('Requires the frozen Stage 6A policy and original Full MAS source')
    monkeypatch.syspath_prepend(directory)
    for key in ('probe_policy','probe_tools'):
        monkeypatch.delitem(sys.modules,key,raising=False)
    base = importlib.import_module('probe_policy')
    tools = new.paired.tool_module(base)
    assert Path(base.__file__).resolve().parent == Path(directory).resolve()
    native = tools.source_root()
    tools.catalog(str(native))  # includes both frozen launch digests
    for name in ('mm_agents','mm_agents.structagent','mm_agents.structagent.actions'):
        mod = ModuleType(name)
        mod.__path__ = [str(native.joinpath(*name.split('.')))]
        monkeypatch.setitem(sys.modules,name,mod)
    return base


@pytest.mark.parametrize('task,domain,proposal,witness', [
    ('4127319a-8b79-4410-b58a-7a151e15f3d7','os',
     {'op':'cli_run','cmd':"/usr/bin/find . -type f -name '*.php' -exec wc -l {} +"}, 'cli_run [fg]'),
    ('23393935-50c7-4a86-aeea-2b78fd089c5c','os',
     {'op':'cli_run','cmd':"mkdir -p collected && find pictures -type f -name '*.jpg' -exec cp {} collected \\;"},
     'cli_run [fg]'),
    ('37608790-6147-45d0-9f20-1137bb35703d','libreoffice_calc',
     {'action':'calc_split_text','sheet':'Data','src_col':'A','first_row':2,'last_row':5,
      'out_cols':['B','C','D'],'delimiter':' '}, 'op_split_text'),
    ('841b50aa-df53-47bd-a73a-22d3a9f73160','libreoffice_impress',
     {'action':'impress_set_notes','slide':1,'text':'Sample'}, 'op_impress_set_notes'),
    ('841b50aa-df53-47bd-a73a-22d3a9f73160','libreoffice_impress',
     {'action':'impress_set_background','slide':1,'color':'#808080'}, 'op_impress_set_background'),
])
def test_registered_gate_actions_compile_without_executing(frozen_office,task,domain,proposal,witness):
    import ast
    with new.binding(frozen_office,domain,task) as (tools,offered):
        cfg = new.paired.schemas(frozen_office.schema,'B',domain,offered)
        def check(act, normalized):
            return (*new.paired.classify(frozen_office,'B',act,cfg,domain,task),[])
        target,d = new.classify_choice(choice([proposal]),check)
        assert d['valid_schema'],d['reason']
        action=json.loads(target)['actions'][0]
        program=tools.compile_tool(action,domain,task)
        assert witness in program
        ast.parse(program)


def test_installed_student_and_desktop_use_frozen_scope_and_restore_hooks(frozen_office,tmp_path,monkeypatch):
    from integrations.structagent.dagger import DesktopAdapter
    from stateguard.dagger.policy import VLLMStudent

    task='23393935-50c7-4a86-aeea-2b78fd089c5c'
    domain='os'
    (tmp_path/'attempt.json').write_text(json.dumps({'task_id':task,'domain':domain}))
    pre_generate,pre_desktop=VLLMStudent.generate,DesktopAdapter.execute
    original_norm=frozen_office.normalize_tool
    snap=SimpleNamespace(id='s',data=lambda:{'task_id':task,'domain':domain})
    monkeypatch.setattr(frozen_office,'messages',lambda *args:([{'role':'system','content':'base'},
                                                                {'role':'user','content':'current frame'}],{}))
    responses=[]
    def transport(req,timeout):
        body=json.loads(req.data)
        assert body['max_tokens']==1024 and body['messages'][0]['content']==responses[0]
        return io.BytesIO(new.public_response(json.dumps({'choices':[choice([{'op':'cli_run','cmd':'/bin/ls .'}])],
                     'usage':{'prompt_tokens':123,'completion_tokens':28}}).encode()))
    monkeypatch.setattr(frozen_office.request,'urlopen',transport)
    with new.binding(frozen_office,domain,task) as (tools,offered):
        menu=tools.domain_tool_prompt(domain)
        responses.append(new.messages(frozen_office,snap,domain,task,offered,menu)[0][0]['content'])
    client=SimpleNamespace(base_url=frozen_office.WIRE_BASE,model_name=frozen_office.WIRE_MODEL,
                           max_new_tokens=1024,max_prompt_length=31744,timeout=1)
    with new.install_student(frozen_office,'B',tmp_path,reasoning_mode='json_object',domain=domain,task_id=task):
        result=VLLMStudent.generate(client,snap)
        assert result['valid_schema'] and result['decision']['actions']==[{'op':'cli_run','command':'ls .'}]
        assert frozen_office.normalize_tool is not original_norm
    assert VLLMStudent.generate is pre_generate and frozen_office.normalize_tool is original_norm
    def denied(_env):
        raise ValueError('test containment denied')
    with new.install_desktop(frozen_office,'B',domain=domain,task_id=task,check_containment=denied):
        assert DesktopAdapter.execute is not pre_desktop
        # The real checker runs before compiling or dispatching an operation.
        with pytest.raises(ValueError,match='test containment denied'):
            DesktopAdapter.execute(SimpleNamespace(task_id=task,env=None),result['decision']['actions'][0])
    assert DesktopAdapter.execute is pre_desktop and frozen_office.normalize_tool is original_norm

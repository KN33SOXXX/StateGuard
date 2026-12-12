"""The same registered B-Struct-v2 office operations validate and compile."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from stateguard.probes import stage7av3_protocol as protocol
from stateguard.probes import stage7av3_files as files
from stateguard.probes import stage7av3_office as office
from tests.test_stage7a_protocol import frozen_office


OS = '4127319a-8b79-4410-b58a-7a151e15f3d7'
PHOTOS = '23393935-50c7-4a86-aeea-2b78fd089c5c'
CALC = '37608790-6147-45d0-9f20-1137bb35703d'


def classify(base, tools, offered, domain, tid, action):
    cfg = protocol.paired.schemas(base.schema, 'B', domain, offered)
    def validate(value, encoded):
        return (*protocol.paired.classify(base, 'B', value, cfg, domain, tid),
                protocol.paired.proposed_tools({'proposed_tools': []},encoded,cfg))
    text = json.dumps(dict(thought='The document is visible.', mode='ACT', actions=[action]))
    return protocol.classify_choice(dict(message={'content':text},finish_reason='stop'), validate)


# Representative requests constructed from public task descriptions. The v2
# meter did not retain complete rejected student commands.
@pytest.mark.parametrize('domain,tid,action,witness', [
    ('os',OS,dict(op='cli_run',command="find . -type f -name '*.txt' -print0 | xargs -0 wc -l"), 'xargs -0 wc -l'),
    ('os',PHOTOS,dict(op='cli_run',command="mkdir -p /home/user/Documents/collected && "
                       "find /home/user/Pictures -type f -iname '*.jpg' -exec cp {} /home/user/Documents/collected \\;"), 'Pictures'),
    ('libreoffice_calc',CALC,dict(op='office_tool',name='calc_split_text',arguments=dict(
        sheet='Sheet1',src_col='A',first_row=2,last_row=6,out_cols=['B','C'],delimiter=' ')), 'op_split_text'),
    ('libreoffice_calc',CALC,dict(op='office_tool',name='calc_set_cell',arguments=dict(
        sheet='Sheet1',a1_ref='B1',formula='=SUM(A1:A6)')), '=SUM(A1:A6)'),
])
def test_registered_document_examples_pass_both_student_and_executor(frozen_office,domain,tid,action,witness):
    with protocol.binding(frozen_office, domain, tid) as (tools, offered):
        target, diag = classify(frozen_office, tools, offered, domain, tid, action)
        assert diag['valid_schema'], diag['reason']
        script = tools.compile_tool(json.loads(target)['actions'][0], domain, tid)
        ast.parse(script)
        assert witness in script


@pytest.mark.parametrize('command,want', [
    ("grep -F 'Total' /home/user/Documents/report.txt",'grep -F -- Total'),
    ("sed -n '1,3p' /tmp/work/input.txt",'1,3p'),
    ("awk '{s+=$2} END {print s}' /home/user/Downloads/data.tsv",'total += $2'),
    ("python3 -c 'import sys; print(sum(1 for line in open(sys.argv[1])))' /tmp/data.txt",'python3 -I'),
    ('mv -n /tmp/work/old.txt /home/user/Desktop/new.txt','mv -n --'),
])
def test_office_file_grammar_checks_native_guest_paths(frozen_office,command,want):
    with protocol.binding(frozen_office,'os',OS) as (tools, offered):
        op=dict(op='cli_run',command=command)
        accepted, diag=classify(frozen_office,tools,offered,'os',OS,op)
        assert diag['valid_schema'] and accepted
        result, paths=tools.guest_command(command,'os',OS)
        assert want in result and paths
        script = tools.compile_tool(op,'os',OS)
        assert '_office_node' in script
        assert ('def _owned_tmp' in script) == any(x.startswith('/tmp/') for x in paths)
        ast.parse(script)


@pytest.mark.parametrize('command', [
    'ls /etc', 'ls /home/user/.config', 'ls /tmp', 'ls /tmp/dbus-session/token.txt',
    'grep -F x /home/user/Documents/../.config/private.txt',
    "awk 'BEGIN {exit}' file.txt", "sed -n '1e' file.txt",
    "python3 -c 'print(43)' file.txt", "python3 task_script.py",
    'ls . | xargs -0 wc -l', 'find . -print | xargs -0 wc -l',
    'mv /home/user/Documents /home/user/Desktop', 'wc -l x.txt > /home/user/Desktop/out.txt',
])
def test_forbidden_targets_never_dispatch(frozen_office,command):
    with protocol.binding(frozen_office,'os',OS) as (tools,offered):
        op=dict(op='cli_run',command=command)
        target,diag=classify(frozen_office,tools,offered,'os',OS,op)
        assert not target and diag['tool_semantic_rejected']
        with pytest.raises(ValueError):
            tools.compile_tool(op,'os',OS)


def test_family_menu_matches_every_real_native_wire_handler(frozen_office):
    with protocol.binding(frozen_office,'libreoffice_calc',CALC) as (tools,offered):
        seen=set()
        for family in tools.FAMILIES:
            rows=office.menu(tools,'libreoffice_'+family)
            registered=tools.family_source(family)._WIRE_HANDLERS
            assert {row.partition(' ')[0] for row in rows}==set(registered)
            for row in rows:
                name,_,args=row.partition(' ')
                assert tools.office_args(dict(name=name,arguments=args)) is not None
                seen.add(name)
        assert seen==set(office.EXAMPLES)
        live_menu=tools.domain_tool_prompt('libreoffice_calc')
        prompt=protocol.system_prompt(live_menu,offered)
        assert 'calc_split_text {"sheet"' in prompt and 'src_col' in prompt
        assert 'impress_set_notes ' not in prompt and 'Each native LibreOffice operation' not in prompt
        assert 'extract_info' not in prompt


def test_known_office_name_requires_real_native_parameters(frozen_office):
    with protocol.binding(frozen_office,'libreoffice_calc',CALC) as (tools,offered):
        op=dict(op='office_tool',name='calc_split_text',arguments={'sheet':'Sheet1','src_col':'A'})
        out,diag=classify(frozen_office,tools,offered,'libreoffice_calc',CALC,op)
        assert not out and diag['reason']=='native_office_arguments'


@pytest.mark.parametrize('formula', ['=WEBSERVICE("example")', '=DDE("x";"A1:A3";"B")'])
def test_native_external_expression_limits_remain_active(frozen_office,formula):
    with protocol.binding(frozen_office,'libreoffice_calc',CALC) as (tools,offered):
        op=dict(op='office_tool',name='calc_set_cell',arguments=dict(sheet='Sheet1',a1_ref='A1',formula=formula))
        out,diag=classify(frozen_office,tools,offered,'libreoffice_calc',CALC,op)
        assert not out and diag['tool_semantic_rejected']


def test_owned_tmp_check_refuses_other_owner_before_tool():
    code=files.checked_program(lambda s,p:s, 'did_execute = True', ['/tmp/sample.txt'])
    with patch.object(Path,'exists',return_value=True), patch.object(Path,'lstat',return_value=SimpleNamespace(st_uid=-1)):
        with pytest.raises(ValueError, match='belongs to another user'):
            exec(code,{})


def test_new_protocol_restores_frozen_policy(frozen_office):
    tools=protocol.paired.tool_module(frozen_office)
    before=(tools.guest_command, tools.guest_path, tools.domain_tool_prompt, tools.restrictions, frozen_office.normalize_tool)
    with protocol.binding(frozen_office, 'os',OS):
        assert tools.guest_path is not before[1]
    assert before==(tools.guest_command, tools.guest_path, tools.domain_tool_prompt, tools.restrictions, frozen_office.normalize_tool)

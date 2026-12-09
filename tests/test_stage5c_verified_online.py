from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from PIL import Image
import pytest

from integrations.structagent.dagger import DesktopAdapter, FusionTeacherBackend, TeacherAccessError, measured_native_perceiver
from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.contracts import Observation, Progress, Scope
from stateguard.dagger.geometry import boxes_path, frame_boxes
from stateguard.dagger.public_progress import EpisodeProgress
from stateguard.dagger.teacher import TeacherOracle
from tests.test_dagger import CLICK, TASK, Env, Student
from tests.test_stage5b1_guided import Expert, passive


def picture(color, level=1):
    buf = BytesIO()
    Image.new('RGB',(1920,1080),color).save(buf, format='PNG',compress_level=level)
    return buf.getvalue()


def observe(directory, seq, color, controls, level=1):
    path = directory/f'observation_{seq:05d}.png'
    path.parent.mkdir(exist_ok=True)
    pixels = picture(color,level)
    path.write_bytes(pixels)
    return Observation(seq,str(path),hashlib.sha256(pixels).hexdigest(),controls)


def test_frozen_direction_freshness_and_image_equality(tmp_path):
    tracker = EpisodeProgress()
    first = observe(tmp_path,1,'white','push-button\tOK\tenabled\nlabel\tDec 8 13:48\t-')
    clock = observe(tmp_path,2,'black','push-button\tOK\tfocused,enabled\nlabel\tDec 8 14:03\t-')
    dialog = observe(tmp_path,3,'white','dialog\tSave as\tenabled\nentry\tFilename\tenabled')
    same = observe(tmp_path,4,'white',dialog.controls,9)
    def check(a,b,teacher=True):
        return tracker.transition(CLICK,a,b,Progress(),Scope('test'),teacher=teacher)
    z=check(first,clock)
    assert z['complete'] and z['pixels_changed'] and not z['semantic_controls_changed']
    assert not z['progress_observed'] and z['status']=='no_verified_progress'
    check(clock,dialog,teacher=False)
    assert not check(dialog,clock)['progress_observed']
    assert not check(clock,dialog)['progress_observed']
    assert dialog.image_sha256 != same.image_sha256 and not check(dialog,same)['pixels_changed']
    assert EpisodeProgress().transition(CLICK,clock,dialog,Progress(),Scope('new'),teacher=True)['progress_observed']
    missing=check(dialog,None)
    assert missing['status']=='progress_unknown' and not missing['complete'] and not missing['progress_observed']


def test_collector_journals_teacher_effects_and_keeps_student_input_clean(tmp_path):
    class Desktop(Env):
        def observe(self):
            self.seq+=1
            return observe(self.path,self.seq,'white' if self.seq==1 else 'black',
                           'push-button\tOpen\tenabled' if self.seq<3 else 'dialog\tSave as\tenabled')
        def check_progress(self,*args):
            return Progress()
    student=Student()
    action=dict(mode='ACT',actions=[CLICK,CLICK])
    c=Collector(student, Desktop(tmp_path/'frames'), passive(),Limits(2,4,2,60,takeover_events=4,takeover_actions=4),
                tmp_path/'ep',mode='train',teacher=TeacherOracle(Expert(action),mode='train'),
                max_takeover_actions_per_episode=4,verified_teacher_progress=True)
    rows,_=c.run(TASK,episode_id='ep')
    journal=[json.loads(s) for s in (tmp_path/'ep/transitions.jsonl').read_text().splitlines()]
    assert journal==[x for r in rows for x in r['execution']]
    assert [x['progress_observed'] for x in rows[0]['execution']]==[False,True]
    assert rows[0]['verified_takeover']==dict(landed_actions=2,progress_actions=1,complete=True)
    assert rows[0]['progress_observed'] is True
    assert not rows[1]['progress_observed']
    for prompt in student.inputs:
        assert all(key not in json.dumps(prompt) for key in ['progress_observed','progress_evidence','verified_takeover','bbox','perceiver_calls'])


def install_a11y(monkeypatch):
    # The installed native filter is used in production. Stub just its public
    # selector interface so the unit test also runs without a StructAgent install.
    package = ModuleType('mm_agents.structagent.utils.a11y_tree')
    ns='https://accessibility.ubuntu.example.org/ns/'
    public=SimpleNamespace(state_ns_ubuntu=ns+'state',component_ns_ubuntu=ns+'component',
        find_active_applications=lambda tree,state: ['Editor'],
        judge_node=lambda node,platform,check_image: node.tag=='push-button'
        and node.get('{'+ns+'state}visible')=='true' and node.get('{'+ns+'state}showing')=='true',
        linearize_accessibility_tree=lambda xml,platform:'tag\ttext\tstate\npush-button\tPrivate button\tenabled')
    package.accessibility_tree_handle=public
    monkeypatch.setitem(sys.modules,package.__name__,package)
    monkeypatch.setitem(sys.modules,package.__name__+'.accessibility_tree_handle',public)
    return ns


def test_geometry_is_frame_bound_redacted_and_not_a_student_observation(tmp_path,monkeypatch):
    ns=install_a11y(monkeypatch)
    visible='<push-button name="Private button" s:showing="true" s:visible="true" c:screencoord="(1900, 1050)" c:size="(40, 60)"/>'
    xml=(f'<desktop-frame xmlns:c="{ns}component" xmlns:s="{ns}state"><application name="Editor"><frame s:active="true">'
         +visible+visible+visible.replace('s:visible="true"','s:visible="false"')+'</frame></application>'
         +'<application name="Hidden">'+visible.replace('1900','120')+'</application></desktop-frame>')
    controls=iter([{'AT_SPI':xml},'<desktop-frame/>','tag\ttext\tstate','<broken'])
    ctl=SimpleNamespace(get_screenshot=lambda:picture('white'),get_accessibility_tree=lambda:next(controls))
    adapter=DesktopAdapter(SimpleNamespace(controller=ctl),tmp_path/'images',capture_control_boxes=True)
    for status,expected in [('observed',[{'role':'push-button','bbox':[1900,1050,1920,1080]}]),('observed',[]),
                            ('unavailable',[]),('unavailable',[])]:
        o=adapter.observe()
        evidence=json.loads(boxes_path(o.image).read_text())
        assert evidence==dict(sequence=o.sequence,image_sha256=o.image_sha256,width=1920,height=1080,status=status,boxes=expected)
        assert 'Private' not in json.dumps(evidence)
        assert not {'bbox','boxes','control_boxes'}.intersection(asdict(o))
    assert len(list((tmp_path/'images').rglob('observation_*.json')))==4


def test_native_perceiver_uses_current_frame_and_actual_metered_invocations():
    pixels=b'original frame';controls='tag\ttext\tstate\nentry\tSearch\t-'
    row={'observation':dict(sequence=4,image_sha256=hashlib.sha256(pixels).hexdigest(),controls=controls)}
    meter=SimpleNamespace(receipts=[]);calls=[]
    loop=SimpleNamespace(_linearize_obs_a11y=lambda obs,max_items:'native xml')
    def perceive(**kwargs):
        meter.receipts.append({'status':'returned'})
        return object()
    module=SimpleNamespace(perceive=perceive)
    with measured_native_perceiver(loop,module,row,meter,calls):
        assert loop._linearize_obs_a11y({'accessibility_tree':controls})==controls
        assert loop._linearize_obs_a11y({'accessibility_tree':'<desktop-frame/>'})=='native xml'
        module.perceive(screenshot_bytes=pixels)
        with pytest.raises(TeacherAccessError, match='different frame'):
            module.perceive(screenshot_bytes=b'another frame')
    assert module.perceive is perceive
    assert calls==[dict(image_sha256=row['observation']['image_sha256'],sequence=4,http_calls=1,returned_snapshot=True)]


def test_native_planner_done_proof_requires_task_level_branch_and_same_frame(tmp_path):
    class Native:
        all_done_after_step=False
        def _pa_advance_or_finish(self,*args):
            return 'DONE rejected by ledger; deferring to next turn for replan.', ['WAIT']
    backend=FusionTeacherBackend(tmp_path/'teacher',max_http_calls=2,deadline=0)
    agent=backend._make_label_agent(Native,[])()
    img=b'frame';frame=dict(snapshot_id='s',image_sha256=hashlib.sha256(img).hexdigest(),sequence=9)
    agent._dagger_terminal_frame=frame
    ctx=SimpleNamespace(step_idx=0,obs={'screenshot':img})
    agent._pa_advance_or_finish(ctx,None,'DONE',False)
    ctx.step_idx=2
    agent._pa_advance_or_finish(ctx,None,'CONTINUE',False)
    assert not hasattr(agent,'_dagger_terminal_proposal')
    agent._pa_advance_or_finish(ctx,None,'DONE',False)
    assert agent._dagger_terminal_proposal==dict(frame,source='native_task_planner',mode='DONE',disposition='ledger_deferred_wait')
    ctx.obs={'screenshot':b'late'}
    with pytest.raises(TeacherAccessError,match='different frame'):
        agent._pa_advance_or_finish(ctx,None,'DONE',False)

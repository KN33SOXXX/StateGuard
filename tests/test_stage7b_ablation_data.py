"""No GPU, teacher or VM is needed for the ablation data invariants."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from scripts import stage7b_ablation_data as data


def sample(n, score=1):
    atom=dict(op="click",x=n,y=20)
    obj=dict(thought="Inspect the visible control.",mode="ACT",actions=[atom])
    row=dict(task_id="task",event=n,attempt_id="one",image_sha256="frame",labels_sha256="labels",
             target=data.compact(obj),image_tokens=2040,prompt_tokens=2500,total_tokens=2505,target_tokens=5)
    proof=dict(task_id="task",event=n,attempt_id="one",pre_image_sha256="frame",labels_sha256="labels",
               canonical_action_sha256=data.identity(row)[-1],native_score=score,tier_name="1" if score==1 else "2b")
    return row,proof


class Tokenizer:
    def encode(self,text,add_special_tokens):
        if add_special_tokens or not text.endswith("<|im_end|>\n"):
            raise AssertionError("Unexpected suffix")
        return SimpleNamespace(ids=list(range(len(text))))


class TestAblationData(unittest.TestCase):
    def test_first_anchor_and_only_native_full(self):
        a,_=sample(1)
        b,z=sample(2)
        c,w=sample(3,.997741)
        d0,d1=data.retain([a,dict(a,attempt_id="two")],[a,b,c],[z,w])
        self.assertEqual(d0,[a])
        self.assertEqual(d1,[(b,z)])

    def test_score_contradiction(self):
        x,z=sample(1)
        for val in (0,.99999,None,True):
            with self.assertRaises(ValueError):
                data.retain([], [x], [dict(z,native_score=val)])

    def test_causal_index_identity(self):
        x,z=sample(1)
        for field in ("attempt_id","task_id","event","pre_image_sha256","canonical_action_sha256","labels_sha256"):
            with self.assertRaises(ValueError):
                data.retain([], [x], [dict(z,**{field:"altered"})])

    def test_rewrite_does_not_change_prompt_or_action(self):
        x,_=sample(2)
        prev=deepcopy(x)
        y=data.replace(x,"Select the indicated option.",Tokenizer())
        self.assertEqual(x,prev)
        self.assertEqual(data.identity(x),data.identity(y))
        self.assertNotEqual(x["labels_sha256"],y["labels_sha256"])
        self.assertEqual(y["total_tokens"],x["prompt_tokens"]+y["target_tokens"])

    def test_no_incomplete_or_truncated_rewrites(self):
        x,_=sample(2)
        for row,txt in ((dict(x,image_tokens=2039),"One"),(dict(x,prompt_tokens=8190),"One"),(x,""),(x,"word "*41)):
            with self.assertRaises(ValueError):
                data.replace(row,txt,Tokenizer())

    def test_private_reasons_not_copied(self):
        atom=dict(op="office_tool",name="calc_fill_column",arguments="{}")
        target=dict(mode="ACT",actions=[atom])
        thought=data.project(target,"Thought: calc_fill_column private-abc\nAction: calc_fill_column",False,"","")
        self.assertNotIn("private",thought)
        self.assertIn("column",thought)
        with self.assertRaises(ValueError):
            data.project(target,"Thought: unrelated\nAction: calc_fill_column",False,"","")

    def test_control_requires_public_binding(self):
        target=dict(mode="ACT",actions=[dict(op="click")])
        resp="Thought: Click the sheet tab.\nAction: click"
        self.assertNotIn("sheet",data.project(target,resp,False,"",""))
        self.assertIn("sheet",data.project(target,resp,False,"sheet tab",""))
        with self.assertRaises(ValueError):
            data.project(target,"Action: click",False,"sheet tab","")

    def test_done_requires_archived_verification(self):
        target=dict(mode="FINISH",actions=[])
        with self.assertRaises(ValueError):
            data.project(target,"done",False,"search","search")
        self.assertIn("search",data.project(target,"done",True,"search","search"))
        self.assertNotIn("search",data.project(target,"done",True,"","search"))

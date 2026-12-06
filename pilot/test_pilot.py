import copy
import unittest
from report import compare


def row(family, key, sibling, correct):
    return {"family":family,"id":key+sibling,"group":key,"question":"q","keys":["a","b"],
            "type":"choice","label":0,"p":[0.9,0.1] if correct else [0.1,0.9],
            "pair_id":key if family=="policy" else None,"sibling":sibling if family=="policy" else None}


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.base = []
        for f in ("routing","dates","policy","documents","paraphrase"):
            for i in range(10):
                for s in ("a","b") if f=="policy" else ("",):
                    self.base.append(row(f,f"{f}/{i}",s,i<5))
        self.perfect = [{**r,"p":[0.9,0.1]} for r in self.base]

    def test_equal_checkpoint_is_not_an_upgrade(self):
        d = compare(self.base,self.base)
        self.assertEqual(d["paired_ci95"],[0,0])
        self.assertFalse(d["quality_pass"])

    def test_clear_gain(self):
        self.assertTrue(compare(self.base,self.perfect)["quality_pass"])

    def test_same_id_with_changed_options_fails(self):
        changed = copy.deepcopy(self.perfect)
        changed[0]["keys"].reverse()
        with self.assertRaises(ValueError):
            compare(self.base,changed)

    def test_one_correct_policy_sibling_scores_zero(self):
        changed = copy.deepcopy(self.perfect)
        for r in changed:
            if r["family"]=="policy" and r["sibling"]=="b":
                r["p"]=[0.1,0.9]
        self.assertEqual(compare(self.base,changed)["candidate"]["accuracy"]["policy"],0)

    def test_document_regression_blocks_better_macro(self):
        changed = copy.deepcopy(self.perfect)
        for r in changed:
            if r["family"]=="documents":
                r["p"]=[0.1,0.9]
        d=compare(self.base,changed)
        self.assertGreater(d["macro_delta"],0.03)
        self.assertFalse(d["quality_pass"])


if __name__=="__main__":
    unittest.main()

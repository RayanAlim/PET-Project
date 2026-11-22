"""Turn a DDXPlus patient row into a short clinical text record.

The diagnosis is always the last line, so `prompt` (everything up to "Diagnosis:")
+ `target` (" " + name) gives a continuation-style diagnosis eval.
"""
import ast
import json
from collections import OrderedDict

from .ddx_phrases import BINARY, NONBINARY

SEX_WORD = {"F": "female", "M": "male"}

# Each template: (header, symptoms line, history line, diagnosis prefix).
TEMPLATES = [
    ("Patient: {age}-year-old {sex}.", "Symptoms: {sym}.", "History: {hist}.", "Diagnosis:"),
    ("Age {age}, sex {sex}.", "Presenting with: {sym}.", "Relevant history: {hist}.", "Final diagnosis:"),
    ("Case summary. Demographics: {sex}, {age} years.", "Findings: {sym}.", "Background: {hist}.", "Assessed diagnosis:"),
    ("Clinical note for a {age}-year-old {sex} patient.", "Reported: {sym}.", "Past history and risk factors: {hist}.", "Most likely diagnosis:"),
    # 4, 5: added in data v3 for the third owner; 0-3 are unchanged so v2 rebuilds identically
    ("Intake note: {sex}, age {age}.", "Complaints: {sym}.", "Risk profile: {hist}.", "Working diagnosis:"),
    ("Referral for a {sex} patient aged {age}.", "On interview: {sym}.", "Prior conditions and exposures: {hist}.", "Impression:"),
]


class Renderer:
    def __init__(self, evidences_path, conditions_path):
        self.ev = json.load(open(evidences_path))
        conds = json.load(open(conditions_path))
        # PATHOLOGY in the English CSVs already uses cond-name-eng; keep a map
        # from both names so either release works.
        self.patho_name = {}
        for c in conds.values():
            self.patho_name[c["condition_name"]] = c["cond-name-eng"]
            self.patho_name[c["cond-name-eng"]] = c["cond-name-eng"]
        missing = [k for k, v in self.ev.items() if v["data_type"] == "B" and k not in BINARY]
        missing += [k for k, v in self.ev.items() if v["data_type"] != "B" and k not in NONBINARY]
        if missing:
            raise ValueError(f"evidence codes without a label: {missing}")

    def phrases(self, evidences):
        """Return (symptom phrases, history phrases), skipping default values."""
        sym, hist = [], []
        grouped = OrderedDict()
        for item in evidences:
            if "_@_" in item:
                code, val = item.split("_@_")
                grouped.setdefault(code, []).append(val)
            else:
                grouped.setdefault(item, None)
        for code, vals in grouped.items():
            e = self.ev[code]
            dest = hist if e["is_antecedent"] else sym
            if vals is None:
                dest.append(BINARY[code])
                continue
            default = str(e["default_value"])
            vals = [v for v in vals if v != default]
            if not vals:
                continue
            meaning = e["value_meaning"]
            if meaning:
                words = [meaning[v]["en"] for v in vals]
                words = [{"Y": "yes", "N": "no"}.get(w, w) for w in words]
                dest.append(f"{NONBINARY[code]}: {', '.join(words)}")
            else:  # numeric 0-10 scale
                dest.append(f"{NONBINARY[code]}: {vals[0]}/10")
        return sym, hist

    def render(self, age, sex, pathology, evidences, template_id, extra_line=None):
        if isinstance(evidences, str):
            evidences = ast.literal_eval(evidences)
        sym, hist = self.phrases(evidences)
        head, sym_t, hist_t, diag_t = TEMPLATES[template_id]
        lines = [head.format(age=age, sex=SEX_WORD[sex])]
        if extra_line:
            lines.append(extra_line)
        lines.append(sym_t.format(sym="; ".join(sym) if sym else "none reported"))
        lines.append(hist_t.format(hist="; ".join(hist) if hist else "none reported"))
        prompt = "\n".join(lines) + "\n" + diag_t
        target = " " + self.patho_name[pathology]
        return prompt, target

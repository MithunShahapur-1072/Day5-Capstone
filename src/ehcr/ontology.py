"""Canonical medical entity resolution (Step 3).

Maps brand names, generics, ICD-10 / RxNorm / CPT codes and policy identifiers to
unified node IDs.  This is a compact, synthetic demo ontology; in production this
would be backed by UMLS / RxNorm / ICD-10-CM releases behind mcp-clinical-terminology.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

# id, type, name, aliases, codes, description
_E = [
    # ---- drugs (RxNorm RxCUI) ----
    ("drug:warfarin", "Drug", "Warfarin", ["Coumadin", "Jantoven"], {"rxnorm": "11289"}, "Vitamin K antagonist anticoagulant."),
    ("drug:apixaban", "Drug", "Apixaban", ["Eliquis"], {"rxnorm": "1364430"}, "Direct oral anticoagulant (factor Xa inhibitor)."),
    ("drug:rivaroxaban", "Drug", "Rivaroxaban", ["Xarelto"], {"rxnorm": "1114195"}, "Direct oral anticoagulant (factor Xa inhibitor)."),
    ("drug:clarithromycin", "Drug", "Clarithromycin", ["Biaxin"], {"rxnorm": "21212"}, "Macrolide antibiotic and strong CYP3A4 inhibitor."),
    ("drug:simvastatin", "Drug", "Simvastatin", ["Zocor"], {"rxnorm": "36567"}, "HMG-CoA reductase inhibitor (statin)."),
    ("drug:atorvastatin", "Drug", "Atorvastatin", ["Lipitor"], {"rxnorm": "83367"}, "HMG-CoA reductase inhibitor (statin)."),
    ("drug:amiodarone", "Drug", "Amiodarone", ["Pacerone", "Cordarone"], {"rxnorm": "703"}, "Class III antiarrhythmic."),
    ("drug:fluconazole", "Drug", "Fluconazole", ["Diflucan"], {"rxnorm": "4450"}, "Triazole antifungal."),
    ("drug:metformin", "Drug", "Metformin", ["Glucophage"], {"rxnorm": "6809"}, "Biguanide antihyperglycemic."),
    ("drug:lisinopril", "Drug", "Lisinopril", ["Zestril", "Prinivil"], {"rxnorm": "29046"}, "ACE inhibitor."),
    ("drug:spironolactone", "Drug", "Spironolactone", ["Aldactone"], {"rxnorm": "9997"}, "Potassium-sparing diuretic."),
    ("drug:ibuprofen", "Drug", "Ibuprofen", ["Advil", "Motrin"], {"rxnorm": "5640"}, "Non-steroidal anti-inflammatory drug."),
    ("drug:clopidogrel", "Drug", "Clopidogrel", ["Plavix"], {"rxnorm": "32968"}, "P2Y12 antiplatelet prodrug."),
    ("drug:omeprazole", "Drug", "Omeprazole", ["Prilosec"], {"rxnorm": "7646"}, "Proton pump inhibitor."),
    ("drug:empagliflozin", "Drug", "Empagliflozin", ["Jardiance"], {"rxnorm": "1545653"}, "SGLT2 inhibitor."),
    ("drug:semaglutide", "Drug", "Semaglutide", ["Ozempic", "Wegovy"], {"rxnorm": "1991302"}, "GLP-1 receptor agonist."),
    ("drug:sildenafil", "Drug", "Sildenafil", ["Viagra"], {"rxnorm": "136411"}, "PDE5 inhibitor."),
    ("drug:nitroglycerin", "Drug", "Nitroglycerin", ["Nitrostat"], {"rxnorm": "4917"}, "Organic nitrate vasodilator."),
    ("drug:digoxin", "Drug", "Digoxin", ["Lanoxin"], {"rxnorm": "3407"}, "Cardiac glycoside."),
    # ---- conditions (ICD-10-CM) ----
    ("cond:atrial_fibrillation", "Condition", "Atrial fibrillation", ["AFib", "A-fib"], {"icd10": "I48.91"}, "Supraventricular arrhythmia."),
    ("cond:ckd", "Condition", "Chronic kidney disease", ["CKD"], {"icd10": "N18.9"}, "Chronic kidney disease, unspecified."),
    ("cond:ckd_stage4", "Condition", "CKD stage 4", ["CKD stage IV", "chronic kidney disease stage 4"], {"icd10": "N18.4"}, "Severe CKD, eGFR 15-29 mL/min/1.73m2."),
    ("cond:type2_diabetes", "Condition", "Type 2 diabetes", ["T2DM", "type 2 diabetes mellitus"], {"icd10": "E11.9"}, "Type 2 diabetes mellitus without complications."),
    ("cond:hypertension", "Condition", "Hypertension", ["high blood pressure"], {"icd10": "I10"}, "Essential hypertension."),
    ("cond:heart_failure", "Condition", "Heart failure", ["HFrEF", "congestive heart failure"], {"icd10": "I50.9"}, "Heart failure, unspecified."),
    ("cond:hyperkalemia", "Condition", "Hyperkalemia", ["high potassium"], {"icd10": "E87.5"}, "Elevated serum potassium."),
    ("cond:gi_bleed", "Condition", "GI bleeding", ["gastrointestinal bleeding", "GI hemorrhage"], {"icd10": "K92.2"}, "Gastrointestinal hemorrhage."),
    ("cond:rhabdomyolysis", "Condition", "Rhabdomyolysis", [], {"icd10": "M62.82"}, "Breakdown of skeletal muscle."),
    # ---- outcomes ----
    ("outcome:bleeding", "Outcome", "Bleeding", ["bleeding risk", "hemorrhage"], {}, "Increased bleeding risk."),
    ("outcome:elevated_inr", "Outcome", "Elevated INR", ["INR elevation", "supratherapeutic INR"], {}, "INR above therapeutic range."),
    ("outcome:qt_prolongation", "Outcome", "QT prolongation", ["prolonged QT"], {}, "Delayed cardiac repolarization."),
    ("outcome:hypotension", "Outcome", "Severe hypotension", ["hypotension"], {}, "Dangerous drop in blood pressure."),
    # ---- enzymes / transporters ----
    ("enzyme:cyp3a4", "Enzyme", "CYP3A4", ["cytochrome P450 3A4"], {}, "Major hepatic drug-metabolizing enzyme."),
    ("enzyme:cyp2c9", "Enzyme", "CYP2C9", ["cytochrome P450 2C9"], {}, "Metabolizes warfarin S-enantiomer and NSAIDs."),
    ("enzyme:cyp2c19", "Enzyme", "CYP2C19", ["cytochrome P450 2C19"], {}, "Activates clopidogrel."),
    ("enzyme:pgp", "Enzyme", "P-glycoprotein", ["P-gp"], {}, "Efflux transporter."),
    # ---- labs / procedures ----
    ("lab:inr", "Lab", "INR", ["international normalized ratio"], {}, "Prothrombin time ratio used to monitor warfarin."),
    ("lab:egfr", "Lab", "eGFR", ["estimated glomerular filtration rate", "renal function"], {}, "Estimated glomerular filtration rate."),
    ("lab:hba1c", "Lab", "HbA1c", ["glycated hemoglobin", "CPT 83036"], {"cpt": "83036"}, "Glycated hemoglobin assay."),
    ("proc:cpt_93306", "Procedure", "Echocardiogram", ["CPT 93306", "TTE"], {"cpt": "93306"}, "Transthoracic echocardiography, complete."),
    # ---- policies ----
    ("policy:pa_anticoag", "Policy", "PA-ANTICOAG-001", [], {}, "Prior authorization policy for direct oral anticoagulants."),
    ("policy:pa_glp1", "Policy", "PA-GLP1-002", [], {}, "Prior authorization policy for GLP-1 receptor agonists."),
    ("policy:pa_sglt2", "Policy", "PA-SGLT2-003", [], {}, "Prior authorization policy for SGLT2 inhibitors."),
    ("policy:renal_dosing", "Policy", "REN-DOSE-004", [], {}, "Renal dose adjustment policy."),
    ("policy:ddi_alert", "Policy", "DDI-ALERT-005", [], {}, "Hard-stop drug-drug interaction alert policy."),
    ("policy:hipaa_breach", "Policy", "HIPAA-BREACH-006", ["breach notification"], {}, "Breach notification procedure."),
    ("policy:pa_imaging", "Policy", "PA-IMG-007", [], {}, "Prior authorization policy for advanced cardiac imaging."),
    ("policy:hipaa_minnec", "Policy", "HIPAA-MINNEC-008", ["minimum necessary"], {}, "Minimum-necessary access policy."),
    ("policy:disha_consent", "Policy", "DISHA-CONSENT-009", [], {}, "Purpose-specific digital health data consent policy."),
    # ---- regulations ----
    ("reg:hipaa", "Regulation", "HIPAA", [], {}, "US Health Insurance Portability and Accountability Act."),
    ("reg:disha", "Regulation", "DISHA", [], {}, "India's Digital Information Security in Healthcare framework."),
]


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    entity_id: str
    surface: str


@dataclass(frozen=True)
class OntEntity:
    id: str
    type: str
    name: str
    aliases: tuple
    codes: dict
    description: str


class Ontology:
    def __init__(self):
        self.entities: dict[str, OntEntity] = {}
        self._alias: dict[str, str] = {}
        self._codes: dict[str, str] = {}
        for eid, typ, name, aliases, codes, desc in _E:
            self.entities[eid] = OntEntity(eid, typ, name, tuple(aliases), dict(codes), desc)
            surfaces = [name, *aliases]
            for system, code in codes.items():
                self._codes[code.lower()] = eid
                if system == "rxnorm":
                    surfaces += [f"RxNorm {code}", f"RXCUI {code}"]
                elif system == "icd10":
                    surfaces += [code]
                elif system == "cpt":
                    surfaces += [f"CPT {code}", code]
            for s in surfaces:
                self._alias[s.lower()] = eid
        keys = sorted(self._alias, key=len, reverse=True)
        pattern = r"(?<![\w])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w])"
        self._rx = re.compile(pattern, re.IGNORECASE)

    def find_mentions(self, text: str) -> list[Mention]:
        return [Mention(m.start(), m.end(), self._alias[m.group(0).lower()], m.group(0)) for m in self._rx.finditer(text)]

    def entity_ids(self, text: str) -> list[str]:
        seen, out = set(), []
        for m in self.find_mentions(text):
            if m.entity_id not in seen:
                seen.add(m.entity_id)
                out.append(m.entity_id)
        return out

    def resolve(self, surface: str) -> str | None:
        s = surface.strip().lower()
        return self._alias.get(s) or self._codes.get(s) or (s if s in self.entities else None)

    def lookup_code(self, code: str) -> dict | None:
        eid = self._codes.get(code.strip().lower()) or self._alias.get(code.strip().lower())
        if not eid:
            return None
        e = self.entities[eid]
        return {"entity_id": eid, "name": e.name, "type": e.type, "codes": e.codes, "aliases": list(e.aliases)}

    def name(self, eid: str) -> str:
        e = self.entities.get(eid)
        return e.name if e else eid

    def canonicalize_text(self, text: str) -> str:
        """Replace every mention with its node-id token (used for embeddings/vocabulary unification)."""
        out, last = [], 0
        for m in self.find_mentions(text):
            out.append(text[last:m.start])
            out.append(" " + m.entity_id.replace(":", "_") + " ")
            last = m.end
        out.append(text[last:])
        return "".join(out)


@lru_cache(maxsize=1)
def get_ontology() -> Ontology:
    return Ontology()

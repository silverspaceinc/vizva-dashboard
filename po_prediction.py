"""PO prediction — candidate-level feature builder + scorer for the Vizva dashboard.

Used by the "PO Prediction" tab in Deep-Dive Analytics.

Model : ExtraTreesClassifier (500 trees, depth 6) shipped in models/po_model.joblib
X     : 17 count features + Technology_Code (ordinal) + 4 feedback-sentiment scores
y     : PO_Converted (1 = candidate received a PO)
Scope : UK only — Location is fixed at 0 (the model was trained on UK + US rows,
        but this deployment scores the UK dataset; there is no region selector).
        Candidates = those with at least one row in the last N days (default 30);
        features are computed over their FULL history in the dataset.
        Already-converted candidates (PO on record, bundle["converted_names"]) are excluded;
        rows that were in training are scored by the fold model that never saw them (bundle["fold_models"]),
        on their current features.

Feature rules are identical to the offline training pipeline (ml/build_features.py):
  * interview rows  = support_name == Interview Support (Mock Interview and every other task type excluded)
                      AND task_status == completed AND expert != Self
  * assessment rows = support_name == Assessment Support AND completed AND expert != Self
  * assessment type = keyword rules on feedback (Take Home > Technical > Behavioural;
                      Both when both match; Unknown excluded)
  * conversion      = any interview (same candidate + company, ANY status/any expert)
                      Interview Support only, dated within 0..45 days after the assessment
  * sentiment       = DistilBERT SST-2 score ((P(positive)-0.5) x 200, -100..+100) over completed,
                      non-Self feedback rows; mean over all / assessment / interview / Final-round texts
                      (missing sub-score falls back to Sent_All, then 0 = neutral)
  * similar cases   = KNN (default k=5) over the 1,301 training candidates (data/po_neighbours.csv):
                      weighted Euclidean distance over the 20 numeric features (weights = the model's
                      Gini importance, mean 1) + a penalty for a different technology (+0.75)
                      and market (+1.0, mixed UK+US pool); each neighbour
                      is returned with its REAL outcome (PO = 1 received a PO / 0 did not)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "models" / "po_model.joblib"

# ── Technology taxonomy (same 17 buckets, same ordering as training) ────────
TECH_TAXONOMY = [
    "DevOps, Cloud & Platform", "Data Analytics & BI", "Data Engineering", "Data Science & AI",
    "Software Engineering", "QA & Test Engineering", "Business Analyst", "Finance & Banking Analysis",
    "Cyber Security & SOC", "Marketing, Sales & BD", "Engineering (non-IT)", "Supply Chain & Operations",
    "Project & Programme Mgmt", "ERP & CRM Platforms", "Product Management", "Healthcare & Other",
    "Other / Unmapped",
]
TECH_CODE = {t: i for i, t in enumerate(sorted(TECH_TAXONOMY))}
OTHER_TECH_CODE = TECH_CODE["Other / Unmapped"]

FEATURES = ["Location", "Interviews", "Unique", "1st", "2nd", "3rd", "4th", "5th", "Screening",
            "Tech/Coding", "Final", "Tech_Assmt", "Tech_conv", "Behav_Assmt", "Behav_conv",
            "Assessments", "Converted", "Technology_Code",
            "Sent_All", "Sent_Assmt", "Sent_IV", "Sent_Final"]

FEATURE_LABELS = {
    "Final": "Final / on-site rounds", "Interviews": "Completed interviews", "2nd": "2nd rounds",
    "3rd": "3rd rounds", "Unique": "Unique company pairs", "Location": "Location (UK=0 / US=1)",
    "Tech/Coding": "Tech / coding rounds", "1st": "1st rounds", "Screening": "Screening rounds",
    "Tech_Assmt": "Technical assessments", "Converted": "Assessments converted", "Tech_conv": "Technical conversions",
    "Behav_Assmt": "Behavioural assessments", "Behav_conv": "Behavioural conversions", "Assessments": "Total assessments",
    "Technology_Code": "Technology (ordinal)", "4th": "4th rounds", "5th": "5th rounds",
    "Sent_All": "Feedback sentiment — all feedback", "Sent_Assmt": "Feedback sentiment — assessments",
    "Sent_IV": "Feedback sentiment — interviews", "Sent_Final": "Feedback sentiment — final rounds",
}

BUCKETS = ["1st", "2nd", "3rd", "4th", "5th", "Screening", "Tech/Coding", "Other", "Final"]

# ── Candidates that already have a PO on record (hard-coded, from the training table,
#    master_features.csv: PO_Converted = 1). They remain part of the model's training data;
#    they are only hidden from the prediction list because they have already converted.
#    Keys are normalised: strip -> lower -> collapse inner whitespace.
ALREADY_CONVERTED_KEYS = frozenset([
    "aayush limbodia", "abhinav chopra", "abhishek kumar sahu", "abhishek wadhwani",
    "adish betawar", "aditi surve", "aditya anil chavan", "adnan f momin",
    "aishwarya halvagal", "ajay karthik rao perala", "akanksha das", "akanksha devulapally",
    "akanksha panchaneni", "akhil kurella", "akhil reddy", "akhila nethi",
    "akkshara mohan", "akram asgar pathan", "akshay raskar", "akshitha emani",
    "alekya santoshi gayitri maddu", "alisha tibrewal", "alok kumar mishra", "amadeus martinez",
    "amish siwakoti", "amit bendale", "amogh kori", "amrutha gondhipalli",
    "anam ejaz", "ankita bhutkar", "ankita sahoo", "ankith reddy godala",
    "anna joyce tenali", "anurag kumar", "anurag maturu", "anusha gujjula",
    "apurva singh", "aravind mallaiahgari", "aravind reddy", "aravind siddartha kari",
    "archana kallakuri", "archana rodda", "archil chovatiya", "arun baddam",
    "aruna shrestha", "ashish nagaraju", "ashnaben rakeshbhai patel", "ashwini solanki",
    "atharva rishi", "atharva sandeep parte", "balkrishna mallikarjun", "bhagyesh patel",
    "bhanu shree ramaiahgiri", "bharathkumar deenadayalan", "bharati kadimi", "bhaumik purohit",
    "bhavya vishnubhaktula", "bhoomi ponakiya", "bikram baniya", "binu gaire",
    "chaitanya venkata jagan mohan", "chaitra daddolu", "charan teja vangapandu", "charitha pally",
    "chetana thanneru", "deepak meka", "deepali jain", "deepika mallampati",
    "denis ebere nyambi", "dhanush raj", "dhatri punyamurthula", "dhaval minesh patel",
    "dikesh kumar kantilal kanani", "dimple shruti amaraneni", "divya penumutchu", "divyalatha devanaboina",
    "divyang patel", "dominic devaratnam", "drashti panchal", "elsa weshi",
    "eman zindani", "evidence nchamukong", "fayaz ahmed shaik", "felagot desta",
    "francis atakora", "gamya rithika kolla", "ganesh patil", "gauthami bindu puppala",
    "giri bellam prasad", "gopichand tadapaneni", "gouthami venkatesh", "govardhan datta koripella",
    "greeshma jayanth", "hampi vakkantula", "hari krishna jarabani", "harika kata",
    "harika kondakindi", "harika thota", "harindra karri", "haripriya suryanarayana",
    "harishreddy anugu", "haritha brahmeswari reddy nakka", "harsha chandan reddy pakkireddy", "harsha kiran adapala",
    "harsha koganti", "harshada joshi", "harshini kosuri", "heena begum",
    "hema kurapati", "hemaraj jupudi", "hemish veeraboina", "himabindu miryala",
    "hitesh gupta", "humphrey awambeng", "ikra bagwan", "indira gorli",
    "jagadish babu kodiganti", "jagandeep singh", "jahnavi tirumala sitty", "janaki ramudu dadi",
    "janhavi khadgi", "janvisree puligundla", "jash unadkat", "jashwanth kumar enabothula",
    "jay soni", "jayapal reddy myaka", "jaykumar patel", "jeet rohit joshi",
    "jeevika", "jenish patel", "jithin mohammed", "jyothi priya murari",
    "kalyan patrudu", "kalyan ram poluri", "karan patil", "karthik gubba",
    "kavana venkatesh", "keano vispears", "keerthana gogineni", "keerthi kuncham",
    "khushboo zope", "kinza ateeq", "kiran kumar malla", "kisanet gebregziabher",
    "koteswara charan teja ayodhya", "kranti mahadev avhad", "krishna chaitanya emmala", "krishna kumaran",
    "krishna piyush pandya", "krishna sankaramani ramamoorthie", "krishna vikas meduri", "krishnaveni ranganath",
    "krupa patel", "kshitija suryavanshi", "kundana sai muthyala", "kusum malik",
    "lakshmi priyanka vishnumolakala", "lata pathange", "lavanya achanta", "maahi patel",
    "maaz syed", "macharla vinay reddy", "madathil geetanjali menon", "madhav ponnu durai",
    "madhuri somavarapu", "maithili solanki", "malav prashantbhai patel", "manan jignesh desai",
    "manashwini ambati", "manaswini kotapati", "maneesh reddy", "manekar akula",
    "mani rahul zallipalli", "manish reddy busireddy", "manoj chowdary", "mansi kaneria",
    "mansi patel", "mansiben patel", "mansoor shaik", "meehir ahire",
    "meghana agirishetty", "meghashree gundeti", "melaku mengistu haile", "midhun kesarapu",
    "minal kulkarni", "mohammad zubair shaik", "monil rawka", "mounica pentyala",
    "mounika abhilasha yenugula", "mounika kavadapu", "mounika rayapudi", "mounika vemula",
    "mourya allena venkata", "mugdha jadhav", "muhammad m hashmi", "naga pradeep dhanenkula",
    "namit rasalkar", "namratha ravipati", "namrutha vannampalli thimmareddy", "nandini kadiyala",
    "narasimha naidu kommi", "narasimha rao jalagam", "narendra babu k", "naresh balla",
    "naveen kumar mallemala", "naveen kumar somarowthu", "navya kanchisamudram", "nayana gugulothu",
    "neeharika bairi", "neha jaladi", "niharika pabbathi", "nike ojetola",
    "nikita makkena", "nikitha kommineni", "nirmal jain", "nishant karri",
    "nishanth reddy polu", "nishanth sura", "nishid joshi", "nitish reddy salla",
    "niveditha manne padmaraju", "niyazuddin shaik", "obehi ifeadi", "olufemi i afolami",
    "omkar jaywant talbar", "padmanaban rajan", "padmini gopisetti", "paparao karlapudi",
    "parankush randhar", "parth tikkiwal", "pavan kumar gajawada", "pavan kumar reddy bommareddy",
    "pavani devi nagabhairu", "pawan abburi", "piyush anand", "prachi upadhyay",
    "pradeep", "pradeep reddy kunta", "pramod begur nagaraj", "pranay krishna krishnakumar",
    "pranay kumar ganji", "pranay reddy nagula", "prashansa chaudhary", "prashanth ramesh",
    "pratik sunil kohok", "pratyush mohan", "prerna ninad deolekar", "pritpal singh bambrah",
    "priya nandivada", "priyam vaidya", "priyanka vanga", "prudhvi raj",
    "pulak jain", "purnabhishek sripathi", "pushpalatha bandapu", "ragha ramesh babu",
    "raghav soni", "raginee upadhyaya", "rahat bhuiyan", "raheel ahsan",
    "rahul brahmbhatt", "rahul maddula", "rahul sanjay agrawal", "rahul sharma",
    "rajesh patel", "rakesh mudigere rajanna", "ramon bolds", "ramya reddy mothe",
    "ramya sruthi reddy", "ranjith reddy velmareddy", "rashi vora", "ravi teja kasula",
    "ravi teja seera", "ravikanth gundala", "ravikiran katakam", "reethu goud panjula",
    "ria shrishti", "rishab jain", "risshikaa yantrapati", "robert ndum",
    "rohan umesh", "rohith billakanti", "roseanne boldsukh", "ruchit patel",
    "rutvi nar", "sadhana dobbala", "sahith damera", "sahithya godishala",
    "sahitya vidya laxmi grandhe", "sai kartheek mahankali", "sai keerthana gudimetla", "sai kiran uriti",
    "sai koushik teddu", "sai krishna jajula", "sai krishna kolla", "sai kumar bommareddy",
    "sai manikanta maram", "sai meghana suragani", "sai nikhil nagula", "sai pavan grandhi",
    "sai pavan kunda", "sai prasanna kumar kumaru", "sai pratheek taniparthy", "sai shashank boyanpally",
    "sai sree harsha perendra", "sai sree mannem", "sai supraj reddy", "sai vamsi krishna ramavarapu",
    "sai vishwas pathem", "sailakshmi paidimarla", "saketha kodali", "samhitha reddy",
    "sampada kiran chavan", "samuel ayotunde olayinka", "sana rafiq", "sandeep reddy",
    "sangamithra murugesan", "saniya sayyed", "sanjana thandra", "sanjana umashankar",
    "sanjay singh", "santhiya nagarajan", "sarita rayamajhi", "sarvarjon namazov",
    "satya sri puli", "saurabh tripathi", "sayona sebastian nettikadan", "shalini donthireddy",
    "sharada bhukya", "shashikanthji bussary", "shiek ausaf ali sayeed", "shilpitha prasad velamati",
    "shiva kumar dudaka", "shiva prasad manchikatla", "shivani badinehal reddy", "shivansh sharma",
    "shiwani deshmukh", "shravya dongala", "shravya maya", "shreya kulshrestha",
    "shubham thakur", "shubham yerpude", "siby babu", "siddartha gundrathi",
    "siddhantkumar maske", "siddhi vaibhav borole", "sindhu mitta", "sindhusha suggala",
    "sinduja alugubelly", "sirisha muppala", "siva ganesh rongala", "sivani josyula",
    "smit kalathiya", "smriti pradhan", "soma sekhar reddy dronadhula", "somya sharma",
    "sowjanya yalavarthi", "sowmyasree battu", "spurthy ramappa", "sravani muthyam",
    "sravya hanumanula", "sreehitha barlanka", "sreeja akuthota", "sri harsha kodali",
    "sri harsha reddy pothireddy", "sri ram gowd vuppala", "sri ram reddy", "sri siddhardha kurra",
    "sri vardhani jammalamadaka", "srijeeth reddy", "srinivas aravapalli", "srinivas reddy nagula",
    "srujan kumar kondi", "sruthi kanuka", "subhakar bobba", "sucharan reddy vadla",
    "suchitra reddy ambati", "sudheer dadala", "sujita raut", "sukeerthi nalla",
    "sukesh gajawada", "sukritin gupta", "sumaiya taj", "sumanth reddy alluri",
    "sumit sakarkar", "sunanda kusumanchi", "suneet jain", "suraj pawar vadeghar",
    "surya prakash", "swaroop srinivas", "swathi vangala", "syama venkata seshasai kota",
    "taha rizvi", "tanaya vivek mahakalkar", "tashi dolma gurung", "tasnim munir",
    "teja potturi", "thejasvi velaga", "trinadh rongala", "umama arif poonawala",
    "umesh mahajan", "urva surti", "vaidehi pandya", "vaishnavi khati",
    "valarmathi ganessin", "vamsi tallam", "varsha bobbili", "varshith reddy gopu",
    "varun kumar", "varun shewalkar", "ved vyas", "veda samhitha manne",
    "vedavathi thatikonda", "veenu balveer bishnoi", "venkata harun ganta", "venkata lakshmi madduru",
    "venkata naga sai neeharika surampudi", "venkata raghu teja kumar gollapudi", "venkata rathna nishanth dangethi", "venkata sai srimanth teja janapati",
    "vijaya durga bandi", "vikas sanhotra", "vinay baja", "vinay thamatam",
    "vinay vagu", "vineeth reddy chintala", "vinjal doshi", "vishwanath reddy yasa",
    "vivek kumar dodda", "yash kishor kawade", "yashita vajpayee", "yaswanth dommaraju",
    "yeswanth adduru", "yogeeswara rao battula", "zenith tenali",
])
INTERVIEW_SUPPORTS = {"interview support"}   # strict scope: Mock Interview rows are excluded
CONV_WINDOW_DAYS = 45

_TAKE_HOME = ["take-home", "take home", "takehome", "at home assessment", "home assessment"]
_TECH = ["technical", "coding", "code", "codes", "programming", "sql", "python", "java", "hackerrank",
         "codility", "algorithm", "data structure", "mcq", "mcqs", "test case", "skill-based",
         "skill based", "numerical", "aptitude", "dsa", "machine learning"]
_BEHAV = ["behavioural", "behavioral", "situational", "psychometric", "personality", "culture",
          "competency", "competenc", "star", "motivational", "leadership"]
_RX_TH = re.compile("|".join(re.escape(k) for k in _TAKE_HOME), re.I)
_RX_TECH = re.compile("|".join(r"\b" + re.escape(k).replace(r"\ ", r"\s+") + r"\w*" for k in _TECH), re.I)
_RX_BEH = re.compile("|".join(r"\b" + re.escape(k).replace(r"\ ", r"\s+") + r"\w*" for k in _BEHAV), re.I)


def _round_bucket(r) -> str:
    """Exactly the training rule (round_name trimmed/lowercased, priority order)."""
    if r is None:
        s = ""
    else:
        try:
            if pd.isna(r):
                s = ""
            else:
                s = str(r).strip().lower()
        except (TypeError, ValueError):
            s = str(r).strip().lower()
    if s in {"1", "1.0", "1st"}:
        return "1st"
    if s in {"2", "2.0", "2nd"}:
        return "2nd"
    if s in {"3", "3.0", "3rd"}:
        return "3rd"
    if s in {"4", "4.0", "4th"}:
        return "4th"
    if s in {"5", "5.0", "5th"}:
        return "5th"
    if "screen" in s:
        return "Screening"
    if any(k in s for k in ("technical", "coding", "system design")):
        return "Tech/Coding"
    if any(k in s for k in ("final", "on site", "onsite")):
        return "Final"
    return "Other"


def _classify_feedback(txt) -> str:
    t = txt if isinstance(txt, str) else ""
    if _RX_TH.search(t):
        return "Take Home"
    tech, beh = bool(_RX_TECH.search(t)), bool(_RX_BEH.search(t))
    if tech and beh:
        return "Both"
    if tech:
        return "Technical"
    if beh:
        return "Behavioural"
    return "Unknown"


def _mode_label(s):
    vc = s.value_counts()
    if vc.empty:
        return None
    return sorted(vc[vc == vc.max()].index.astype(str))[0]


def _cand_key_series(df) -> pd.Series:
    return (df["candidate_name"].astype("string").str.strip().str.lower()
            .str.replace(r"\s+", " ", regex=True))


# ── feedback sentiment: DistilBERT SST-2 (same definition as ml/build_sentiment_distilbert.py) ──
# The transformer is NOT loaded in the dashboard: every feedback text of the UK export was scored
# offline and ships as a hash -> score memo (data/distilbert_memo.json, sha1(text)[:16]).
# A text that is not in the memo (brand-new feedback) uses the calibrated VADER fallback fitted on
# 2,823 UK texts (bundle["sentiment_fallback"]): score = intercept + slope * vader_score.
_SENT_MEMO_FILE = Path(__file__).resolve().parent / "data" / "distilbert_memo.json"
_SENT_MEMO = None
_SENT_VADER = None
_FALLBACK_SLOPE = 0.4612
_FALLBACK_INTERCEPT = -17.716


def _get_sent_memo():
    """DistilBERT score memo: sha1(text)[:16] -> (P(positive)-0.5)*200 on -100..+100."""
    global _SENT_MEMO
    if _SENT_MEMO is None:
        _SENT_MEMO = {}
        try:
            with open(_SENT_MEMO_FILE, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                _SENT_MEMO = {k: float(v) for k, v in data.items()}
        except Exception:
            pass
    return _SENT_MEMO


def score_feedback_text(text):
    """DistilBERT sentiment on -100..+100 (1 decimal); VADER fallback for unseen texts."""
    global _SENT_VADER
    if not isinstance(text, str) or not text.strip():
        return None
    import hashlib
    key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]
    memo = _get_sent_memo()
    val = memo.get(key)
    if val is not None:
        return val
    if _SENT_VADER is None:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        _SENT_VADER = SentimentIntensityAnalyzer()
    val = round(_FALLBACK_INTERCEPT + _FALLBACK_SLOPE * (_SENT_VADER.polarity_scores(text)["compound"] * 100), 1)
    memo[key] = val
    return val


def build_candidate_features(df, location: int = 0) -> pd.DataFrame:
    """One row per candidate with the model features (+ descriptive columns).

    df needs: candidate_name, support_name, task_status, round_name, expert_name,
    date, feedback; optional company_canon / company_name / tech_canon.
    """
    need = ["candidate_name", "support_name", "task_status", "round_name", "expert_name", "date"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError("build_candidate_features: missing column(s): " + ", ".join(missing))

    d = pd.DataFrame(index=df.index)
    d["cand"] = df["candidate_name"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    d["cand_raw"] = df["candidate_name"].astype("string").str.strip().str.lower()   # pre-collapse spelling (training key)
    if "company_canon" in df.columns:
        comp = df["company_canon"].astype("string")
        if "company_name" in df.columns:
            comp = comp.fillna(df["company_name"].astype("string"))
    elif "company_name" in df.columns:
        comp = df["company_name"].astype("string")
    else:
        comp = pd.Series(pd.NA, index=df.index, dtype="string")
    d["comp"] = comp.str.strip().str.lower().str.replace(r"\s+", " ", regex=True).fillna("")
    d["support"] = (df["support_name"].astype("string").str.strip().str.lower()
                    .str.replace(r"\s+", " ", regex=True))
    d["status"] = df["task_status"].astype("string").str.strip().str.lower()
    d["round"] = df["round_name"].astype("string") if "round_name" in df.columns else pd.Series(pd.NA, index=df.index, dtype="string")
    d["expert"] = df["expert_name"].astype("string").str.strip().str.lower()
    d["date"] = pd.to_datetime(df["date"], errors="coerce")
    d["feedback"] = df["feedback"] if "feedback" in df.columns else pd.Series(None, index=df.index, dtype="object")
    if "tech_canon" in df.columns:
        d["tech"] = df["tech_canon"].astype("string")
    elif "candidate_technology" in df.columns:
        d["tech"] = df["candidate_technology"].astype("string")
    else:
        d["tech"] = pd.Series(pd.NA, index=df.index, dtype="string")

    d["is_self"] = d["expert"].eq("self").fillna(False).astype(bool)
    d["cand_key"] = d["cand"].str.lower().str.replace(r"\s+", " ", regex=True)
    d = d[d["cand"].notna() & (d["cand"].str.len() > 0)].copy()

    out = pd.DataFrame(index=pd.Index(sorted(d["cand_key"].dropna().unique()), name="cand_key"))

    # ── interviews: completed, non-Self ────────────────────────────────
    iv = d[d["support"].isin(INTERVIEW_SUPPORTS) & d["status"].eq("completed") & (~d["is_self"])].copy()
    iv["bucket"] = iv["round"].map(_round_bucket).astype(str)
    if iv.empty:
        bcounts = pd.DataFrame(columns=BUCKETS, dtype=float)
    else:
        bcounts = (iv.groupby(["cand_key", "bucket"]).size().unstack(fill_value=0)
                   .reindex(columns=BUCKETS, fill_value=0))
    for b in BUCKETS:
        out[b] = bcounts[b].reindex(out.index).fillna(0).astype(int) if b in bcounts.columns else 0
    out["Interviews"] = out[BUCKETS].sum(axis=1).astype(int)
    out["Unique"] = (iv.drop_duplicates(subset=["cand_key", "comp"]).groupby("cand_key").size()
                     .reindex(out.index).fillna(0).astype(int)) if not iv.empty else 0
    out["First Interview Date"] = (iv.groupby("cand_key")["date"].min().dt.strftime("%Y-%m-%d")
                                   .reindex(out.index)) if not iv.empty else pd.NA

    # ── assessments: completed, non-Self, classified from feedback ─────
    asr = d[d["support"].eq("assessment support") & d["status"].eq("completed") & (~d["is_self"])].copy()
    asr["category"] = asr["feedback"].map(_classify_feedback)
    asr = asr[asr["category"] != "Unknown"].dropna(subset=["date"]).copy()

    tgt = d[d["support"].isin(INTERVIEW_SUPPORTS)].dropna(subset=["date"])
    tgt = tgt[tgt["comp"].astype(str).str.len() > 0]   # training dropped interview targets without a company
    tgt["cand_raw_key"] = tgt["cand_key"]   # same collapsed key on both sides (v28.15)
    tgt_map = tgt.groupby(["cand_raw_key", "comp"])["date"].apply(lambda s: np.sort(s.values)).to_dict()

    def _converted(row) -> int:
        arr = tgt_map.get((row["cand_key"], row["comp"]))
        if arr is None:
            return 0
        lo = np.datetime64(row["date"])
        hi = np.datetime64(row["date"] + pd.Timedelta(days=CONV_WINDOW_DAYS))
        return int(bool(((arr >= lo) & (arr <= hi)).any()))

    if len(asr):
        asr["converted"] = asr.apply(_converted, axis=1).astype(int)
    else:
        asr["converted"] = pd.Series(dtype=int)
    asr["tech_side"] = asr["category"].isin(["Technical", "Both", "Take Home"]).astype(int)

    tech_as, beh_as = asr[asr["tech_side"] == 1], asr[asr["tech_side"] == 0]
    out["Tech_Assmt"] = tech_as.groupby("cand_key").size().reindex(out.index).fillna(0).astype(int)
    out["Tech_conv"] = tech_as.groupby("cand_key")["converted"].sum().reindex(out.index).fillna(0).astype(int)
    out["Behav_Assmt"] = beh_as.groupby("cand_key").size().reindex(out.index).fillna(0).astype(int)
    out["Behav_conv"] = beh_as.groupby("cand_key")["converted"].sum().reindex(out.index).fillna(0).astype(int)
    out["Assessments"] = out["Tech_Assmt"] + out["Behav_Assmt"]
    out["Converted"] = out["Tech_conv"] + out["Behav_conv"]

    # ── feedback sentiment: completed, non-Self, scope-only (Assessment + Interview Support) ──
    _sent = d[d["status"].eq("completed") & (~d["is_self"])
              & d["support"].isin(INTERVIEW_SUPPORTS | {"assessment support"})].copy()
    _sent["_fb"] = _sent["feedback"].fillna("").astype(str).str.strip()
    _blank = _sent["_fb"].str.lower().isin(["", "-", "nan", "none", "null", "na", "n/a", "0"])
    _sent = _sent[~_blank].copy()
    if len(_sent):
        _sent["_s"] = [score_feedback_text(t) for t in _sent["_fb"]]
        out["Sent_All"] = _sent.groupby("cand_key")["_s"].mean().reindex(out.index)
        out["Sent_Assmt"] = (_sent[_sent["support"].eq("assessment support")]
                             .groupby("cand_key")["_s"].mean().reindex(out.index))
        _isfin = _sent["round"].map(_round_bucket).astype(str).eq("Final")
        _isiv = _sent["support"].isin(INTERVIEW_SUPPORTS)
        out["Sent_IV"] = (_sent[_isiv & (~_isfin)]
                          .groupby("cand_key")["_s"].mean().reindex(out.index))
        out["Sent_Final"] = (_sent[_isiv & _isfin]
                             .groupby("cand_key")["_s"].mean().reindex(out.index))
    else:
        for _c in ("Sent_All", "Sent_Assmt", "Sent_IV", "Sent_Final"):
            out[_c] = np.nan
    for _c in ("Sent_Assmt", "Sent_IV", "Sent_Final"):
        out[_c] = out[_c].fillna(out["Sent_All"])
    for _c in ("Sent_All", "Sent_Assmt", "Sent_IV", "Sent_Final"):
        out[_c] = out[_c].fillna(0.0).round(1)

    # ── technology (per-candidate mode of tech_canon → ordinal code) ───
    tech_per_cand = d.groupby("cand_key")["tech"].agg(_mode_label).reindex(out.index)
    out["Technology"] = tech_per_cand.fillna("Other / Unmapped").astype(str)
    out["Technology_Code"] = (tech_per_cand.map(lambda x: TECH_CODE.get(str(x).strip(), OTHER_TECH_CODE))
                              .reindex(out.index).fillna(OTHER_TECH_CODE).astype(int))

    out["Location"] = int(location)

    # ── descriptive columns for the UI ────────────────────────────────
    out.insert(0, "Candidate", d.groupby("cand_key")["cand"].agg(_mode_label).reindex(out.index))
    out["Last Activity"] = d.groupby("cand_key")["date"].max().dt.strftime("%Y-%m-%d").reindex(out.index)
    out["Total Rows"] = d.groupby("cand_key").size().reindex(out.index).fillna(0).astype(int)
    out["cand_key"] = out.index.astype(str)
    return out.reset_index(drop=True)


def active_candidate_keys(df, window_days: int = 30, anchor=None):
    """Candidate keys with at least one row in [anchor - window, anchor]."""
    dates = pd.to_datetime(df["date"], errors="coerce")
    end = pd.Timestamp(anchor).normalize() if anchor is not None else pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=window_days)
    mask = (dates >= start) & (dates <= end)
    fallback = False
    if not mask.any():
        latest = dates.max()
        if pd.isna(latest):
            return set(), start, end, fallback
        end = pd.Timestamp(latest).normalize()
        start = end - pd.Timedelta(days=window_days)
        mask = (dates >= start) & (dates <= end)
        fallback = True
    keys = _cand_key_series(df)[mask].dropna().unique().tolist()
    return set(keys), start, end, fallback


# ── model loading (cached once per Streamlit process) ──────────────────────
def _load_bundle(path=None):
    import joblib
    p = Path(path) if path else MODEL_PATH
    if not p.exists():
        raise FileNotFoundError("PO model not found at " + str(p) +
                                " — commit models/po_model.joblib to the repo.")
    return joblib.load(p)


try:
    import streamlit as _st
    load_po_model = _st.cache_resource(show_spinner=False)(_load_bundle)
except Exception:                                            # pragma: no cover
    load_po_model = _load_bundle


# ── similar cases (KNN over the 1,301 training candidates) ─────────────────
# data/po_neighbours.csv = the training table the model was fitted on (name, technology,
# region, the 22 model features, actual PO label 1/0). For any scored candidate the k
# nearest rows are returned with their real outcome → "3 of 5 similar cases got a PO".
NEIGHBOURS_PATH = Path(__file__).resolve().parent / "data" / "po_neighbours.csv"

SIM_FEATURES = ["Interviews", "Unique", "1st", "2nd", "3rd", "4th", "5th", "Screening",
                "Tech/Coding", "Final", "Tech_Assmt", "Tech_conv", "Behav_Assmt", "Behav_conv",
                "Assessments", "Converted", "Sent_All", "Sent_Assmt", "Sent_IV", "Sent_Final"]
SIM_TECH_PENALTY = 0.75     # extra distance when the technology bucket differs (z-units)
SIM_REGION_PENALTY = 1.0    # extra distance when the market differs (mixed UK+US pool only)
# weights = the shipped model's Gini importance as a share of the total (mean 1), so
# "similar" means "similar in the features that actually drive PO conversion".
# Validated leave-one-out on the training table: the similar-PO rate alone ranks candidates
# at ROC-AUC 0.72 (k=5) / 0.74 (k=10) — supporting evidence beside the model, not a 2nd model.
SIM_WEIGHTS = {"Interviews": 2.229,
               "Unique": 0.797,
               "1st": 0.330,
               "2nd": 3.040,
               "3rd": 1.579,
               "4th": 0.040,
               "5th": 0.080,
               "Screening": 0.238,
               "Tech/Coding": 0.559,
               "Final": 6.873,
               "Tech_Assmt": 0.288,
               "Tech_conv": 0.284,
               "Behav_Assmt": 0.242,
               "Behav_conv": 0.149,
               "Assessments": 0.267,
               "Converted": 0.244,
               "Sent_All": 0.776,
               "Sent_Assmt": 0.248,
               "Sent_IV": 1.100,
               "Sent_Final": 0.637}

_NEIGHBOURS = None


def load_neighbour_pool():
    """Training candidates with their real PO outcome — the pool similar cases come from."""
    global _NEIGHBOURS
    if _NEIGHBOURS is None:
        if not NEIGHBOURS_PATH.exists():
            raise FileNotFoundError(
                "Similar-case pool not found at " + str(NEIGHBOURS_PATH) +
                " — commit data/po_neighbours.csv to the repo.")
        ref = pd.read_csv(NEIGHBOURS_PATH)
        ref = ref.loc[:, ~ref.columns.duplicated()]
        for c in SIM_FEATURES + ["Location"]:
            ref[c] = pd.to_numeric(ref[c], errors="coerce").fillna(0.0)
        ref["PO"] = pd.to_numeric(ref["PO"], errors="coerce").fillna(0).astype(int)
        _NEIGHBOURS = ref
    return _NEIGHBOURS


def _neighbour_scale(ref):
    """Mean / std (population) of the similarity features over the whole training pool."""
    mu = ref[SIM_FEATURES].mean().to_numpy(dtype=float)
    sd = ref[SIM_FEATURES].std(ddof=0).replace(0, 1.0).to_numpy(dtype=float)
    return mu, sd


def similar_cases(row, k=5, pool="all", ref=None, scale=None):
    """The k most similar training candidates to one scored candidate (KNN).

    Distance = weighted Euclidean over the z-scored 20 numeric features (16 counts + 4
    DistilBERT sentiment scores; weights = the model's Gini importance, mean 1), plus SIM_TECH_PENALTY² when the technology differs and, with the mixed
    UK+US pool, SIM_REGION_PENALTY² when the market differs.  The candidate is
    never its own neighbour.  Returns Candidate, Outcome, Region, Technology, Distance,
    the headline features and the ACTUAL PO label (1 = received a PO, 0 = did not).
    """
    ref = load_neighbour_pool() if ref is None else ref
    mu, sd = _neighbour_scale(ref) if scale is None else scale
    uk_only = str(pool).lower().startswith("uk")
    cand = ref[ref["Region"].astype(str).str.upper().eq("UK")].copy() if uk_only else ref.copy()
    key = str(row.get("cand_key", "") or "").strip().lower()
    if key:
        cand = cand[cand["cand_key"].astype(str).str.strip().str.lower().ne(key)]
    x = pd.to_numeric(pd.Series(row), errors="coerce").reindex(SIM_FEATURES).fillna(0.0).to_numpy(dtype=float)
    z = (cand[SIM_FEATURES].to_numpy(dtype=float) - mu) / sd
    w = np.array([SIM_WEIGHTS[f] for f in SIM_FEATURES], dtype=float)
    d2 = (((z - (x - mu) / sd) ** 2) * w).sum(axis=1)
    d2 = d2 + (cand["Technology"].astype(str).str.strip()
               .ne(str(row.get("Technology", "")).strip()).to_numpy() * (SIM_TECH_PENALTY ** 2))
    if not uk_only:
        d2 = d2 + (cand["Location"].astype(int).ne(int(row.get("Location", 0) or 0)).to_numpy()
                   * (SIM_REGION_PENALTY ** 2))
    cand = cand.assign(Distance=np.sqrt(d2)).sort_values("Distance", kind="mergesort").head(max(int(k), 1))
    out = pd.DataFrame({
        "Candidate": cand["Candidate"].astype(str).to_numpy(),
        "Outcome": np.where(cand["PO"].astype(int).to_numpy() == 1, "PO (1)", "No PO (0)"),
        "Region": cand["Region"].astype(str).to_numpy(),
        "Technology": cand["Technology"].astype(str).to_numpy(),
        "Distance": cand["Distance"].round(2).to_numpy(),
        "Interviews": cand["Interviews"].astype(int).to_numpy(),
        "Unique": cand["Unique"].astype(int).to_numpy(),
        "Final": cand["Final"].astype(int).to_numpy(),
        "Assessments": cand["Assessments"].astype(int).to_numpy(),
        "Converted": cand["Converted"].astype(int).to_numpy(),
        "Sent_All": cand["Sent_All"].astype(float).round(1).to_numpy(),
        "PO": cand["PO"].astype(int).to_numpy(),
    })
    return out.reset_index(drop=True)


def add_similar_columns(frame, k=5, pool="all", ref=None):
    """Add Similar_PO_Rate (share of the k neighbours who got a PO), Similar_Cases ('3/5')
    and Similar_Nearest_Distance to a scored-candidate frame."""
    if frame is None or not len(frame):
        return frame
    ref = load_neighbour_pool() if ref is None else ref
    scale = _neighbour_scale(ref)
    out = frame.copy()
    rates, cases, near, ponames = [], [], [], []
    for _, r in out.iterrows():
        s = similar_cases(r, k=k, pool=pool, ref=ref, scale=scale)
        n = len(s)
        npos = int(s["PO"].sum()) if n else 0
        rates.append(round(npos / n, 4) if n else np.nan)
        cases.append(str(npos) + "/" + str(n) if n else "")
        near.append(float(s["Distance"].iloc[0]) if n else np.nan)
        pos = s.loc[s["PO"] == 1, "Candidate"].tolist() if n else []
        ponames.append((", ".join(pos[:3]) + (" +" + str(len(pos) - 3) + " more" if len(pos) > 3 else ""))
                       if pos else "—")
    out["Similar_PO_Rate"] = rates
    out["Similar_Cases"] = cases
    out["Similar_PO_Cases"] = ponames
    out["Similar_Nearest_Distance"] = near
    return out


def score_candidates(df, window_days: int = 30, anchor=None, location: int = 0, bundle=None,
                     include_converted: bool = False, sim_k: int = 5, sim_pool: str = "all",
                     sim_ref=None):
    """Score every candidate active in the window → DataFrame + meta dict.

    location is fixed at 0 (UK). Two safeguards against leakage:
      * already-converted candidates (PO on record) are EXCLUDED from the list
        unless include_converted=True — "will they get a PO" is moot for them;
      * candidates that were rows of the training table are scored with their
        OUT-OF-FOLD model prediction (bundle["fold_models"] + bundle["fold_of"]) instead of the in-sample one,
        because the shipped model was refit on all 1,301 training rows.
    """
    bundle = bundle or load_po_model()
    keys, start, end, fell_back = active_candidate_keys(df, window_days, anchor)
    feats = build_candidate_features(df, location=location)
    feats = feats[feats["cand_key"].isin(keys)].copy()

    cols = ["Candidate", "Technology", "Interviews", "Unique", "1st", "2nd", "3rd", "Screening",
            "Tech/Coding", "Final", "Tech_Assmt", "Tech_conv", "Behav_Assmt", "Behav_conv",
            "Assessments", "Converted", "Sent_All", "First Interview Date", "Last Activity", "Total Rows"]
    cols = [c for c in cols if c in feats.columns]
    feats["PO_Probability"] = np.nan
    feats["Score_Source"] = ""
    if len(feats):
        X = feats[bundle["features"]].astype(float)
        p = bundle["model"].predict_proba(X)[:, 1]
        src = np.full(len(feats), "model (new candidate)", dtype=object)
        fold_models = bundle.get("fold_models") or []
        fold_of = bundle.get("fold_of") or {}
        if fold_models and fold_of:
            # A trained candidate is scored by the fold model that never saw them,
            # on their CURRENT features - so the score still moves with new activity.
            fold_ids = feats["cand_key"].map(fold_of)
            for k in sorted({int(v) for v in fold_ids.dropna().unique()}):
                idx = (fold_ids == k).to_numpy()
                if idx.any() and k < len(fold_models):
                    p[idx] = fold_models[k].predict_proba(X[idx])[:, 1]
                    src[idx] = "OOF model (in training)"
        else:                                   # old bundles: frozen out-of-fold value
            oof_map = bundle.get("oof_prob", {}) or {}
            oof_vals = feats["cand_key"].map(oof_map)
            m_oof = oof_vals.notna().to_numpy()
            p[m_oof] = oof_vals[m_oof].astype(float)
            src[m_oof] = "OOF (in training)"
        feats["PO_Probability"] = np.round(p, 4)
        feats["Score_Source"] = src

    # ── already-converted exclusion ─────────────────────────────────────
    conv_names = set(bundle.get("converted_names", []) or []) | set(ALREADY_CONVERTED_KEYS)
    feats["Already_Converted"] = feats["cand_key"].isin(conv_names).astype(int)
    n_conv = int(feats["Already_Converted"].sum())
    if not include_converted:
        feats = feats[feats["Already_Converted"] == 0].copy()

    feats["Segment"] = pd.cut(feats["PO_Probability"], bins=[-0.01, 0.40, 0.60, 1.0],
                              labels=["Low (<40%)", "Medium (40–60%)", "High (≥60%)"]).astype(str)
    feats = feats.sort_values("PO_Probability", ascending=False).reset_index(drop=True)
    _sim_err = None
    try:                                                     # similar past cases (KNN)
        feats = add_similar_columns(feats, k=sim_k, pool=sim_pool, ref=sim_ref)
    except Exception as exc:                                 # pool file missing: list still works
        _sim_err = type(exc).__name__
    meta = {"window_days": window_days, "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d"),
            "fallback": fell_back, "n_candidates": int(len(feats)),
            "excluded_already_converted": 0 if include_converted else n_conv,
            "n_window_all": int(len(feats) + (0 if include_converted else n_conv)),
            "expected_pos": float(feats["PO_Probability"].sum()) if len(feats) else 0.0,
            "high": int((feats["PO_Probability"] >= 0.60).sum()) if len(feats) else 0,
            "med": int(((feats["PO_Probability"] >= 0.40) & (feats["PO_Probability"] < 0.60)).sum()) if len(feats) else 0,
            "low": int((feats["PO_Probability"] < 0.40).sum()) if len(feats) else 0,
            "similar_ready": "Similar_PO_Rate" in feats.columns, "similar_error": _sim_err,
            "similar_k": int(sim_k), "similar_pool": sim_pool}
    display = ["Candidate", "Technology", "PO_Probability"]
    if "Similar_PO_Rate" in feats.columns:
        display += ["Similar_PO_Rate", "Similar_Cases", "Similar_PO_Cases", "Similar_Nearest_Distance"]
    display += ["Segment", "Score_Source", "Already_Converted"] + \
               [c for c in cols if c not in ("Candidate", "Technology")]
    # hidden feature columns let the 'Similar cases' tab recompute neighbours for any row
    display += [c for c in SIM_FEATURES + ["Location", "cand_key"]
                if c not in display and c in feats.columns]
    return feats[display].copy(), meta


def render_po_prediction(all_case_df, key_prefix: str = "po", default_window: int = 30):
    """Streamlit UI for the "PO Prediction" tab (Deep-Dive Analytics)."""
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    try:
        bundle = load_po_model()
    except Exception as exc:                                     # noqa: BLE001
        st.error("PO model could not be loaded: " + type(exc).__name__ + ": " + str(exc)[:300])
        return
    _mt0 = bundle.get("metrics", {}) or {}
    st.subheader("PO Prediction — candidates active in the last 30 days")
    st.caption("UK only (Location = 0) · Model: ExtraTreesClassifier (500 trees, depth 6) · "
               + str(len(bundle.get("features", []))) + " features (17 counts + Technology_Code + 4 DistilBERT "
               "feedback-sentiment scores) · CV ROC-AUC " + f"{_mt0.get('cv_auc_repeated', float('nan')):.3f}"
               + " · predicts P(candidate receives a PO). Features are computed over each candidate's full "
               "history; the window only selects *who* is scored.")

    c1, c2 = st.columns([1, 2])
    with c1:
        window = st.selectbox("Window (days)", [7, 14, 30, 60, 90], index=[7, 14, 30, 60, 90].index(default_window),
                              key=key_prefix + "_window")
    with c2:
        show_conv = st.checkbox("Include candidates who already have a PO", value=False,
                                key=key_prefix + "_show_conv",
                                help="Off by default: a candidate with a PO on record has already converted, "
                                     "so scoring them as a prospect is meaningless (and the model saw their label).")
    # Location is fixed: this deployment is UK-only (Location = 0 in the model).
    location = 0

    try:
        _ref = load_neighbour_pool()
        _n_all = int(len(_ref))
        _n_uk = int(_ref["Region"].astype(str).str.upper().eq("UK").sum())
    except Exception:
        _ref, _n_all, _n_uk = None, 0, 0
    c3, c4 = st.columns([1, 2])
    with c3:
        sim_k = st.slider("Similar cases (k)", 3, 15, 5, 1, key=key_prefix + "_sim_k",
                          help="How many of the most similar past candidates are compared with each row.")
    with c4:
        if _ref is not None:
            _pool_opts = ["All training (UK + US) · " + str(_n_all) + " cases",
                          "UK only · " + str(_n_uk) + " cases"]
            sim_pool_label = st.radio("Similar-case pool", _pool_opts, index=0, horizontal=True,
                                      key=key_prefix + "_sim_pool",
                                      help="Candidates the neighbours are drawn from: the full training table, "
                                           "or UK cases only (like-for-like market).")
        else:
            sim_pool_label = "UK only"
            st.caption("Similar cases need data/po_neighbours.csv in the repo (training cases with outcomes).")
    sim_pool = "uk" if sim_pool_label.startswith("UK") else "all"

    scored, meta = score_candidates(all_case_df, window_days=window, location=location, bundle=bundle,
                                    include_converted=show_conv, sim_k=sim_k, sim_pool=sim_pool,
                                    sim_ref=_ref)
    if meta["fallback"]:
        st.info("No rows in the last " + str(window) + " days — anchored the window to the latest data date ("
                + meta["end"] + ").")
    _conv_note = (" · already-converted excluded: **" + str(meta.get("excluded_already_converted", 0)) + "**"
                  if not show_conv else " · already-converted included (shown with flag)")
    st.caption("Window: **" + meta["start"] + " → " + meta["end"] + "** · candidates scored: **"
               + str(meta["n_candidates"]) + "**" + _conv_note
               + " · rows that were in training use their **out-of-fold** probability (marked *OOF*).")
    if scored.empty:
        st.info("No candidates had activity in this window.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Candidates scored", meta["n_candidates"])
    k2.metric("Expected POs (Σ probability)", f"{meta['expected_pos']:.1f}")
    k3.metric("High confidence (≥60%)", meta["high"])
    k4.metric("Medium (40–60%)", meta["med"])

    _mt = bundle.get("metrics", {}) or {}
    if _mt:
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Model ROC-AUC (5-fold CV)", f"{_mt['oof_auc']:.3f}")
        a2.metric("Accuracy @ 0.50", f"{_mt['oof_acc'] * 100:.1f}%",
                  help="Out-of-fold accuracy on the 1,301 training candidates; predicting 'no PO' for everyone scores "
                       + f"{_mt['majority_acc'] * 100:.1f}%.")
        a3.metric("Precision @ 0.50", f"{_mt['oof_precision'] * 100:.0f}%")
        a4.metric("Recall @ 0.50", f"{_mt['oof_recall'] * 100:.0f}%")

    _vcols = ["Candidate", "Technology", "PO_Probability"]
    if "Similar_PO_Rate" in scored.columns:
        _vcols += ["Similar_PO_Rate", "Similar_Cases", "Similar_PO_Cases"]
    _vcols += ["Segment", "Score_Source"]
    if show_conv and "Already_Converted" in scored.columns:
        _vcols.append("Already_Converted")
    _vcols += ["Interviews", "Unique", "Final", "Assessments", "Converted", "Sent_All", "Last Activity"]
    view = scored[_vcols].copy()
    _cfg = {"PO_Probability": st.column_config.ProgressColumn(
        "PO Probability", min_value=0.0, max_value=1.0, format="%.3f")}
    if "Similar_PO_Rate" in view.columns:
        _cfg["Similar_PO_Rate"] = st.column_config.ProgressColumn(
            "Similar PO rate (k=" + str(sim_k) + ")", min_value=0.0, max_value=1.0, format="%.2f",
            help="Share of the k most similar past candidates (KNN over the training cases, DistilBERT "
                 "sentiment included) that actually received a PO.")
        _cfg["Similar_Cases"] = st.column_config.TextColumn(
            "Similar outcomes", help="e.g. 3/5 = 3 of the 5 most similar training candidates got a PO (1); "
                                     "the other 2 did not (0). See the 'Similar cases' tab for who they are.")
        _cfg["Similar_PO_Cases"] = st.column_config.TextColumn(
            "Similar PO cases", help="Names of the similar past candidates who ACTUALLY GOT A PO (outcome 1). "
                                     "'—' means none of the k neighbours got a PO.")
    st.dataframe(view, use_container_width=True, hide_index=True, column_config=_cfg)
    if "Similar_PO_Rate" in scored.columns:
        st.caption("**Similar PO rate** = share of the k=" + str(sim_k) + " nearest training candidates (same "
                   "feature space, DistilBERT sentiment included) whose real outcome was a PO. Open the "
                   "**Similar cases** tab to see the individual cases and their 1/0 outcome.")
    st.download_button("Download predictions (CSV)", scored.to_csv(index=False).encode("utf-8"),
                       file_name="po_predictions_" + meta["end"] + ".csv", mime="text/csv",
                       key=key_prefix + "_dl")

    t1, t2, ts, t3, t4, t5 = st.tabs(["Distribution", "By technology", "Similar cases", "Model drivers",
                                       "Profile", "Model accuracy"])
    with t1:
        fig = px.histogram(scored, x="PO_Probability", nbins=20, color="Segment",
                           color_discrete_map={"High (≥60%)": "#2ecc71", "Medium (40–60%)": "#f39c12",
                                               "Low (<40%)": "#e74c3c"},
                           title="Distribution of predicted PO probability")
        fig.add_vline(x=0.6, line_dash="dash", line_color="#2ecc71")
        fig.add_vline(x=0.4, line_dash="dash", line_color="#f39c12")
        fig.update_layout(bargap=0.05, height=380, margin=dict(t=50, b=20, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)
        top = scored.head(15).sort_values("PO_Probability")
        fig2 = go.Figure(go.Bar(y=top["Candidate"], x=top["PO_Probability"], orientation="h",
                               marker_color="#2ecc71", text=top["PO_Probability"].map(lambda v: f"{v:.0%}"),
                               textposition="outside"))
        fig2.update_layout(title="Top 15 candidates by PO probability", height=420,
                          margin=dict(t=50, b=20, l=10, r=30), xaxis_range=[0, 1])
        st.plotly_chart(fig2, use_container_width=True)
    with t2:
        by_tech = (scored.groupby("Technology").agg(Candidates=("Candidate", "size"),
                                                     Avg_Probability=("PO_Probability", "mean"),
                                                     Expected_POs=("PO_Probability", "sum"))
                   .reset_index().sort_values("Avg_Probability", ascending=False))
        by_tech["Avg_Probability"] = by_tech["Avg_Probability"].round(3)
        fig = px.bar(by_tech, x="Avg_Probability", y="Technology", orientation="h", color="Avg_Probability",
                     color_continuous_scale="Teal", hover_data=["Candidates", "Expected_POs"])
        fig.update_layout(title="Average predicted PO probability by technology", height=420,
                          yaxis_title="", margin=dict(t=50, b=20, l=10, r=20))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(by_tech, use_container_width=True, hide_index=True)
    with ts:
        st.markdown("### Similar past candidates — and what actually happened to them")
        st.caption("KNN lookup over the training candidates (k = " + str(sim_k) + ", pool: "
                   + ("UK only" if sim_pool == "uk" else "UK + US") + "). Distance = standardised difference "
                   "across the 20 numeric model features (16 counts + 4 DistilBERT sentiment scores), weighted "
                   "by the model's Gini importance, plus a penalty for a different technology"
                   + (" and a different market (UK vs US)" if sim_pool == "all" else "")
                   + ". **Outcome is the candidate's real PO label: 1 = received a PO, 0 = did not** — the "
                   "evidence behind the 'Similar outcomes' column of the list.")
        if not meta.get("similar_ready", False):
            st.warning("Similar cases are unavailable — data/po_neighbours.csv is missing from the repo"
                       + (" (" + str(meta.get("similar_error")) + ")" if meta.get("similar_error") else "")
                       + ". The predictions above still work.")
        else:
            _labels = (scored["Candidate"].astype(str) + " · " + scored["Technology"].astype(str)
                       + " · P(PO) = " + scored["PO_Probability"].map(lambda v: format(v, ".0%")))
            _choice = st.selectbox("Candidate to inspect", scored.index.tolist(),
                                   format_func=lambda i: _labels.loc[i], key=key_prefix + "_sim_cand")
            _row = scored.loc[_choice]
            _sim = similar_cases(_row, k=sim_k, pool=sim_pool, ref=_ref)
            _nsim = len(_sim)
            _npos = int(_sim["PO"].sum()) if _nsim else 0
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model PO probability", format(float(_row["PO_Probability"]), ".0%"))
            m2.metric("Similar cases that got a PO", (str(_npos) + " of " + str(_nsim)) if _nsim else "—")
            m3.metric("Similar PO rate", format(_npos / _nsim, ".0%") if _nsim else "—")
            m4.metric("Distance to nearest case", format(float(_sim["Distance"].iloc[0]), ".2f") if _nsim else "—")
            _yes = _sim.loc[_sim["PO"].eq(1), "Candidate"].tolist() if _nsim else []
            _no = _sim.loc[_sim["PO"].eq(0), "Candidate"].tolist() if _nsim else []
            st.markdown("**✅ Got a PO (" + str(len(_yes)) + " of " + str(_nsim) + "):** "
                        + (", ".join(_yes) if _yes else "none")
                        + "  \n**❌ Did not get a PO (" + str(len(_no)) + "):** "
                        + (", ".join(_no) if _no else "none"))
            _disp = _sim.copy()
            _disp.insert(1, "Got PO", _disp["PO"].astype(bool))
            _disp["Outcome"] = np.where(_disp["PO"].eq(1), "✅ PO (1)", "❌ No PO (0)")
            st.dataframe(
                _disp[["Candidate", "Got PO", "Outcome", "PO", "Region", "Technology", "Distance", "Interviews",
                       "Unique", "Final", "Assessments", "Converted", "Sent_All"]],
                use_container_width=True, hide_index=True,
                column_config={
                    "Got PO": st.column_config.CheckboxColumn(
                        "Got PO", help="Ticked = this similar candidate received a PO (label 1); "
                                       "unticked = no PO on record (label 0)."),
                    "Outcome": st.column_config.TextColumn(
                        "PO outcome", help="Real label of that training candidate: PO (1) = received a PO, "
                                           "No PO (0) = did not."),
                    "PO": st.column_config.NumberColumn(
                        "PO (1/0)", help="1 = received a PO, 0 = did not.")})
            _oc = (_sim["Outcome"].value_counts().reindex(["PO (1)", "No PO (0)"]).fillna(0)
                   .rename_axis("Outcome").reset_index(name="Cases"))
            _fig = px.bar(_oc, x="Outcome", y="Cases", color="Outcome", text="Cases",
                          color_discrete_map={"PO (1)": "#2ecc71", "No PO (0)": "#e74c3c"})
            _fig.update_layout(height=240, showlegend=False, margin=dict(t=20, b=10, l=10, r=10),
                               yaxis_title="Similar cases")
            st.plotly_chart(_fig, use_container_width=True)
            st.caption("Distance 0 = identical profile; lower = more similar. The candidate itself is never "
                       "its own neighbour. Outcomes are the training labels, not model predictions. "
                       "Sanity check: leave-one-out over the 1,301 training cases, the similar-PO rate alone "
                       "ranks candidates at ROC-AUC 0.72 (k=5) / 0.74 (k=10) — a supporting signal, not a second model.")
    with t3:
        imp = pd.DataFrame({"Feature": list(bundle["features"]), "Importance": bundle["model"].feature_importances_})
        imp["Label"] = imp["Feature"].map(FEATURE_LABELS).fillna(imp["Feature"])
        imp = imp.sort_values("Importance", ascending=False)
        fig = px.bar(imp, x="Importance", y="Label", orientation="h", title="Impurity-based importance (Gini)")
        fig.update_layout(height=480, yaxis_title="", margin=dict(t=50, b=20, l=10, r=20))
        st.plotly_chart(fig, use_container_width=True)
        _fi = bundle.get("feature_importance") or {}
        if _fi:
            _pf = pd.DataFrame([{"Feature": k, **v} for k, v in _fi.items()])
            _pf["Label"] = _pf["Feature"].map(FEATURE_LABELS).fillna(_pf["Feature"])
            _pf = _pf.rename(columns={"Perm_AUC_drop": "AUC drop (permutation)", "Gini": "Gini importance"})
            _pf = _pf.sort_values("AUC drop (permutation)", ascending=False)
            st.markdown("**Permutation importance** — drop in holdout ROC-AUC when one feature is shuffled")
            _figp = px.bar(_pf, x="AUC drop (permutation)", y="Label", orientation="h",
                           color="AUC drop (permutation)", color_continuous_scale="Teal")
            _figp.update_layout(height=480, yaxis_title="", margin=dict(t=50, b=20, l=10, r=20))
            st.plotly_chart(_figp, use_container_width=True)
            st.dataframe(_pf[["Label", "AUC drop (permutation)", "Gini importance"]].round(4),
                         use_container_width=True, hide_index=True)
            st.caption("Permutation = 20% stratified holdout, 20 repeats, scoring ROC-AUC. Gini = impurity "
                       "importance of the full model. Sentiment = 4 DistilBERT scores: OOF ROC-AUC "
                       + f"{_mt.get('oof_auc', float('nan')):.3f}" + " with them vs "
                       + f"{_mt.get('baseline_oof_auc', float('nan')):.3f}" + " without (see table).")
        st.caption("Discrimination: CV ROC-AUC " + f"{_mt.get('cv_auc_repeated', float('nan')):.3f}" + " ± "
                   + f"{_mt.get('cv_auc_repeated_std', float('nan')):.3f}" + " (repeated 5-fold). "
                   "Probabilities are for ranking; treat a point value as ±0.1.")
    with t4:
        profile = (scored.assign(Group=np.where(scored["PO_Probability"] >= 0.6, "High (≥60%)", "Rest"))
                   .groupby("Group")[["Interviews", "Unique", "Final", "Assessments", "Converted", "Sent_All"]].mean().round(2))
        st.dataframe(profile.reset_index(), use_container_width=True, hide_index=True)
        st.caption("Average feature values for the high-probability group vs the rest of the window.")
    with t5:
        st.markdown("### Model accuracy — how well does the PO model predict?")
        st.caption("Measured **out-of-fold** on the 1,301 training candidates (5-fold cross-validation: every "
                   "candidate is scored by a model that never saw them). In-sample figures are memorisation and are "
                   "deliberately not shown. With the 4 DistilBERT sentiment features OOF ROC-AUC is "
                   + f"{_mt.get('oof_auc', float('nan')):.3f}" + " vs "
                   + f"{_mt.get('baseline_oof_auc', float('nan')):.3f}" + " without them (VADER version was "
                   + f"{_mt.get('vader_oof_auc', float('nan')):.3f}" + ").")
        ymap = bundle.get("training_y", {}) or {}
        pmap = bundle.get("oof_prob", {}) or {}
        _ev = pd.DataFrame({"y": pd.Series(ymap), "p": pd.Series(pmap)}).dropna()
        if _mt and len(_ev):
            _ev["y"] = _ev["y"].astype(int)
            _ev["p"] = _ev["p"].astype(float)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("ROC-AUC (5-fold OOF)", f"{_mt['oof_auc']:.3f}")
            c2.metric("Accuracy @ 0.50", f"{_mt['oof_acc'] * 100:.1f}%")
            c3.metric("F1 @ 0.50", f"{_mt['oof_f1']:.3f}")
            c4.metric("Brier score (lower = better)", f"{_mt['oof_brier']:.3f}")
            kk = st.columns(4)
            kk[0].metric("Candidates evaluated", f"{_mt['n']:,}")
            kk[1].metric("PO conversions (positives)", f"{_mt['positives']:,} ({_mt['base_rate'] * 100:.1f}%)")
            kk[2].metric("Always-'no PO' baseline accuracy", f"{_mt['majority_acc'] * 100:.1f}%")
            kk[3].metric("Repeated-CV ROC-AUC", f"{_mt['cv_auc_repeated']:.3f} ± {_mt['cv_auc_repeated_std']:.3f}")
            st.markdown("**Confusion matrix at the 0.50 threshold (out-of-fold)**")
            cm = pd.DataFrame([[ _mt["tn"], _mt["fp"]], [ _mt["fn"], _mt["tp"] ]],
                              index=["Actual: no PO", "Actual: PO"],
                              columns=["Predicted: no PO", "Predicted: PO"])
            fig = go.Figure(go.Heatmap(z=cm.values, x=list(cm.columns), y=list(cm.index), text=cm.values,
                                       texttemplate="%{text}", colorscale="Blues", showscale=False))
            fig.update_layout(height=300, margin=dict(t=30, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(cm.reset_index().rename(columns={"index": ""}), use_container_width=True, hide_index=True)

            st.markdown("**Threshold trade-off (out-of-fold)**")
            _rows = []
            for thr in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
                _pd = (_ev["p"] >= thr).astype(int)
                _tp = int(((_pd == 1) & (_ev["y"] == 1)).sum()); _fp = int(((_pd == 1) & (_ev["y"] == 0)).sum())
                _fn = int(((_pd == 0) & (_ev["y"] == 1)).sum())
                _rows.append({"Threshold": thr,
                              "Accuracy": round(float((_pd == _ev["y"]).mean()), 3),
                              "Precision": round(_tp / (_tp + _fp), 3) if (_tp + _fp) else 0.0,
                              "Recall": round(_tp / (_tp + _fn), 3) if (_tp + _fn) else 0.0,
                              "Flagged share": round(float(_pd.mean()), 3)})
            st.dataframe(pd.DataFrame(_rows), use_container_width=True, hide_index=True)
            st.caption("Precision = share of flagged candidates who actually got a PO; Recall = share of real PO "
                       "conversions that were flagged. Raising the threshold flags fewer people but is more precise.")
        else:
            st.info("Accuracy metrics are not stored in this model bundle (rebuild models/po_model.joblib).")

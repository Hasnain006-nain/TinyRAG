"""Build corrected course QA v2 from Hasnain's 24 Dec 2026 review of all 175.
gold_answer = verbatim span (contiguous in layout-extracted source chunk where
feasible) used for EM/F1 + strict retrieval credit.
full_answer = Hasnain's complete corrected/expanded answer.
Unchanged questions keep question+gold; full_answer=gold_answer.
"""
import json, subprocess, re, os, csv
HERE = os.path.dirname(os.path.abspath(__file__))

def pdf_slides(path, n):
    d = {}
    for i in range(1, n + 1):
        t = subprocess.check_output(['pdftotext', '-layout', '-f', str(i), '-l', str(i),
                                     os.path.expanduser(path), '-']).decode()
        d[i] = re.sub(r'\s+', ' ', t).strip()
    return d

def txt_slides(fn):
    txt = open(os.path.join(HERE, fn)).read().split("\n\f\n")
    return {i + 1: ' '.join(t.split()) for i, t in enumerate(txt)}

def norm(s):
    return ' '.join(re.sub(r'[^a-z0-9 ]', ' ', s.lower()).split())

COURSES = [
    ("OS", "course_qa_50.json", "course_qa_50_v2.json", 0,
     lambda: pdf_slides("~/workspace/user/files/Test.pdf", 50), list(range(3, 50))),
    ("SE", "course_qa_se_50.json", "course_qa_se_50_v2.json", 50,
     lambda: pdf_slides("~/workspace/user/files/CCC2143_Chapter_1.pdf", 31), list(range(2, 30))),
    ("MGMT", "course_qa_mgmt.json", "course_qa_mgmt_v2.json", 100,
     lambda: txt_slides("slides_mgmt.txt"), list(range(2, 46))),
    ("ENT", "course_qa_ent.json", "course_qa_ent_v2.json", 150,
     lambda: txt_slides("slides_ent.txt"), list(range(2, 20))),
]

# global_qid -> dict(cat, question?, gold?, full, note)
C = {
 # MUST FIX 9
 4: dict(cat="must_fix", gold="until it is loaded into memory",
         full="When it is loaded into memory.",
         note="Hasnain gold; full wording not verbatim ('when' vs slide 'until'), verbatim span kept as gold_answer."),
 5: dict(cat="must_fix", gold="a process", full="A process.",
         note="Hasnain gold; verbatim in slide title 'What is a process?'. Old gold was the definition, not the name."),
 54: dict(cat="must_fix", question="What customer-related problem can occur in software development?",
          gold="does not fulfill the needs of the customer",
          full="The final software does not fulfill the needs of the customer.",
          note="Question rewritten per Hasnain; gold/full verbatim slide bullet."),
 55: dict(cat="must_fix",
          gold="Hard to extend and improve: adding functionality later can be near impossible",
          full="Because the software may be difficult to extend or improve, making new functionality nearly impossible to add.",
          note="Hasnain full answer is a supported paraphrase (slide: 'near impossible', 'adding functionality later'); verbatim span kept as gold_answer."),
 58: dict(cat="must_fix", gold="wise person avoids it",
          full="A wise person avoids a problem.",
          note="Slide quote: 'A clever person solves a problem. A wise person avoids it.' Pronoun resolved per Hasnain; contiguous verbatim span 'wise person avoids it' (leading 'A' is column-interleaved in layout extraction)."),
 78: dict(cat="must_fix", gold="Functionality on which new applications are built",
          full="Functionality on which new applications are built, such as Facebook and its Facebook apps.",
          note="Hasnain full adds slide example bullet ('Example: Facebook and its Facebook apps'); definition span verbatim."),
 80: dict(cat="must_fix", gold="on the vendor's servers", full="On the vendor's servers.",
          note="Hasnain gold; slide text 'some or all execution and data storage on the vendor's servers' + diagram labels Product functionality/User data under Vendor's servers. Old gold was diagram labels, not location."),
 128: dict(cat="must_fix", question="How readily available is information for programmed decisions?",
           gold="Readily available", full="Information is readily available.",
           note="Question rewritten per Hasnain; gold verbatim in Exhibit 3-6 Information row."),
 148: dict(cat="must_fix",
           gold="take advantage of the strengths of both approaches while mitigating the risks of relying on either",
           full="Combining human judgment with AI can use the strengths of both and reduce the risks of relying on either alone.",
           note="Hasnain full is supported paraphrase (slide: integrate human judgment and AI; strengths of both; mitigating risks of relying on either); verbatim span kept as gold_answer."),
 # INCOMPLETE 14
 31: dict(cat="incomplete",
          gold="needs to read data from a disk but the data isn't immediately available",
          full="It needs to read data from a disk, but the disk data is not immediately available.",
          note="Added missing detail; expanded gold verbatim (slide curly apostrophe normalised)."),
 42: dict(cat="incomplete", gold="the process's priority, scheduling state, and time quantum",
          full="The process's priority, scheduling state, and time quantum, which applies in a pre-emptive scheduling system.",
          note="Added pre-emptive qualifier; slide 'time quantum if it's a pre-emptive scheduling system' is column-interleaved in layout extraction, so verbatim span stops before qualifier."),
 43: dict(cat="incomplete", gold="prevent processes from accessing each other's memory",
          full="Base and limit registers define the memory boundaries for the process, helping prevent processes from accessing each other's memory.",
          note="Added base/limit registers; that clause is column-interleaved in layout extraction, old verbatim span kept as gold_answer."),
 47: dict(cat="incomplete",
          gold="maximize CPU utilization while minimizing response time and ensuring fairness among processes",
          full="Maximize CPU utilization while minimizing response time and ensuring fairness among processes.",
          note="Added fairness; expanded gold verbatim."),
 51: dict(cat="incomplete", gold="software: reliable",
          full="High-quality software: reliable, and reasonably easy to understand, modify and maintain.",
          note="Added reasonably-easy detail; full is visually verbatim but column-interleaved in layout extraction (old gold also non-contiguous); contiguous span 'software: reliable' kept as gold_answer."),
 59: dict(cat="incomplete",
          gold="The application of a systematic, disciplined, quantifiable approach to the development, operation, and maintenance of software",
          full="The application of a systematic, disciplined, quantifiable approach to the development, operation, and maintenance of software; that is, the application of engineering to software. Also the study of such engineering approaches.",
          note="Added study-of-approaches detail. Slide wording is 'Also the study of such approaches' (after 'application of engineering to software'), so 'engineering approaches' is supported in substance, wording variant flagged. Gold kept shorter: full verbatim span is ~30 words, at/over extractive 30-token cap, EM would be impossible."),
 66: dict(cat="incomplete", gold="software project management",
          full="Software project management, and developing tools, methods and theories that support production.",
          note="Added tools/methods/theories; slide clause column-interleaved ('developing the tools, methods and ... theories that support production'), old verbatim span kept."),
 82: dict(cat="incomplete", gold="What, Who, Why",
          full="What is the product? Who are its users? Why should customers buy it?",
          note="Expanded three questions per Hasnain. Slide exact wording: 'What is the product to be developed? Who are the target customers and users? Why should customers buy this product?' (column-interleaved); Hasnain wording supported in substance."),
 125: dict(cat="incomplete",
           gold="problems that are new or unusual and for which information is ambiguous or incomplete",
           full="Problems that are new or unusual and for which information is ambiguous or incomplete.",
           note="Added ambiguous/incomplete; expanded gold verbatim."),
 138: dict(cat="incomplete",
           gold="losing decision-making objectivity by focusing on the most recent events",
           full="Losing decision-making objectivity by focusing on the most recent events.",
           note="Added objectivity detail; expanded gold verbatim."),
 141: dict(cat="incomplete",
           gold="mistakenly believing that an event could have been predicted once the actual outcome is known",
           full="Mistakenly believing that an event could have been predicted once the actual outcome is known.",
           note="Added outcome-known detail; expanded gold verbatim."),
 142: dict(cat="incomplete",
           gold="the vast amount of quantifiable data that can be analyzed by highly sophisticated data processing",
           full="The vast amount of quantifiable data that can be analyzed by highly sophisticated data processing.",
           note="Added sophisticated-processing detail; expanded gold verbatim."),
 147: dict(cat="incomplete",
           gold="the use of mathematics, statistics, predictive modeling, and machine learning to find meaningful patterns in a data set",
           full="The use of mathematics, statistics, predictive modeling, and machine learning to find meaningful patterns in a dataset.",
           note="Added meaningful-patterns detail; expanded gold verbatim (slide 'data set', full 'dataset')."),
 152: dict(cat="incomplete", gold="Wants to change the world",
           full="An entrepreneur wants to change the world, while a small-business owner wants to make a living.",
           note="Added small-business-owner contrast; both clauses verbatim on slide but not contiguous, entrepreneur span kept as gold_answer."),
 # AMBIGUOUS 5
 20: dict(cat="ambiguous",
          question="Which memory area is used for dynamic memory allocation during program execution, with data allocated and deallocated as needed, rather than for function-call stack frames?",
          gold="The heap",
          full="The heap is a dynamic memory area used for allocating memory during the program's execution.",
          note="Question now specifies dynamic allocation (heap) vs stack frames; gold/full verbatim."),
 23: dict(cat="ambiguous",
          question="What ordering principle does the stack follow for managing function calls and local variables?",
          gold="Last-In-First-Out (LIFO)",
          full="Last-In-First-Out (LIFO): when a function exits, its stack frame is removed.",
          note="Informal 'give things back' wording replaced; gold verbatim, full second clause visually verbatim (column-interleaved)."),
 71: dict(cat="ambiguous",
          question="Why were project-based software engineering methods a poor fit for software product development?",
          gold="Project-based and product-based development differ fundamentally",
          full="Project-based methods assumed successful software engineering needs a lot of preparatory work before writing programs, but project-based and product-based development differ fundamentally, so applying project-based techniques to software product development was a poor fit.",
          note="Full explains fundamental difference per slide columns (Assumption/Adapted/But a poor fit). Gold is visually verbatim but NOT contiguous in layout-extracted chunk (4-column interleaving): strict retrieval credit and extractive-span EM are impossible for this item as extracted; generator EM remains possible. Disclosed, not silent."),
 92: dict(cat="ambiguous", gold="extremely complex",
          full="Software systems can quickly become extremely complex and difficult to understand.",
          note="Question repetition ('expensive to change') removed from answer. Full visually verbatim minus repeated tail; layout extraction interleaves right column, contiguous span 'extremely complex' kept as gold_answer (short span: read F1 vs full_answer too)."),
 140: dict(cat="ambiguous",
           question="What do sunk-cost errors forget about current actions?",
           gold="cannot influence past events",
           full="Sunk-cost errors forget that current actions cannot influence past events and relate only to future consequences.",
           note="Grammar fixed ('sunk costs errors forget' -> natural question); gold/full verbatim."),
 # MULTI-SLIDE
 175: dict(cat="multi_slide", gold="Cost Leadership Strategy, Differentiation Strategy, Focus Strategy",
           full="Cost Leadership Strategy, Differentiation Strategy, Focus Strategy",
           note="Answer correct per Hasnain; source slides 17 (Cost Leadership), 18 (Differentiation), 19 (Focus). No single chunk contains full gold; retrieval credit = any of slides 17-19 (labelled exception). Readers get dense top-1 single-slide context, so full-list EM from context alone is impossible unless model supplies other strategies from prior knowledge; disclosed."),
}

def chunk(text):
    out, s = [], 0
    while s < len(text):
        e = min(s + 1024, len(text)); out.append(text[s:e])
        if e >= len(text): break
        s = e - 128
    return out or [""]

all_rows = []
for course, fn, out_fn, off, get_slides, corpus in COURSES:
    slides = get_slides()
    chunks = [(i, c) for i in corpus for c in chunk(slides[i])]
    rows = []
    for r in json.load(open(os.path.join(HERE, fn))):
        g = off + r['qid']
        c = C.get(g)
        q = c.get('question', r['question']) if c else r['question']
        gold = c['gold'] if c else r['gold_answer']
        full = c['full'] if c else r['gold_answer']
        src_slides = [17, 18, 19] if g == 175 else [r['source_slide']]
        gold_in_src = any(sl in src_slides and norm(gold) in norm(ch) for sl, ch in chunks)
        gold_anywhere = [sl for sl, ch in chunks if norm(gold) in norm(ch)]
        full_in_src = any(sl in src_slides and norm(full) in norm(ch) for sl, ch in chunks)
        if gold_in_src and norm(full) == norm(gold):
            vs = "verbatim"
        elif gold_in_src:
            vs = "verbatim_span_gold_full_expanded"
        elif g == 175:
            vs = "multi_slide_no_single_chunk"
        else:
            vs = "gold_not_contiguous_in_extracted_chunk"
        row = dict(
            qid=r['qid'], global_qid=g, course=course, question=q,
            gold_answer=gold, full_answer=full,
            source_slide=r['source_slide'], source_slides=src_slides,
            type=r['type'], authored_by=r['authored_by'],
            correction_category=c['cat'] if c else "unchanged_reviewed_correct",
            correction_note=c['note'] if c else "Reviewed by Hasnain 24 Dec 2026 vs original slides: correct, unchanged.",
            old_question=r['question'], old_gold_answer=r['gold_answer'],
            verbatim_status=vs, gold_in_source_chunk=gold_in_src,
            gold_in_any_chunk_slides=gold_anywhere, full_answer_in_source_chunk=full_in_src,
        )
        rows.append(row); all_rows.append(row)
    json.dump(rows, open(os.path.join(HERE, out_fn), 'w'), indent=1)
    with open(os.path.join(HERE, out_fn.replace('.json', '.csv')), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(course, len(rows), "->", out_fn)

print("\nCorrected items verification:")
for r in all_rows:
    if r['correction_category'] != "unchanged_reviewed_correct":
        print(f"Q{r['global_qid']} [{r['correction_category']}] slide{r['source_slides']} "
              f"gold_in_src={r['gold_in_source_chunk']} full_in_src={r['full_answer_in_source_chunk']} "
              f"status={r['verbatim_status']}\n  Q: {r['question']}\n  gold: {r['gold_answer']}\n  full: {r['full_answer']}")
imp = [r['global_qid'] for r in all_rows if not r['gold_in_any_chunk_slides'] and r['global_qid'] != 175]
print("\nStrict-retrieval-impossible (gold in no chunk, excl Q175 exception):", len(imp), imp)
print("Corrected among them:", [g for g in imp if g in C])
json.dump(all_rows, open(os.path.join(HERE, "course_qa_all_v2.json"), 'w'), indent=1)

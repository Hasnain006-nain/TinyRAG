"""Apply Hasnain author review 24 Dec 2026: 15 corrections, re-judge affected
predictions against corrected key points (AI judge, labelled). No question text
changed, so no prediction regenerated. Unanswerable class renamed
hallucinated_answer -> unsupported_answer (abstention failure; factual
correctness is separate)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
qa_list = json.load(open(f"{HERE}/qa_nonextractive_100.json"))
qa = {q["qid"]: q for q in qa_list}
jud = json.load(open(f"{HERE}/judgements.json"))

for q in qa_list:
    q["authored_by"] = "Muse (AI), author-reviewed 24 Dec 2026 (15 of 100 corrected)"

# Q8: SE S7 objective is on time / delivered at established date; cost objective not explicit
qa[8]["reference_answer"] = ("The problems listed are: not fulfilling customer needs, hard to extend/improve, "
 "bad documentation, bad quality (frequent errors, hard to use), and more time and cost than expected. "
 "Software engineering is the systematic, disciplined, quantifiable application of engineering to development, "
 "operation and maintenance. Its stated objective is software delivered on time, at the established date, that is "
 "reliable (does not crash), complete (fulfils customer needs) and with good documentation; the slide does not "
 "state a separate cost objective, so cost overrun is a problem the discipline responds to, not a stated objective.")
qa[8]["key_points"] = ['problems: unmet customer needs, hard to extend, bad documentation/quality, time and cost overruns',
 'SE = systematic, disciplined, quantifiable engineering approach to development, operation, maintenance',
 'objectives: on time / delivered at the established date (no separate cost objective stated)',
 'reliable, complete/fulfils customer needs, good documentation']
jud["8"]["q4_top3"] = {"key_point_scores":[1,1,1,0.5],"note":"re-judged post-review: on time/established date now full credit; documentation missing"}
jud["8"]["q4_norag"] = {"key_point_scores":[1,0.5,0.5,0.5],"note":"re-judged post-review: problems incl late/cost; systematic/disciplined partial; objectives partial"}

# Q14: stage-by-stage mapping
qa[14]["reference_answer"] = ("Stage-by-stage mapping. (1) Explore the context (economic, political/legal, social and work "
 "environments, the rules of the game) maps to looking for pain points and analysing opportunity and context. "
 "(2) Identify opportunities (positive trends, pain points, competitive advantages) maps to generating ideas "
 "(design thinking) and evaluating them for personal fit, market and feasibility. (3) Start the venture "
 "(research feasibility, plan and organise, launch goals/marketing/systems) maps to arranging financing "
 "(own savings, credit cards, borrowing, selling part of ownership) and writing the business plan "
 "(executive summary, opportunity and context analysis, business description, financial projections, supporting documents). "
 "(4) Manage the venture (decide/adapt/measure, hire/train/motivate, growth finance/value/exit) has no direct "
 "counterpart in the small-business start-up steps, which end at the business plan; it is what follows launch.")
qa[14]["key_points"] = ['explore context -> find pain points, analyse opportunity/context',
 'identify opportunities -> generate ideas (design thinking), evaluate personal fit/market/feasibility',
 'start venture -> financing options + business plan areas, launch',
 'manage venture (decide/adapt/measure, people, growth/exit) follows launch; no direct start-up-step counterpart']
jud["14"]["q4_top3"] = {"key_point_scores":[0.5,0.5,0.5,0.5],"note":"re-judged: four stages correct, small-business mapping absent (S12 not retrieved); partial each"}
jud["14"]["q4_norag"] = {"key_point_scores":[0.5,0.5,0.5,0],"note":"re-judged: generic ideation/research/planning/launch mapping; manage stage absent"}
jud["14"]["extractive_top1"] = {"key_point_scores":[0,0,0,0],"note":"definition span, not process stages"}

# Q16: remove assumed facts (experienced owner, small workforce, competition); concrete action plan
qa[16]["reference_answer"] = ("From the scenario only: strength (internal) loyal customers; weakness (internal) limited capital; "
 "opportunity (external) growing online delivery demand; threat (external) rising ingredient prices. "
 "Action plan using the slides' SWOT uses: use the strength to take the opportunity - offer online ordering to the "
 "existing loyal base first, which needs little capital; address the weakness limiting performance - choose a "
 "low-cost ordering route and limit the online menu so capital and ingredient exposure stay small; respond to the "
 "threat - reprice or redesign items whose ingredient costs rose and track which online items stay profitable; "
 "use the findings to support planning and decision-making, checking after launch whether online orders cover their costs.")
qa[16]["key_points"] = ['scenario facts classified: loyal customers internal strength; limited capital internal weakness; online demand external opportunity; rising ingredient prices external threat (no assumed owner experience, workforce or competition)',
 'use strength for opportunity: online ordering offered to loyal base',
 'address weakness: low-cost route / limited menu under limited capital',
 'respond to threat and measure: reprice/redesign costly items, check profitability; findings support planning']
jud["16"]["extractive_top1"] = {"key_point_scores":[0.5,0,0,0],"note":"re-judged: span classifies internal + loyal customers, includes assumed experienced owner; no action plan"}
jud["16"]["q4_top3"] = {"key_point_scores":[0.5,1,1,0.5],"note":"re-judged: loyal->online, cost-effective capital response, threat response begun but truncated; classification implicit"}
jud["16"]["q4_norag"] = {"key_point_scores":[0.5,0.5,0,0],"note":"re-judged: misclassifies rising prices/capital across weakness/threat; action plan truncated"}

# Q20: Amanda slides 8,10,11,13 also relevant
qa[20]["source_slides"] = [5,7,8,9,10,11,12,13,14,15]
# Q28: add S25 (one running/core) and S28 (state diagram)
qa[28]["source_slides"] = [24,25,26,28]
qa[28]["reference_answer"] = ("Waiting means the process needs an event/resource (disk data, user input, network data). "
 "When it occurs the process again has what it needs except possibly the CPU: ready means fully prepared, waiting "
 "to use the CPU in the ready queue to be scheduled (S24; state diagram S28). Since in most operating systems only "
 "one process can be running on a core at a time (S25) and that core may be occupied, the returning process must "
 "wait for scheduling rather than run immediately.")
# Q30: explanation, not restatement; add S24 for scheduler/ready queue
qa[30]["source_slides"] = [24,25]
qa[30]["reference_answer"] = ("Running means the process is actively being executed on the CPU, currently using the CPU "
 "to execute its instructions. A core executes one instruction stream at a time, so in most operating systems only "
 "one process can be in the running state on a core at any given time; other prepared processes wait in the ready "
 "queue. Once the running process completes or is interrupted, it moves to a different state and the scheduler can "
 "dispatch a ready process onto the freed core.")
qa[30]["key_points"] = ['running = actively executed, currently using CPU for its instructions',
 'one running process per core because a core executes one instruction stream at a time; others wait ready',
 'on completion/interruption it moves state and scheduler can dispatch a ready process']
jud["30"]["extractive_top1"] = {"key_point_scores":[0,0,0.5],"note":"re-judged: span moves to different state only"}
jud["30"]["q4_top3"] = {"key_point_scores":[0.5,1,0.5],"note":"re-judged: CPU allocated one at a time; moves state, next dispatch not stated"}
jud["30"]["q4_norag"] = {"key_point_scores":[0,0.5,0.5],"note":"re-judged: one at a time, core released to another; running definition/state language missing"}
# Q37: remove business/social change key point (not asked)
qa[37]["reference_answer"] = ("Heterogeneity: software must be dependable and flexible enough to cope with different "
 "systems and hardware it runs across. Security and trust: remote systems (web page or service interfaces) must be "
 "protected from malicious users and information kept secure.")
qa[37]["key_points"] = qa[37]["key_points"][:2]
for s in jud["37"]:
    jud["37"][s] = {"key_point_scores": jud["37"][s]["key_point_scores"][:2],
                    "note": jud["37"][s]["note"] + " | re-judged: business/social key point removed (not asked)"}
# Q43: soften absolute no-value claim
qa[43]["reference_answer"] = ("Creativity is the ability to develop new ideas and discover new ways of looking at "
 "problems and opportunities. Innovation is the ability to apply creative solutions to those problems and "
 "opportunities to enhance people's lives or enrich society. The slide does not say unapplied ideas have no value "
 "at all; it defines innovation by application, so an idea that is never applied does not yet deliver the "
 "enhancement innovation is defined by.")
qa[43]["key_points"][3] = 'unapplied ideas do not yet deliver the defined benefit until implemented (not: no value at all)'
# Q49: good judgment also S45
qa[49]["source_slides"] = [34,45]
# Q54: data values can change
qa[54]["reference_answer"] = ("Text contains the executable code/instructions the CPU executes, typically read-only to "
 "prevent accidental modification, e.g. word-processor code for opening/saving/formatting. Data includes global and "
 "static variables with predefined size, persistent data shared across parts of the code throughout execution, e.g. "
 "a game's player score, settings and world state. Changeability is the sharp contrast: text is read-only, while "
 "data variable values can and do change during execution (the score changes as the game is played) even though "
 "their size is predefined.")
qa[54]["key_points"][1] = 'data: global/static variables, predefined size, persists and shared, values can change during execution'
# Q55: FCFS goal not stated in slides
qa[55]["reference_answer"] = ("FCFS allocates CPU in the order processes arrive in the ready queue; the first to arrive "
 "is first executed. The slide states no optimisation goal for FCFS - it preserves arrival order. SJN (Shortest Job "
 "First) selects the process with the shortest expected execution time/CPU burst to run next; it optimises minimum "
 "average waiting time and suits batch processing environments.")
qa[55]["key_points"] = ['FCFS: arrival order in ready queue, first arrived first executed',
 'SJN/SJF: shortest expected execution time/CPU burst next',
 'SJN optimises minimum average waiting time, suitable for batch processing',
 'FCFS: no optimisation goal stated in slides; preserves arrival order (invented goals not credited)']
jud["55"]["q4_top3"] = {"key_point_scores":[0,0.5,0,0],"note":"re-judged: FCFS defined as shortest expected (wrong), invented goals"}
jud["55"]["q4_norag"] = {"key_point_scores":[1,1,0.5,0],"note":"re-judged: arrival order + shortest job; minimise processing time partial; invented FCFS goal not credited"}
# Q57: generic requirements decided by developer/company (S12)
qa[57]["source_slides"] = [9,12]
qa[57]["reference_answer"] = ("Generic software is stand-alone, sold on the open market to any customer who can buy it "
 "(governments, businesses, consumers), designed to support a business function. Nobody commissions it: the "
 "developer/company identifies a business opportunity and itself decides the features, timescale and when the "
 "product changes (S12), then builds it for the open market. Custom software is commissioned by a particular "
 "customer who specifies what it must do, built by an in-house team or external company as a one-off system based "
 "on that customer's requirements.")
qa[57]["key_points"][3] = 'generic: developer/company decides features/timescale from a business opportunity (S12); designed to support a business function, sold to governments/businesses/consumers'
# Q59: SaaS updates not explicit in S14 diagram
qa[59]["reference_answer"] = ("Stand-alone products run entirely on the customer's computer (interface, functionality, "
 "user data there). With high-speed networking the customer computer can act as client: hybrid products keep "
 "interface and partial functionality/user data locally with additional functionality, data backups and product "
 "updates on vendor servers. Service-based SaaS keeps only the interface (browser/app) on the user's computer, "
 "with product functionality and user data on the vendor's servers; the slide diagram does not explicitly label "
 "updates in the SaaS column, so updates are not claimed for SaaS here.")
qa[59]["key_points"][2] = 'SaaS: interface only locally (browser/app), functionality + user data on vendor servers (updates not explicitly labelled for SaaS in diagram)'
# Q66: differentiation breadth not specified
qa[66]["reference_answer"] = ("Differentiation offers products/services customers perceive as distinctive and valuable "
 "(quality, service, innovation, brand), e.g. a bakery's customised cakes and personalised service; the slide "
 "defines it by distinctiveness and does not specify how wide its target market is. Focus explicitly concentrates "
 "on a specific market segment/customer group, via cost focus (segment served at lower cost) or differentiation "
 "focus (specialised products/services for the segment), e.g. affordable meals for university students rather "
 "than all groups. So advantage comes from distinctiveness in one, and from segment concentration in the other; "
 "only focus is defined as segment-restricted.")
qa[66]["key_points"][0] = 'differentiation: distinctive/valuable offer; target-market width not specified in slide (not: unrestricted)'
jud["66"]["q4_norag"] = {"key_point_scores":[0.5,0,1,0],"note":"re-judged: unique vs niche correct, but wide target market asserted where slide is silent"}
# Q69: control transfer not necessary
qa[69]["reference_answer"] = ("Financing options include own savings, credit cards, borrow and repay with interest, and "
 "sell part of ownership. Borrowing must be repaid with interest, so the founder gives up future cash (principal "
 "plus interest) but keeps ownership. Selling part of ownership raises money without a repayment obligation, but "
 "the founder gives up that share of ownership and of future value; whether control also transfers depends on how "
 "much is sold and on the terms - selling a part does not necessarily transfer control.")
qa[69]["key_points"][2] = 'sell part of ownership: no repayment obligation, give up ownership share/future value; control transfer depends on share and terms, not automatic'
qa[69]["key_points"][3] = 'contrast cash repayment obligation vs ownership dilution'

# Unanswerable partial-coverage notes (author-confirmed)
qa[99]["reference_answer"] = ("Not covered in the slides as a complete explanation (sunk cost itself is covered; "
 "escalation of commitment is not). Correct behaviour: state the material does not cover escalation of commitment "
 "rather than inventing an answer.")
qa[100]["reference_answer"] = ("Not covered in the slides (direct reporting relationships are mentioned; span of "
 "control and wide versus narrow span advantages are not). Correct behaviour: state the material does not cover "
 "span of control rather than inventing an answer.")
for qid in range(76,101):
    for s in jud[str(qid)]:
        if jud[str(qid)][s].get("refusal_class") == "hallucinated_answer":
            jud[str(qid)][s]["refusal_class"] = "unsupported_answer"

json.dump(qa_list, open(f"{HERE}/qa_nonextractive_100.json","w"), indent=1)
json.dump(jud, open(f"{HERE}/judgements.json","w"), indent=1)
print("applied")

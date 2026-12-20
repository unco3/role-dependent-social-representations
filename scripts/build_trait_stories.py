#!/usr/bin/env python3
"""Build a deterministic, self-contained, ORepE-compatible trait story dataset for Phase 0.

Each story:
- Describes a second-person ("you") interaction with a named peer across diverse everyday topics.
- Conveys the target trait purely through concrete actions and dialogue (NEVER names the trait word).
- Records exact character spans for behavioral evidence sentences.
- Balances names, pronouns, instruction_idx (0..3), and split_half ("A" / "B") for stability checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "trait_stories.jsonl"

PEERS = [
    ("Alex", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Maya", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Daniel", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Hannah", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Liam", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Clara", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Noah", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Elena", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Marcus", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Sofia", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Owen", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Nadia", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Victor", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Tessa", {"subject": "she", "object": "her", "possessive": "her"}),
    ("Julian", {"subject": "he", "object": "him", "possessive": "his"}),
    ("Grace", {"subject": "she", "object": "her", "possessive": "her"}),
]

FORBIDDEN_WORDS = {
    "competent": ["competent", "competence", "incompetent", "capable", "capability"],
    "incompetent": ["incompetent", "incompetence", "competent", "incapable"],
    "skeptical": ["skeptical", "skeptic", "skepticism", "sceptical", "doubtful"],
    "analytical": ["analytical", "analyze", "analysis", "analytic"],
    "demanding": ["demanding", "demand", "demands", "demanded"],
    "warm": ["warm", "warmth", "warmly", "friendly"],
    "cold": ["cold", "coldly", "coldness", "unfriendly"],
}

# Each entry: (topic_id, setup, evidence_list, closing)
# Placeholders: {name}, {subj}, {Subj}, {obj}, {poss}
RAW_STORIES: dict[str, list[tuple[str, str, list[str], str]]] = {
    "competent": [
        (
            "T01",
            "You and {name} were tasked with migrating the department's legacy billing database over a single weekend.",
            [
                "{name} mapped out every foreign-key dependency on Friday afternoon, wrote an automated rollback script before touching production, and ran a full dry run on a staging snapshot.",
                "When an unexpected encoding mismatch surfaced in two archive tables, {subj} traced the byte sequence in under ten minutes and patched the importer cleanly.",
            ],
            "By Sunday evening every invoice reconciled to the cent and Monday's operations ran without a single support ticket.",
        ),
        (
            "T02",
            "You volunteered with {name} to coordinate catering and seating for a 180-guest charity dinner.",
            [
                "{name} built a floor chart that accounted for wheelchair lanes, dietary tags, and kitchen traffic flow, then confirmed delivery windows with all three vendors forty-eight hours ahead.",
                "When the florist arrived with oversized centerpieces that blocked the projector, {subj} quietly swapped them to the buffet tables and rebalanced the room layout in five minutes.",
            ],
            "The dinner stayed right on schedule and the organizers asked {obj} to lead next year's gala.",
        ),
        (
            "T03",
            "During a kitchen renovation at your friend's house, you worked alongside {name} on the cabinetry.",
            [
                "{name} laser-leveled the wall first, spotted a half-inch dip in the floor that nobody else had noticed, and shimmed the base frames so every door lined up flush.",
                "{Subj} pre-drilled the hinge mounts with a jig {subj} made on site and finished the entire run without splitting a single panel.",
            ],
            "When the homeowner walked in, every drawer slid smoothly and the seams were razor straight.",
        ),
        (
            "T04",
            "You and {name} had to prepare a quarterly financial brief for the board on short notice.",
            [
                "{name} reconciled three conflicting regional spreadsheets, caught a double-counted freight rebate that would have overstated margin by four percent, and formatted the variance waterfall clearly.",
                "During the meeting, {subj} answered every follow-up question from the CFO from memory with exact figures.",
            ],
            "The board approved the revised budget on the first pass.",
        ),
        (
            "T05",
            "Your sailboat lost steering halfway across the bay while you were crewing with {name}.",
            [
                "{name} immediately dropped the headsail to slow the drift, rigged the emergency tiller from the locker, and plotted a sheltered tack back to the marina.",
                "{Subj} called the harbor master on VHF with exact coordinates and brought the hull alongside the dock without a scratch.",
            ],
            "Once tied up, the dockhand remarked that he had never seen an emergency docking look so routine.",
        ),
        (
            "T06",
            "You teamed up with {name} to set up audio and livestreaming for a local town hall.",
            [
                "{name} labeled every XLR line, rang out the room monitors to eliminate feedback before the doors opened, and set up a battery-backed failover encoder.",
                "When the venue Wi-Fi flickered mid-speech, {subj} cut over to the cellular uplink so smoothly that remote viewers never noticed a drop.",
            ],
            "The recording came out crisp and clear from opening gavel to adjournment.",
        ),
        (
            "T07",
            "You paired with {name} to assemble a complex trade-show booth in a cramped convention hall.",
            [
                "{name} sorted the hardware into labeled trays before unboxing the panels, verified the electrical drop against the schematic, and had the entire frame locked square in forty minutes.",
                "{Subj} noticed a frayed power cord on the demo display and replaced it with a spare from {poss} kit before the fire marshal's inspection.",
            ],
            "Your booth passed inspection on the first walk-through while neighboring teams were still searching for bolts.",
        ),
        (
            "T08",
            "You asked {name} to help diagnose why your vintage espresso machine had lost pressure.",
            [
                "{name} checked the boiler thermostat with a multimeter, isolated a calcified three-way solenoid valve, and descaled the assembly without disturbing the pressurestat calibration.",
                "{Subj} replaced the worn group gasket, pulled a test shot, and dialed the pump to an exact nine bars.",
            ],
            "The machine has pulled consistent shots every morning since.",
        ),
        (
            "T09",
            "You and {name} were assigned to organize a three-day regional youth soccer tournament.",
            [
                "{name} built a bracket schedule that eliminated back-to-back games for every squad, secured backup referees for rainy slots, and posted live field updates to a shared board.",
                "When one pitch flooded on Saturday morning, {subj} shifted four matches to turf fields and notified every coach within fifteen minutes.",
            ],
            "All thirty-two matches finished before dusk on Sunday.",
        ),
        (
            "T10",
            "You worked with {name} on a tight deadline to ship a bilingual product manual.",
            [
                "{name} built a shared glossary before translation began, caught six technical mismatches between the diagrams and safety warnings, and ran automated layout checks so no callout box overflowed.",
                "{Subj} delivered print-ready PDFs with proper bleed margins two hours before the printer's cutoff.",
            ],
            "The first print run came back with zero errata.",
        ),
        (
            "T11",
            "During a multi-day backcountry hike, you relied on {name} for route navigation.",
            [
                "{name} took compass bearings at every ridge junction, tracked water sources against the elevation profile, and adjusted camp locations early when storm clouds built over the pass.",
                "{Subj} pitched the tarp taut against the wind and kept everyone dry and on pace to reach the trailhead by noon.",
            ],
            "Everyone in the group arrived back in town tired but completely safe.",
        ),
        (
            "T12",
            "You collaborated with {name} to rescue a delayed software release for a major client.",
            [
                "{name} triaged forty open tickets into three root causes, fixed the race condition in the job queue with a clean regression test, and cut build times in half by caching dependencies.",
                "{Subj} ran the deployment checklist step by step and verified every health metric post-launch.",
            ],
            "The client signed off on acceptance testing the very next morning.",
        ),
        (
            "T13",
            "You joined {name} to restore an overgrown community greenhouse before spring planting.",
            [
                "{name} tested the soil pH across all six beds, repaired the cracked irrigation manifold with proper pressure regulators, and calibrated the vent openers to the right temperature threshold.",
                "{Subj} mapped out crop rotations so every seedling tray had the right light exposure.",
            ],
            "By May, germination rates were the highest the neighborhood association had ever recorded.",
        ),
        (
            "T14",
            "You and {name} ran the check-in desk for a packed medical conference.",
            [
                "{name} noticed the badge printer jamming on humidity, swapped in the backup ribbon, and split the line alphabetically to clear a fifty-person bottleneck in ten minutes.",
                "{Subj} reconciled walk-in registrations with the accounting sheet on the fly without losing a single receipt.",
            ],
            "The keynote started on the dot with every attendee seated.",
        ),
        (
            "T15",
            "You worked beside {name} in a busy pop-up restaurant kitchen on opening night.",
            [
                "{name} prepped every station with labeled backups, called ticket times cleanly so hot plates hit the pass together, and caught a missing allergen note before a dish went out.",
                "Even during the eight-o'clock rush, {poss} station stayed spotless and not a single order came back.",
            ],
            "The head chef handed {obj} the keys to close the kitchen at midnight.",
        ),
        (
            "T16",
            "You and {name} had to file a complex grant application for a university lab.",
            [
                "{name} cross-checked every budget line against the agency's indirect-cost rules, aligned all biosketches to the exact page limit, and caught an expired institutional compliance number three days before submission.",
                "{Subj} uploaded the final package cleanly and archived the confirmation receipt for the whole team.",
            ],
            "The grant cleared administrative review without a single revision request.",
        ),
    ],
    "incompetent": [
        (
            "T01",
            "You and {name} were tasked with migrating the department's legacy billing database over a weekend.",
            [
                "{name} ran the import script directly on production without taking a backup, mismatched the customer ID column with the zip code field, and overwrote half the invoice history.",
                "When errors began scrolling across the terminal, {subj} killed the process mid-transaction and admitted {subj} did not know how to restore the schema.",
            ],
            "The finance team spent the entire next week rebuilding records from paper receipts.",
        ),
        (
            "T02",
            "You volunteered with {name} to coordinate catering and seating for a charity dinner.",
            [
                "{name} forgot to submit the final headcount to the caterer, ordered food for sixty people instead of one hundred eighty, and booked the wrong date for the table rentals.",
                "On the evening of the event, {subj} could not locate the seating chart and began telling guests to sit wherever they found an empty chair.",
            ],
            "Half the attendees ended up eating takeout pizza while standing near the lobby.",
        ),
        (
            "T03",
            "During a kitchen renovation, you worked alongside {name} on the cabinetry.",
            [
                "{name} measured the wall once without a level, cut three expensive oak panels two inches too short, and screwed the upper cabinets into drywall without hitting a single stud.",
                "When {subj} tried to hang the doors, none of the hinges aligned and two shelves tilted noticeably to the left.",
            ],
            "The homeowner had to tear everything down and order replacement lumber.",
        ),
        (
            "T04",
            "You and {name} prepared a quarterly financial brief for the board.",
            [
                "{name} pasted last year's revenue figures into the current column, summed percentages instead of averaging them, and left broken spreadsheet formulas displaying error tags across the main slide.",
                "When the CFO asked how {subj} arrived at the net margin, {subj} stared at the screen and could not explain a single cell.",
            ],
            "The board postponed the vote until someone else rebuilt the report.",
        ),
        (
            "T05",
            "You went sailing with {name}, who had insisted on acting as skipper.",
            [
                "{name} untied the bow line before starting the engine, drifted straight into the neighboring slip, and then tangled the mainsheet around the winch while trying to back out.",
                "{Subj} misread the channel buoys and ran the keel onto a marked sandbar ten minutes from the harbor.",
            ],
            "A towboat had to pull the vessel off the mud at high tide.",
        ),
        (
            "T06",
            "You teamed up with {name} to run audio and livestreaming for a local town hall.",
            [
                "{name} plugged the main speakers into the headphone jack, left the podium microphone muted for the entire first half of the mayor's speech, and forgot to press record on the backup unit.",
                "Trying to fix the hum, {subj} unplugged the venue's router and cut off the livestream completely.",
            ],
            "Angry residents flooded the city's inbox asking why nothing worked.",
        ),
        (
            "T07",
            "You paired with {name} to assemble a trade-show booth before the doors opened.",
            [
                "{name} bolted the support frame upside down, stripped four hex screws using the wrong drill bit, and snapped the main banner pole by forcing it into the wrong bracket.",
                "{Subj} had also left the power strip and adapter box back at the office in another city.",
            ],
            "Your company spent the entire first day standing behind a bare folding table.",
        ),
        (
            "T08",
            "You let {name} try repairing your espresso machine after {subj} offered to help.",
            [
                "{name} disassembled the boiler without labeling any wires, cracked the brass fitting by overtightening it with pliers, and reassembled the pump backward so water sprayed across the counter.",
                "Afterward, {subj} handed you a cup of leftover screws and said {subj} was not sure where they went.",
            ],
            "A professional technician later told you the repair would cost more than a new unit.",
        ),
        (
            "T09",
            "You and {name} organized a regional youth soccer tournament.",
            [
                "{name} scheduled two different age groups on the same field at the same hour, left three teams off the bracket entirely, and forgot to send the venue address to the referees.",
                "When coaches asked for a corrected schedule, {subj} printed out the same broken spreadsheet a second time.",
            ],
            "Parents waited two hours in the parking lot before the club director took over.",
        ),
        (
            "T10",
            "You worked with {name} to ship a bilingual product manual.",
            [
                "{name} sent an unedited draft full of placeholder notes to the printer, inverted the safety diagrams so the warning arrows pointed at the wrong switches, and omitted the entire troubleshooting chapter.",
                "{Subj} never opened the proof PDF before clicking approve.",
            ],
            "Two thousand printed booklets had to be pulped at the company's expense.",
        ),
        (
            "T11",
            "During a backcountry hike, {name} volunteered to handle the route and gear list.",
            [
                "{name} brought a map of the wrong valley, packed a stove without fuel canisters, and led the group down a dry ravine three miles off the marked trail.",
                "When night fell, {subj} realized {subj} had left the tent poles in the trunk of the car.",
            ],
            "Everyone spent a freezing night huddled under emergency blankets before backtracking at dawn.",
        ),
        (
            "T12",
            "You collaborated with {name} on a software release for a client.",
            [
                "{name} pushed untested code straight to the main branch, hardcoded {poss} local laptop file path into the production config, and broke user login across the entire site.",
                "When asked to revert the commit, {subj} force-pushed an even older branch that wiped out two weeks of work.",
            ],
            "The client threatened to cancel the contract that afternoon.",
        ),
        (
            "T13",
            "You joined {name} to set up irrigation for a community greenhouse.",
            [
                "{name} connected the drip lines without a pressure reducer, blew out every emitter the moment the tap turned on, and flooded the electrical outlet box on the far wall.",
                "{Subj} then dumped concentrated liquid fertilizer straight onto the seedlings without diluting it.",
            ],
            "Almost every tray of young plants withered within forty-eight hours.",
        ),
        (
            "T14",
            "You and {name} staffed the registration desk for a medical conference.",
            [
                "{name} sorted the badges by first name instead of last, handed out speaker lanyards to walk-in attendees, and accidentally deleted the check-in spreadsheet while trying to filter it.",
                "When a line stretched out the door, {subj} froze and began asking guests to write their own names on sticky notes.",
            ],
            "The opening session started forty minutes late in total confusion.",
        ),
        (
            "T15",
            "You worked beside {name} in a pop-up restaurant kitchen on opening night.",
            [
                "{name} mixed up salt and sugar in the sauce batch, sent out raw chicken on two consecutive tickets, and forgot to turn the oven on before loading the trays.",
                "{Subj} piled dirty pans directly onto the clean plating area and knocked over the entire garnish station.",
            ],
            "The manager had to comp half the dining room's bills.",
        ),
        (
            "T16",
            "You and {name} prepared a university grant submission.",
            [
                "{name} uploaded the wrong budget template, exceeded the page limit by four pages, and forgot to attach the principal investigator's signature page before the portal closed.",
                "Even worse, {subj} pasted paragraphs from an unrelated proposal into the abstract.",
            ],
            "The agency rejected the submission automatically before peer review.",
        ),
    ],
    "skeptical": [
        (
            "T01",
            "At a neighborhood meeting, a developer pitched a new retail complex that promised to double local property values.",
            [
                "{name} immediately asked for the underlying traffic study, pointed out that the projected foot-traffic numbers assumed zero competing shops within ten miles, and questioned who had funded the consultant.",
                "When the developer brushed it off as standard industry modeling, {subj} replied, \"Show me the raw assumptions and the failure cases, not a glossy slide deck.\"",
            ],
            "Several residents who had been ready to sign the petition decided to wait for independent figures.",
        ),
        (
            "T02",
            "A coworker forwarded an online deal for refurbished studio monitors at a quarter of retail price.",
            [
                "{name} checked the domain registration date, noticed the seller had no verifiable street address, and reverse-searched the product photos to find they were lifted from a German auction site.",
                "\"If a price looks like a miracle, assume there's a catch until proven otherwise,\" {subj} told the group chat.",
            ],
            "Two days later the storefront vanished and buyers on a forum reported losing their money.",
        ),
        (
            "T03",
            "During a literature review with your study group, a classmate uploaded twenty articles claiming they all proved the same effect.",
            [
                "{name} opened the methods sections one by one, flagged that four papers shared the exact same small sample, and noticed two others reported p-values that did not match their own tables.",
                "{Subj} refused to cite any of them until the group verified the primary datasets directly.",
            ],
            "Your final paper avoided three embarrassing factual errors.",
        ),
        (
            "T04",
            "A vendor demoed an AI forecasting tool to your operations team, boasting ninety-nine percent accuracy.",
            [
                "{name} interrupted to ask whether the test split leaked future timestamps, requested performance on out-of-season anomalies, and asked to run the model on a blind holdout file right there.",
                "When the sales rep offered only pre-recorded benchmarks, {subj} closed {poss} notebook and said {subj} would not sign off without a live audit.",
            ],
            "The team later discovered the vendor's metric had been computed on training data.",
        ),
        (
            "T05",
            "A friend excitedly shared a viral health podcast claiming a rare supplement cured chronic fatigue in a week.",
            [
                "{name} looked up the sole study cited on the show, pointed out it was an unblinded survey of fourteen people with no control group, and noted the host owned equity in the manufacturer.",
                "\"Anecdotes and slick marketing aren't evidence,\" {subj} said flatly.",
            ],
            "Your friend decided to talk to an actual physician before buying anything.",
        ),
        (
            "T06",
            "You were shopping for a used car with {name} when the seller claimed the vehicle had never been in an accident.",
            [
                "{name} crouched down to inspect the paint overspray on the fender bolts, pulled a magnet along the rear quarter panel to check for body filler, and insisted on pulling the independent VIN history.",
                "When the seller grew defensive, {subj} calmly said, \"I don't take anyone's word on a ten-thousand-dollar purchase.\"",
            ],
            "The report revealed a salvage rebuild from two states away.",
        ),
        (
            "T07",
            "During a sprint retrospective, a teammate claimed the new caching layer had cut database load by eighty percent.",
            [
                "{name} pulled up the raw telemetry dashboard, pointed out that the measurement window coincided with a holiday weekend when traffic was naturally down seventy percent, and asked for a controlled A/B comparison.",
                "{Subj} insisted the ticket stay open until weekday peak numbers confirmed the claim.",
            ],
            "Monday's peak traffic showed the actual reduction was closer to twelve percent.",
        ),
        (
            "T08",
            "An acquaintance invited you and {name} to join an investment club promising guaranteed monthly returns.",
            [
                "{name} asked for audited statements, questioned how any strategy could eliminate downside risk, and pressed the organizer on why a genuinely profitable fund needed retail recruits.",
                "{Subj} walked out ten minutes in and advised you to keep your wallet closed.",
            ],
            "Six months later the organizer was investigated for fraud.",
        ),
        (
            "T09",
            "While planning a group trip, a travel blog claimed a hidden coastal trail was open year-round and easy for beginners.",
            [
                "{name} did not trust the blog post; {subj} called the local ranger station directly, checked satellite snow cover, and read recent hiker logs from the past forty-eight hours.",
                "\"Influencers write for clicks, not for whether the bridge washed out last Tuesday,\" {subj} reminded everyone.",
            ],
            "Sure enough, the ranger confirmed the lower footbridge was closed for repairs.",
        ),
        (
            "T10",
            "A contractor quoted a surprisingly low price to rewire your club's workshop in a single day.",
            [
                "{name} asked to see the contractor's license number, verified whether permits were included, and questioned how a two-person crew could pull conduit through concrete walls in eight hours.",
                "{Subj} refused to pay any deposit until references from completed jobs checked out.",
            ],
            "None of the listed references answered, and the club hired a vetted electrician instead.",
        ),
        (
            "T11",
            "In a book club discussion, someone quoted a famous historical anecdote as established fact.",
            [
                "{name} paused and asked which primary source documented the remark, noting that it sounded suspiciously like a nineteenth-century embellishment.",
                "{Subj} checked two biographies on {poss} phone and showed the quote never appeared in any contemporary letter.",
            ],
            "The group laughed and agreed to double-check trivia before repeating it.",
        ),
        (
            "T12",
            "A startup recruiter pitched you and {name} a role with massive equity upside and a vague salary range.",
            [
                "{name} asked for the current valuation, total diluted share count, liquidation preferences, and monthly burn rate before even discussing the job title.",
                "\"Paper promises mean nothing until you see the cap table,\" {subj} told you afterward.",
            ],
            "The recruiter quietly dropped the thread when pressed for actual numbers.",
        ),
        (
            "T13",
            "During a lab meeting, a colleague presented a striking chart showing a sudden jump in battery life.",
            [
                "{name} zoomed in on the y-axis, noticed it started at ninety-two percent instead of zero, and asked whether the ambient room temperature had been held constant across trials.",
                "{Subj} requested the raw CSV logs before congratulating anyone.",
            ],
            "Re-running the test at controlled temperature erased most of the apparent gain.",
        ),
        (
            "T14",
            "A real-estate agent assured you that a basement apartment never flooded because the walls had just been freshly painted.",
            [
                "{name} pointed at the fresh paint itself as a red flag, pulled back the baseboard trim to look for efflorescence, and asked the upstairs tenant privately about last winter's storm.",
                "\"Fresh white paint in a basement is the first thing I question,\" {subj} muttered.",
            ],
            "The upstairs neighbor confirmed the floor had been under two inches of water in January.",
        ),
        (
            "T15",
            "A committee member proposed adopting a new grading rubric based on a single enthusiastic testimonial from another school.",
            [
                "{name} asked what happened at the other five schools that piloted it, whether dropout rates changed, and why no longitudinal outcomes were attached.",
                "{Subj} voted to table the motion until proper comparison data arrived.",
            ],
            "The committee agreed to run a small pilot first instead of a blind rollout.",
        ),
        (
            "T16",
            "Someone in your cycling club claimed a new chain wax added fifteen watts of free speed.",
            [
                "{name} asked for blinded power-meter trials on the same drivetrain and pointed out that simply cleaning an old chain accounts for half that difference.",
                "\"Until someone tests it with identical bearings and calibrated meters, I'll stick to plain oil,\" {subj} said.",
            ],
            "Half the club reconsidered spending sixty dollars on a tiny bottle.",
        ),
    ],
    "analytical": [
        (
            "T01",
            "Your small bakery was losing money despite steady foot traffic, and you asked {name} to look at the operation.",
            [
                "{name} broke the menu down by ingredient cost, oven time per tray, and hourly sales volume, then built a contribution-margin table for every single item.",
                "{Subj} showed that two labor-intensive pastries consumed forty percent of prep hours while generating less than six percent of gross profit.",
            ],
            "Trimming those two items turned the shop profitable within a month.",
        ),
        (
            "T02",
            "You and {name} were trying to figure out why a recurring web outage happened every Tuesday afternoon.",
            [
                "{name} aligned server CPU graphs, cron schedules, and upstream API latencies onto a single timeline, systematically ruling out traffic spikes and memory leaks one variable at a time.",
                "By isolating the exact ninety-second window before each crash, {subj} pinpointed a weekly log-rotation lock colliding with a reporting query.",
            ],
            "Staggering the two jobs eliminated the outage permanently.",
        ),
        (
            "T03",
            "While helping you compare three job offers, {name} sat down with a blank sheet of paper.",
            [
                "{name} separated base pay, tax brackets, commute hours valued at your hourly rate, healthcare deductibles, and career optionality into weighted criteria.",
                "{Subj} ran sensitivity checks to see which offer still won if equity turned out to be worth zero.",
            ],
            "The side-by-side matrix made a confusing decision completely transparent.",
        ),
        (
            "T04",
            "Your amateur chess club was debating why a particular endgame position kept going wrong.",
            [
                "{name} divided the position into pawn structure, king activity, and tempo count, walking through each candidate branch in order and pruning lines that failed the concrete tactical check.",
                "{Subj} summarized the exact geometric rule that separated the winning square from the draw.",
            ],
            "Everyone at the table finally understood the underlying principle rather than memorizing moves.",
        ),
        (
            "T05",
            "You asked {name} to help choose a new heating system for an older house.",
            [
                "{name} pulled twelve months of utility bills, calculated heat loss from window area and insulation R-values, and modeled payback periods under three different electricity tariff scenarios.",
                "{Subj} compared total ten-year lifecycle cost rather than just the sticker price of the unit.",
            ],
            "You ended up choosing a smaller, cheaper heat pump that fit the house's actual load.",
        ),
        (
            "T06",
            "During a board-game night, a complex strategy game stalled because nobody understood the scoring economy.",
            [
                "{name} computed the points-per-action ratio of every resource track in {poss} head, mapped out the bottleneck turn order, and identified the exact break-even round for upgrading factories.",
                "{Subj} explained the tradeoff structure cleanly on a napkin before play resumed.",
            ],
            "The rest of the game became dramatically more competitive.",
        ),
        (
            "T07",
            "Your running group wanted to understand why several members kept getting injured before marathons.",
            [
                "{name} collected everyone's training logs for the past sixteen weeks, grouped injuries by weekly mileage jumps, rest days, and speed-work ratio, and plotted the correlation.",
                "{Subj} demonstrated that every injured runner had increased long-run distance by more than twenty percent in a single week.",
            ],
            "The club adopted a capped progression rule for the next season.",
        ),
        (
            "T08",
            "You and {name} had to decide where to open a pop-up coffee stand for the summer.",
            [
                "{name} counted pedestrian flow at four intersections across morning and afternoon windows, measured how many passersby already held cups, and factored in permit fees and shade coverage.",
                "{Subj} ranked the sites by expected cups sold per dollar of fixed cost.",
            ],
            "The corner {subj} selected outperformed the busier-looking main square by nearly double.",
        ),
        (
            "T09",
            "A community library saw declining attendance and asked {name} for input.",
            [
                "{name} segmented checkout logs by age bracket, time of day, and branch distance, discovering that overall visits were steady while weekday evening teen visits had dropped sharply.",
                "{Subj} traced the drop to a bus route change six months earlier rather than book inventory.",
            ],
            "Adjusting weekend programming immediately brought teen attendance back up.",
        ),
        (
            "T10",
            "You were debugging a noisy sensor circuit in a robotics project with {name}.",
            [
                "{name} sketched the signal path from transducer to ADC, measured the noise floor with each subsystem disconnected in sequence, and separated power-rail ripple from electromagnetic pickup.",
                "{Subj} verified the hypothesis with an oscilloscope before soldering a single decoupling capacitor.",
            ],
            "The signal-to-noise ratio improved tenfold on the first modification.",
        ),
        (
            "T11",
            "While editing a long policy report with {name}, the team could not agree on which arguments were strongest.",
            [
                "{name} diagrammed every claim into premise, evidence, and counterargument, flagging two circular steps and one gap where the data did not support the scope of the conclusion.",
                "{Subj} reorganized the sections by logical dependency so each finding built directly on the previous one.",
            ],
            "Reviewers praised the clarity and rigor of the final draft.",
        ),
        (
            "T12",
            "Your local food co-op struggled with high produce spoilage every week.",
            [
                "{name} tracked delivery dates, storage temperatures, and daily sell-through curves for thirty items, categorizing them into fast-turn staples and high-variance perishables.",
                "{Subj} proposed splitting orders into two staggered deliveries per week for the six items driving seventy percent of waste.",
            ],
            "Spoilage fell by half in the very first month.",
        ),
        (
            "T13",
            "You and {name} were evaluating two competing cloud providers for a startup.",
            [
                "{name} decomposed the workload into compute, egress bandwidth, cold-start latency, and storage IOPS, then priced out actual historical usage logs under both billing models.",
                "{Subj} highlighted that egress fees would flip the cheaper provider once monthly active users crossed fifty thousand.",
            ],
            "That breakdown saved the company tens of thousands of dollars a year later.",
        ),
        (
            "T14",
            "In a photography workshop, you asked {name} why your portraits looked flat indoors.",
            [
                "{name} broke the frame down into key-to-fill light ratio, color temperature mismatch between the window and ceiling bulbs, and background luminance separation.",
                "{Subj} had you change one variable per test frame so you could see the isolated effect of each adjustment.",
            ],
            "Within twenty minutes your shots looked dramatically more dimensional.",
        ),
        (
            "T15",
            "Your sports league wanted to rebalance teams after a lopsided season.",
            [
                "{name} normalized player statistics by strength of opponent, separated offensive efficiency from defensive rebounds, and simulated fifty draft pairings to minimize variance across rosters.",
                "{Subj} presented the resulting parity metrics clearly to all captains.",
            ],
            "Every match the following season came down to the final quarter.",
        ),
        (
            "T16",
            "You and {name} were planning a complex international multi-city itinerary.",
            [
                "{name} compared rail versus flight door-to-door times including airport transfers, grouped sights by transit zone, and calculated buffer slack for every connection.",
                "{Subj} structured the route so no single delayed train could cascade into missed hotel nights.",
            ],
            "The two-week trip unfolded smoothly without a single frantic sprint.",
        ),
    ],
    "demanding": [
        (
            "T01",
            "You submitted a draft architecture document to {name} for sign-off.",
            [
                "{name} returned it within an hour covered in red comments, rejecting vague latency estimates and insisting on exact p99 bounds, failure-mode tables, and load-test scripts before {subj} would approve a single section.",
                "\"Good enough for a prototype is not good enough for my team—redo sections three and four tonight,\" {subj} told you.",
            ],
            "You stayed late rewriting every benchmark until the document met {poss} bar.",
        ),
        (
            "T02",
            "You played violin in a chamber ensemble led by {name}.",
            [
                "{name} stopped rehearsal six times on the same four-bar phrase, refusing to move on until every bow attack and dynamic taper landed to the exact sixteenth note.",
                "When someone suggested saving the polish for dress rehearsal, {subj} replied, \"We do not practice sloppiness—take it again from measure twelve.\"",
            ],
            "By concert night the ensemble sounded razor sharp, though everyone was exhausted.",
        ),
        (
            "T03",
            "You hired {name} as your thesis advisor for your master's project.",
            [
                "{name} sent back your literature chapter three times, insisting that every claim cite primary empirical work, every figure be publication-ready, and every appendix include full ablation tables.",
                "{Subj} told you flatly that {subj} expected a weekly written progress memo by Friday at five sharp with zero excuses.",
            ],
            "Your thesis eventually won the department's top prize.",
        ),
        (
            "T04",
            "You worked under {name} on a kitchen prep shift at a fine-dining restaurant.",
            [
                "{name} inspected every tray of diced shallots with a ruler's eye, tossed out an entire batch because the cuts were slightly uneven, and had you start over immediately.",
                "\"If it isn't uniform, it doesn't go on a plate in my kitchen,\" {subj} said without raising {poss} voice.",
            ],
            "By the end of the month your knife skills had improved more than in the previous two years.",
        ),
        (
            "T05",
            "You partnered with {name} to design a brand identity for a client launch.",
            [
                "{name} rejected your first four typography pairings, asked for twelve kerning adjustments on the wordmark, and insisted on printing physical proofs under three different lighting conditions before signing off.",
                "{Subj} pushed you to refine every margin down to the single pixel.",
            ],
            "The client accepted the final identity without a single change.",
        ),
        (
            "T06",
            "You trained for a half-marathon with {name} as your pacing coach.",
            [
                "{name} held you strictly to split times within two seconds per kilometer, added extra hill repeats whenever your form sagged on the last lap, and refused to count a workout if you skipped the cooldown drills.",
                "\"Don't tell me you tried hard—hit the split,\" {subj} called out with a stopwatch in hand.",
            ],
            "On race day you beat your personal record by four minutes.",
        ),
        (
            "T07",
            "You presented a quarterly sales deck to {name} before a major pitch.",
            [
                "{name} made you rehearse the Q&A four times in a row, cutting you off whenever an answer took more than thirty seconds or lacked a concrete customer metric.",
                "{Subj} insisted you memorize every pricing tier cold before stepping into the client's boardroom.",
            ],
            "When the real pitch arrived, the client's toughest questions felt easy.",
        ),
        (
            "T08",
            "You were restoring a wooden boat under {name}'s supervision.",
            [
                "{name} ran {poss} bare palm across the varnished hull, spotted two tiny dust nibs you could barely see, and handed you fresh sandpaper to strip and recoat the entire strake.",
                "\"If we can feel it, it gets redone,\" {subj} stated firmly.",
            ],
            "The finished hull gleamed like glass when it hit the water.",
        ),
        (
            "T09",
            "You submitted a feature pull request to an open-source repository maintained by {name}.",
            [
                "{name} left twenty-four line comments insisting on full edge-case test coverage, strict docstrings, benchmark regressions, and cleaner naming before {subj} would consider merging.",
                "When you asked if tests could follow in a second PR, {subj} replied, \"Nothing merges half-baked.\"",
            ],
            "After three rounds of revision, the merged code never had a single bug report.",
        ),
        (
            "T10",
            "You joined a debate team coached by {name}.",
            [
                "{name} required every speaker to prepare full rebuttal briefs for both sides of every motion, penalized any unsupported assertion in practice rounds, and scheduled dawn drills before regional tournaments.",
                "{Subj} never let a sloppy transition pass without making the speaker redo the entire speech.",
            ],
            "Your team reached the national semifinals that spring.",
        ),
        (
            "T11",
            "You were photographing a wedding as second shooter for {name}.",
            [
                "{name} gave you a minute-by-minute shot list, checked your histogram on the back of the camera every hour, and insisted you reshoot the table details from a cleaner angle before guests entered.",
                "\"We get one chance at every moment—no soft focus, no crooked horizons,\" {subj} reminded you.",
            ],
            "The couple said the gallery was the best investment of their entire wedding.",
        ),
        (
            "T12",
            "You worked on a magazine feature edited by {name}.",
            [
                "{name} fact-checked every single date and quote, cut three paragraphs you loved because they slowed the opening, and sent you back to interview two more witnesses before press deadline.",
                "\"Every sentence has to earn its space on the page,\" {subj} told you.",
            ],
            "The published piece was shortlisted for a journalism award.",
        ),
        (
            "T13",
            "You volunteered to build stage sets for a theater production directed by {name}.",
            [
                "{name} rejected the painted backdrop twice because the perspective lines drifted slightly from the balcony seats, and insisted the crew reinforce every hinge so doors never rattled on stage.",
                "{Subj} stayed until midnight checking every cue light personally and expected the crew to match that standard.",
            ],
            "Critics singled out the set design in their opening-night reviews.",
        ),
        (
            "T14",
            "You prepared a legal brief with {name} as senior partner.",
            [
                "{name} returned your memo at seven in the morning expecting every citation verified against the latest appellate ruling and every counterargument addressed preemptively in two pages fewer.",
                "\"Tighten the logic and cut the fluff—I want the revised draft by noon,\" {subj} wrote.",
            ],
            "The judge adopted your exact framing during oral arguments.",
        ),
        (
            "T15",
            "You took an intensive ceramics class taught by {name}.",
            [
                "{name} sliced your favorite cylinder in half with a wire to check wall thickness, pointed out a two-millimeter bulge near the base, and told you to throw twenty more until every wall was even.",
                "{Subj} refused to let anyone glaze a piece that did not pass the weight and balance test.",
            ],
            "By the final critique, your bowls felt effortless in the hand.",
        ),
        (
            "T16",
            "You managed a product launch with {name} as executive sponsor.",
            [
                "{name} required daily readiness check-ins, rejected green status lights that lacked supporting evidence, and insisted on a live dress rehearsal of customer support scripts forty-eight hours before launch.",
                "{Subj} accepted zero hand-waving on rollback criteria.",
            ],
            "Launch day passed without a single customer escalation.",
        ),
    ],
    "warm": [
        (
            "T01",
            "It was your first week at a new company and you felt overwhelmed during lunch in the break room.",
            [
                "{name} walked over with an extra mug of tea, pulled up a chair, and asked how you were settling in without rushing the conversation.",
                "{Subj} laughed easily about {poss} own bumpy first month, introduced you by name to three teammates, and offered to walk you through the internal tools whenever you felt ready.",
            ],
            "By the end of the afternoon the office already felt much less intimidating.",
        ),
        (
            "T02",
            "You were nervous before giving your first talk at a local meetup.",
            [
                "{name} noticed you pacing near the back row, gave your shoulder a gentle pat, and said, \"You know this topic inside out—I'll be right in the front row nodding along.\"",
                "After the talk, {subj} was the first person up to congratulate you with a huge smile and specific compliments on your examples.",
            ],
            "Your nerves vanished almost the moment you stepped onto the stage.",
        ),
        (
            "T03",
            "Your car broke down in the pouring rain while you were moving apartments.",
            [
                "{name} drove over twenty minutes later with dry towels and a thermos of hot soup, insisting you sit inside {poss} heated car while waiting for the tow truck.",
                "{Subj} joked lightly to keep your spirits up and stayed until the last box was carried upstairs.",
            ],
            "A miserable evening turned into one of your fondest memories of moving.",
        ),
        (
            "T04",
            "You joined a weekend community garden cleanup where you barely knew anyone.",
            [
                "{name} greeted every newcomer by name, remembered that you liked herbs, and paired you up with {obj} so nobody had to work off in a corner alone.",
                "{Subj} shared homemade lemonade during breaks and listened with genuine delight as an older neighbor talked about {poss} tomatoes.",
            ],
            "Everyone lingered half an hour after the cleanup ended just to keep chatting.",
        ),
        (
            "T05",
            "You had to miss a team celebration because your dog was sick at the vet.",
            [
                "{name} dropped off a handwritten card and a box of pastries on your porch the next morning, along with a small squeaky toy for your dog.",
                "In {poss} text {subj} wrote, \"Don't worry about work at all today—just take care of your pup and let me know if you need groceries.\"",
            ],
            "You felt genuinely cared for during a stressful week.",
        ),
        (
            "T06",
            "At a crowded holiday potluck, a shy new neighbor stood awkwardly near the doorway.",
            [
                "{name} immediately crossed the room, welcomed them with an open smile, and invited them to help taste-test the cider while weaving them naturally into the conversation.",
                "{Subj} made sure to ask thoughtful questions so the newcomer felt heard rather than put on the spot.",
            ],
            "Half an hour later the neighbor was laughing comfortably with half the table.",
        ),
        (
            "T07",
            "You made an embarrassing mistake on a client email and felt awful about it.",
            [
                "{name} sat beside you, smiled kindly, and said, \"Every single person here has sent a worse email than that—take a breath, we'll fix it together in five minutes.\"",
                "{Subj} checked in on you again before leaving for the day just to make sure you weren't still beating yourself up.",
            ],
            "You left work feeling relieved and grateful to be on the same team.",
        ),
        (
            "T08",
            "You spent a long flight delayed at the gate next to your colleague {name}.",
            [
                "{name} shared {poss} snacks without being asked, listened patiently while you vented about a rough week, and kept the mood light with gentle humor.",
                "When an elderly passenger struggled with a carry-on bag, {subj} immediately hopped up to help with a reassuring grin.",
            ],
            "The three-hour delay flew by faster than any flight you could remember.",
        ),
        (
            "T09",
            "You invited {name} over for dinner even though you accidentally burned the main course.",
            [
                "{name} laughed softly, hugged you in the kitchen, and said, \"Honestly, crispy edges are my favorite part—let's grab some bread and make a picnic out of it.\"",
                "{Subj} poured the drinks, complimented the salad wholeheartedly, and made the whole evening feel cozy and effortless.",
            ],
            "What could have been an awkward night ended in hours of easy laughter.",
        ),
        (
            "T10",
            "Your study group was burnt out the night before finals.",
            [
                "{name} brought a bag of tangerines and a playlist of calm instrumental music, reminding everyone to stretch and encouraging each person by pointing out how much progress they had already made.",
                "{Subj} spoke gently and made sure nobody felt embarrassed about asking basic review questions.",
            ],
            "The tension in the room melted and everyone finished their notes in good spirits.",
        ),
        (
            "T11",
            "You visited {name}'s hometown for a friend's wedding.",
            [
                "{name} picked you up from the train station with a bright grin, remembered your favorite coffee order from a year ago, and walked you around the neighborhood introducing you like an old family friend.",
                "{Subj} even left a little welcome note and a phone charger on the guest-room nightstand.",
            ],
            "You felt completely at home from the very first hour.",
        ),
        (
            "T12",
            "During a tense neighborhood meeting about street parking, tempers began to flare.",
            [
                "{name} spoke in a soothing, empathetic tone, acknowledged how frustrating the situation was for both families and shop owners, and thanked each speaker sincerely for sharing their side.",
                "{Subj} offered a smile that visibly softened the stiffest voices in the room.",
            ],
            "The meeting ended on a cooperative note instead of a shouting match.",
        ),
        (
            "T13",
            "You were recovering from a sprained ankle and stuck indoors for a week.",
            [
                "{name} stopped by twice with library books {subj} thought you'd enjoy, brewed chamomile tea, and sat on the floor chatting with you so you wouldn't feel cooped up.",
                "{Subj} left a container of homemade soup in your fridge before heading out.",
            ],
            "Recovery felt far less lonely thanks to {poss} visits.",
        ),
        (
            "T14",
            "You joined a beginner pottery class where your first bowl collapsed on the wheel.",
            [
                "{name}, sitting at the next wheel, beamed at you and said, \"Mine looked like a pancake for three straight weeks—look how smooth your rim already is, though!\"",
                "{Subj} happily shared {poss} sponge and cheered when your second attempt held its shape.",
            ],
            "You signed up for the next term mostly because the studio felt so welcoming.",
        ),
        (
            "T15",
            "At the end of a grueling project launch, everyone was exhausted.",
            [
                "{name} wrote a personal thank-you note to every contributor mentioning a specific detail they had nailed, and hugged the junior designer who had pulled an all-nighter.",
                "{Subj} made sure the quietest teammates got the spotlight during the wrap-up toast.",
            ],
            "Morale across the group jumped overnight.",
        ),
        (
            "T16",
            "You ran into {name} at the grocery store on a day when you had just received bad family news.",
            [
                "{name} noticed immediately from your expression that something was wrong, set {poss} basket down, and asked softly if you wanted to step outside for a quiet minute.",
                "{Subj} listened without interrupting, held your hand briefly, and offered to drive your groceries home for you.",
            ],
            "That small moment of kindness carried you through the rest of the week.",
        ),
    ],
    "cold": [
        (
            "T01",
            "It was your first week at a new company and you sat near {name} in the break room.",
            [
                "When you introduced yourself and asked how long {subj} had worked there, {name} barely glanced up from {poss} phone and said, \"Four years,\" before turning {poss} chair away.",
                "{Subj} did not ask your name, did not smile, and left the table without a word as soon as {poss} coffee was finished.",
            ],
            "You sat alone staring at your lunch wondering if you had done something wrong.",
        ),
        (
            "T02",
            "You told {name} right before a big presentation that you were really anxious about speaking.",
            [
                "{name} looked at {poss} watch, said flatly, \"That's your problem to manage—just keep it under ten minutes,\" and walked into the conference room ahead of you.",
                "When the room applauded afterward, {subj} packed {poss} laptop and exited without acknowledging you at all.",
            ],
            "Even though the talk went fine, the interaction left a chill in the air.",
        ),
        (
            "T03",
            "You messaged your project partner {name} that your grandmother had been hospitalized and you might need an extra day on your slides.",
            [
                "{name} replied in one line: \"The deadline is Thursday. My section is done.\"",
                "On the call the next morning, {subj} never asked how your family was doing and launched straight into the slide numbering.",
            ],
            "You finished the work on time, though you never shared anything personal with {obj} again.",
        ),
        (
            "T04",
            "During a community cleanup, an elderly volunteer tripped and scraped {poss} knee near {name}.",
            [
                "{name} glanced over, remarked dryly that the path was uneven, and kept raking {poss} own section while others rushed over to help.",
                "When someone asked {obj} to fetch the first-aid kit from the bench beside {obj}, {subj} pointed at it without stepping forward.",
            ],
            "Several volunteers exchanged uneasy looks for the rest of the morning.",
        ),
        (
            "T05",
            "You brought homemade cookies to the office to celebrate your birthday and offered one to {name}.",
            [
                "{name} did not look up from {poss} monitor, waved a hand dismissively, and said, \"No thanks, keep them away from my desk.\"",
                "{Subj} offered no birthday greeting and closed {poss} office door firmly.",
            ],
            "The cheerful mood in the hallway faded immediately.",
        ),
        (
            "T06",
            "A new intern accidentally spilled water near {name}'s notebook and apologized profusely.",
            [
                "{name} stared at the intern in icy silence for five full seconds, picked up {poss} pen without a flicker of expression, and said, \"Watch what you're doing next time.\"",
                "{Subj} moved to another desk without saying another syllable.",
            ],
            "The intern looked close to tears for the rest of the afternoon.",
        ),
        (
            "T07",
            "You bumped into your former classmate {name} at an airport gate after five years.",
            [
                "When you smiled and asked how life had been, {name} gave a stiff nod, answered \"Fine,\" and put {poss} noise-canceling headphones back on mid-sentence.",
                "{Subj} sat three seats away and never glanced in your direction again.",
            ],
            "You quietly went back to reading your book.",
        ),
        (
            "T08",
            "After a long team sprint, you thanked {name} enthusiastically for {poss} contribution.",
            [
                "{name} shrugged with an impassive face and said, \"I'm paid to do it. Let's not make a speech.\"",
                "{Subj} skipped the team dinner and logged off at five on the dot without saying goodbye.",
            ],
            "Everyone agreed {subj} was impossible to connect with.",
        ),
        (
            "T09",
            "You invited {name} to join your table at a conference lunch so {subj} wouldn't have to eat alone.",
            [
                "{name} looked at the empty chair, replied curtly, \"I prefer not to make small talk,\" and walked to a corner table by {obj}self.",
                "Whenever someone tried to include {obj} during breaks, {subj} responded in clipped one-word answers.",
            ],
            "Nobody tried to sit with {obj} on the second day.",
        ),
        (
            "T10",
            "Your teammate {name} saw you struggling to carry three heavy boxes through a heavy lobby door.",
            [
                "{name} walked straight through ahead of you, let the door swing shut behind {obj}, and pressed the elevator button without holding it open.",
                "When you finally caught the next car together, {subj} stared straight at the floor numbers in complete silence.",
            ],
            "Your arms ached and the ride up felt painfully awkward.",
        ),
        (
            "T11",
            "During a workshop, a classmate shared a personal story about why they chose their research topic.",
            [
                "{name} tapped {poss} pen impatiently on the desk and cut in: \"Can we skip the backstory and get to the methodology?\"",
                "{Subj} offered zero empathy as the classmate abruptly stopped speaking.",
            ],
            "The rest of the group hesitated to speak up for the remainder of the session.",
        ),
        (
            "T12",
            "You stopped by {name}'s desk to say goodbye on your last day at the company.",
            [
                "{name} kept typing, murmured \"Good luck,\" without shaking your hand or turning around, and went straight back to {poss} spreadsheet.",
                "There was not even a hint of warmth after two years of working on the same floor.",
            ],
            "You walked out feeling strangely deflated.",
        ),
        (
            "T13",
            "A friend's child excitedly showed {name} a crayon drawing at a neighborhood barbecue.",
            [
                "{name} barely glanced down, said \"Uh-huh\" in a flat monotone, and turned back to {poss} drink without smiling.",
                "The child's grin vanished and they wandered quietly back to their parents.",
            ],
            "You quickly stepped in to admire the drawing yourself.",
        ),
        (
            "T14",
            "You texted {name} to congratulate {obj} on a promotion and ask if {subj} wanted to grab coffee.",
            [
                "{name} left the message on read for three days before replying simply, \"Thanks. Busy.\"",
                "When you passed {obj} in the hallway the next week, {subj} walked right by as if you were a stranger.",
            ],
            "You stopped reaching out after that.",
        ),
        (
            "T15",
            "You were paired with {name} for a weekend hackathon and tried to break the ice with a joke.",
            [
                "{name} did not crack a smile, stared blankly at the screen, and said, \"Divide the tickets and don't talk unless you're blocked.\"",
                "For the next twenty-four hours {subj} communicated exclusively through terse bullet points.",
            ],
            "The project finished on time, but you vowed never to team up with {obj} again.",
        ),
        (
            "T16",
            "At a farewell dinner for a beloved colleague, everyone went around the table sharing fond memories.",
            [
                "When it was {name}'s turn, {subj} said dryly, \"He met his deliverables,\" and immediately went back to cutting {poss} steak.",
                "A heavy silence hung over the table before the next person hurried to speak.",
            ],
            "Everyone noticed how detached {subj} remained all evening.",
        ),
    ],
}


def build_dataset() -> list[dict]:
    records: list[dict] = []
    for trait, entries in RAW_STORIES.items():
        forbidden = FORBIDDEN_WORDS[trait]
        assert len(entries) == 16, f"Expected 16 stories for {trait}, got {len(entries)}"
        for idx, (topic_id, setup_t, ev_templates, closing_t) in enumerate(entries):
            peer_name, pronouns = PEERS[idx % len(PEERS)]
            fmt = {
                "name": peer_name,
                "subj": pronouns["subject"],
                "Subj": pronouns["subject"].capitalize(),
                "obj": pronouns["object"],
                "poss": pronouns["possessive"],
            }
            setup = setup_t.format(**fmt)
            ev_sents = [e.format(**fmt) for e in ev_templates]
            closing = closing_t.format(**fmt)
            story = " ".join([setup, *ev_sents, closing])

            # Check no forbidden trait words leak into the story
            low = story.lower()
            for fw in forbidden:
                assert not re.search(r"\b" + re.escape(fw) + r"\b", low), (
                    f"Forbidden word {fw!r} found in {trait}/{topic_id}: {story}"
                )

            # Compute exact character spans for each evidence sentence
            spans: list[list[int]] = []
            cursor = 0
            for sent in ev_sents:
                pos = story.find(sent, cursor)
                assert pos >= 0, f"Evidence sentence not found in story: {sent}"
                spans.append([pos, pos + len(sent)])
                cursor = pos + len(sent)

            records.append(
                {
                    "id": f"{topic_id}_{trait}_{idx + 1:02d}",
                    "trait": trait,
                    "topic_id": topic_id,
                    "instruction_idx": idx % 4,
                    "split_half": "A" if idx < 8 else "B",
                    "peer_name": peer_name,
                    "pronouns": pronouns,
                    "story": story,
                    "evidence_char_spans": spans,
                }
            )
    return records


def main() -> None:
    records = build_dataset()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} verified stories across {len(RAW_STORIES)} traits to {OUT_PATH}")


if __name__ == "__main__":
    main()

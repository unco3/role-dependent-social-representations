#!/usr/bin/env python3
"""Build an expanded 48-story leak-free dataset for 'competent' (16 original + 32 new topics)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import PROJECT_ROOT, load_jsonl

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

FORBIDDEN = ["competent", "competence", "incompetent", "capable", "capability"]

EXTRA_32: list[tuple[str, str, list[str], str]] = [
    ("T17", "Your bicycle rear derailleur bent during a century ride with {name}.", [
        "{name} straightened the hanger using a spare wheel axle as an alignment gauge, re-indexed the cable tension by ear, and adjusted both limit screws so every gear shifted crisply.",
        "{Subj} also checked the chain quick-link before you rolled out again."
    ], "You finished the remaining forty miles without a single skipped tooth."),
    ("T18", "You and {name} managed logistics for a neighborhood blood drive.", [
        "{name} timed donor throughput across intake, screening, and recovery beds, eliminated a bottleneck at the consent tablets by pre-loading offline forms, and kept cold-chain transport logs up to the minute.",
        "When a nurse called in sick, {subj} coordinated a certified replacement from the regional center within twenty minutes."
    ], "The drive collected thirty percent more units than any prior year."),
    ("T19", "During a sudden power outage at your lab, you worked with {name} to protect the freezers.", [
        "{name} immediately logged internal temperatures, connected the critical minus-eighty unit to the backup generator in the exact load sequence, and packed dry ice around the secondary racks.",
        "{Subj} verified voltage stability on the transfer switch before stepping away."
    ], "Not a single biological sample thawed during the six-hour blackout."),
    ("T20", "You asked {name} to help tile a small bathroom floor over the weekend.", [
        "{name} snapped chalk reference lines from the center of the doorway, dry-laid the entire pattern to avoid narrow edge slivers, and mixed thinset to the exact notched-trowel consistency.",
        "{Subj} used leveling clips on every seam and cut clean curves around the toilet flange on the first pass."
    ], "Once grouted, the floor looked like it had been laid by a master mason."),
    ("T21", "You and {name} were responsible for onboarding twelve summer interns in one morning.", [
        "{name} provisioned every repository permission and sandbox key the evening before, wrote a single verification script that caught missing environment variables automatically, and ran a crisp ninety-minute walkthrough.",
        "By noon every intern had merged their first test pull request cleanly."
    ], "The engineering director called it the smoothest onboarding cohort in company history."),
    ("T22", "Your small theater troupe needed lighting cues programmed for opening night, and {name} stepped in.", [
        "{name} mapped all forty-eight dimmer channels into clean submasters, timed every blackout to the stage manager's script beats, and saved a redundant show file onto a spare console.",
        "During tech rehearsal {subj} fixed a flickering LED wash by diagnosing a missing DMX terminator in two minutes."
    ], "Every single cue landed on the beat throughout the entire run."),
    ("T23", "You paired with {name} to negotiate a complex office lease renewal.", [
        "{name} benchmarked comparable per-square-foot rates across six nearby buildings, spotted an ambiguous operating-expense escalation clause in the landlord's draft, and proposed a capped renewal schedule backed by hard numbers.",
        "{Subj} secured a two-month rent abatement and upgraded HVAC maintenance terms without stalling the timeline."
    ], "The signed agreement saved your startup nearly forty thousand dollars over three years."),
    ("T24", "You and {name} rebuilt the carburetors on an old four-cylinder motorcycle.", [
        "{name} photographed every linkage before disassembly, ultrasonically cleaned the pilot jets, measured each float height with a vernier caliper, and synchronized all four throttles with a manometer.",
        "When you thumbed the starter, the engine settled into a smooth idle on the very first crank."
    ], "The bike ran cleaner than it had in a decade."),
    ("T25", "You worked alongside {name} to catalog a donated collection of two thousand rare books.", [
        "{name} designed a standardized metadata schema matching Library of Congress fields, trained volunteers to handle brittle bindings safely, and built a barcode check that prevented duplicate shelf marks.",
        "{Subj} flagged three misattributed first editions that nobody had recognized."
    ], "The archive went live online a full week ahead of the grant deadline."),
    ("T26", "During a heavy winter storm, your town's warming shelter relied on {name} for operations.", [
        "{name} set up intake tracking, spaced cots to meet fire-code aisles, coordinated hot meal deliveries with two local diners, and scheduled volunteer rotations so nobody worked past exhaustion.",
        "{Subj} kept clear radio contact with emergency dispatch all night."
    ], "Every resident stayed warm, fed, and accounted for until the roads cleared."),
    ("T27", "You teamed up with {name} to optimize a slow analytics dashboard for the sales team.", [
        "{name} profiled the SQL execution plans, replaced three nested subqueries with a properly indexed materialized view, and cut page-load latency from fourteen seconds to under four hundred milliseconds.",
        "{Subj} verified row-for-row parity against the legacy queries before switching traffic."
    ], "Sales reps started using the dashboard live on customer calls the next day."),
    ("T28", "You asked {name} to help tune and set up an acoustic guitar with severe fret buzz.", [
        "{name} measured neck relief with a feeler gauge, gave the truss rod a precise quarter-turn, crowned two high frets cleanly, and sanded the bone saddle flat to dial in exact string action.",
        "{Subj} checked intonation at the twelfth fret across all six strings."
    ], "The buzz vanished completely and chords rang true up the entire neck."),
    ("T29", "You and {name} planned a cross-country moving truck load for a four-bedroom house.", [
        "{name} calculated cubic volume before reserving the truck, packed heavy appliances low against the front bulkhead, interlocked boxes in tight vertical tiers, and strapped every tier to the e-track rails.",
        "{Subj} left a clean walk-off zone for essentials needed on the first night."
    ], "After two thousand miles of highway driving, not a single glass or frame was chipped."),
    ("T30", "You collaborated with {name} to prepare an ISO security audit for your engineering org.", [
        "{name} assembled a traceability matrix linking every control to automated evidence logs, closed four access-review gaps ahead of the pre-audit, and walked the external auditor directly through each verification artifact.",
        "When the auditor probed key-rotation history, {subj} produced the exact timestamped logs in seconds."
    ], "The company passed certification with zero non-conformities."),
    ("T31", "You joined {name} to brew a large batch of beer for a friend's wedding reception.", [
        "{name} calibrated the mash thermometer, adjusted water mineral profile for the style, hit the exact target original gravity, and maintained fermentation temperature within half a degree.",
        "{Subj} purged the kegs with carbon dioxide before transfer so the hop aroma stayed crisp."
    ], "Guests emptied both kegs before the speeches were even over."),
    ("T32", "You and {name} were tasked with repairing a leaking flat roof on a community workshop.", [
        "{name} traced the water path back from the ceiling stain to a cracked flashing seam twelve feet upslope, dried and primed the membrane thoroughly, and heat-welded a reinforced patch with proper lap overlap.",
        "{Subj} cleared the scupper drain and tested the repair with a garden hose for twenty minutes."
    ], "Through three heavy autumn rainstorms, the workshop ceiling stayed bone dry."),
    ("T33", "You paired with {name} to run a live charity auction for a local animal shelter.", [
        "{name} reconciled bidder paddle numbers with payment pre-authorizations in advance, paced the live lots to keep energy high, and closed out every invoice within fifteen minutes of the final gavel.",
        "When a wireless card reader dropped out, {subj} switched smoothly to the backup terminal without holding up the line."
    ], "The shelter raised double its fundraising target."),
    ("T34", "You worked with {name} to calibrate a multi-camera motion-capture rig in a studio.", [
        "{name} masked stray reflective markers, balanced infrared exposure across all twelve lenses, ran a clean wand calibration achieving sub-millimeter residual error, and verified timecode sync against the audio recorder.",
        "{Subj} documented the camera positions so the setup could be repeated the next morning."
    ], "The captured takes required almost no manual cleanup in post-production."),
    ("T35", "You asked {name} to help rescue a corrupted presentation deck an hour before a keynote.", [
        "{name} unzipped the XML archive, located the malformed media reference that caused the crash, repaired the slide relation tag in a text editor, and re-embedded the fonts cleanly.",
        "{Subj} exported both a working deck and a backup PDF and tested both on the venue projector."
    ], "The speaker walked on stage right on time with every animation intact."),
    ("T36", "You and {name} coordinated a multi-school science fair with ninety student exhibits.", [
        "{name} assigned judges so no judge evaluated their own school, distributed clear scoring rubrics, enforced electricity safety checks at every booth, and tabulated final scores with a double-entry check.",
        "{Subj} resolved a tie-breaker calmly using the published criteria before the awards ceremony."
    ], "Principals from all six schools praised how smoothly the entire day ran."),
    ("T37", "During a coastal kayak trip, tide charts shifted unexpectedly while you paddled with {name}.", [
        "{name} calculated the current set across the channel, adjusted your ferry angle to avoid the rip off the headland, and timed the beach landing cleanly between swell sets.",
        "{Subj} checked everyone's spray skirts and tow lines before crossing the open stretch."
    ], "The whole group reached the cove dry and right on schedule."),
    ("T38", "You teamed up with {name} to wire a home studio with patch bays and acoustic panels.", [
        "{name} separated audio lines from AC power runs to avoid hum, soldered balanced TRS snakes with heat-shrink strain relief, tested every patch point with a continuity checker, and mounted bass traps at the exact reflection points.",
        "When you powered up the monitors, the noise floor was dead silent."
    ], "Mixing sessions in the room immediately translated cleanly to outside speakers."),
    ("T39", "You and {name} organized an emergency inventory count at a busy hardware warehouse.", [
        "{name} partitioned the aisles into non-overlapping scan zones, set up blind recount rules for any variance over two percent, and reconciled pallet manifests against the ERP ledger in real time.",
        "{Subj} caught a recurring unit-of-measure misconfiguration on bulk fasteners that explained months of phantom shrinkage."
    ], "The annual audit closed two days ahead of schedule."),
    ("T40", "You worked beside {name} to install a rainwater harvesting cistern for a community orchard.", [
        "{name} leveled a compacted gravel pad rated for the full water weight, installed a first-flush diverter on the downspout, fitted proper overflow drainage away from the foundation, and sealed every bulkhead fitting cleanly.",
        "{Subj} calculated gutter catchment area to size the mesh leaf screen accurately."
    ], "After the very first storm, the tank filled cleanly with crystal-clear water."),
    ("T41", "You paired with {name} to prepare a complex customs shipment of prototype robotics hardware.", [
        "{name} verified the exact harmonized tariff codes for each lithium battery and actuator, assembled compliant safety data sheets and commercial invoices, and pre-cleared the broker documentation forty-eight hours early.",
        "{Subj} packed shock indicators inside the flight cases and labeled every crate clearly."
    ], "The shipment cleared international customs in under three hours without a single hold."),
    ("T42", "You and {name} ran a weekend coding bootcamp workshop for forty beginners.", [
        "{name} pre-built cloud workspaces so nobody wasted an hour on local installs, paced each live exercise with clear checkpoints, and debugged tricky syntax errors calmly in under thirty seconds each.",
        "{Subj} left every participant with a deployed web app and concise reference notes."
    ], "Post-workshop feedback gave the session the highest rating of the year."),
    ("T43", "Your friend's wooden deck had rotted joists, and you rebuilt it with {name}.", [
        "{name} checked local span tables before ordering pressure-treated lumber, flashed the ledger board properly against the house siding, crowned every joist upward, and fastened joist hangers with structural screws.",
        "{Subj} spaced the deck boards consistently for drainage and mitered the border trim tight."
    ], "The city building inspector signed off on the permit in under five minutes."),
    ("T44", "You collaborated with {name} to migrate an organization's email domain with zero downtime.", [
        "{name} lowered DNS TTL values forty-eight hours in advance, configured SPF, DKIM, and DMARC records accurately, ran parallel mail-routing tests on staging accounts, and monitored bounce logs live during cutover.",
        "{Subj} verified calendar and alias forwarding for every executive account."
    ], "Not a single inbound or outbound email was lost during the transition."),
    ("T45", "You and {name} planned the catering menu and prep timeline for a sixty-person outdoor wedding.", [
        "{name} built a backward prep schedule from dinner service, kept cold dishes strictly below forty degrees in labeled coolers, coordinated oven space across three courses, and plated allergen-free meals on separate stations.",
        "Every main course reached the tables hot and perfectly seasoned."
    ], "Guests asked all evening which professional catering firm had been hired."),
    ("T46", "You asked {name} to help troubleshoot an intermittent Wi-Fi dead zone across a three-story office.", [
        "{name} ran a channel-utilization survey on every floor, identified co-channel interference from overlapping access points, lowered transmit power on crowded bands, and wired a clean PoE ceiling drop to the far wing.",
        "{Subj} verified seamless roaming across all three floors with a live packet-loss test."
    ], "Video calls stopped dropping across the entire building that same afternoon."),
    ("T47", "You teamed up with {name} to restore an antique pendulum wall clock.", [
        "{name} let down the mainsprings safely before opening the plates, cleaned and polished the worn pivots, re-bushed a loose arbor hole to restore proper gear mesh, and oiled each bearing sparingly with synthetic clock oil.",
        "{Subj} regulated the pendulum bob over forty-eight hours until it kept time within ten seconds a week."
    ], "The clock has chimed steadily on the hour ever since."),
    ("T48", "You and {name} prepared a high-stakes regulatory filing for a clinical data study.", [
        "{name} audited every statistical table against the raw analysis scripts, reconciled participant flow numbers across all appendices, verified anonymization compliance, and formatted every cross-reference cleanly.",
        "{Subj} caught a unit conversion discrepancy in a lab biomarker table two days before the deadline."
    ], "The review board accepted the filing on the first submission without queries."),
]


def main() -> None:
    orig = [r for r in load_jsonl(PROJECT_ROOT / "data" / "trait_stories.jsonl") if r["trait"] == "competent"]
    assert len(orig) == 16
    records = list(orig)

    for idx, (topic_id, setup_t, ev_templates, closing_t) in enumerate(EXTRA_32, start=16):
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

        low = story.lower()
        for fw in FORBIDDEN:
            assert not re.search(r"\b" + re.escape(fw) + r"\b", low), f"Forbidden {fw!r} in {topic_id}"

        spans = []
        cursor = 0
        for sent in ev_sents:
            pos = story.find(sent, cursor)
            assert pos >= 0, f"Evidence not found: {sent}"
            spans.append([pos, pos + len(sent)])
            cursor = pos + len(sent)

        records.append(
            {
                "id": f"{topic_id}_competent_{idx + 1:02d}",
                "trait": "competent",
                "topic_id": topic_id,
                "instruction_idx": idx % 4,
                "split_half": "A" if (idx % 2 == 0) else "B",
                "peer_name": peer_name,
                "pronouns": pronouns,
                "story": story,
                "evidence_char_spans": spans,
            }
        )

    out_path = PROJECT_ROOT / "data" / "competent_expanded_48.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} verified leak-free 'competent' stories to {out_path}")


if __name__ == "__main__":
    main()

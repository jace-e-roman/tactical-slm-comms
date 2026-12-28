"""Synthetic unclassified tactical communications benchmark dataset."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TacticalSample:
    sample_id: str
    raw_text: str
    expected_msg_type: str
    expected_priority: str
    expected_unit_id: str
    expected_grid: str
    expected_threat_level: int
    expected_entity_count: int
    key_terms: tuple[str, ...]
    regime: str = "clean"


TACTICAL_DATASET: tuple[TacticalSample, ...] = (
    TacticalSample(
        sample_id="TX-01",
        raw_text=(
            "IMMEDIATE SALUTE report from reconnaissance element ALPHA-2 operating near "
            "grid 38SMB44812903. Observed 4 armored vehicles moving northwest along highway 7 "
            "at approximately 30 kph. Request immediate anti-armor overwatch and ISR tasking."
        ),
        expected_msg_type="SALUTE",
        expected_priority="IMMEDIATE",
        expected_unit_id="ALPHA-2",
        expected_grid="38SMB44812903",
        expected_threat_level=2,
        expected_entity_count=4,
        key_terms=("ALPHA-2", "38SMB44812903", "4", "armored"),
    ),
    TacticalSample(
        sample_id="TX-02",
        raw_text=(
            "FLASH MEDEVAC request from BRAVO-1 at grid 38SMB51203340. Two urgent surgical "
            "casualties with blast injuries requiring hoist extraction within 20 minutes. "
            "Landing zone marked with IR strobe, hostile small arms fire suppressed."
        ),
        expected_msg_type="MEDEVAC",
        expected_priority="FLASH",
        expected_unit_id="BRAVO-1",
        expected_grid="38SMB51203340",
        expected_threat_level=3,
        expected_entity_count=2,
        key_terms=("BRAVO-1", "38SMB51203340", "2", "MEDEVAC"),
    ),
    TacticalSample(
        sample_id="TX-03",
        raw_text=(
            "PRIORITY EW_ALERT from SIGINT detachment VIPER-4 at grid 38SMB60114822. "
            "Detected 3 broadband GPS and VHF jamming emitters on azimuth 245 degrees "
            "degrading tactical data link throughput by 70 percent. Recommend frequency hop."
        ),
        expected_msg_type="EW_ALERT",
        expected_priority="PRIORITY",
        expected_unit_id="VIPER-4",
        expected_grid="38SMB60114822",
        expected_threat_level=2,
        expected_entity_count=3,
        key_terms=("VIPER-4", "38SMB60114822", "3", "jamming"),
    ),
    TacticalSample(
        sample_id="TX-04",
        raw_text=(
            "ROUTINE LOGISTICS resupply request from CHARLIE-3 at grid 38SMB39001120. "
            "Current Class V ammunition at 40 percent and battery reserves critical. "
            "Requesting 6 pallets of 5.56mm, 200 liters potable water, and 12 lithium packs."
        ),
        expected_msg_type="LOGISTICS",
        expected_priority="ROUTINE",
        expected_unit_id="CHARLIE-3",
        expected_grid="38SMB39001120",
        expected_threat_level=0,
        expected_entity_count=6,
        key_terms=("CHARLIE-3", "38SMB39001120", "resupply"),
    ),
    TacticalSample(
        sample_id="TX-05",
        raw_text=(
            "IMMEDIATE ISR_CONTACT from unmanned aerial system HAWK-7 over grid 38SMB77215509. "
            "Thermal sensor confirms 2 mobile surface-to-air radar launchers deploying inside "
            "tree line. High threat to rotary wing corridor; awaiting strike clearance."
        ),
        expected_msg_type="ISR_CONTACT",
        expected_priority="IMMEDIATE",
        expected_unit_id="HAWK-7",
        expected_grid="38SMB77215509",
        expected_threat_level=3,
        expected_entity_count=2,
        key_terms=("HAWK-7", "38SMB77215509", "2", "radar"),
    ),
    TacticalSample(
        sample_id="TX-06",
        raw_text=(
            "ROUTINE SITREP from forward outpost DELTA-5 at grid 38SMB22198841. "
            "All 18 personnel accounted for, perimeter sensors operational, zero hostile "
            "contacts in past 6 hours. Weather overcast with 4 km visibility."
        ),
        expected_msg_type="SITREP",
        expected_priority="ROUTINE",
        expected_unit_id="DELTA-5",
        expected_grid="38SMB22198841",
        expected_threat_level=0,
        expected_entity_count=18,
        key_terms=("DELTA-5", "38SMB22198841", "18"),
    ),
    TacticalSample(
        sample_id="TX-07",
        raw_text=(
            "FLASH COMMAND directive to ECHO-6 at grid 38SMB48902115. Halt eastern advance "
            "immediately due to 1 bridge collapse at checkpoint Bravo. Establish defensive "
            "screen facing north and await engineering reconnaissance team."
        ),
        expected_msg_type="COMMAND",
        expected_priority="FLASH",
        expected_unit_id="ECHO-6",
        expected_grid="38SMB48902115",
        expected_threat_level=2,
        expected_entity_count=1,
        key_terms=("ECHO-6", "38SMB48902115", "bridge"),
    ),
    TacticalSample(
        sample_id="TX-08",
        raw_text=(
            "PRIORITY ISR_CONTACT from maritime patrol TRITON-2 at grid 38SMB91046632. "
            "Detected 5 fast attack craft converging on friendly convoy at 28 knots. "
            "No weapons fired yet; maintaining standoff at 4 nautical miles."
        ),
        expected_msg_type="ISR_CONTACT",
        expected_priority="PRIORITY",
        expected_unit_id="TRITON-2",
        expected_grid="38SMB91046632",
        expected_threat_level=2,
        expected_entity_count=5,
        key_terms=("TRITON-2", "38SMB91046632", "5", "craft"),
    ),
    TacticalSample(
        sample_id="TX-09",
        raw_text=(
            "IMMEDIATE SALUTE from sniper team GHOST-3 at grid 38SMB33127745. "
            "Observed 12 dismounted infantry setting up mortar position on ridge 400m north "
            "of main supply route. Requesting counter-battery fire mission."
        ),
        expected_msg_type="SALUTE",
        expected_priority="IMMEDIATE",
        expected_unit_id="GHOST-3",
        expected_grid="38SMB33127745",
        expected_threat_level=3,
        expected_entity_count=12,
        key_terms=("GHOST-3", "38SMB33127745", "12", "mortar"),
    ),
    TacticalSample(
        sample_id="TX-10",
        raw_text=(
            "FLASH EW_ALERT from cyber-EW node SPECTRE-1 at grid 38SMB55019920. "
            "Detected 2 hostile spoofing transmitters broadcasting false GPS L1 signals "
            "across sector east. Switch all autonomous UAVs to inertial navigation."
        ),
        expected_msg_type="EW_ALERT",
        expected_priority="FLASH",
        expected_unit_id="SPECTRE-1",
        expected_grid="38SMB55019920",
        expected_threat_level=3,
        expected_entity_count=2,
        key_terms=("SPECTRE-1", "38SMB55019920", "2", "spoofing"),
    ),
    TacticalSample(
        sample_id="TX-11",
        raw_text=(
            "PRIORITY MEDEVAC from mechanized platoon TITAN-4 at grid 38SMB66712230. "
            "One litter-urgent casualty with severe arterial bleeding after IED strike. "
            "Ground ambulance route blocked; requesting rotary wing extraction."
        ),
        expected_msg_type="MEDEVAC",
        expected_priority="PRIORITY",
        expected_unit_id="TITAN-4",
        expected_grid="38SMB66712230",
        expected_threat_level=2,
        expected_entity_count=1,
        key_terms=("TITAN-4", "38SMB66712230", "1", "IED"),
    ),
    TacticalSample(
        sample_id="TX-12",
        raw_text=(
            "ROUTINE LOGISTICS from forward arming point NOMAD-8 at grid 38SMB11845502. "
            "Fuel bladders at 55 percent capacity; 4 tactical trucks delayed by mudslide. "
            "Requesting engineer clearing support and 3000 liters JP-8."
        ),
        expected_msg_type="LOGISTICS",
        expected_priority="ROUTINE",
        expected_unit_id="NOMAD-8",
        expected_grid="38SMB11845502",
        expected_threat_level=0,
        expected_entity_count=4,
        key_terms=("NOMAD-8", "38SMB11845502", "4", "JP-8"),
    ),
    TacticalSample(
        sample_id="TX-13",
        raw_text=(
            "IMMEDIATE ISR_CONTACT from UUV ORCA-2 at grid 38SMB88410019. "
            "Sonar array classified 3 moored naval mines along harbor approach channel. "
            "Marking exclusion zone and requesting EOD dive team."
        ),
        expected_msg_type="ISR_CONTACT",
        expected_priority="IMMEDIATE",
        expected_unit_id="ORCA-2",
        expected_grid="38SMB88410019",
        expected_threat_level=3,
        expected_entity_count=3,
        key_terms=("ORCA-2", "38SMB88410019", "3", "mines"),
    ),
    TacticalSample(
        sample_id="TX-14",
        raw_text=(
            "ROUTINE SITREP from air defense battery AEGIS-5 at grid 38SMB41208877. "
            "Radar sector clear, 8 interceptor missiles ready on rail, generator fuel at 90 percent. "
            "Maintaining passive emission control until 0400Z."
        ),
        expected_msg_type="SITREP",
        expected_priority="ROUTINE",
        expected_unit_id="AEGIS-5",
        expected_grid="38SMB41208877",
        expected_threat_level=0,
        expected_entity_count=8,
        key_terms=("AEGIS-5", "38SMB41208877", "8", "radar"),
    ),
    TacticalSample(
        sample_id="TX-15",
        raw_text=(
            "FLASH COMMAND to strike element FALCON-9 at grid 38SMB70334418. "
            "Abort kinetic engagement immediately; friendly SOF team entered target compound "
            "with 6 personnel. Hold altitude and maintain sensor track only."
        ),
        expected_msg_type="COMMAND",
        expected_priority="FLASH",
        expected_unit_id="FALCON-9",
        expected_grid="38SMB70334418",
        expected_threat_level=3,
        expected_entity_count=6,
        key_terms=("FALCON-9", "38SMB70334418", "6", "Abort"),
    ),
    TacticalSample(
        sample_id="TX-16",
        raw_text=(
            "PRIORITY SALUTE from cavalry scout SABER-1 at grid 38SMB29446102. "
            "Identified 2 self-propelled howitzers camouflaged inside industrial warehouse. "
            "Crews actively loading ammunition; high priority target."
        ),
        expected_msg_type="SALUTE",
        expected_priority="PRIORITY",
        expected_unit_id="SABER-1",
        expected_grid="38SMB29446102",
        expected_threat_level=2,
        expected_entity_count=2,
        key_terms=("SABER-1", "38SMB29446102", "2", "howitzers"),
    ),
    TacticalSample(
        sample_id="TX-17",
        raw_text=(
            "IMMEDIATE EW_ALERT from drone swarm controller RAVEN-6 at grid 38SMB51997321. "
            "Lost C2 datalink to 4 quadcopters due to directional 2.4 GHz jamming from south hill. "
            "Remaining drones executing autonomous return-to-home."
        ),
        expected_msg_type="EW_ALERT",
        expected_priority="IMMEDIATE",
        expected_unit_id="RAVEN-6",
        expected_grid="38SMB51997321",
        expected_threat_level=2,
        expected_entity_count=4,
        key_terms=("RAVEN-6", "38SMB51997321", "4", "jamming"),
    ),
    TacticalSample(
        sample_id="TX-18",
        raw_text=(
            "ROUTINE LOGISTICS from medical station ATLAS-3 at grid 38SMB64021985. "
            "Blood plasma inventory low after mass casualty drill. Requesting 10 units O-negative "
            "whole blood and 4 portable oxygen concentrators on next resupply."
        ),
        expected_msg_type="LOGISTICS",
        expected_priority="ROUTINE",
        expected_unit_id="ATLAS-3",
        expected_grid="38SMB64021985",
        expected_threat_level=0,
        expected_entity_count=10,
        key_terms=("ATLAS-3", "38SMB64021985", "10", "blood"),
    ),
    TacticalSample(
        sample_id="TX-19",
        raw_text=(
            "PRIORITY SITREP from border observation post KESTREL-2 at grid 38SMB14559012. "
            "Heavy fog reducing thermal range to 600 meters. 14 personnel on watch, "
            "communications relay operating on backup battery."
        ),
        expected_msg_type="SITREP",
        expected_priority="PRIORITY",
        expected_unit_id="KESTREL-2",
        expected_grid="38SMB14559012",
        expected_threat_level=1,
        expected_entity_count=14,
        key_terms=("KESTREL-2", "38SMB14559012", "14", "fog"),
    ),
    TacticalSample(
        sample_id="TX-20",
        raw_text=(
            "FLASH COMMAND to armored company IRON-7 at grid 38SMB83214490. "
            "Breach minefield lane 2 immediately and seize bridgehead before 0530Z. "
            "3 mine-clearing vehicles attached for lead assault."
        ),
        expected_msg_type="COMMAND",
        expected_priority="FLASH",
        expected_unit_id="IRON-7",
        expected_grid="38SMB83214490",
        expected_threat_level=3,
        expected_entity_count=3,
        key_terms=("IRON-7", "38SMB83214490", "3", "bridgehead"),
    ),
    # --- 20 Messy / Unstructured / ASR-Noisy Tactical Messages (TX-21..TX-40) ---
    TacticalSample(
        sample_id="TX-21",
        raw_text=(
            "hey actual this is alpha two over uh we got eyes on three bmp infantry carriers "
            "rolling south past the depot near 38SMB44102850 need air support asap break"
        ),
        expected_msg_type="SALUTE",
        expected_priority="IMMEDIATE",
        expected_unit_id="ALPHA-2",
        expected_grid="38SMB44102850",
        expected_threat_level=2,
        expected_entity_count=3,
        key_terms=("38SMB44102850", "bmp", "south"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-22",
        raw_text=(
            "bravo one calling nine line guy took shrapnel bad bleeding out need dustoff now "
            "were at 38SMB51003210 pop smoke green enemy suppressed for the moment"
        ),
        expected_msg_type="MEDEVAC",
        expected_priority="FLASH",
        expected_unit_id="BRAVO-1",
        expected_grid="38SMB51003210",
        expected_threat_level=3,
        expected_entity_count=1,
        key_terms=("38SMB51003210", "dustoff", "shrapnel"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-23",
        raw_text=(
            "viper four here radio noise floor spiked hard cant hold sat lock gps drifted 200m "
            "suspect two spoofers on west ridge 38SMB60224711 switch to backup freqs"
        ),
        expected_msg_type="EW_ALERT",
        expected_priority="PRIORITY",
        expected_unit_id="VIPER-4",
        expected_grid="38SMB60224711",
        expected_threat_level=2,
        expected_entity_count=2,
        key_terms=("38SMB60224711", "spoofers", "backup"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-24",
        raw_text=(
            "charlie three status check running dry on five five six and batteries maybe two days left "
            "send five crates ammo plus water next convoy 38SMB39111099 no rush routine"
        ),
        expected_msg_type="LOGISTICS",
        expected_priority="ROUTINE",
        expected_unit_id="CHARLIE-3",
        expected_grid="38SMB39111099",
        expected_threat_level=0,
        expected_entity_count=5,
        key_terms=("38SMB39111099", "ammo", "water"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-25",
        raw_text=(
            "hawk seven feed shows a pair of mobile launchers hiding under netting east tree line "
            "38SMB77105480 looks like sam threat hold helos back waiting on your call"
        ),
        expected_msg_type="ISR_CONTACT",
        expected_priority="IMMEDIATE",
        expected_unit_id="HAWK-7",
        expected_grid="38SMB77105480",
        expected_threat_level=3,
        expected_entity_count=2,
        key_terms=("38SMB77105480", "launchers", "sam"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-26",
        raw_text=(
            "delta five quiet night all twelve guys accounted for wire intact zero movement "
            "since dusk rain coming in low visibility at 38SMB22308790 over"
        ),
        expected_msg_type="SITREP",
        expected_priority="ROUTINE",
        expected_unit_id="DELTA-5",
        expected_grid="38SMB22308790",
        expected_threat_level=0,
        expected_entity_count=12,
        key_terms=("38SMB22308790", "quiet", "twelve"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-27",
        raw_text=(
            "all stations stop movement on route copper bridge is out at 38SMB48802050 "
            "echo six hold north bank do not cross repeat do not cross"
        ),
        expected_msg_type="COMMAND",
        expected_priority="FLASH",
        expected_unit_id="ECHO-6",
        expected_grid="38SMB48802050",
        expected_threat_level=2,
        expected_entity_count=1,
        key_terms=("38SMB48802050", "bridge", "stop"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-28",
        raw_text=(
            "triton two sea track four small fast boats closing on tanker heading two zero zero "
            "grid 38SMB91106600 no shots yet shadowing them"
        ),
        expected_msg_type="ISR_CONTACT",
        expected_priority="PRIORITY",
        expected_unit_id="TRITON-2",
        expected_grid="38SMB91106600",
        expected_threat_level=2,
        expected_entity_count=4,
        key_terms=("38SMB91106600", "boats", "tanker"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-29",
        raw_text=(
            "ghost three spotted roughly eight fighters digging in with a tube behind barn "
            "north of the road 38SMB33057700 need indirect fire asap"
        ),
        expected_msg_type="SALUTE",
        expected_priority="IMMEDIATE",
        expected_unit_id="GHOST-3",
        expected_grid="38SMB33057700",
        expected_threat_level=3,
        expected_entity_count=8,
        key_terms=("38SMB33057700", "fighters", "indirect"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-30",
        raw_text=(
            "spectre one warning heavy uplink jamming on l band knocking out three drones "
            "38SMB55209890 drop to inertial mode immediately"
        ),
        expected_msg_type="EW_ALERT",
        expected_priority="FLASH",
        expected_unit_id="SPECTRE-1",
        expected_grid="38SMB55209890",
        expected_threat_level=3,
        expected_entity_count=3,
        key_terms=("38SMB55209890", "jamming", "inertial"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-31",
        raw_text=(
            "titan four ied hit lead humvee got two walking wounded and one stretcher case "
            "road blocked send bird to 38SMB66802200"
        ),
        expected_msg_type="MEDEVAC",
        expected_priority="IMMEDIATE",
        expected_unit_id="TITAN-4",
        expected_grid="38SMB66802200",
        expected_threat_level=2,
        expected_entity_count=3,
        key_terms=("38SMB66802200", "ied", "stretcher"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-32",
        raw_text=(
            "nomad eight fuel truck stuck in mudslide near 38SMB11905480 down to half tanks "
            "need tow rig plus diesel when you can nothing hot here"
        ),
        expected_msg_type="LOGISTICS",
        expected_priority="ROUTINE",
        expected_unit_id="NOMAD-8",
        expected_grid="38SMB11905480",
        expected_threat_level=0,
        expected_entity_count=1,
        key_terms=("38SMB11905480", "fuel", "diesel"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-33",
        raw_text=(
            "orca two underwater scan picked up two tethered mines across the narrows "
            "38SMB88500040 marking channel keep ships clear need divers"
        ),
        expected_msg_type="ISR_CONTACT",
        expected_priority="IMMEDIATE",
        expected_unit_id="ORCA-2",
        expected_grid="38SMB88500040",
        expected_threat_level=3,
        expected_entity_count=2,
        key_terms=("38SMB88500040", "mines", "divers"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-34",
        raw_text=(
            "aegis five all green six interceptors hot on launcher skies clear "
            "running silent on backup genny 38SMB41308850 nothing to report"
        ),
        expected_msg_type="SITREP",
        expected_priority="ROUTINE",
        expected_unit_id="AEGIS-5",
        expected_grid="38SMB41308850",
        expected_threat_level=0,
        expected_entity_count=6,
        key_terms=("38SMB41308850", "interceptors", "silent"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-35",
        raw_text=(
            "falcon nine abort abort friendlies inside compound four personnel on ground "
            "38SMB70404400 wave off weapons stay high eyes only"
        ),
        expected_msg_type="COMMAND",
        expected_priority="FLASH",
        expected_unit_id="FALCON-9",
        expected_grid="38SMB70404400",
        expected_threat_level=3,
        expected_entity_count=4,
        key_terms=("38SMB70404400", "abort", "friendlies"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-36",
        raw_text=(
            "saber one peeking into depot saw a single heavy artillery piece under tarp "
            "38SMB29506080 crew loading rounds high value"
        ),
        expected_msg_type="SALUTE",
        expected_priority="PRIORITY",
        expected_unit_id="SABER-1",
        expected_grid="38SMB29506080",
        expected_threat_level=2,
        expected_entity_count=1,
        key_terms=("38SMB29506080", "artillery", "tarp"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-37",
        raw_text=(
            "raven six lost link to two quads over south ridge heavy two point four interference "
            "38SMB52007300 rest coming home on auto"
        ),
        expected_msg_type="EW_ALERT",
        expected_priority="IMMEDIATE",
        expected_unit_id="RAVEN-6",
        expected_grid="38SMB52007300",
        expected_threat_level=2,
        expected_entity_count=2,
        key_terms=("38SMB52007300", "interference", "auto"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-38",
        raw_text=(
            "atlas three clinic low on o neg blood request eight bags and oxygen bottles "
            "next supply drop 38SMB64101960 routine priority"
        ),
        expected_msg_type="LOGISTICS",
        expected_priority="ROUTINE",
        expected_unit_id="ATLAS-3",
        expected_grid="38SMB64101960",
        expected_threat_level=0,
        expected_entity_count=8,
        key_terms=("38SMB64101960", "blood", "oxygen"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-39",
        raw_text=(
            "kestrel two fog rolled in down to five hundred meters all nine troopers ok "
            "relay running off battery bank 38SMB14608990"
        ),
        expected_msg_type="SITREP",
        expected_priority="PRIORITY",
        expected_unit_id="KESTREL-2",
        expected_grid="38SMB14608990",
        expected_threat_level=1,
        expected_entity_count=9,
        key_terms=("38SMB14608990", "fog", "battery"),
        regime="messy",
    ),
    TacticalSample(
        sample_id="TX-40",
        raw_text=(
            "iron seven push through lane one right now take the crossing before dawn "
            "two plow tanks leading the breach 38SMB83304470 flash priority"
        ),
        expected_msg_type="COMMAND",
        expected_priority="FLASH",
        expected_unit_id="IRON-7",
        expected_grid="38SMB83304470",
        expected_threat_level=3,
        expected_entity_count=2,
        key_terms=("38SMB83304470", "crossing", "plow"),
        regime="messy",
    ),
)

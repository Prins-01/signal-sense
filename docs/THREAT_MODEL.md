# Threat model: safety and privacy

## Safety hazards

| Hazard | Cause | Mitigation in this project | Verified by |
|---|---|---|---|
| Conflicting greens | controller bug, bad mapping, learned model output | controller only proposes; shield owns the signals; independent conflict monitor with a link-level foe matrix from the network geometry; flash on violation | property tests; 0 monitor violations in every experiment run |
| Too-short amber / all-red | controller requests an instant switch | shield inserts amber (≥ 3 s, IRC:93 floor 2 s) and ITE all-red on every change | `test_full_clearance_sequence_is_inserted`; monitor checks |
| Starvation | max-pressure or a stuck request keeps one approach green | shield max green 60 s and a proven 200 s max-red bound | proof in ALGORITHMS §6; adversarial property tests |
| Pedestrians cut off | short green when someone pressed the button | pedestrian minimum green 19 s (7 s walk + 14 m / 1.2 m/s) when a call is pending | `test_pedestrian_call_extends_minimum_green` |
| Camera dead | power, network, vandalism | watchdog (no data 2 s) → dead reckoning → fixed-time plan | sweep "2 cameras dead"; `test_two_camera_blackout_drives_the_ladder` |
| Camera frozen | stuck encoder/stream | identical-content check (10 s) | sweep "1 camera frozen"; watchdog tests |
| Camera degraded (glare, dirt) | partial loss of recall | **not detected** (counts look plausible) | sweep "glare" measures the cost; listed as a limitation |
| Controller crash | exception, timeout | caught; request becomes "hold"; fixed-time for 60 s | `test_controller_crash_falls_back_to_fixed_time` |
| Power cut at the junction | grid failure | out of scope for software; Ludhiana's ATCS specification calls for 8 h battery backup | |

## Privacy (India's Digital Personal Data Protection Act 2023 and Rules 2025)

* CCTV frames can contain personal data (faces, number plates). The Act covers *digital personal data*; aggregate
  counts with no image, face or plate are not personal data.
* Design: frames are processed at the camera; only per-approach counts (a few hundred bytes per second) leave it.
  The repository contains no video (`.gitignore` blocks `*.mp4`, `*.avi`, `*.mov`); figures from real footage
  have plates blurred.
* The DPDP Rules were notified in November 2025 with a phased rollout; most data-fiduciary obligations apply from
  May 2027. A deployment by a city would still need its own legal review: this is not legal advice.
* If you record your own junction video for the demo: film from a public place, keep raw video off shared drives,
  blur faces and plates before showing it, and delete raw footage after counting.

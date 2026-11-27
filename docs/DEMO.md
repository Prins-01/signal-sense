# Live demo script (about 6 minutes)

Start it before you are called: `bash run.sh` (or press Run on Replit), open the page, choose
**SIGNAL-SENSE + max-pressure rule**, scenario **drift**, seed 0, press **Start**, speed 8×.

| Time | Do | Say |
|---|---|---|
| 0:00 | Point at the junction | "This is SUMO running live: a four-arm Indian junction, left-hand traffic, 64% two-wheelers. Watch the yellow two-wheelers filter between cars; that's the sublane model." |
| 0:40 | Point at the blue camera zones and the bars on the right | "Each approach has one CCTV camera that sees 60 m. The blue bar is what the camera-based estimate says, the grey bar is the truth. The controller never sees grey." |
| 1:20 | Point at the decision log | "Every green change and every shield intervention is logged with its reason." |
| 1:50 | Select E, press **Blackout** | "I've just killed the east camera." Wait about 2 s. "The watchdog marked it failed. Mode is now *degraded*: east is served from the filter's estimate, which keeps growing at the learned arrival rate instead of reading zero." |
| 2:50 | Select N, press **Blackout** | "Two cameras down. That's beyond what we trust, so the ladder drops to the Webster fixed-time plan." Point at the mode badge. |
| 3:30 | Press **Clear faults** | "Cameras are back, but it waits 30 s of good health before returning to adaptive, so a flickering camera can't make it oscillate." |
| 4:10 | Press **Crash controller** | "Now the adaptive controller throws exceptions. The junction doesn't care: requests become 'hold', and the fixed-time plan takes over for a minute." |
| 4:50 | Point at **conflicts = 0** | "Whatever the controller does, it can only propose. The shield owns the lights, and an independent conflict monitor checks what's displayed. Zero conflicts, here and in every experiment run." |
| 5:20 | Press **Pedestrian** on S | "A pedestrian call stretches that phase's minimum green to 19 seconds: 7 s walk plus 14 m at 1.2 m/s." |
| 5:40 | Switch to the presentation | "That's the live system; the numbers come from experiments with paired seeds." |

## If something goes wrong

* Page blank: refresh; then press Start again (the server keeps one simulation at a time).
* SUMO fails to start on Replit: the `.replit` file lists the X/GL libraries the SUMO binaries need; restart the Repl.
* No network at the venue: run locally with `bash run.sh`; nothing needs the internet after installation.
* Keep `docs/figures/dashboard.png` in the slides as a fallback.

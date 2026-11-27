# Research foundation

A condensed literature and practice review behind the design (researched November 2026). Claims are paraphrased;
follow the sources for exact wording. Items marked ⚠ could not be verified against a primary source.

## 1. Detection models (2025-2026)

* **Ultralytics YOLO26** is the current production line. The official docs list YOLO26n at 40.9 COCO mAP, 2.4 M
  parameters and about 39 ms per 640 px frame on a 2 GHz Xeon CPU with ONNX, and claim up to 43% faster CPU
  inference than YOLO11n. A third-party overview (arXiv 2510.09653) lists 39.8 mAP; we quote the official table and
  note the gap. **YOLO27** was announced at YOLO Vision 2026 (September) but the docs say the weights are not
  available, so nothing here depends on it.
* **RF-DETR** (ICLR 2026) has the best accuracy per GPU millisecond (nano 48.0 AP at 2.3 ms on a T4 with TensorRT)
  but about 30 M parameters, which makes it a GPU model. It is the natural "accuracy ceiling" comparison.
* Ultralytics YOLO is AGPL-3.0; the IISc UVH-26 fine-tuned weights are Apache-2.0.

## 2. Indian CCTV data

* **UVH-26** (IISc AIM, arXiv 2511.02563, November 2025): 26,646 1080p frames sampled from about 2,800 Bengaluru
  Safe-City cameras over four weeks; 1.8 M crowd-sourced boxes from 565 students consolidated into roughly 283k-316k
  consensus boxes across 14 India-specific classes; boxes include the rider. Models fine-tuned on it improved
  mAP50:95 by about 8.4-31.5% over the same architectures trained on COCO (RT-DETR-X: 0.67 vs 0.40 on the shared
  car/bus/truck classes). Data CC BY 4.0, models Apache-2.0. (The paper's introduction says 26,678 images.)
* ⚠ IDD, UA-DETRAC, AI City Challenge, TRANCOS, CityCam, IITM-HeTra, DATS: sizes and licences not re-verified.

## 3. PCU values

* **Indo-HCM 2017** (CSIR-CRRI), signalised intersections: two-wheeler 0.4, auto 0.5, car 1.0, LCV 1.1, bus 1.6,
  heavy vehicle 1.6; bicycle about 0.3 from one secondary source. ⚠ Read from papers that reproduce the table; one
  source gives LCV 1.6. Verify against the CRRI PDF before quoting.
* **IRC:106-1990** is an urban *mid-block* table whose values depend on composition (for example two-wheeler 0.5 at
  5% share, 0.75 at 10%+; truck/bus 2.2 at 5%, 3.7 at 10%+). The two tables disagree most on heavy vehicles and
  autos, so the project treats PCU as a parameter and tests sensitivity.

## 4. Signal control methods and evidence

| Method | Evidence | Role here |
|---|---|---|
| Webster fixed-time | textbook standard; used in Indian practice | baseline |
| Actuated | decades of field use | baseline and SIGNAL-SENSE rule |
| SCOOT / SCATS | widely deployed, proprietary | discussed only |
| C-DAC CoSiCoSt | Indian adaptive system behind Bengaluru's BATCS | discussed only (algorithm not public) |
| Max-pressure (Varaiya 2013) | throughput-optimal under idealised assumptions; small field tests: a delay-based variant cut maximum approach delay by 12-30% at 7 junctions in Thane, Noida and Bandung (Dixit et al., PLOS ONE 2020); about 4% lower travel time at a Jerusalem junction (Mercader et al., TR-C 2020) | SIGNAL-SENSE rule |
| Heterogeneity-aware max-pressure | already published for Indian mixed traffic (Agarwal et al., Expert Systems with Applications 254, 2024; compared against actuated, CoSiCoSt, cyclic and acyclic MP); composite MP (arXiv 2610.31037) | so we do **not** claim PCU-weighted MP as new |
| Reinforcement learning (IntelliLight, PressLight, FRAP, MPLight, CoLight, AttendLight, Advanced-MP) | simulation only; the 2022 review "The Real Deal" (Chen, Fang & Sadeh, arXiv 2206.11996) found no deployment and named detection uncertainty as the first barrier | not used; can sit behind the shield |
| LLM/VLM controllers (LLMLight KDD 2025, VLMLight NeurIPS 2025) | simulation only | discussed only (latency, determinism, no guarantees) |

## 5. Detection noise and control

* Composite max-pressure (arXiv 2610.31037): a higher per-lane missed-detection rate hurts queue-based max-pressure
  much more than the share of lanes affected. This motivated testing a *single* degraded camera (glare).
* Rodrigues & Azevedo (arXiv 1904.08353) modelled bursty sensor failure as a two-state Markov process (about 16%
  downtime, mean outage 20 steps) and found that controllers never exposed to failures become unreliable. Our
  dropout model uses the same structure.

## 6. Safety timing

* **IRC:93-1985** (still the catalogued edition in 2025): amber adjustable to 2-5 s and never shown for less than
  2 s; flashing amber/red for flashing operation.
* **ITE** yellow change interval `Y = t + v/(2a + 2Gg)` (t = 1.0 s, a = 3.05 m/s²) and red clearance `R = (W + L)/v`.
* Pedestrian minimum green in Indian practice: 7 s walk plus crossing length at 1.2 m/s.
* **NEMA TS2**: a hardware conflict monitor / malfunction management unit outside the controller forces flash on
  conflicting greens, which is the pattern of our independent `ConflictMonitor`.
* ⚠ Some Indian timing conventions (2 s amber per phase, 6 s + 2 s per vehicle) come from textbook summaries rather
  than the code text.

## 7. Indian deployments

| City / system | Reported | Caveats |
|---|---|---|
| Bengaluru BATCS (CoSiCoSt), 169 junctions, 2024-25 | 15-20% lower travel time, 20% higher corridor throughput, 10% lower estimated emissions; Hudson Circle −33% | reported by the city police (Deccan Herald op-ed, Dec 2025); no independent before/after study found |
| Pune Smart City ATMS (2023) | — | local news reported inconsistent timings and congestion; police re-tuned by hand |
| Ludhiana ATCS (Punjab), 42 junctions, ₹7.48 crore under NCAP | — | 8-hour battery backup specified because of power cuts (Tribune, March 2024) |
| Noida ITMS, Mumbai (MUTP) | qualitative | |

Agency figures compare against old, often poorly tuned fixed-time plans, so they are not comparable with a
simulation against a well-tuned Webster plan.

## 8. Simulation

* SUMO's sublane model (`--lateral-resolution`) represents lane-less filtering; vTypes with realistic widths and
  `latAlignment="arbitrary"` let two-wheelers filter. A September 2025 study (arXiv 2509.21745) released a laneless
  heterogeneous SUMO set-up with the 64.0/25.7/6.3/3.9 mix we use by default.
* CityFlow is lane-based (no sublane model); RESCO, sumo-rl and LibSignal are RL benchmark harnesses, not needed here.
* Releases in 2026: 1.26.0 (January, sublane fixes), 1.27.x (May-June); this project pins 1.28.0, the version on
  PyPI at build time.

## 9. Edge hardware (indicative; measure your own)

| Platform | Throughput reported | Confidence |
|---|---|---|
| Jetson Orin Nano, TensorRT | YOLOX-S 49 / 98 / 126 FPS at FP32 / FP16 / INT8 (inference only); INT8 cost about 4 mAP | medium |
| Raspberry Pi 5, CPU (NCNN) | about 7-11 FPS for nano YOLO | low-medium |
| Raspberry Pi 5 + Hailo-8L | about 25-30 FPS YOLO11n (practitioner guides) | low |
| x86 CPU, ONNX Runtime | YOLO26n about 25 FPS (official) | high |

Signal control needs counts about once a second, so even a Raspberry Pi is enough for one approach.

## 10. Privacy

DPDP Rules 2025 were notified on 13-14 November 2025 with an 18-month phased rollout; most data-fiduciary duties
apply from 13 May 2027. The Act regulates digital personal data only; aggregate counts are not personal data.

## Sources

* Ultralytics YOLO26 docs: https://docs.ultralytics.com/models/yolo26 · YOLO27 status: https://docs.ultralytics.com/models/yolo27
* YOLO overview, arXiv 2510.09653: https://arxiv.org/html/2510.09653v2
* RF-DETR (ICLR 2026): https://proceedings.iclr.cc/paper_files/paper/2026/file/5bed8703db85ab27dc32f6a42f8fbdb6-Paper-Conference.pdf
* UVH-26, arXiv 2511.02563: https://arxiv.org/html/2511.02563v1
* Indo-HCM 2017 (reproduction): https://pdfcoffee.com/indo-hcm-2017pdf-pdf-free.html
* The Real Deal (RL deployment review), arXiv 2206.11996: https://arxiv.org/pdf/2206.11996
* LLMLight, arXiv 2312.16044: https://arxiv.org/pdf/2312.16044v5 · VLMLight (NeurIPS 2025): https://proceedings.neurips.cc/paper_files/paper/2025/file/3849b5861dcaeaf4758eef0979a98cc6-Paper-Conference.pdf
* Composite max-pressure, arXiv 2610.31037: https://arxiv.org/pdf/2610.31037
* Rodrigues & Azevedo, arXiv 1904.08353: https://arxiv.org/pdf/1904.08353
* Agarwal et al. 2024 (ESWA 254): https://www.sciencedirect.com/science/article/abs/pii/S095741742401282X
* IRC:93-1985: https://ia801909.us.archive.org/4/items/govlawircy1985sp93_0/irc.gov.in.093.1985.en.html · IRC catalogue 2025: https://irc.nic.in/WriteReadData/LINKS/Catalogue%20Updated%2009%20July,%20%202025%20(1)2aaca7ba-f12e-4931-8fd7-39dfb20199f6.pdf
* FHWA Signal Timing Manual, ch. 5: https://ops.fhwa.dot.gov/publications/fhwahop08024/chapter5.htm
* Bengaluru adaptive signals: https://www.deccanherald.com/amp/story/india%2Fkarnataka%2Fbengaluru%2Fai-traffic-system-cuts-travel-time-by-a-third-at-key-junctions-in-bengaluru-2-3226394
* Pune ATMS: https://www.punekarnews.in/punes-automated-traffic-signals-under-smart-city-system-cause-chaos-and-congestion/
* Ludhiana ATCS: https://www.tribuneindia.com/news/ludhiana/sensor-based-smart-traffic-lights-to-come-up-at-42-main-junctions-in-ludhiana-600038
* Mumbai MUTP: https://www.worldbank.org/en/news/feature/2011/06/14/mumbai-modern-traffic-management-system
* SUMO change log: https://sumo.dlr.de/docs/ChangeLog.html · laneless SUMO, arXiv 2509.21745: https://arxiv.org/html/2509.21745
* Jetson benchmark: https://github.com/Idein/aicast_jetson_benchmark · arXiv 2502.15737: https://arxiv.org/pdf/2502.15737
* DPDP Rules 2025: https://www.azbpartners.com/bank/indias-digital-personal-data-protection-act-phased-rollout-and-key-compliance-milestones/

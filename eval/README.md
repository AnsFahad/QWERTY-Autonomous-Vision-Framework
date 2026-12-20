# Evaluation clips

Each clip is a video plus a JSON file that lists the events in it:

```json
{
  "video": "synthetic_collision.mp4",
  "events": [
    {"type": "collision", "start_sec": 4.533, "end_sec": 5.5}
  ]
}
```

`type` is the incident type the search reports (`collision`, `fight`, `missing helmet`, `abandoned bag`, `zone entry`, or the label your prompt produces). Times are seconds from the start of the video.

## The synthetic clip

```bash
python scripts/make_eval_clips.py          # writes eval/synthetic_collision.mp4 and .json
python -m pytest -q tests/test_acceptance.py -m slow -k synthetic_collision_scores -s
```

The synthetic cars are flat drawings, and neither the open-vocabulary detector nor YOLOv8n detects them. The test therefore turns on the colour-blob detector the synthetic feeds were drawn for (`synthetic_fallback`), runs the search once with each tracker, and scores the run against the JSON file. This clip measures the collision rule and the trackers, not the detector. A plain `qwerty_search.py` run on it finds no cars and reports nothing.

To score any other run:

```bash
python scripts/evaluate.py --gt eval/<clip>.json --run runs/<the run folder the search printed>
```

`evaluate.py` prints precision, recall, F1, the mean start and end errors, and the counts of matched, false and missed events. A prediction matches an event of the same type when its start is within `--tolerance` seconds (default 1.0) or the two time spans overlap.

## Adding your own clips

1. Put the video in this folder. Videos are not committed (`*.mp4` is ignored); keep them local or share them separately.
2. Watch it and write `<name>.json` in the format above, one entry per event, with the time it starts and ends. Label every event of the kinds you will search for, including the ones you expect to be missed.
3. Run the search with the prompt you care about ("people fighting", "worker without a helmet", "bag left behind") and score the run with `evaluate.py`.

Useful clips cover the cases that fool rules: people hugging or dancing next to a fight, helmets that leave the frame, bags put down for a moment, traffic that overlaps on screen without touching. Label a few clips with no event at all; every incident there is a false positive.

## Comparing scan models

The semantic scan (for prompts the fast rules cannot express) can use a cheaper model than verification. Compare them on the same labelled clips:

```bash
python scripts/qwerty_search.py --video eval/<clip>.mp4 --prompt "<prompt>" --scan-model <model id> --budget-usd 2
python scripts/evaluate.py --gt eval/<clip>.json --run runs/<run folder>
```

Repeat with each model you are considering, and compare recall, precision and `spent_usd` in each run's `summary.json`. Keep a cheaper scan model only if its recall on your clips matches the default; verification still decides what is reported.

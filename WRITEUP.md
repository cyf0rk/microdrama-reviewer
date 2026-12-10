# Approach and accuracy

## How it examines the video

The live tool sends the whole episode, picture and sound, to Gemini 3.1 Pro in one request, with the episode laid out the way an editor would see it.

1. **Find the cuts.** Shot detection runs locally, and the model gets the list of shots with their start and end times. It names problems against that list.
2. **Watch closely.** The video goes in at 2 frames per second and high resolution, so short glitches and faces or props that change are not skipped.
3. **Hear it.** Gemini hears the soundtrack too, so it can comment on delivery, music and lip-sync, not only the picture.
4. **Watch like a viewer.** The prompt asks what a strategist asks: do I understand this, do I care, would I keep watching? Hair, outfit and prop differences get a separate short list, because they are easy to miss and costly to fix later.
5. **Let code set the time.** Timecodes come from the detected cuts, not from the model's guess.

## Why Gemini, when Claude scored higher

I built and tuned the reviewer on Claude first, with each shot shown as three frames (start, middle, end) and the transcript under it. Claude found the most notes. The live version uses Gemini because it costs about half as much and takes about a minute instead of two to three, and it can hear the episode. On the test video it found fewer notes (1 of 12 against 2 to 4 of 12 for Claude). With more time I would tune Gemini the same way Claude was tuned.

## What I tried that didn't work

All rows count strategist notes found, with a strict judge: a note counts when one of ours is within 3 seconds and names the same problem. The same check with every note shifted by 20 seconds shows how many matches are just luck.

| Approach | Found |
|---|---|
| Sampled frames, one prompt, local model | 3 of 96 |
| Local model describes shots, text critics find problems | 6 of 96 |
| Claude, first prompt (acted like a continuity checker) | 11 of 96 |
| Claude, "watch like a viewer" | 17 to 19 of 96 |
| Claude, given real notes from other series as examples | 19 of 96, 5 by luck |
| Claude, each third of the episode in close detail | 17 of 96, 9 by luck |
| Claude, wide net: every possible note, about 250 per episode | 66 of 96, but only by writing 1,265 notes |
| Wide net, then Claude picks the 20 best | 16 of 96, at five times the cost |
| Gemini 3 Flash | 1 of 12 (one video) |
| Gemini 3.1 Pro, 1 frame per second | 0 of 12 (one video) |
| **Gemini 3.1 Pro, 2 frames per second, full set of notes (live)** | **1 of 12 (one video)** |

The most useful finding: with a wide net, Claude raises two thirds of the problems strategists write about. What fails is choosing which ones a strategist would actually send. Neither ranking nor a second filtering pass fixed that.

## Accuracy

On the three examples (five cuts, 96 notes), Claude found **17 to 20%** of the strategist's notes, close to the client's current 20%. On two episodes I kept aside and only scored at the end, it found **9%**. Gemini was only tested on one cut, for budget reasons, so its share is not reliable, but it was lower.

One review with Gemini costs about **$0.30** and takes about **1 minute**.

## What it still misses

- **Priorities.** It sees many real problems but can't tell which ones a strategist would bother writing. This is the main weakness, and the reason for most false positives.
- **The rest of the series.** It can't tell that a character behaves differently from earlier episodes.
- **Creative direction.** Many notes propose a new line, beat or shot rather than naming a fault.
- **Next step.** Use the wide net, then train a small classifier on strategists' past notes to pick which candidates to keep. That needs more labelled episodes than the three examples.

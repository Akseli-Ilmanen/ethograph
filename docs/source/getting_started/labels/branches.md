(target-label-branches)=
# Label branches

```{warning}
Don't open a new branch unless you need one. Segmentation models treat each
branch as a separate classification problem, so use a second branch only when
labels genuinely overlap in time (e.g. transient events vs. longer states).
```

Within a single branch, each timepoint can only belong to **one label** ---
overlapping labels in the same branch are trimmed/split automatically.
Branches let you keep **independent, overlapping tiers** (e.g. transient
`song`/`peck`/`jump` events vs. longer `active`/`resting`/`sleep` states)
that never trim each other.

Every branch you show can be edited, and a label placed in one branch never
trims labels in another.

```{tip}
**A new question is a new branch — and the old branch can help answer it.**
If you trained a segmentation model on one question and your labels are
curated across every session, start the finer question (a moment inside a
state, an event that only follows another) on a new branch and feed the old
branch's labels to the new model as inputs:
{ref}`features.label_inputs <segment-config-label-inputs>`. The two must be
different branches — the config refuses the same one, since a model handed
its own targets learns to copy them.
```

```{raw} html
<video autoplay loop muted playsinline style="width:100%">
  <source src="../../_static/media/branch.mp4" type="video/mp4">
</video>
```

---

## Choosing which branches to show

You can have **as many branches as you like**, and show up to **3 at once**.
The first three are shown by default; use the checkbox next to a branch's name
to choose others. With three ticked, untick one to free its place. The shown
branches are drawn in order of their number:

| Shown branch | Draws as |
|--------------|----------|
| lowest | **Full** --- fills the plot |
| second | **Top 1** --- thin top strip |
| third | **Top 2** --- thin strip below Top 1 |

If Top 1/Top 2 are shown, Full automatically stops short of them instead of
covering them.

**Every shown branch is editable; a hidden branch is locked.** There is nothing
to switch between: a label's key already says which branch it goes to, and
Ctrl+E (edit) and Ctrl+D (delete) act on the label you clicked. To protect a
finished branch, untick it --- pressing one of its keys then only shows a
message.

Any label you can **see** can be clicked to select it, play it (V), edit it or
delete it. Where branches overlap, the strip you click in decides which label
is meant. A **prediction**, clicked on its own predictions panel, can be
selected and played too, but it is read-only.

- Each branch has its own **checkbox** (left of its **x** delete button) to
  show or hide it.
- Drag a label row between branch tables to move it; the mapping file
  updates automatically.
- **+** adds a new branch; **x** deletes one (must be empty first).
- Imported **predictions** never use a branch strip: each file gets its own
  panel (see {ref}`target-prediction-panels`).

---

## Assigning branches in `mapping.txt`

Add a third column to any line in `mapping.txt` (any whole number from
`0`; omitted defaults to `0`):

```
0 background
1 song 0
2 peck 0
3 jump 0
4 active 1
5 resting 1
6 sleep 1
```

Here `song`/`peck`/`jump` live on branch 0 (Full) and `active`/`resting`/
`sleep` on branch 1 (Top 1) --- a `song` interval and an `active` interval
can overlap freely. See {doc}`mapping` for the full mapping file format.

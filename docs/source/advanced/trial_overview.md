(target-trial-overview)=
# Trial overview

**Tools → Labels: Trial overview** opens a window with one row per trial, each
showing that trial's labels, so all trials can be compared at a glance. Leave
it open beside the main window while labelling.

- **State labels** are rectangles in the label's colour. **Point labels** are dashes as tall as their row.
  Labels a model wrote and nobody has curated yet are dotted, as on the plots.
- The **spikes** of the unit selected in the neuron table are black ticks
  over the labels of every trial, and follow the selection as it changes.
  With several units selected only the first is drawn, and the toolbar says so. Untick **Spikes** to hide them.
- **Show** picks what stretch of each trial a row holds. *Labelled part* (the
  default) runs from the trial's first label to its last, with the **Padding**
  you set either side, and lines the rows up on the first label. *Whole trial*
  shows each trial from its start. Either way every row shares one time
  scale, so lengths can be compared across trials.
- The rows are the trials the trials table shows: filter the table and the
  overview shows that subset.
- **Branch** picks which label branch the rows show, or *All* to overlay every
  branch. Your choice is remembered the next time you open Ethograph.
- **Condition** picks a column of the trials' metadata, and a strip of colour
  left of each row shows that trial's value in it. The colours are named above
  the rows; hover the strip to read a trial's value. Trials without a value are
  grey. A column with many different numbers is shaded from low to high.
- **Sort** orders the rows: by the time from a trial's first label to its last
  (the default) or by trial duration, both shortest first, or as in the trials
  table.
- About fifty trials are on screen at a time. The mouse wheel and the scroll
  bar move through the rest; Ctrl + wheel zooms.
- The current trial's row has a light band behind it.
- **Click** a row to go to that trial with the time cursor at the time
  clicked. Drag to pan; hover a label for its name, onset and duration.

The overview shows the labels of the individual selected in the sidebar.
